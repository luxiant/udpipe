//! Pure safe Rust TensorFlow `compat.v1`-compatible `LSTM` and `GRU` kernels.
//!
//! Matches `udpipe2.py` cell equations exactly:
//! - `tf.nn.rnn_cell.LSTMCell`: `[x_t, h_{t-1}] @ W + b` split in `(i, j, f, o)`
//!   order with `forget_bias = 1.0` default and `tanh` activation.
//! - `tf.nn.rnn_cell.GRUCell`: `gates` `[D_in + H, 2H]` split in `(r, u)` order
//!   (`reset` first, `update` second), `candidate` `[D_in + H, H]` with
//!   `reset_after = false` (`c = tanh([x_t, r * h_{t-1}] @ W_c + b_c)`), and
//!   state update `h_t = u * h_{t-1} + (1 - u) * c`.
//! - `tf.nn.bidirectional_dynamic_rnn`: zero-masked padding outputs for
//!   `t >= seq_len[b]` and reverse execution over valid prefix `[0..seq_len[b])`.

// DD:DQ-40 — Implement pure safe Rust f32 RNN cells without external ML frameworks.
// DD:DQ-41 — Match udpipe2.py TensorFlow compat.v1 LSTM/GRU gate ordering, forget_bias, reset placement, and bidirectional masking.
// DD:DQ-45 — Enforce TF compat.v1 LSTM (i,j,f,o) forget_bias=1.0, GRU (r,u) reset_after=false, and zero-masked BiRNN padding.
// DD:DQ-14 — Mark extensible RNN weight and output types as #[non_exhaustive] with explicit constructors.
// DD:F-1 — Reject dimension mismatches, invalid sequence lengths, and non-finite inputs via UdpipeError::Tensor.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::ops::{concat_last_dim, sigmoid_scalar};
use crate::tensor::{Tensor, checked_numel};

/// Default forget gate bias used by TensorFlow `tf.nn.rnn_cell.LSTMCell`.
pub const DEFAULT_LSTM_FORGET_BIAS: f32 = 1.0;

/// Strategy for combining forward and backward RNN sequence outputs.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiRnnMerge {
    /// Concatenates forward and backward hidden states along the last axis (`[B, T, 2H]`).
    Concat,
    /// Sums forward and backward hidden states element-wise (`[B, T, H]`), used by UDPipe 2 word-level BiRNNs.
    Sum,
}

/// Weights for a single TensorFlow `compat.v1` `LSTMCell`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LstmWeights {
    input_dim: usize,
    hidden_dim: usize,
    forget_bias: f32,
    kernel: Tensor,
    bias: Tensor,
}

impl LstmWeights {
    /// Creates validated LSTM weights with an explicit `forget_bias`.
    ///
    /// Expected shapes: `kernel` `[input_dim + hidden_dim, 4 * hidden_dim]`,
    /// `bias` `[4 * hidden_dim]`, ordered as `(i, j, f, o)`.
    pub fn new(
        input_dim: usize,
        hidden_dim: usize,
        kernel: Tensor,
        bias: Tensor,
        forget_bias: f32,
    ) -> UdpipeResult<Self> {
        if input_dim == 0 || hidden_dim == 0 {
            return Err(UdpipeError::Tensor(format!(
                "LstmWeights requires positive input_dim and hidden_dim, got ({input_dim}, {hidden_dim})"
            )));
        }
        if !forget_bias.is_finite() {
            return Err(UdpipeError::Tensor(format!(
                "LstmWeights forget_bias must be finite, got {forget_bias}"
            )));
        }
        kernel.validate_finite()?;
        bias.validate_finite()?;
        let expected_in = input_dim.checked_add(hidden_dim).ok_or_else(|| {
            UdpipeError::Tensor("LSTM input+hidden dimension overflow".to_string())
        })?;
        let expected_gates = hidden_dim
            .checked_mul(4)
            .ok_or_else(|| UdpipeError::Tensor("LSTM gate dimension overflow".to_string()))?;
        let (k_rows, k_cols) = kernel.expect_2d()?;
        let b_len = bias.expect_1d()?;
        if k_rows != expected_in || k_cols != expected_gates || b_len != expected_gates {
            return Err(UdpipeError::Tensor(format!(
                "LstmWeights shape mismatch: expected kernel [{expected_in}, {expected_gates}] and bias [{expected_gates}], got {:?} and {:?}",
                kernel.shape(),
                bias.shape()
            )));
        }
        Ok(Self {
            input_dim,
            hidden_dim,
            forget_bias,
            kernel,
            bias,
        })
    }

    /// Creates validated LSTM weights using [`DEFAULT_LSTM_FORGET_BIAS`] (`1.0`).
    pub fn with_default_forget_bias(
        input_dim: usize,
        hidden_dim: usize,
        kernel: Tensor,
        bias: Tensor,
    ) -> UdpipeResult<Self> {
        Self::new(
            input_dim,
            hidden_dim,
            kernel,
            bias,
            DEFAULT_LSTM_FORGET_BIAS,
        )
    }

    /// Creates zero-initialized LSTM weights with [`DEFAULT_LSTM_FORGET_BIAS`].
    pub fn zeros(input_dim: usize, hidden_dim: usize) -> UdpipeResult<Self> {
        let in_total = input_dim.checked_add(hidden_dim).ok_or_else(|| {
            UdpipeError::Tensor("LSTM input+hidden dimension overflow".to_string())
        })?;
        let gates = hidden_dim
            .checked_mul(4)
            .ok_or_else(|| UdpipeError::Tensor("LSTM gate dimension overflow".to_string()))?;
        Self::with_default_forget_bias(
            input_dim,
            hidden_dim,
            Tensor::zeros(vec![in_total, gates])?,
            Tensor::zeros(vec![gates])?,
        )
    }

    /// Returns the input feature dimension.
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Returns the hidden unit dimension.
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Returns the forget gate bias scalar.
    pub fn forget_bias(&self) -> f32 {
        self.forget_bias
    }

    /// Returns the kernel matrix `[input_dim + hidden_dim, 4 * hidden_dim]`.
    pub fn kernel(&self) -> &Tensor {
        &self.kernel
    }

    /// Returns the bias vector `[4 * hidden_dim]`.
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }
}

/// Weights for a single TensorFlow `compat.v1` `GRUCell`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GruWeights {
    input_dim: usize,
    hidden_dim: usize,
    gates_kernel: Tensor,
    gates_bias: Tensor,
    candidate_kernel: Tensor,
    candidate_bias: Tensor,
}

impl GruWeights {
    /// Creates validated GRU weights matching `tf.nn.rnn_cell.GRUCell`.
    ///
    /// Expected shapes:
    /// - `gates_kernel`: `[input_dim + hidden_dim, 2 * hidden_dim]` (`(r, u)` order)
    /// - `gates_bias`: `[2 * hidden_dim]`
    /// - `candidate_kernel`: `[input_dim + hidden_dim, hidden_dim]` (`[x_t, r * h_{t-1}]`)
    /// - `candidate_bias`: `[hidden_dim]`
    pub fn new(
        input_dim: usize,
        hidden_dim: usize,
        gates_kernel: Tensor,
        gates_bias: Tensor,
        candidate_kernel: Tensor,
        candidate_bias: Tensor,
    ) -> UdpipeResult<Self> {
        if input_dim == 0 || hidden_dim == 0 {
            return Err(UdpipeError::Tensor(format!(
                "GruWeights requires positive input_dim and hidden_dim, got ({input_dim}, {hidden_dim})"
            )));
        }
        gates_kernel.validate_finite()?;
        gates_bias.validate_finite()?;
        candidate_kernel.validate_finite()?;
        candidate_bias.validate_finite()?;

        let expected_in = input_dim.checked_add(hidden_dim).ok_or_else(|| {
            UdpipeError::Tensor("GRU input+hidden dimension overflow".to_string())
        })?;
        let expected_gates = hidden_dim
            .checked_mul(2)
            .ok_or_else(|| UdpipeError::Tensor("GRU gate dimension overflow".to_string()))?;
        let (gk_rows, gk_cols) = gates_kernel.expect_2d()?;
        let gb_len = gates_bias.expect_1d()?;
        let (ck_rows, ck_cols) = candidate_kernel.expect_2d()?;
        let cb_len = candidate_bias.expect_1d()?;

        if gk_rows != expected_in
            || gk_cols != expected_gates
            || gb_len != expected_gates
            || ck_rows != expected_in
            || ck_cols != hidden_dim
            || cb_len != hidden_dim
        {
            return Err(UdpipeError::Tensor(format!(
                "GruWeights shape mismatch for ({input_dim}, {hidden_dim}): gates {:?}/{:?}, candidate {:?}/{:?}",
                gates_kernel.shape(),
                gates_bias.shape(),
                candidate_kernel.shape(),
                candidate_bias.shape()
            )));
        }

        Ok(Self {
            input_dim,
            hidden_dim,
            gates_kernel,
            gates_bias,
            candidate_kernel,
            candidate_bias,
        })
    }

    /// Creates zero-initialized GRU weights.
    pub fn zeros(input_dim: usize, hidden_dim: usize) -> UdpipeResult<Self> {
        let in_total = input_dim.checked_add(hidden_dim).ok_or_else(|| {
            UdpipeError::Tensor("GRU input+hidden dimension overflow".to_string())
        })?;
        let gates = hidden_dim
            .checked_mul(2)
            .ok_or_else(|| UdpipeError::Tensor("GRU gate dimension overflow".to_string()))?;
        Self::new(
            input_dim,
            hidden_dim,
            Tensor::zeros(vec![in_total, gates])?,
            Tensor::zeros(vec![gates])?,
            Tensor::zeros(vec![in_total, hidden_dim])?,
            Tensor::zeros(vec![hidden_dim])?,
        )
    }

    /// Returns the input feature dimension.
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Returns the hidden unit dimension.
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Returns the gate kernel `[input_dim + hidden_dim, 2 * hidden_dim]`.
    pub fn gates_kernel(&self) -> &Tensor {
        &self.gates_kernel
    }

    /// Returns the gate bias `[2 * hidden_dim]`.
    pub fn gates_bias(&self) -> &Tensor {
        &self.gates_bias
    }

    /// Returns the candidate kernel `[input_dim + hidden_dim, hidden_dim]`.
    pub fn candidate_kernel(&self) -> &Tensor {
        &self.candidate_kernel
    }

    /// Returns the candidate bias `[hidden_dim]`.
    pub fn candidate_bias(&self) -> &Tensor {
        &self.candidate_bias
    }
}

/// Output of a unidirectional dynamic RNN execution over a padded batch.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RnnOutput {
    /// Per-timestep hidden outputs with shape `[batch, max_time, hidden_dim]`.
    /// Entries at `t >= seq_lens[b]` are guaranteed to be `0.0`.
    pub outputs: Tensor,
    /// Final hidden state per sequence with shape `[batch, hidden_dim]`.
    pub final_h: Tensor,
    /// Final cell state per sequence (`Some([batch, hidden_dim])` for LSTM, `None` for GRU).
    pub final_c: Option<Tensor>,
}

/// Output of a bidirectional dynamic RNN execution over a padded batch.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BiRnnOutput {
    /// Combined per-timestep outputs (`[batch, max_time, 2 * hidden_dim]` for
    /// [`BiRnnMerge::Concat`] or `[batch, max_time, hidden_dim]` for [`BiRnnMerge::Sum`]).
    pub outputs: Tensor,
    /// Final forward hidden state per sequence with shape `[batch, hidden_dim]`.
    pub final_fwd_h: Tensor,
    /// Final backward hidden state per sequence with shape `[batch, hidden_dim]`.
    pub final_bwd_h: Tensor,
}

impl BiRnnOutput {
    /// Concatenates `final_fwd_h` and `final_bwd_h` along axis 1 (`[batch, 2 * hidden_dim]`),
    /// matching UDPipe 2 character-level embedding construction.
    pub fn final_states_concat(&self) -> UdpipeResult<Tensor> {
        concat_last_dim(&[&self.final_fwd_h, &self.final_bwd_h])
    }
}

/// Computes a single TensorFlow `compat.v1` `LSTMCell` step.
pub fn lstm_step(
    input: &[f32],
    prev_h: &[f32],
    prev_c: &[f32],
    weights: &LstmWeights,
) -> UdpipeResult<(Vec<f32>, Vec<f32>)> {
    let d_in = weights.input_dim;
    let h = weights.hidden_dim;
    if input.len() != d_in || prev_h.len() != h || prev_c.len() != h {
        return Err(UdpipeError::Tensor(format!(
            "lstm_step slice length mismatch: input={} (exp {d_in}), prev_h={} (exp {h}), prev_c={} (exp {h})",
            input.len(),
            prev_h.len(),
            prev_c.len()
        )));
    }
    let mut gate_buf = vec![0.0f32; 4 * h];
    let mut next_h = vec![0.0f32; h];
    let mut next_c = vec![0.0f32; h];
    lstm_step_into(
        input,
        prev_h,
        prev_c,
        weights,
        &mut gate_buf,
        &mut next_h,
        &mut next_c,
    )?;
    Ok((next_h, next_c))
}

fn lstm_step_into(
    input: &[f32],
    prev_h: &[f32],
    prev_c: &[f32],
    weights: &LstmWeights,
    gate_buf: &mut [f32],
    next_h: &mut [f32],
    next_c: &mut [f32],
) -> UdpipeResult<()> {
    let d_in = weights.input_dim;
    let h = weights.hidden_dim;
    let gates = 4 * h;
    let kernel = weights.kernel.as_slice();
    let bias = weights.bias.as_slice();

    gate_buf.copy_from_slice(bias);
    for (k, &x_k) in input.iter().enumerate() {
        if x_k == 0.0 {
            continue;
        }
        let row = &kernel[k * gates..(k + 1) * gates];
        for (dst, &w) in gate_buf.iter_mut().zip(row.iter()) {
            *dst += x_k * w;
        }
    }
    for (k, &h_k) in prev_h.iter().enumerate() {
        if h_k == 0.0 {
            continue;
        }
        let row = &kernel[(d_in + k) * gates..(d_in + k + 1) * gates];
        for (dst, &w) in gate_buf.iter_mut().zip(row.iter()) {
            *dst += h_k * w;
        }
    }

    let forget_bias = weights.forget_bias;
    for u in 0..h {
        let i = sigmoid_scalar(gate_buf[u]);
        let j = gate_buf[h + u].tanh();
        let f = sigmoid_scalar(gate_buf[2 * h + u] + forget_bias);
        let o = sigmoid_scalar(gate_buf[3 * h + u]);
        let c = f * prev_c[u] + i * j;
        let out_h = o * c.tanh();
        if !c.is_finite() || !out_h.is_finite() {
            return Err(UdpipeError::Tensor(
                "non-finite state produced during LSTM step".to_string(),
            ));
        }
        next_c[u] = c;
        next_h[u] = out_h;
    }
    Ok(())
}

/// Computes a single TensorFlow `compat.v1` `GRUCell` step.
pub fn gru_step(input: &[f32], prev_h: &[f32], weights: &GruWeights) -> UdpipeResult<Vec<f32>> {
    let d_in = weights.input_dim;
    let h = weights.hidden_dim;
    if input.len() != d_in || prev_h.len() != h {
        return Err(UdpipeError::Tensor(format!(
            "gru_step slice length mismatch: input={} (exp {d_in}), prev_h={} (exp {h})",
            input.len(),
            prev_h.len()
        )));
    }
    let mut gate_buf = vec![0.0f32; 2 * h];
    let mut cand_buf = vec![0.0f32; h];
    let mut next_h = vec![0.0f32; h];
    gru_step_into(
        input,
        prev_h,
        weights,
        &mut gate_buf,
        &mut cand_buf,
        &mut next_h,
    )?;
    Ok(next_h)
}

fn gru_step_into(
    input: &[f32],
    prev_h: &[f32],
    weights: &GruWeights,
    gate_buf: &mut [f32],
    cand_buf: &mut [f32],
    next_h: &mut [f32],
) -> UdpipeResult<()> {
    let d_in = weights.input_dim;
    let h = weights.hidden_dim;
    let gates = 2 * h;
    let gk = weights.gates_kernel.as_slice();
    let gb = weights.gates_bias.as_slice();
    let ck = weights.candidate_kernel.as_slice();
    let cb = weights.candidate_bias.as_slice();

    // 1. Gates: [r, u] = sigmoid([x_t, h_{t-1}] @ W_g + b_g)
    gate_buf.copy_from_slice(gb);
    for (k, &x_k) in input.iter().enumerate() {
        if x_k == 0.0 {
            continue;
        }
        let row = &gk[k * gates..(k + 1) * gates];
        for (dst, &w) in gate_buf.iter_mut().zip(row.iter()) {
            *dst += x_k * w;
        }
    }
    for (k, &h_k) in prev_h.iter().enumerate() {
        if h_k == 0.0 {
            continue;
        }
        let row = &gk[(d_in + k) * gates..(d_in + k + 1) * gates];
        for (dst, &w) in gate_buf.iter_mut().zip(row.iter()) {
            *dst += h_k * w;
        }
    }
    for val in gate_buf.iter_mut() {
        *val = sigmoid_scalar(*val);
    }

    // 2. Candidate: c = tanh([x_t, r * h_{t-1}] @ W_c + b_c)
    cand_buf.copy_from_slice(cb);
    for (k, &x_k) in input.iter().enumerate() {
        if x_k == 0.0 {
            continue;
        }
        let row = &ck[k * h..(k + 1) * h];
        for (dst, &w) in cand_buf.iter_mut().zip(row.iter()) {
            *dst += x_k * w;
        }
    }
    for (k, &h_k) in prev_h.iter().enumerate() {
        let rh = gate_buf[k] * h_k;
        if rh == 0.0 {
            continue;
        }
        let row = &ck[(d_in + k) * h..(d_in + k + 1) * h];
        for (dst, &w) in cand_buf.iter_mut().zip(row.iter()) {
            *dst += rh * w;
        }
    }

    // 3. State update: h_t = u * h_{t-1} + (1 - u) * tanh(c)
    for u in 0..h {
        let update = gate_buf[h + u];
        let cand = cand_buf[u].tanh();
        let out_h = update * prev_h[u] + (1.0 - update) * cand;
        if !out_h.is_finite() {
            return Err(UdpipeError::Tensor(
                "non-finite state produced during GRU step".to_string(),
            ));
        }
        next_h[u] = out_h;
    }
    Ok(())
}

fn validate_batch_inputs(
    inputs: &Tensor,
    seq_lens: &[usize],
    expected_input_dim: usize,
) -> UdpipeResult<(usize, usize, usize)> {
    inputs.validate_finite()?;
    if inputs.ndim() != 3 {
        return Err(UdpipeError::Tensor(format!(
            "RNN expects 3D input [batch, max_time, input_dim], got {:?}",
            inputs.shape()
        )));
    }
    let batch = inputs.shape()[0];
    let max_time = inputs.shape()[1];
    let d_in = inputs.shape()[2];
    if d_in != expected_input_dim {
        return Err(UdpipeError::Tensor(format!(
            "RNN input feature dim {d_in} does not match weights input_dim {expected_input_dim}"
        )));
    }
    if seq_lens.len() != batch {
        return Err(UdpipeError::Tensor(format!(
            "seq_lens length {} does not match batch size {batch}",
            seq_lens.len()
        )));
    }
    for (b, &len) in seq_lens.iter().enumerate() {
        if len > max_time {
            return Err(UdpipeError::Tensor(format!(
                "seq_lens[{b}] ({len}) exceeds max_time ({max_time})"
            )));
        }
    }
    Ok((batch, max_time, d_in))
}

fn run_lstm_direction(
    inputs: &Tensor,
    seq_lens: &[usize],
    weights: &LstmWeights,
    reverse: bool,
) -> UdpipeResult<RnnOutput> {
    let (batch, max_time, d_in) = validate_batch_inputs(inputs, seq_lens, weights.input_dim)?;
    let h = weights.hidden_dim;
    let out_len = checked_numel(&[batch, max_time, h])?;
    let state_len = checked_numel(&[batch, h])?;
    let mut outputs = vec![0.0f32; out_len];
    let mut final_h = vec![0.0f32; state_len];
    let mut final_c = vec![0.0f32; state_len];

    let in_data = inputs.as_slice();
    let mut gate_buf = vec![0.0f32; 4 * h];
    let mut cur_h = vec![0.0f32; h];
    let mut cur_c = vec![0.0f32; h];
    let mut next_h = vec![0.0f32; h];
    let mut next_c = vec![0.0f32; h];

    for (b, &seq_len) in seq_lens.iter().enumerate() {
        cur_h.fill(0.0);
        cur_c.fill(0.0);
        for step in 0..seq_len {
            let t = if reverse { seq_len - 1 - step } else { step };
            let in_offset = (b * max_time + t) * d_in;
            let x_t = &in_data[in_offset..in_offset + d_in];
            lstm_step_into(
                x_t,
                &cur_h,
                &cur_c,
                weights,
                &mut gate_buf,
                &mut next_h,
                &mut next_c,
            )?;
            let out_offset = (b * max_time + t) * h;
            outputs[out_offset..out_offset + h].copy_from_slice(&next_h);
            cur_h.copy_from_slice(&next_h);
            cur_c.copy_from_slice(&next_c);
        }
        final_h[b * h..(b + 1) * h].copy_from_slice(&cur_h);
        final_c[b * h..(b + 1) * h].copy_from_slice(&cur_c);
    }

    Ok(RnnOutput {
        outputs: Tensor::from_vec(vec![batch, max_time, h], outputs)?,
        final_h: Tensor::from_vec(vec![batch, h], final_h)?,
        final_c: Some(Tensor::from_vec(vec![batch, h], final_c)?),
    })
}

fn run_gru_direction(
    inputs: &Tensor,
    seq_lens: &[usize],
    weights: &GruWeights,
    reverse: bool,
) -> UdpipeResult<RnnOutput> {
    let (batch, max_time, d_in) = validate_batch_inputs(inputs, seq_lens, weights.input_dim)?;
    let h = weights.hidden_dim;
    let out_len = checked_numel(&[batch, max_time, h])?;
    let state_len = checked_numel(&[batch, h])?;
    let mut outputs = vec![0.0f32; out_len];
    let mut final_h = vec![0.0f32; state_len];

    let in_data = inputs.as_slice();
    let mut gate_buf = vec![0.0f32; 2 * h];
    let mut cand_buf = vec![0.0f32; h];
    let mut cur_h = vec![0.0f32; h];
    let mut next_h = vec![0.0f32; h];

    for (b, &seq_len) in seq_lens.iter().enumerate() {
        cur_h.fill(0.0);
        for step in 0..seq_len {
            let t = if reverse { seq_len - 1 - step } else { step };
            let in_offset = (b * max_time + t) * d_in;
            let x_t = &in_data[in_offset..in_offset + d_in];
            gru_step_into(
                x_t,
                &cur_h,
                weights,
                &mut gate_buf,
                &mut cand_buf,
                &mut next_h,
            )?;
            let out_offset = (b * max_time + t) * h;
            outputs[out_offset..out_offset + h].copy_from_slice(&next_h);
            cur_h.copy_from_slice(&next_h);
        }
        final_h[b * h..(b + 1) * h].copy_from_slice(&cur_h);
    }

    Ok(RnnOutput {
        outputs: Tensor::from_vec(vec![batch, max_time, h], outputs)?,
        final_h: Tensor::from_vec(vec![batch, h], final_h)?,
        final_c: None,
    })
}

fn merge_bidirectional(
    fwd: RnnOutput,
    bwd: RnnOutput,
    merge: BiRnnMerge,
) -> UdpipeResult<BiRnnOutput> {
    let outputs = match merge {
        BiRnnMerge::Concat => concat_last_dim(&[&fwd.outputs, &bwd.outputs])?,
        BiRnnMerge::Sum => crate::ops::add(&fwd.outputs, &bwd.outputs)?,
    };
    Ok(BiRnnOutput {
        outputs,
        final_fwd_h: fwd.final_h,
        final_bwd_h: bwd.final_h,
    })
}

/// Runs a forward dynamic LSTM over a padded 3D batch `[batch, max_time, input_dim]`.
pub fn lstm_forward(
    inputs: &Tensor,
    seq_lens: &[usize],
    weights: &LstmWeights,
) -> UdpipeResult<RnnOutput> {
    run_lstm_direction(inputs, seq_lens, weights, false)
}

/// Runs a forward dynamic GRU over a padded 3D batch `[batch, max_time, input_dim]`.
pub fn gru_forward(
    inputs: &Tensor,
    seq_lens: &[usize],
    weights: &GruWeights,
) -> UdpipeResult<RnnOutput> {
    run_gru_direction(inputs, seq_lens, weights, false)
}

/// Runs a bidirectional dynamic LSTM with `Concat` or `Sum` output merging.
pub fn bi_lstm(
    inputs: &Tensor,
    seq_lens: &[usize],
    fwd_weights: &LstmWeights,
    bwd_weights: &LstmWeights,
    merge: BiRnnMerge,
) -> UdpipeResult<BiRnnOutput> {
    if fwd_weights.hidden_dim != bwd_weights.hidden_dim
        || fwd_weights.input_dim != bwd_weights.input_dim
    {
        return Err(UdpipeError::Tensor(format!(
            "bi_lstm forward/backward dimension mismatch: fwd=({}, {}), bwd=({}, {})",
            fwd_weights.input_dim,
            fwd_weights.hidden_dim,
            bwd_weights.input_dim,
            bwd_weights.hidden_dim
        )));
    }
    let fwd = run_lstm_direction(inputs, seq_lens, fwd_weights, false)?;
    let bwd = run_lstm_direction(inputs, seq_lens, bwd_weights, true)?;
    merge_bidirectional(fwd, bwd, merge)
}

/// Runs a bidirectional dynamic GRU with `Concat` or `Sum` output merging.
pub fn bi_gru(
    inputs: &Tensor,
    seq_lens: &[usize],
    fwd_weights: &GruWeights,
    bwd_weights: &GruWeights,
    merge: BiRnnMerge,
) -> UdpipeResult<BiRnnOutput> {
    if fwd_weights.hidden_dim != bwd_weights.hidden_dim
        || fwd_weights.input_dim != bwd_weights.input_dim
    {
        return Err(UdpipeError::Tensor(format!(
            "bi_gru forward/backward dimension mismatch: fwd=({}, {}), bwd=({}, {})",
            fwd_weights.input_dim,
            fwd_weights.hidden_dim,
            bwd_weights.input_dim,
            bwd_weights.hidden_dim
        )));
    }
    let fwd = run_gru_direction(inputs, seq_lens, fwd_weights, false)?;
    let bwd = run_gru_direction(inputs, seq_lens, bwd_weights, true)?;
    merge_bidirectional(fwd, bwd, merge)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "mismatch at {i}: actual={a}, expected={b}, diff={}",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn lstm_matches_tf_compat_v1_ijfo_and_forget_bias_equation() {
        // input_dim = 2, hidden_dim = 2, gates = 8 (i0,i1, j0,j1, f0,f1, o0,o1)
        let mut k = vec![0.0f32; 4 * 8];
        for (idx, slot) in k.iter_mut().enumerate() {
            *slot = ((idx as f32) * 0.13 - 1.2).sin() * 0.5;
        }
        let b: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.1).collect();
        let weights = LstmWeights::with_default_forget_bias(
            2,
            2,
            Tensor::from_vec(vec![4, 8], k.clone()).unwrap(),
            Tensor::from_vec(vec![8], b.clone()).unwrap(),
        )
        .unwrap();

        let seq = Tensor::from_vec(
            vec![2, 3, 2],
            vec![
                0.5, -0.25, 0.75, 0.1, -0.4, 0.9, // batch 0 (len 2, t=2 padded)
                -0.2, 0.6, 0.0, 0.0, 0.0, 0.0, // batch 1 (len 1)
            ],
        )
        .unwrap();

        let out = lstm_forward(&seq, &[2, 1], &weights).unwrap();
        assert_eq!(out.outputs.shape(), &[2, 3, 2]);
        // Padded timesteps must be strictly 0.0.
        assert_eq!(&out.outputs.as_slice()[4..6], &[0.0, 0.0]);
        assert_eq!(&out.outputs.as_slice()[8..12], &[0.0, 0.0, 0.0, 0.0]);

        // Manual reference for batch 0 (t=0, t=1)
        let mut h = [0.0f32; 2];
        let mut c = [0.0f32; 2];
        for (step, x) in [[0.5f32, -0.25], [0.75, 0.1]].iter().enumerate() {
            let mut g = [0.0f32; 8];
            let concat = [x[0], x[1], h[0], h[1]];
            for col in 0..8 {
                let mut acc = b[col];
                for row in 0..4 {
                    acc += concat[row] * k[row * 8 + col];
                }
                g[col] = acc;
            }
            for u in 0..2 {
                let i = 1.0 / (1.0 + (-g[u]).exp());
                let j = g[2 + u].tanh();
                let f = 1.0 / (1.0 + (-(g[4 + u] + 1.0)).exp());
                let o = 1.0 / (1.0 + (-g[6 + u]).exp());
                c[u] = f * c[u] + i * j;
                h[u] = o * c[u].tanh();
            }
            assert_close(&out.outputs.as_slice()[step * 2..(step + 1) * 2], &h, 1e-6);
        }
        assert_close(&out.final_h.as_slice()[0..2], &h, 1e-6);
        assert_close(&out.final_c.as_ref().unwrap().as_slice()[0..2], &c, 1e-6);
    }

    #[test]
    fn gru_matches_tf_compat_v1_ru_and_reset_before_matmul_equation() {
        let gk: Vec<f32> = (0..(4 * 4))
            .map(|i| ((i as f32) * 0.27).cos() * 0.4)
            .collect();
        let gb = vec![0.1, -0.2, 0.3, -0.1];
        let ck: Vec<f32> = (0..(4 * 2))
            .map(|i| ((i as f32) * 0.41).sin() * 0.5)
            .collect();
        let cb = vec![0.05, -0.15];
        let weights = GruWeights::new(
            2,
            2,
            Tensor::from_vec(vec![4, 4], gk.clone()).unwrap(),
            Tensor::from_vec(vec![4], gb.clone()).unwrap(),
            Tensor::from_vec(vec![4, 2], ck.clone()).unwrap(),
            Tensor::from_vec(vec![2], cb.clone()).unwrap(),
        )
        .unwrap();

        let x0 = [0.3f32, -0.7];
        let x1 = [-0.5f32, 0.8];
        let (mut h0, mut h1) = (0.0f32, 0.0f32);
        let mut expected_steps = Vec::new();
        for x in [x0, x1] {
            let concat_g = [x[0], x[1], h0, h1];
            let mut g = [0.0f32; 4];
            for col in 0..4 {
                let mut acc = gb[col];
                for row in 0..4 {
                    acc += concat_g[row] * gk[row * 4 + col];
                }
                g[col] = 1.0 / (1.0 + (-acc).exp());
            }
            let r = [g[0], g[1]];
            let u = [g[2], g[3]];
            let concat_c = [x[0], x[1], r[0] * h0, r[1] * h1];
            let mut c = [0.0f32; 2];
            for col in 0..2 {
                let mut acc = cb[col];
                for row in 0..4 {
                    acc += concat_c[row] * ck[row * 2 + col];
                }
                c[col] = acc.tanh();
            }
            h0 = u[0] * h0 + (1.0 - u[0]) * c[0];
            h1 = u[1] * h1 + (1.0 - u[1]) * c[1];
            expected_steps.push([h0, h1]);
        }

        let input = Tensor::from_vec(vec![1, 2, 2], vec![x0[0], x0[1], x1[0], x1[1]]).unwrap();
        let out = gru_forward(&input, &[2], &weights).unwrap();
        assert_close(&out.outputs.as_slice()[0..2], &expected_steps[0], 1e-6);
        assert_close(&out.outputs.as_slice()[2..4], &expected_steps[1], 1e-6);
        assert_close(out.final_h.as_slice(), &expected_steps[1], 1e-6);
    }

    #[test]
    fn bidirectional_merge_modes_zero_lengths_and_validation_work() {
        let fwd = GruWeights::new(
            2,
            2,
            Tensor::from_vec(vec![4, 4], vec![0.2; 16]).unwrap(),
            Tensor::from_vec(vec![4], vec![0.1; 4]).unwrap(),
            Tensor::from_vec(vec![4, 2], vec![0.3; 8]).unwrap(),
            Tensor::from_vec(vec![2], vec![0.05; 2]).unwrap(),
        )
        .unwrap();
        let bwd = GruWeights::new(
            2,
            2,
            Tensor::from_vec(vec![4, 4], vec![-0.15; 16]).unwrap(),
            Tensor::from_vec(vec![4], vec![0.2; 4]).unwrap(),
            Tensor::from_vec(vec![4, 2], vec![0.25; 8]).unwrap(),
            Tensor::from_vec(vec![2], vec![-0.05; 2]).unwrap(),
        )
        .unwrap();

        let input = Tensor::from_vec(
            vec![2, 3, 2],
            vec![
                1.0, 0.5, -0.5, 0.25, 9.0, 9.0, // batch 0: len 2 (t=2 is junk padding)
                3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // batch 1: len 0 (all padded)
            ],
        )
        .unwrap();

        let bi_concat = bi_gru(&input, &[2, 0], &fwd, &bwd, BiRnnMerge::Concat).unwrap();
        assert_eq!(bi_concat.outputs.shape(), &[2, 3, 4]);
        // Padded slot t=2 of batch 0 and all of batch 1 must be exact zeros.
        assert_eq!(&bi_concat.outputs.as_slice()[8..12], &[0.0; 4]);
        assert_eq!(&bi_concat.outputs.as_slice()[12..24], &[0.0; 12]);
        assert_eq!(bi_concat.final_states_concat().unwrap().shape(), &[2, 4]);
        assert_eq!(
            &bi_concat.final_states_concat().unwrap().as_slice()[4..8],
            &[0.0; 4]
        );

        let bi_sum = bi_gru(&input, &[2, 0], &fwd, &bwd, BiRnnMerge::Sum).unwrap();
        assert_eq!(bi_sum.outputs.shape(), &[2, 3, 2]);
        for t in 0..2 {
            for u in 0..2 {
                let f = bi_concat.outputs.as_slice()[t * 4 + u];
                let b = bi_concat.outputs.as_slice()[t * 4 + 2 + u];
                let s = bi_sum.outputs.as_slice()[t * 2 + u];
                assert!((f + b - s).abs() < 1e-6);
            }
        }

        // Empty batch and zero max_time should succeed cleanly.
        let empty = Tensor::zeros(vec![0, 0, 2]).unwrap();
        let empty_out = bi_gru(&empty, &[], &fwd, &bwd, BiRnnMerge::Sum).unwrap();
        assert_eq!(empty_out.outputs.shape(), &[0, 0, 2]);

        // seq_len exceeding max_time must fail with Tensor error.
        assert!(matches!(
            bi_gru(&input, &[4, 0], &fwd, &bwd, BiRnnMerge::Sum),
            Err(UdpipeError::Tensor(_))
        ));
    }
}
