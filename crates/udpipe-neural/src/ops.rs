//! Pure safe Rust `f32` linear algebra, activation, softmax, embedding, and
//! UDPipe 2 Biaffine scoring kernels.
//!
//! All operations enforce deterministic accumulation order and validate shapes,
//! bounds, and finite `f32` invariants before and after execution.

// DD:DQ-40 — Implement pure safe Rust f32 kernels without external ML frameworks.
// DD:DQ-41 — Provide deterministic matmul, linear, embedding, activation, softmax, and UDPipe 2 additive-bias Biaffine kernels.
// DD:DQ-45 — Match udpipe2.py additive-bias Biaffine formula (d + b_d)^T W (h + b_h) without constant-1 augmentation.
// DD:DQ-14 — Mark extensible parameter structs as #[non_exhaustive] with explicit constructors.
// DD:F-1 — Propagate shape, index, and numerical failures through UdpipeError::Tensor.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::tensor::{Tensor, checked_numel, validate_slice_finite};

/// Numerically stable scalar logistic sigmoid avoiding overflow on large negative inputs.
#[inline]
pub(crate) fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Deterministic row-major 2D matrix multiplication (`[M, K] @ [K, N] -> [M, N]`).
///
/// Uses a cache-friendly `i-k-j` loop order with fixed accumulation order.
pub fn matmul_2d(lhs: &Tensor, rhs: &Tensor) -> UdpipeResult<Tensor> {
    lhs.validate_finite()?;
    rhs.validate_finite()?;
    let (m, k_lhs) = lhs.expect_2d()?;
    let (k_rhs, n) = rhs.expect_2d()?;
    if k_lhs != k_rhs {
        return Err(UdpipeError::Tensor(format!(
            "matmul_2d inner dimension mismatch: lhs {:?} vs rhs {:?}",
            lhs.shape(),
            rhs.shape()
        )));
    }
    let out_len = checked_numel(&[m, n])?;
    let mut out = vec![0.0f32; out_len];
    let lhs_data = lhs.as_slice();
    let rhs_data = rhs.as_slice();

    for i in 0..m {
        let out_row = &mut out[i * n..(i + 1) * n];
        let lhs_row = &lhs_data[i * k_lhs..(i + 1) * k_lhs];
        for (k, &a_ik) in lhs_row.iter().enumerate() {
            if a_ik == 0.0 {
                continue;
            }
            let rhs_row = &rhs_data[k * n..(k + 1) * n];
            for (dst, &b_kj) in out_row.iter_mut().zip(rhs_row.iter()) {
                *dst += a_ik * b_kj;
            }
        }
    }

    Tensor::from_vec(vec![m, n], out)
}

/// Deterministic 2D matrix multiplication with transposed right-hand side
/// (`[M, K] @ [N, K]^T -> [M, N]`).
pub fn matmul_2d_transpose_rhs(lhs: &Tensor, rhs: &Tensor) -> UdpipeResult<Tensor> {
    lhs.validate_finite()?;
    rhs.validate_finite()?;
    let (m, k_lhs) = lhs.expect_2d()?;
    let (n, k_rhs) = rhs.expect_2d()?;
    if k_lhs != k_rhs {
        return Err(UdpipeError::Tensor(format!(
            "matmul_2d_transpose_rhs inner dimension mismatch: lhs {:?} vs rhs {:?}",
            lhs.shape(),
            rhs.shape()
        )));
    }
    let out_len = checked_numel(&[m, n])?;
    let mut out = vec![0.0f32; out_len];
    let lhs_data = lhs.as_slice();
    let rhs_data = rhs.as_slice();

    for i in 0..m {
        let lhs_row = &lhs_data[i * k_lhs..(i + 1) * k_lhs];
        let out_row = &mut out[i * n..(i + 1) * n];
        for (j, dst) in out_row.iter_mut().enumerate() {
            let rhs_row = &rhs_data[j * k_rhs..(j + 1) * k_rhs];
            let mut acc = 0.0f32;
            for (&a, &b) in lhs_row.iter().zip(rhs_row.iter()) {
                acc += a * b;
            }
            *dst = acc;
        }
    }

    Tensor::from_vec(vec![m, n], out)
}

/// Adds a 1D bias vector `[D]` across the last axis of an arbitrary-rank tensor `[..., D]`.
pub fn add_bias(input: &Tensor, bias: &Tensor) -> UdpipeResult<Tensor> {
    input.validate_finite()?;
    bias.validate_finite()?;
    let Some(&last_dim) = input.shape().last() else {
        return Err(UdpipeError::Tensor(
            "add_bias requires an input tensor with rank >= 1".to_string(),
        ));
    };
    let bias_dim = bias.expect_1d()?;
    if last_dim != bias_dim {
        return Err(UdpipeError::Tensor(format!(
            "add_bias dimension mismatch: input last dim {last_dim} vs bias {bias_dim}"
        )));
    }
    let mut out = input.as_slice().to_vec();
    if last_dim > 0 {
        let bias_slice = bias.as_slice();
        for chunk in out.chunks_exact_mut(last_dim) {
            for (dst, &b) in chunk.iter_mut().zip(bias_slice.iter()) {
                *dst += b;
            }
        }
    }
    Tensor::from_vec(input.shape().to_vec(), out)
}

/// Applies an affine projection `[..., in_dim] @ [in_dim, out_dim] + bias`
/// matching TensorFlow `tf.layers.dense` kernel layout.
pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> UdpipeResult<Tensor> {
    input.validate_finite()?;
    weight.validate_finite()?;
    if let Some(b) = bias {
        b.validate_finite()?;
    }
    let Some((&in_dim, leading)) = input.shape().split_last() else {
        return Err(UdpipeError::Tensor(
            "linear requires an input tensor with rank >= 1".to_string(),
        ));
    };
    let (w_in, out_dim) = weight.expect_2d()?;
    if in_dim != w_in {
        return Err(UdpipeError::Tensor(format!(
            "linear input dimension mismatch: input last dim {in_dim} vs weight {:?}",
            weight.shape()
        )));
    }
    if let Some(b) = bias {
        let b_dim = b.expect_1d()?;
        if b_dim != out_dim {
            return Err(UdpipeError::Tensor(format!(
                "linear bias dimension mismatch: bias {b_dim} vs weight out_dim {out_dim}"
            )));
        }
    }

    let rows = checked_numel(leading)?;
    let mut out_shape = leading.to_vec();
    out_shape.push(out_dim);
    let out_len = checked_numel(&out_shape)?;
    let mut out = vec![0.0f32; out_len];

    let in_data = input.as_slice();
    let w_data = weight.as_slice();
    let b_slice = bias.map(Tensor::as_slice);

    for r in 0..rows {
        let out_row = &mut out[r * out_dim..(r + 1) * out_dim];
        if let Some(b) = b_slice {
            out_row.copy_from_slice(b);
        }
        let in_row = &in_data[r * in_dim..(r + 1) * in_dim];
        for (k, &x_rk) in in_row.iter().enumerate() {
            if x_rk == 0.0 {
                continue;
            }
            let w_row = &w_data[k * out_dim..(k + 1) * out_dim];
            for (dst, &w_kj) in out_row.iter_mut().zip(w_row.iter()) {
                *dst += x_rk * w_kj;
            }
        }
    }

    Tensor::from_vec(out_shape, out)
}

/// Looks up rows from a 2D embedding table `[vocab, dim]` for a 1D index slice.
pub fn embedding_lookup(table: &Tensor, indices: &[usize]) -> UdpipeResult<Tensor> {
    embedding_lookup_nd(table, &[indices.len()], indices)
}

/// Looks up rows from a 2D embedding table `[vocab, dim]` for arbitrary-rank index coordinates.
pub fn embedding_lookup_nd(
    table: &Tensor,
    index_shape: &[usize],
    indices: &[usize],
) -> UdpipeResult<Tensor> {
    table.validate_finite()?;
    let (vocab, dim) = table.expect_2d()?;
    let expected = checked_numel(index_shape)?;
    if indices.len() != expected {
        return Err(UdpipeError::Tensor(format!(
            "embedding index count {} does not match index_shape {index_shape:?}",
            indices.len()
        )));
    }
    let mut out_shape = index_shape.to_vec();
    out_shape.push(dim);
    let out_len = checked_numel(&out_shape)?;
    let mut out = Vec::with_capacity(out_len);
    let table_data = table.as_slice();

    for (pos, &id) in indices.iter().enumerate() {
        if id >= vocab {
            return Err(UdpipeError::Tensor(format!(
                "embedding index {id} at position {pos} out of bounds for vocab size {vocab}"
            )));
        }
        let start = id * dim;
        out.extend_from_slice(&table_data[start..start + dim]);
    }

    Tensor::from_vec(out_shape, out)
}

/// Element-wise addition of two identically shaped tensors.
pub fn add(lhs: &Tensor, rhs: &Tensor) -> UdpipeResult<Tensor> {
    lhs.validate_finite()?;
    rhs.validate_finite()?;
    if lhs.shape() != rhs.shape() {
        return Err(UdpipeError::Tensor(format!(
            "add shape mismatch: lhs {:?} vs rhs {:?}",
            lhs.shape(),
            rhs.shape()
        )));
    }
    let out: Vec<f32> = lhs
        .as_slice()
        .iter()
        .zip(rhs.as_slice().iter())
        .map(|(&a, &b)| a + b)
        .collect();
    Tensor::from_vec(lhs.shape().to_vec(), out)
}

/// Element-wise multiplication (Hadamard product) of two identically shaped tensors.
pub fn mul(lhs: &Tensor, rhs: &Tensor) -> UdpipeResult<Tensor> {
    lhs.validate_finite()?;
    rhs.validate_finite()?;
    if lhs.shape() != rhs.shape() {
        return Err(UdpipeError::Tensor(format!(
            "mul shape mismatch: lhs {:?} vs rhs {:?}",
            lhs.shape(),
            rhs.shape()
        )));
    }
    let out: Vec<f32> = lhs
        .as_slice()
        .iter()
        .zip(rhs.as_slice().iter())
        .map(|(&a, &b)| a * b)
        .collect();
    Tensor::from_vec(lhs.shape().to_vec(), out)
}

/// Concatenates one or more tensors along their last axis.
pub fn concat_last_dim(tensors: &[&Tensor]) -> UdpipeResult<Tensor> {
    let Some(&first) = tensors.first() else {
        return Err(UdpipeError::Tensor(
            "concat_last_dim requires at least one tensor".to_string(),
        ));
    };
    let Some((_, prefix)) = first.shape().split_last() else {
        return Err(UdpipeError::Tensor(
            "concat_last_dim requires tensors with rank >= 1".to_string(),
        ));
    };

    let mut total_last = 0usize;
    for tensor in tensors {
        tensor.validate_finite()?;
        let Some((&last_dim, t_prefix)) = tensor.shape().split_last() else {
            return Err(UdpipeError::Tensor(
                "concat_last_dim requires tensors with rank >= 1".to_string(),
            ));
        };
        if t_prefix != prefix {
            return Err(UdpipeError::Tensor(format!(
                "concat_last_dim leading shape mismatch: expected {prefix:?}, got {t_prefix:?}"
            )));
        }
        total_last = total_last
            .checked_add(last_dim)
            .ok_or_else(|| UdpipeError::Tensor("concat_last_dim dimension overflow".to_string()))?;
    }

    let rows = checked_numel(prefix)?;
    let mut out_shape = prefix.to_vec();
    out_shape.push(total_last);
    let out_len = checked_numel(&out_shape)?;
    let mut out = Vec::with_capacity(out_len);

    for r in 0..rows {
        for tensor in tensors {
            let last_dim = tensor.shape()[tensor.ndim() - 1];
            let start = r * last_dim;
            out.extend_from_slice(&tensor.as_slice()[start..start + last_dim]);
        }
    }

    Tensor::from_vec(out_shape, out)
}

/// Applies element-wise hyperbolic tangent (`tanh`).
pub fn tanh(input: &Tensor) -> UdpipeResult<Tensor> {
    input.validate_finite()?;
    let out: Vec<f32> = input.as_slice().iter().map(|&x| x.tanh()).collect();
    Tensor::from_vec(input.shape().to_vec(), out)
}

/// Applies element-wise numerically stable logistic sigmoid.
pub fn sigmoid(input: &Tensor) -> UdpipeResult<Tensor> {
    input.validate_finite()?;
    let out: Vec<f32> = input
        .as_slice()
        .iter()
        .map(|&x| sigmoid_scalar(x))
        .collect();
    Tensor::from_vec(input.shape().to_vec(), out)
}

/// Applies element-wise rectified linear unit (`max(0.0, x)`).
pub fn relu(input: &Tensor) -> UdpipeResult<Tensor> {
    input.validate_finite()?;
    let out: Vec<f32> = input
        .as_slice()
        .iter()
        .map(|&x| if x > 0.0 { x } else { 0.0 })
        .collect();
    Tensor::from_vec(input.shape().to_vec(), out)
}

/// Applies element-wise leaky ReLU (`x` if `x >= 0`, else `negative_slope * x`).
pub fn leaky_relu(input: &Tensor, negative_slope: f32) -> UdpipeResult<Tensor> {
    if !negative_slope.is_finite() {
        return Err(UdpipeError::Tensor(format!(
            "leaky_relu negative_slope must be finite, got {negative_slope}"
        )));
    }
    input.validate_finite()?;
    let out: Vec<f32> = input
        .as_slice()
        .iter()
        .map(|&x| if x >= 0.0 { x } else { negative_slope * x })
        .collect();
    Tensor::from_vec(input.shape().to_vec(), out)
}

/// Computes numerically stable softmax along the last axis using max subtraction.
pub fn softmax_last_dim(input: &Tensor) -> UdpipeResult<Tensor> {
    input.validate_finite()?;
    let Some(&last_dim) = input.shape().last() else {
        return Err(UdpipeError::Tensor(
            "softmax_last_dim requires rank >= 1".to_string(),
        ));
    };
    if last_dim == 0 {
        return Err(UdpipeError::Tensor(
            "softmax_last_dim requires non-empty last dimension".to_string(),
        ));
    }

    let mut out = vec![0.0f32; input.len()];
    for (src_row, dst_row) in input
        .as_slice()
        .chunks_exact(last_dim)
        .zip(out.chunks_exact_mut(last_dim))
    {
        let mut max_val = src_row[0];
        for &v in &src_row[1..] {
            if v > max_val {
                max_val = v;
            }
        }
        let mut sum = 0.0f32;
        for (dst, &v) in dst_row.iter_mut().zip(src_row.iter()) {
            let e = (v - max_val).exp();
            *dst = e;
            sum += e;
        }
        for dst in dst_row.iter_mut() {
            *dst /= sum;
        }
    }

    Tensor::from_vec(input.shape().to_vec(), out)
}

/// Computes numerically stable log-softmax along the last axis using max subtraction.
pub fn log_softmax_last_dim(input: &Tensor) -> UdpipeResult<Tensor> {
    input.validate_finite()?;
    let Some(&last_dim) = input.shape().last() else {
        return Err(UdpipeError::Tensor(
            "log_softmax_last_dim requires rank >= 1".to_string(),
        ));
    };
    if last_dim == 0 {
        return Err(UdpipeError::Tensor(
            "log_softmax_last_dim requires non-empty last dimension".to_string(),
        ));
    }

    let mut out = vec![0.0f32; input.len()];
    for (src_row, dst_row) in input
        .as_slice()
        .chunks_exact(last_dim)
        .zip(out.chunks_exact_mut(last_dim))
    {
        let mut max_val = src_row[0];
        for &v in &src_row[1..] {
            if v > max_val {
                max_val = v;
            }
        }
        let mut sum_exp = 0.0f32;
        for &v in src_row {
            sum_exp += (v - max_val).exp();
        }
        let log_sum_exp = sum_exp.ln();
        for (dst, &v) in dst_row.iter_mut().zip(src_row.iter()) {
            *dst = (v - max_val) - log_sum_exp;
        }
    }

    Tensor::from_vec(input.shape().to_vec(), out)
}

/// Returns deterministic argmax indices along the last axis (ties pick the smallest index).
pub fn argmax_last_dim(input: &Tensor) -> UdpipeResult<Vec<usize>> {
    input.validate_finite()?;
    let Some(&last_dim) = input.shape().last() else {
        return Err(UdpipeError::Tensor(
            "argmax_last_dim requires rank >= 1".to_string(),
        ));
    };
    if last_dim == 0 {
        return Err(UdpipeError::Tensor(
            "argmax_last_dim requires non-empty last dimension".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(input.len() / last_dim);
    for row in input.as_slice().chunks_exact(last_dim) {
        let mut best_idx = 0usize;
        let mut best_val = row[0];
        for (idx, &val) in row.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        out.push(best_idx);
    }
    Ok(out)
}

/// Parameters for UDPipe 2 additive-bias Biaffine dependency arc scoring.
///
/// Matches `udpipe2.py` lines 189-195:
/// `((deps + deps_bias) @ biaffine) @ (roots + roots_bias)^T`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BiaffineArcWeights {
    dim: usize,
    deps_bias: Tensor,
    roots_bias: Tensor,
    biaffine: Tensor,
}

impl BiaffineArcWeights {
    /// Creates validated arc Biaffine weights for hidden dimension `dim`.
    pub fn new(deps_bias: Tensor, roots_bias: Tensor, biaffine: Tensor) -> UdpipeResult<Self> {
        deps_bias.validate_finite()?;
        roots_bias.validate_finite()?;
        biaffine.validate_finite()?;
        let dim = deps_bias.expect_1d()?;
        let roots_dim = roots_bias.expect_1d()?;
        let (rows, cols) = biaffine.expect_2d()?;
        if dim == 0 || roots_dim != dim || rows != dim || cols != dim {
            return Err(UdpipeError::Tensor(format!(
                "invalid BiaffineArcWeights shapes: deps_bias {:?}, roots_bias {:?}, biaffine {:?}",
                deps_bias.shape(),
                roots_bias.shape(),
                biaffine.shape()
            )));
        }
        Ok(Self {
            dim,
            deps_bias,
            roots_bias,
            biaffine,
        })
    }

    /// Creates zero-initialized arc Biaffine weights for dimension `dim`.
    pub fn zeros(dim: usize) -> UdpipeResult<Self> {
        if dim == 0 {
            return Err(UdpipeError::Tensor(
                "BiaffineArcWeights dimension must be positive".to_string(),
            ));
        }
        Self::new(
            Tensor::zeros(vec![dim])?,
            Tensor::zeros(vec![dim])?,
            Tensor::zeros(vec![dim, dim])?,
        )
    }

    /// Returns the hidden representation dimension `D`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the dependent additive bias vector `[D]`.
    pub fn deps_bias(&self) -> &Tensor {
        &self.deps_bias
    }

    /// Returns the head/root additive bias vector `[D]`.
    pub fn roots_bias(&self) -> &Tensor {
        &self.roots_bias
    }

    /// Returns the bilinear weight matrix `[D, D]`.
    pub fn biaffine(&self) -> &Tensor {
        &self.biaffine
    }
}

/// Computes UDPipe 2 additive-bias Biaffine arc scores.
///
/// Accepts either 2D inputs (`deps: [T_dep, D]`, `roots: [T_root, D]` -> `[T_dep, T_root]`)
/// or batched 3D inputs (`deps: [B, T_dep, D]`, `roots: [B, T_root, D]` -> `[B, T_dep, T_root]`).
pub fn biaffine_arc(
    deps: &Tensor,
    roots: &Tensor,
    weights: &BiaffineArcWeights,
) -> UdpipeResult<Tensor> {
    deps.validate_finite()?;
    roots.validate_finite()?;
    let d = weights.dim;

    match (deps.shape(), roots.shape()) {
        (&[_t_dep, d_dep], &[_t_root, d_root]) => {
            if d_dep != d || d_root != d {
                return Err(UdpipeError::Tensor(format!(
                    "biaffine_arc dimension mismatch: deps {:?}, roots {:?}, weight dim {d}",
                    deps.shape(),
                    roots.shape()
                )));
            }
            let deps_shifted = add_bias(deps, &weights.deps_bias)?;
            let roots_shifted = add_bias(roots, &weights.roots_bias)?;
            let projected = matmul_2d(&deps_shifted, &weights.biaffine)?;
            matmul_2d_transpose_rhs(&projected, &roots_shifted)
        }
        (&[batch_d, t_dep, d_dep], &[batch_r, t_root, d_root]) => {
            if batch_d != batch_r || d_dep != d || d_root != d {
                return Err(UdpipeError::Tensor(format!(
                    "biaffine_arc 3D shape mismatch: deps {:?}, roots {:?}, weight dim {d}",
                    deps.shape(),
                    roots.shape()
                )));
            }
            let out_len = checked_numel(&[batch_d, t_dep, t_root])?;
            let mut out = Vec::with_capacity(out_len);
            for b in 0..batch_d {
                let dep_b = deps.slice_axis0(b)?;
                let root_b = roots.slice_axis0(b)?;
                let scores_b = biaffine_arc(&dep_b, &root_b, weights)?;
                out.extend_from_slice(scores_b.as_slice());
            }
            Tensor::from_vec(vec![batch_d, t_dep, t_root], out)
        }
        _ => Err(UdpipeError::Tensor(format!(
            "biaffine_arc expects matching 2D or 3D tensors, got deps {:?} and roots {:?}",
            deps.shape(),
            roots.shape()
        ))),
    }
}

/// Parameters for UDPipe 2 additive-bias Biaffine dependency label (DEPREL) scoring.
///
/// Matches `udpipe2.py` lines 220-226:
/// `score[t, r] = ((deps[t] + deps_bias) @ W_r) · (roots[t] + roots_bias)`,
/// where `biaffine` has shape `[P, num_labels * P]`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BiaffineLabelWeights {
    dim: usize,
    num_labels: usize,
    deps_bias: Tensor,
    roots_bias: Tensor,
    biaffine: Tensor,
}

impl BiaffineLabelWeights {
    /// Creates validated label Biaffine weights for dimension `P` and `num_labels` classes.
    pub fn new(
        num_labels: usize,
        deps_bias: Tensor,
        roots_bias: Tensor,
        biaffine: Tensor,
    ) -> UdpipeResult<Self> {
        deps_bias.validate_finite()?;
        roots_bias.validate_finite()?;
        biaffine.validate_finite()?;
        let dim = deps_bias.expect_1d()?;
        let roots_dim = roots_bias.expect_1d()?;
        let (rows, cols) = biaffine.expect_2d()?;
        let expected_cols = checked_numel(&[num_labels, dim])?;
        if num_labels == 0 || dim == 0 || roots_dim != dim || rows != dim || cols != expected_cols {
            return Err(UdpipeError::Tensor(format!(
                "invalid BiaffineLabelWeights shapes: num_labels={num_labels}, deps_bias {:?}, roots_bias {:?}, biaffine {:?}",
                deps_bias.shape(),
                roots_bias.shape(),
                biaffine.shape()
            )));
        }
        Ok(Self {
            dim,
            num_labels,
            deps_bias,
            roots_bias,
            biaffine,
        })
    }

    /// Creates zero-initialized label Biaffine weights for dimension `dim` and `num_labels`.
    pub fn zeros(num_labels: usize, dim: usize) -> UdpipeResult<Self> {
        if num_labels == 0 || dim == 0 {
            return Err(UdpipeError::Tensor(
                "BiaffineLabelWeights num_labels and dim must be positive".to_string(),
            ));
        }
        let cols = checked_numel(&[num_labels, dim])?;
        Self::new(
            num_labels,
            Tensor::zeros(vec![dim])?,
            Tensor::zeros(vec![dim])?,
            Tensor::zeros(vec![dim, cols])?,
        )
    }

    /// Returns the parser label projection dimension `P`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the number of dependency relation classes.
    pub fn num_labels(&self) -> usize {
        self.num_labels
    }

    /// Returns the dependent additive bias `[P]`.
    pub fn deps_bias(&self) -> &Tensor {
        &self.deps_bias
    }

    /// Returns the head additive bias `[P]`.
    pub fn roots_bias(&self) -> &Tensor {
        &self.roots_bias
    }

    /// Returns the flattened bilinear matrix `[P, num_labels * P]`.
    pub fn biaffine(&self) -> &Tensor {
        &self.biaffine
    }
}

/// Computes UDPipe 2 additive-bias Biaffine dependency label scores.
///
/// Accepts either 2D inputs (`deps: [T, P]`, `roots: [T, P]` -> `[T, num_labels]`)
/// or batched 3D inputs (`deps: [B, T, P]`, `roots: [B, T, P]` -> `[B, T, num_labels]`).
pub fn biaffine_label(
    deps: &Tensor,
    roots: &Tensor,
    weights: &BiaffineLabelWeights,
) -> UdpipeResult<Tensor> {
    deps.validate_finite()?;
    roots.validate_finite()?;
    let p = weights.dim;
    let c = weights.num_labels;

    if deps.shape() != roots.shape() {
        return Err(UdpipeError::Tensor(format!(
            "biaffine_label requires identical deps and roots shapes, got {:?} vs {:?}",
            deps.shape(),
            roots.shape()
        )));
    }
    let rank = deps.ndim();
    if rank != 2 && rank != 3 {
        return Err(UdpipeError::Tensor(format!(
            "biaffine_label expects 2D or 3D tensors, got {:?}",
            deps.shape()
        )));
    }
    let last_dim = deps.shape()[rank - 1];
    if last_dim != p {
        return Err(UdpipeError::Tensor(format!(
            "biaffine_label feature dim {last_dim} does not match weight dim {p}"
        )));
    }

    let leading = &deps.shape()[..rank - 1];
    let total_tokens = checked_numel(leading)?;
    let deps_2d = deps.reshape(vec![total_tokens, p])?;
    let roots_2d = roots.reshape(vec![total_tokens, p])?;

    let deps_shifted = add_bias(&deps_2d, &weights.deps_bias)?;
    let roots_shifted = add_bias(&roots_2d, &weights.roots_bias)?;
    let projected = matmul_2d(&deps_shifted, &weights.biaffine)?;
    let proj_data = projected.as_slice();
    let root_data = roots_shifted.as_slice();

    let out_len = checked_numel(&[total_tokens, c])?;
    let mut out = vec![0.0f32; out_len];
    let row_stride = c * p;

    for t in 0..total_tokens {
        let root_vec = &root_data[t * p..(t + 1) * p];
        let proj_row = &proj_data[t * row_stride..(t + 1) * row_stride];
        let out_row = &mut out[t * c..(t + 1) * c];
        for (r, dst) in out_row.iter_mut().enumerate() {
            let proj_r = &proj_row[r * p..(r + 1) * p];
            let mut acc = 0.0f32;
            for (&a, &b) in proj_r.iter().zip(root_vec.iter()) {
                acc += a * b;
            }
            *dst = acc;
        }
    }

    validate_slice_finite(&out)?;
    let mut out_shape = leading.to_vec();
    out_shape.push(c);
    Tensor::from_vec(out_shape, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "mismatch at index {i}: actual={a}, expected={b}, diff={}",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn matmul_linear_embedding_and_concat_match_reference() {
        let a = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Tensor::from_vec(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let c = matmul_2d(&a, &b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        assert_close(c.as_slice(), &[58.0, 64.0, 139.0, 154.0], 1e-6);

        let bias = Tensor::from_vec(vec![2], vec![0.5, -1.0]).unwrap();
        let lin = linear(&a, &b, Some(&bias)).unwrap();
        assert_close(lin.as_slice(), &[58.5, 63.0, 139.5, 153.0], 1e-6);

        let table = Tensor::from_vec(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let emb = embedding_lookup(&table, &[2, 0, 1]).unwrap();
        assert_eq!(emb.shape(), &[3, 2]);
        assert_close(emb.as_slice(), &[5.0, 6.0, 1.0, 2.0, 3.0, 4.0], 1e-6);
        assert!(matches!(
            embedding_lookup(&table, &[3]),
            Err(UdpipeError::Tensor(_))
        ));

        let cat = concat_last_dim(&[&a, &c]).unwrap();
        assert_eq!(cat.shape(), &[2, 5]);
        assert_close(
            cat.as_slice(),
            &[1.0, 2.0, 3.0, 58.0, 64.0, 4.0, 5.0, 6.0, 139.0, 154.0],
            1e-6,
        );
    }

    #[test]
    fn activations_softmax_and_argmax_are_numerically_stable_and_deterministic() {
        let x =
            Tensor::from_vec(vec![2, 3], vec![-100.0, 0.0, 100.0, 1000.0, 1000.0, 999.0]).unwrap();
        let sig = sigmoid(&x).unwrap();
        assert_close(&sig.as_slice()[0..3], &[0.0, 0.5, 1.0], 1e-6);

        let r = relu(&Tensor::from_vec(vec![3], vec![-2.0, 0.0, 3.5]).unwrap()).unwrap();
        assert_close(r.as_slice(), &[0.0, 0.0, 3.5], 1e-6);

        let lr = leaky_relu(
            &Tensor::from_vec(vec![3], vec![-2.0, 0.0, 3.5]).unwrap(),
            0.1,
        )
        .unwrap();
        assert_close(lr.as_slice(), &[-0.2, 0.0, 3.5], 1e-6);

        let sm = softmax_last_dim(&x).unwrap();
        let row1_sum: f32 = sm.as_slice()[3..6].iter().sum();
        assert!((row1_sum - 1.0).abs() < 1e-6);

        let lsm = log_softmax_last_dim(&x).unwrap();
        for (&p, &lp) in sm.as_slice()[3..6].iter().zip(lsm.as_slice()[3..6].iter()) {
            assert!((p - lp.exp()).abs() < 1e-6);
        }

        // Tie on row 1 between indices 0 and 1 must deterministically pick index 0.
        assert_eq!(argmax_last_dim(&x).unwrap(), vec![2, 0]);
    }

    #[test]
    fn biaffine_arc_and_label_match_additive_bias_udpipe2_formula() {
        // D = 2, T_dep = 2, T_root = 3
        let deps = Tensor::from_vec(vec![1, 2, 2], vec![1.0, -0.5, 0.25, 2.0]).unwrap();
        let roots = Tensor::from_vec(vec![1, 3, 2], vec![0.5, 1.0, -1.0, 0.5, 2.0, -0.25]).unwrap();
        let weights = BiaffineArcWeights::new(
            Tensor::from_vec(vec![2], vec![0.1, -0.2]).unwrap(),
            Tensor::from_vec(vec![2], vec![-0.3, 0.4]).unwrap(),
            Tensor::from_vec(vec![2, 2], vec![0.5, -0.25, 1.0, 0.75]).unwrap(),
        )
        .unwrap();

        let scores = biaffine_arc(&deps, &roots, &weights).unwrap();
        assert_eq!(scores.shape(), &[1, 2, 3]);

        // Manual verification of ((d + bd)^T W (h + bh))
        let bd = [0.1f32, -0.2];
        let bh = [-0.3f32, 0.4];
        let w = [[0.5f32, -0.25], [1.0, 0.75]];
        let d_vecs = [[1.0f32, -0.5], [0.25, 2.0]];
        let h_vecs = [[0.5f32, 1.0], [-1.0, 0.5], [2.0, -0.25]];
        let mut expected = Vec::new();
        for dv in &d_vecs {
            let d0 = dv[0] + bd[0];
            let d1 = dv[1] + bd[1];
            let p0 = d0 * w[0][0] + d1 * w[1][0];
            let p1 = d0 * w[0][1] + d1 * w[1][1];
            for hv in &h_vecs {
                expected.push(p0 * (hv[0] + bh[0]) + p1 * (hv[1] + bh[1]));
            }
        }
        assert_close(scores.as_slice(), &expected, 1e-6);

        // Label Biaffine: B = 1, T = 2, P = 2, C = 3
        let l_deps = Tensor::from_vec(vec![1, 2, 2], vec![0.5, -1.0, 1.5, 0.25]).unwrap();
        let l_roots = Tensor::from_vec(vec![1, 2, 2], vec![-0.5, 2.0, 0.75, -0.25]).unwrap();
        let l_weights = BiaffineLabelWeights::new(
            3,
            Tensor::from_vec(vec![2], vec![0.2, -0.1]).unwrap(),
            Tensor::from_vec(vec![2], vec![-0.4, 0.3]).unwrap(),
            Tensor::from_vec(
                vec![2, 6],
                vec![
                    0.5, -0.2, 0.1, 0.4, -0.3, 0.6, // row 0 across 3 labels x 2
                    -0.1, 0.8, 0.25, -0.5, 0.7, -0.2, // row 1 across 3 labels x 2
                ],
            )
            .unwrap(),
        )
        .unwrap();

        let label_scores = biaffine_label(&l_deps, &l_roots, &l_weights).unwrap();
        assert_eq!(label_scores.shape(), &[1, 2, 3]);

        // Manual check for token 0 and token 1 across 3 classes
        let mut expected_lbl = Vec::new();
        let w_flat = l_weights.biaffine().as_slice();
        for t in 0..2 {
            let d0 = l_deps.as_slice()[t * 2] + 0.2;
            let d1 = l_deps.as_slice()[t * 2 + 1] - 0.1;
            let h0 = l_roots.as_slice()[t * 2] - 0.4;
            let h1 = l_roots.as_slice()[t * 2 + 1] + 0.3;
            for r in 0..3 {
                let p0 = d0 * w_flat[r * 2] + d1 * w_flat[6 + r * 2];
                let p1 = d0 * w_flat[r * 2 + 1] + d1 * w_flat[6 + r * 2 + 1];
                expected_lbl.push(p0 * h0 + p1 * h1);
            }
        }
        assert_close(label_scores.as_slice(), &expected_lbl, 1e-6);
    }
}
