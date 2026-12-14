//! `candle-core` UDPipe 2 multi-task training graph, losses, two-layer dropout,
//! deterministic TF 1.x initialization, and canonical [`Udpipe2Weights`] conversion.
//!
//! Reproduces `crates/udpipe-neural/src/network.rs` (`udpipe2.py`) equations 1:1
//! using low-level `candle-core` operations while keeping every `candle_core`
//! type strictly crate-internal (`F-2`).

// DD:DQ-62 — Implement candle-core UDPipe 2 multi-task training graph with Udpipe2Weights round-trip and < 1e-5 eval parity.
// DD:DQ-63 — Implement SUM_BY_NONZERO_WEIGHTS multi-task loss, label smoothing, two-layer dropout, and TF 1.x deterministic init.
// DD:DQ-67 — Enforce STOP-0 rulings on rnn_layers == 0 argmax tag embeddings, TF 1.x biases, head masking, and special-token dropout preservation.
// DD:F-1 — Reject invalid dimensions, out-of-range gold heads, and non-finite weights explicitly without panics.
// DD:F-2 — Keep candle_core Device, Tensor, and Var strictly crate-internal behind UdpipeError.

use std::collections::{BTreeMap, BTreeSet};

use candle_core::{Device, Tensor as CandleTensor, Var};
use udpipe_resf_core::{DatasetBatch, DatasetMappings, FactorKind, ROOT_ID, UNK_ID};
use udpipe_resf_infra::json::Udpipe2Manifest;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};
use udpipe_resf_neural::{
    BiaffineArcWeights, BiaffineLabelWeights, DEFAULT_LSTM_FORGET_BIAS, DenseWeights, GruWeights,
    LstmWeights, PARSER_TAG_EMBED_DIM, ParserTagEmbeddings, ParserWeights, RnnLayerWeights,
    TagHeadWeights, Tensor as NeuralTensor, Udpipe2Weights,
};

use crate::device::{map_candle_err, tensor_log_softmax, tensor_sigmoid};
use crate::optim::ParamSpec;
use crate::rng::{TrainRng, var_from_f32};

/// Validated structural dimensions derived from [`Udpipe2Manifest`] and [`DatasetMappings`].
#[derive(Debug, Clone)]
pub(crate) struct GraphDimensions {
    pub active_tags: Vec<FactorKind>,
    pub num_words: usize,
    pub num_chars: usize,
    pub num_variants: usize,
    pub num_deprels: usize,
    pub add_we_cle: bool,
    pub input_dim: usize,
    pub shared_out_dim: usize,
    pub tag_hidden_dim: usize,
    pub parser_in_dim: usize,
    pub parser_hidden_dim: usize,
}

/// Parses and validates `manifest.tags`, rejecting unknown or duplicate tags.
pub(crate) fn parse_manifest_tags(tags_field: &str) -> UdpipeResult<Vec<FactorKind>> {
    let mut parsed = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in tags_field
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let kind = match raw {
            "UPOS" => FactorKind::Upos,
            "XPOS" => FactorKind::Xpos,
            "FEATS" => FactorKind::Feats,
            "LEMMAS" => FactorKind::Lemmas,
            other => {
                return Err(UdpipeError::Model(format!(
                    "unsupported tag '{other}' in manifest.tags (allowed: UPOS, XPOS, FEATS, LEMMAS)"
                )));
            }
        };
        if !seen.insert(kind) {
            return Err(UdpipeError::Model(format!(
                "duplicate tag '{raw}' in manifest.tags"
            )));
        }
        parsed.push(kind);
    }
    Ok(parsed)
}

/// Computes and validates UDPipe 2 graph dimensions matching `udpipe-resf-neural`.
pub(crate) fn compute_graph_dimensions(
    manifest: &Udpipe2Manifest,
    mappings: &DatasetMappings,
) -> UdpipeResult<GraphDimensions> {
    if manifest.rnn_cell != "LSTM" && manifest.rnn_cell != "GRU" {
        return Err(UdpipeError::Model(format!(
            "unsupported manifest.rnn_cell '{}' (expected 'LSTM' or 'GRU')",
            manifest.rnn_cell
        )));
    }
    let active_tags = parse_manifest_tags(&manifest.tags)?;
    if active_tags.is_empty() && !manifest.parse {
        return Err(UdpipeError::Config(
            "UDPipe 2 training requires at least one tag in manifest.tags or manifest.parse = true"
                .to_string(),
        ));
    }
    if active_tags.is_empty() && manifest.rnn_layers_tagger > 0 {
        return Err(UdpipeError::Model(
            "manifest specifies rnn_layers_tagger > 0 while manifest.tags is empty".to_string(),
        ));
    }

    let forms_vocab = mappings.factor_vocab(FactorKind::Forms).ok_or_else(|| {
        UdpipeError::Model("dataset mappings missing required FORMS vocabulary".to_string())
    })?;
    let deprel_vocab = mappings.factor_vocab(FactorKind::Deprel).ok_or_else(|| {
        UdpipeError::Model("dataset mappings missing required DEPREL vocabulary".to_string())
    })?;
    let num_words = forms_vocab.len();
    let num_chars = mappings.char_vocab.len();
    let num_variants = mappings.variants.len();
    let num_deprels = deprel_vocab.len();

    if num_words < 3 || num_chars < 3 {
        return Err(UdpipeError::Model(
            "FORMS and char_vocab must contain at least <pad>, <unk>, <root>".to_string(),
        ));
    }

    let add_we_cle = manifest.we_dim > 0
        && manifest.cle_dim > 0
        && 2usize
            .checked_mul(manifest.cle_dim)
            .is_some_and(|d| d == manifest.we_dim);
    let cle_concat_dim = if manifest.cle_dim > 0 && !add_we_cle {
        manifest.cle_dim.checked_mul(2).ok_or_else(|| {
            UdpipeError::Model("cle_dim * 2 overflow in input dimension".to_string())
        })?
    } else {
        0
    };
    let variant_part = if num_variants > 1 && manifest.variant_dim > 0 {
        manifest.variant_dim
    } else {
        0
    };
    let input_dim = manifest
        .we_dim
        .checked_add(cle_concat_dim)
        .and_then(|v| v.checked_add(variant_part))
        .and_then(|v| v.checked_add(mappings.embeddings_size))
        .ok_or_else(|| UdpipeError::Model("total input_dim overflow".to_string()))?;
    if input_dim == 0 {
        return Err(UdpipeError::Model(
            "total network input dimension is zero (enable we_dim, cle_dim, variants, or embeddings_size)"
                .to_string(),
        ));
    }

    if (manifest.rnn_layers > 0
        || manifest.rnn_layers_tagger > 0
        || (manifest.parse && manifest.rnn_layers_parser > 0))
        && manifest.rnn_cell_dim == 0
    {
        return Err(UdpipeError::Model(
            "manifest.rnn_cell_dim must be positive when RNN layers are enabled".to_string(),
        ));
    }

    let shared_out_dim = if manifest.rnn_layers > 0 {
        manifest.rnn_cell_dim
    } else {
        input_dim
    };
    let tag_hidden_dim = if manifest.rnn_layers_tagger > 0 {
        manifest.rnn_cell_dim
    } else {
        shared_out_dim
    };

    if manifest.tag_layers > 0 && !active_tags.is_empty() && tag_hidden_dim != manifest.rnn_cell_dim
    {
        return Err(UdpipeError::Model(format!(
            "tag residual dense layers require tag_hidden_dim ({tag_hidden_dim}) == rnn_cell_dim ({})",
            manifest.rnn_cell_dim
        )));
    }
    for &tag in &active_tags {
        let vocab = mappings.factor_vocab(tag).ok_or_else(|| {
            UdpipeError::Model(format!("missing vocabulary for tag '{}'", tag.as_str()))
        })?;
        if vocab.is_empty() {
            return Err(UdpipeError::Model(format!(
                "vocabulary for tag '{}' cannot be empty",
                tag.as_str()
            )));
        }
    }

    let parser_in_dim = if manifest.parse && manifest.rnn_layers == 0 {
        for required in [FactorKind::Upos, FactorKind::Xpos, FactorKind::Feats] {
            if !active_tags.contains(&required) {
                return Err(UdpipeError::Model(format!(
                    "rnn_layers == 0 parser requires '{}' in manifest.tags",
                    required.as_str()
                )));
            }
        }
        input_dim
            .checked_add(3 * PARSER_TAG_EMBED_DIM)
            .ok_or_else(|| UdpipeError::Model("parser input_dim overflow".to_string()))?
    } else {
        shared_out_dim
    };
    let parser_hidden_dim = if manifest.parse && manifest.rnn_layers_parser > 0 {
        manifest.rnn_cell_dim
    } else {
        parser_in_dim
    };
    if manifest.parse {
        if manifest.parser_layers > 0 && parser_hidden_dim != manifest.rnn_cell_dim {
            return Err(UdpipeError::Model(format!(
                "parser residual arc layers require parser_hidden_dim ({parser_hidden_dim}) == rnn_cell_dim ({})",
                manifest.rnn_cell_dim
            )));
        }
        if manifest.parser_deprel_dim == 0 {
            return Err(UdpipeError::Model(
                "manifest.parser_deprel_dim must be positive when parse is enabled".to_string(),
            ));
        }
        if num_deprels == 0 {
            return Err(UdpipeError::Model(
                "DEPREL vocabulary cannot be empty when parse is enabled".to_string(),
            ));
        }
    }

    Ok(GraphDimensions {
        active_tags,
        num_words,
        num_chars,
        num_variants,
        num_deprels,
        add_we_cle,
        input_dim,
        shared_out_dim,
        tag_hidden_dim,
        parser_in_dim,
        parser_hidden_dim,
    })
}

struct DenseVars {
    kernel: Var,
    bias: Var,
    in_dim: usize,
    out_dim: usize,
}

impl DenseVars {
    fn init(
        in_dim: usize,
        out_dim: usize,
        rng: &mut TrainRng,
        device: &Device,
    ) -> UdpipeResult<Self> {
        let kernel = var_from_f32(
            rng.init_glorot_uniform(in_dim, out_dim)?,
            &[in_dim, out_dim],
            device,
        )?;
        let bias = var_from_f32(TrainRng::init_constant(out_dim, 0.0)?, &[out_dim], device)?;
        Ok(Self {
            kernel,
            bias,
            in_dim,
            out_dim,
        })
    }

    #[cfg(test)]
    fn from_weights(w: &DenseWeights, device: &Device) -> UdpipeResult<Self> {
        let kernel = var_from_f32(w.kernel().as_slice().to_vec(), w.kernel().shape(), device)?;
        let bias = var_from_f32(w.bias().as_slice().to_vec(), w.bias().shape(), device)?;
        Ok(Self {
            kernel,
            bias,
            in_dim: w.in_dim(),
            out_dim: w.out_dim(),
        })
    }

    fn export(&self) -> UdpipeResult<DenseWeights> {
        DenseWeights::new(
            var_to_neural_tensor(&self.kernel)?,
            var_to_neural_tensor(&self.bias)?,
        )
    }

    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        out.push(ParamSpec::dense(self.kernel.clone()));
        out.push(ParamSpec::bias(self.bias.clone()));
    }

    fn forward_3d(&self, x: &CandleTensor) -> UdpipeResult<CandleTensor> {
        let (b, t, d) = x
            .dims3()
            .map_err(|err| map_candle_err("dense forward_3d dims3", err))?;
        if d != self.in_dim {
            return Err(UdpipeError::Tensor(format!(
                "dense input dim {d} does not match expected {}",
                self.in_dim
            )));
        }
        let flat = x
            .contiguous()
            .and_then(|c| c.reshape((b * t, d)))
            .map_err(|err| map_candle_err("dense flatten", err))?;
        let proj = flat
            .matmul(self.kernel.as_tensor())
            .and_then(|m| m.broadcast_add(self.bias.as_tensor()))
            .and_then(|m| m.reshape((b, t, self.out_dim)))
            .map_err(|err| map_candle_err("dense matmul+bias", err))?;
        Ok(proj)
    }
}

struct LstmCellVars {
    input_dim: usize,
    hidden_dim: usize,
    forget_bias: f32,
    kernel: Var,
    bias: Var,
}

impl LstmCellVars {
    fn init(
        input_dim: usize,
        hidden_dim: usize,
        rng: &mut TrainRng,
        device: &Device,
    ) -> UdpipeResult<Self> {
        let in_total = input_dim + hidden_dim;
        let gates = 4 * hidden_dim;
        let kernel = var_from_f32(
            rng.init_glorot_uniform(in_total, gates)?,
            &[in_total, gates],
            device,
        )?;
        let bias = var_from_f32(TrainRng::init_constant(gates, 0.0)?, &[gates], device)?;
        Ok(Self {
            input_dim,
            hidden_dim,
            forget_bias: DEFAULT_LSTM_FORGET_BIAS,
            kernel,
            bias,
        })
    }

    #[cfg(test)]
    fn from_weights(w: &LstmWeights, device: &Device) -> UdpipeResult<Self> {
        Ok(Self {
            input_dim: w.input_dim(),
            hidden_dim: w.hidden_dim(),
            forget_bias: w.forget_bias(),
            kernel: var_from_f32(w.kernel().as_slice().to_vec(), w.kernel().shape(), device)?,
            bias: var_from_f32(w.bias().as_slice().to_vec(), w.bias().shape(), device)?,
        })
    }

    fn export(&self) -> UdpipeResult<LstmWeights> {
        LstmWeights::new(
            self.input_dim,
            self.hidden_dim,
            var_to_neural_tensor(&self.kernel)?,
            var_to_neural_tensor(&self.bias)?,
            self.forget_bias,
        )
    }

    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        out.push(ParamSpec::dense(self.kernel.clone()));
        out.push(ParamSpec::bias(self.bias.clone()));
    }

    fn step(
        &self,
        x_t: &CandleTensor,
        h_prev: &CandleTensor,
        c_prev: &CandleTensor,
    ) -> UdpipeResult<(CandleTensor, CandleTensor)> {
        let h = self.hidden_dim;
        let xh = CandleTensor::cat(&[x_t, h_prev], 1)
            .map_err(|err| map_candle_err("LSTM cat [x, h]", err))?;
        let gates = xh
            .matmul(self.kernel.as_tensor())
            .and_then(|m| m.broadcast_add(self.bias.as_tensor()))
            .map_err(|err| map_candle_err("LSTM gates matmul+bias", err))?;

        let i_gate = tensor_sigmoid(
            &gates
                .narrow(1, 0, h)
                .map_err(|err| map_candle_err("LSTM narrow i", err))?,
        )?;
        let j_gate = gates
            .narrow(1, h, h)
            .and_then(|g| g.tanh())
            .map_err(|err| map_candle_err("LSTM tanh j", err))?;
        let f_pre = gates
            .narrow(1, 2 * h, h)
            .and_then(|g| g.affine(1.0, f64::from(self.forget_bias)))
            .map_err(|err| map_candle_err("LSTM forget_bias", err))?;
        let f_gate = tensor_sigmoid(&f_pre)?;
        let o_gate = tensor_sigmoid(
            &gates
                .narrow(1, 3 * h, h)
                .map_err(|err| map_candle_err("LSTM narrow o", err))?,
        )?;

        let c_next = f_gate
            .mul(c_prev)
            .and_then(|fc| fc.add(&i_gate.mul(&j_gate)?))
            .map_err(|err| map_candle_err("LSTM c_next", err))?;
        let h_next = c_next
            .tanh()
            .and_then(|tc| o_gate.mul(&tc))
            .map_err(|err| map_candle_err("LSTM h_next", err))?;
        Ok((h_next, c_next))
    }
}

struct GruCellVars {
    input_dim: usize,
    hidden_dim: usize,
    gates_kernel: Var,
    gates_bias: Var,
    candidate_kernel: Var,
    candidate_bias: Var,
}

impl GruCellVars {
    fn init(
        input_dim: usize,
        hidden_dim: usize,
        rng: &mut TrainRng,
        device: &Device,
    ) -> UdpipeResult<Self> {
        let in_total = input_dim + hidden_dim;
        let gates_dim = 2 * hidden_dim;
        let gates_kernel = var_from_f32(
            rng.init_glorot_uniform(in_total, gates_dim)?,
            &[in_total, gates_dim],
            device,
        )?;
        // TF 1.x GRUCell default bias_initializer is constant 1.0 for gates_bias and 0.0 for candidate_bias.
        let gates_bias = var_from_f32(
            TrainRng::init_constant(gates_dim, 1.0)?,
            &[gates_dim],
            device,
        )?;
        let candidate_kernel = var_from_f32(
            rng.init_glorot_uniform(in_total, hidden_dim)?,
            &[in_total, hidden_dim],
            device,
        )?;
        let candidate_bias = var_from_f32(
            TrainRng::init_constant(hidden_dim, 0.0)?,
            &[hidden_dim],
            device,
        )?;
        Ok(Self {
            input_dim,
            hidden_dim,
            gates_kernel,
            gates_bias,
            candidate_kernel,
            candidate_bias,
        })
    }

    #[cfg(test)]
    fn from_weights(w: &GruWeights, device: &Device) -> UdpipeResult<Self> {
        Ok(Self {
            input_dim: w.input_dim(),
            hidden_dim: w.hidden_dim(),
            gates_kernel: var_from_f32(
                w.gates_kernel().as_slice().to_vec(),
                w.gates_kernel().shape(),
                device,
            )?,
            gates_bias: var_from_f32(
                w.gates_bias().as_slice().to_vec(),
                w.gates_bias().shape(),
                device,
            )?,
            candidate_kernel: var_from_f32(
                w.candidate_kernel().as_slice().to_vec(),
                w.candidate_kernel().shape(),
                device,
            )?,
            candidate_bias: var_from_f32(
                w.candidate_bias().as_slice().to_vec(),
                w.candidate_bias().shape(),
                device,
            )?,
        })
    }

    fn export(&self) -> UdpipeResult<GruWeights> {
        GruWeights::new(
            self.input_dim,
            self.hidden_dim,
            var_to_neural_tensor(&self.gates_kernel)?,
            var_to_neural_tensor(&self.gates_bias)?,
            var_to_neural_tensor(&self.candidate_kernel)?,
            var_to_neural_tensor(&self.candidate_bias)?,
        )
    }

    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        out.push(ParamSpec::dense(self.gates_kernel.clone()));
        out.push(ParamSpec::bias(self.gates_bias.clone()));
        out.push(ParamSpec::dense(self.candidate_kernel.clone()));
        out.push(ParamSpec::bias(self.candidate_bias.clone()));
    }

    fn step(&self, x_t: &CandleTensor, h_prev: &CandleTensor) -> UdpipeResult<CandleTensor> {
        let h = self.hidden_dim;
        let xh = CandleTensor::cat(&[x_t, h_prev], 1)
            .map_err(|err| map_candle_err("GRU cat [x, h]", err))?;
        let gates_pre = xh
            .matmul(self.gates_kernel.as_tensor())
            .and_then(|m| m.broadcast_add(self.gates_bias.as_tensor()))
            .map_err(|err| map_candle_err("GRU gates matmul+bias", err))?;
        let ru = tensor_sigmoid(&gates_pre)?;
        let r = ru
            .narrow(1, 0, h)
            .map_err(|err| map_candle_err("GRU narrow r", err))?;
        let u = ru
            .narrow(1, h, h)
            .map_err(|err| map_candle_err("GRU narrow u", err))?;

        let rh = r
            .mul(h_prev)
            .map_err(|err| map_candle_err("GRU r * h", err))?;
        let xrh = CandleTensor::cat(&[x_t, &rh], 1)
            .map_err(|err| map_candle_err("GRU cat [x, r*h]", err))?;
        let cand = xrh
            .matmul(self.candidate_kernel.as_tensor())
            .and_then(|m| m.broadcast_add(self.candidate_bias.as_tensor()))
            .and_then(|m| m.tanh())
            .map_err(|err| map_candle_err("GRU candidate tanh", err))?;

        let one_minus_u = u
            .affine(-1.0, 1.0)
            .map_err(|err| map_candle_err("GRU 1 - u", err))?;
        let h_next = u
            .mul(h_prev)
            .and_then(|uh| uh.add(&one_minus_u.mul(&cand)?))
            .map_err(|err| map_candle_err("GRU h_next", err))?;
        Ok(h_next)
    }
}

enum RnnLayerVars {
    Lstm {
        fwd: LstmCellVars,
        bwd: LstmCellVars,
    },
    Gru {
        fwd: GruCellVars,
        bwd: GruCellVars,
    },
}

impl RnnLayerVars {
    fn init(
        cell_type: &str,
        input_dim: usize,
        hidden_dim: usize,
        rng: &mut TrainRng,
        device: &Device,
    ) -> UdpipeResult<Self> {
        match cell_type {
            "LSTM" => Ok(Self::Lstm {
                fwd: LstmCellVars::init(input_dim, hidden_dim, rng, device)?,
                bwd: LstmCellVars::init(input_dim, hidden_dim, rng, device)?,
            }),
            "GRU" => Ok(Self::Gru {
                fwd: GruCellVars::init(input_dim, hidden_dim, rng, device)?,
                bwd: GruCellVars::init(input_dim, hidden_dim, rng, device)?,
            }),
            other => Err(UdpipeError::Model(format!(
                "unsupported rnn_cell '{other}'"
            ))),
        }
    }

    #[cfg(test)]
    fn from_weights(w: &RnnLayerWeights, device: &Device) -> UdpipeResult<Self> {
        match w {
            RnnLayerWeights::Lstm { fwd, bwd } => Ok(Self::Lstm {
                fwd: LstmCellVars::from_weights(fwd, device)?,
                bwd: LstmCellVars::from_weights(bwd, device)?,
            }),
            RnnLayerWeights::Gru { fwd, bwd } => Ok(Self::Gru {
                fwd: GruCellVars::from_weights(fwd, device)?,
                bwd: GruCellVars::from_weights(bwd, device)?,
            }),
            _ => Err(UdpipeError::Model(
                "unsupported RnnLayerWeights variant".to_string(),
            )),
        }
    }

    fn export(&self) -> UdpipeResult<RnnLayerWeights> {
        match self {
            Self::Lstm { fwd, bwd } => RnnLayerWeights::lstm(fwd.export()?, bwd.export()?),
            Self::Gru { fwd, bwd } => RnnLayerWeights::gru(fwd.export()?, bwd.export()?),
        }
    }

    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        match self {
            Self::Lstm { fwd, bwd } => {
                fwd.collect_params(out);
                bwd.collect_params(out);
            }
            Self::Gru { fwd, bwd } => {
                fwd.collect_params(out);
                bwd.collect_params(out);
            }
        }
    }

    fn forward_sum(
        &self,
        input: &CandleTensor,
        seq_lens: &[usize],
        device: &Device,
    ) -> UdpipeResult<CandleTensor> {
        let (fwd_out, _, bwd_out, _) = match self {
            Self::Lstm { fwd, bwd } => {
                let (fo, fh) = run_lstm_dir(input, seq_lens, fwd, false, device)?;
                let (bo, bh) = run_lstm_dir(input, seq_lens, bwd, true, device)?;
                (fo, fh, bo, bh)
            }
            Self::Gru { fwd, bwd } => {
                let (fo, fh) = run_gru_dir(input, seq_lens, fwd, false, device)?;
                let (bo, bh) = run_gru_dir(input, seq_lens, bwd, true, device)?;
                (fo, fh, bo, bh)
            }
        };
        fwd_out
            .add(&bwd_out)
            .map_err(|err| map_candle_err("BiRNN Sum fwd + bwd", err))
    }
}

struct TagHeadVars {
    dense_layers: Vec<DenseVars>,
    output: DenseVars,
}

impl TagHeadVars {
    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        for layer in &self.dense_layers {
            layer.collect_params(out);
        }
        self.output.collect_params(out);
    }

    fn export(&self) -> UdpipeResult<TagHeadWeights> {
        let mut dense_layers = Vec::with_capacity(self.dense_layers.len());
        for layer in &self.dense_layers {
            dense_layers.push(layer.export()?);
        }
        Ok(TagHeadWeights::new(dense_layers, self.output.export()?))
    }
}

struct ParserTagEmbedVars {
    upos: Var,
    xpos: Var,
    feats: Var,
}

impl ParserTagEmbedVars {
    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        out.push(ParamSpec::embedding(self.upos.clone()));
        out.push(ParamSpec::embedding(self.xpos.clone()));
        out.push(ParamSpec::embedding(self.feats.clone()));
    }

    fn export(&self) -> UdpipeResult<ParserTagEmbeddings> {
        ParserTagEmbeddings::new(
            var_to_neural_tensor(&self.upos)?,
            var_to_neural_tensor(&self.xpos)?,
            var_to_neural_tensor(&self.feats)?,
        )
    }
}

struct BiaffineArcVars {
    dim: usize,
    deps_bias: Var,
    roots_bias: Var,
    biaffine: Var,
}

impl BiaffineArcVars {
    fn init(dim: usize, device: &Device) -> UdpipeResult<Self> {
        // udpipe2.py:189-191 uses tf.zeros_initializer for all Biaffine variables.
        Ok(Self {
            dim,
            deps_bias: var_from_f32(TrainRng::init_constant(dim, 0.0)?, &[dim], device)?,
            roots_bias: var_from_f32(TrainRng::init_constant(dim, 0.0)?, &[dim], device)?,
            biaffine: var_from_f32(
                TrainRng::init_constant(dim * dim, 0.0)?,
                &[dim, dim],
                device,
            )?,
        })
    }

    #[cfg(test)]
    fn from_weights(w: &BiaffineArcWeights, device: &Device) -> UdpipeResult<Self> {
        Ok(Self {
            dim: w.dim(),
            deps_bias: var_from_f32(
                w.deps_bias().as_slice().to_vec(),
                w.deps_bias().shape(),
                device,
            )?,
            roots_bias: var_from_f32(
                w.roots_bias().as_slice().to_vec(),
                w.roots_bias().shape(),
                device,
            )?,
            biaffine: var_from_f32(
                w.biaffine().as_slice().to_vec(),
                w.biaffine().shape(),
                device,
            )?,
        })
    }

    fn export(&self) -> UdpipeResult<BiaffineArcWeights> {
        BiaffineArcWeights::new(
            var_to_neural_tensor(&self.deps_bias)?,
            var_to_neural_tensor(&self.roots_bias)?,
            var_to_neural_tensor(&self.biaffine)?,
        )
    }

    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        out.push(ParamSpec::bias(self.deps_bias.clone()));
        out.push(ParamSpec::bias(self.roots_bias.clone()));
        out.push(ParamSpec::dense(self.biaffine.clone()));
    }

    fn forward(&self, deps: &CandleTensor, roots: &CandleTensor) -> UdpipeResult<CandleTensor> {
        let (b, t_dep, d) = deps
            .dims3()
            .map_err(|err| map_candle_err("arc biaffine deps dims3", err))?;
        let d_shifted = deps
            .broadcast_add(self.deps_bias.as_tensor())
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape((b * t_dep, d)))
            .map_err(|err| map_candle_err("arc biaffine deps shift", err))?;
        let proj = d_shifted
            .matmul(self.biaffine.as_tensor())
            .and_then(|t| t.reshape((b, t_dep, self.dim)))
            .map_err(|err| map_candle_err("arc biaffine proj", err))?;
        let r_shifted_t = roots
            .broadcast_add(self.roots_bias.as_tensor())
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(|err| map_candle_err("arc biaffine roots shift+T", err))?;
        proj.matmul(&r_shifted_t)
            .map_err(|err| map_candle_err("arc biaffine scores", err))
    }
}

struct BiaffineLabelVars {
    dim: usize,
    num_labels: usize,
    deps_bias: Var,
    roots_bias: Var,
    biaffine: Var,
}

impl BiaffineLabelVars {
    fn init(num_labels: usize, dim: usize, device: &Device) -> UdpipeResult<Self> {
        // udpipe2.py:220-222 uses tf.zeros_initializer for all Biaffine variables.
        let cols = num_labels * dim;
        Ok(Self {
            dim,
            num_labels,
            deps_bias: var_from_f32(TrainRng::init_constant(dim, 0.0)?, &[dim], device)?,
            roots_bias: var_from_f32(TrainRng::init_constant(dim, 0.0)?, &[dim], device)?,
            biaffine: var_from_f32(
                TrainRng::init_constant(dim * cols, 0.0)?,
                &[dim, cols],
                device,
            )?,
        })
    }

    #[cfg(test)]
    fn from_weights(w: &BiaffineLabelWeights, device: &Device) -> UdpipeResult<Self> {
        Ok(Self {
            dim: w.dim(),
            num_labels: w.num_labels(),
            deps_bias: var_from_f32(
                w.deps_bias().as_slice().to_vec(),
                w.deps_bias().shape(),
                device,
            )?,
            roots_bias: var_from_f32(
                w.roots_bias().as_slice().to_vec(),
                w.roots_bias().shape(),
                device,
            )?,
            biaffine: var_from_f32(
                w.biaffine().as_slice().to_vec(),
                w.biaffine().shape(),
                device,
            )?,
        })
    }

    fn export(&self) -> UdpipeResult<BiaffineLabelWeights> {
        BiaffineLabelWeights::new(
            self.num_labels,
            var_to_neural_tensor(&self.deps_bias)?,
            var_to_neural_tensor(&self.roots_bias)?,
            var_to_neural_tensor(&self.biaffine)?,
        )
    }

    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        out.push(ParamSpec::bias(self.deps_bias.clone()));
        out.push(ParamSpec::bias(self.roots_bias.clone()));
        out.push(ParamSpec::dense(self.biaffine.clone()));
    }

    fn forward(&self, deps: &CandleTensor, roots: &CandleTensor) -> UdpipeResult<CandleTensor> {
        let (b, t, p) = deps
            .dims3()
            .map_err(|err| map_candle_err("label biaffine deps dims3", err))?;
        let d_shifted = deps
            .broadcast_add(self.deps_bias.as_tensor())
            .and_then(|x| x.contiguous())
            .and_then(|x| x.reshape((b * t, p)))
            .map_err(|err| map_candle_err("label biaffine deps shift", err))?;
        let proj = d_shifted
            .matmul(self.biaffine.as_tensor())
            .and_then(|x| x.reshape((b * t, self.num_labels, self.dim)))
            .map_err(|err| map_candle_err("label biaffine proj", err))?;
        let r_col = roots
            .broadcast_add(self.roots_bias.as_tensor())
            .and_then(|x| x.contiguous())
            .and_then(|x| x.reshape((b * t, self.dim, 1)))
            .map_err(|err| map_candle_err("label biaffine roots col", err))?;
        proj.matmul(&r_col)
            .and_then(|x| x.reshape((b, t, self.num_labels)))
            .map_err(|err| map_candle_err("label biaffine scores", err))
    }
}

struct ParserVars {
    tag_embeddings: Option<ParserTagEmbedVars>,
    rnn_layers: Vec<RnnLayerVars>,
    arc_dep_layers: Vec<DenseVars>,
    arc_head_layers: Vec<DenseVars>,
    arc_biaffine: BiaffineArcVars,
    deprel_dep_layers: Vec<DenseVars>,
    deprel_head_layers: Vec<DenseVars>,
    deprel_biaffine: BiaffineLabelVars,
}

impl ParserVars {
    fn collect_params(&self, out: &mut Vec<ParamSpec>) {
        if let Some(te) = &self.tag_embeddings {
            te.collect_params(out);
        }
        for layer in &self.rnn_layers {
            layer.collect_params(out);
        }
        for layer in &self.arc_dep_layers {
            layer.collect_params(out);
        }
        for layer in &self.arc_head_layers {
            layer.collect_params(out);
        }
        self.arc_biaffine.collect_params(out);
        for layer in &self.deprel_dep_layers {
            layer.collect_params(out);
        }
        for layer in &self.deprel_head_layers {
            layer.collect_params(out);
        }
        self.deprel_biaffine.collect_params(out);
    }

    fn export(&self) -> UdpipeResult<ParserWeights> {
        let tag_embeddings = match &self.tag_embeddings {
            Some(te) => Some(te.export()?),
            None => None,
        };
        let mut rnn_layers = Vec::with_capacity(self.rnn_layers.len());
        for layer in &self.rnn_layers {
            rnn_layers.push(layer.export()?);
        }
        let mut arc_dep_layers = Vec::with_capacity(self.arc_dep_layers.len());
        for layer in &self.arc_dep_layers {
            arc_dep_layers.push(layer.export()?);
        }
        let mut arc_head_layers = Vec::with_capacity(self.arc_head_layers.len());
        for layer in &self.arc_head_layers {
            arc_head_layers.push(layer.export()?);
        }
        let mut deprel_dep_layers = Vec::with_capacity(self.deprel_dep_layers.len());
        for layer in &self.deprel_dep_layers {
            deprel_dep_layers.push(layer.export()?);
        }
        let mut deprel_head_layers = Vec::with_capacity(self.deprel_head_layers.len());
        for layer in &self.deprel_head_layers {
            deprel_head_layers.push(layer.export()?);
        }
        Ok(ParserWeights::new(
            tag_embeddings,
            rnn_layers,
            arc_dep_layers,
            arc_head_layers,
            self.arc_biaffine.export()?,
            deprel_dep_layers,
            deprel_head_layers,
            self.deprel_biaffine.export()?,
        ))
    }
}

/// Forward outputs returned by [`Udpipe2Graph::forward`].
pub(crate) struct ForwardOutputs {
    pub tag_logits: BTreeMap<FactorKind, CandleTensor>,
    pub arc_scores: Option<CandleTensor>,
    #[cfg(test)]
    pub arc_log_probs: Option<CandleTensor>,
    pub deprel_logits: Option<CandleTensor>,
}

/// Training-time dropout and smoothing parameters passed into [`Udpipe2Graph::forward_and_loss`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct ForwardTrainOptions {
    pub training: bool,
    pub dropout: f32,
    pub word_dropout: f32,
    pub char_dropout: f32,
    pub label_smoothing: f32,
}

/// Differentiable `candle-core` UDPipe 2 multi-task neural network graph.
pub(crate) struct Udpipe2Graph {
    manifest: Udpipe2Manifest,
    mappings: DatasetMappings,
    dims: GraphDimensions,
    device: Device,
    word_embeddings: Option<Var>,
    char_embeddings: Option<Var>,
    cle_gru: Option<(GruCellVars, GruCellVars)>,
    variant_embeddings: Option<Var>,
    shared_rnn: Vec<RnnLayerVars>,
    tagger_rnn: Vec<RnnLayerVars>,
    tag_heads: BTreeMap<FactorKind, TagHeadVars>,
    parser: Option<ParserVars>,
}

impl Udpipe2Graph {
    /// Deterministically initializes all UDPipe 2 variables using TF 1.x default rules and `TrainRng`.
    pub(crate) fn new_initialized(
        manifest: &Udpipe2Manifest,
        mappings: &DatasetMappings,
        device: &Device,
        rng: &mut TrainRng,
    ) -> UdpipeResult<Self> {
        let dims = compute_graph_dimensions(manifest, mappings)?;

        let word_embeddings = if manifest.we_dim > 0 {
            Some(var_from_f32(
                rng.init_glorot_uniform(dims.num_words, manifest.we_dim)?,
                &[dims.num_words, manifest.we_dim],
                device,
            )?)
        } else {
            None
        };

        let (char_embeddings, cle_gru) = if manifest.cle_dim > 0 {
            let ce = var_from_f32(
                rng.init_glorot_uniform(dims.num_chars, manifest.cle_dim)?,
                &[dims.num_chars, manifest.cle_dim],
                device,
            )?;
            let fwd = GruCellVars::init(manifest.cle_dim, manifest.cle_dim, rng, device)?;
            let bwd = GruCellVars::init(manifest.cle_dim, manifest.cle_dim, rng, device)?;
            (Some(ce), Some((fwd, bwd)))
        } else {
            (None, None)
        };

        let variant_embeddings = if dims.num_variants > 1 && manifest.variant_dim > 0 {
            Some(var_from_f32(
                rng.init_glorot_uniform(dims.num_variants, manifest.variant_dim)?,
                &[dims.num_variants, manifest.variant_dim],
                device,
            )?)
        } else {
            None
        };

        let mut shared_rnn = Vec::with_capacity(manifest.rnn_layers);
        for i in 0..manifest.rnn_layers {
            let in_dim = if i == 0 {
                dims.input_dim
            } else {
                manifest.rnn_cell_dim
            };
            shared_rnn.push(RnnLayerVars::init(
                &manifest.rnn_cell,
                in_dim,
                manifest.rnn_cell_dim,
                rng,
                device,
            )?);
        }

        let mut tagger_rnn = Vec::with_capacity(manifest.rnn_layers_tagger);
        for i in 0..manifest.rnn_layers_tagger {
            let in_dim = if i == 0 {
                dims.shared_out_dim
            } else {
                manifest.rnn_cell_dim
            };
            tagger_rnn.push(RnnLayerVars::init(
                &manifest.rnn_cell,
                in_dim,
                manifest.rnn_cell_dim,
                rng,
                device,
            )?);
        }

        let mut tag_heads = BTreeMap::new();
        for &tag in &dims.active_tags {
            let vocab = mappings.factor_vocab(tag).ok_or_else(|| {
                UdpipeError::Model(format!("missing vocabulary for tag '{}'", tag.as_str()))
            })?;
            let mut dense_layers = Vec::with_capacity(manifest.tag_layers);
            for _ in 0..manifest.tag_layers {
                dense_layers.push(DenseVars::init(
                    dims.tag_hidden_dim,
                    manifest.rnn_cell_dim,
                    rng,
                    device,
                )?);
            }
            let cle_extra = if tag == FactorKind::Lemmas && manifest.cle_dim > 0 {
                2 * manifest.cle_dim
            } else {
                0
            };
            let output =
                DenseVars::init(dims.tag_hidden_dim + cle_extra, vocab.len(), rng, device)?;
            tag_heads.insert(
                tag,
                TagHeadVars {
                    dense_layers,
                    output,
                },
            );
        }

        let parser = if manifest.parse {
            let tag_embeddings = if manifest.rnn_layers == 0 {
                let u_len = mappings
                    .factor_vocab(FactorKind::Upos)
                    .map(|v| v.len())
                    .ok_or_else(|| UdpipeError::Model("missing UPOS vocabulary".to_string()))?;
                let x_len = mappings
                    .factor_vocab(FactorKind::Xpos)
                    .map(|v| v.len())
                    .ok_or_else(|| UdpipeError::Model("missing XPOS vocabulary".to_string()))?;
                let f_len = mappings
                    .factor_vocab(FactorKind::Feats)
                    .map(|v| v.len())
                    .ok_or_else(|| UdpipeError::Model("missing FEATS vocabulary".to_string()))?;
                Some(ParserTagEmbedVars {
                    upos: var_from_f32(
                        rng.init_glorot_uniform(u_len, PARSER_TAG_EMBED_DIM)?,
                        &[u_len, PARSER_TAG_EMBED_DIM],
                        device,
                    )?,
                    xpos: var_from_f32(
                        rng.init_glorot_uniform(x_len, PARSER_TAG_EMBED_DIM)?,
                        &[x_len, PARSER_TAG_EMBED_DIM],
                        device,
                    )?,
                    feats: var_from_f32(
                        rng.init_glorot_uniform(f_len, PARSER_TAG_EMBED_DIM)?,
                        &[f_len, PARSER_TAG_EMBED_DIM],
                        device,
                    )?,
                })
            } else {
                None
            };

            let mut rnn_layers = Vec::with_capacity(manifest.rnn_layers_parser);
            for i in 0..manifest.rnn_layers_parser {
                let in_dim = if i == 0 {
                    dims.parser_in_dim
                } else {
                    manifest.rnn_cell_dim
                };
                rnn_layers.push(RnnLayerVars::init(
                    &manifest.rnn_cell,
                    in_dim,
                    manifest.rnn_cell_dim,
                    rng,
                    device,
                )?);
            }

            let mut arc_dep_layers = Vec::with_capacity(manifest.parser_layers);
            let mut arc_head_layers = Vec::with_capacity(manifest.parser_layers);
            for _ in 0..manifest.parser_layers {
                arc_dep_layers.push(DenseVars::init(
                    dims.parser_hidden_dim,
                    manifest.rnn_cell_dim,
                    rng,
                    device,
                )?);
                arc_head_layers.push(DenseVars::init(
                    dims.parser_hidden_dim,
                    manifest.rnn_cell_dim,
                    rng,
                    device,
                )?);
            }
            let arc_biaffine = BiaffineArcVars::init(dims.parser_hidden_dim, device)?;

            let deprel_layer_count = manifest.parser_layers.max(1);
            let mut deprel_dep_layers = Vec::with_capacity(deprel_layer_count);
            let mut deprel_head_layers = Vec::with_capacity(deprel_layer_count);
            for l in 0..deprel_layer_count {
                let in_dim = if l == 0 {
                    dims.parser_hidden_dim
                } else {
                    manifest.parser_deprel_dim
                };
                deprel_dep_layers.push(DenseVars::init(
                    in_dim,
                    manifest.parser_deprel_dim,
                    rng,
                    device,
                )?);
                deprel_head_layers.push(DenseVars::init(
                    in_dim,
                    manifest.parser_deprel_dim,
                    rng,
                    device,
                )?);
            }
            let deprel_biaffine =
                BiaffineLabelVars::init(dims.num_deprels, manifest.parser_deprel_dim, device)?;

            Some(ParserVars {
                tag_embeddings,
                rnn_layers,
                arc_dep_layers,
                arc_head_layers,
                arc_biaffine,
                deprel_dep_layers,
                deprel_head_layers,
                deprel_biaffine,
            })
        } else {
            None
        };

        Ok(Self {
            manifest: manifest.clone(),
            mappings: mappings.clone(),
            dims,
            device: device.clone(),
            word_embeddings,
            char_embeddings,
            cle_gru,
            variant_embeddings,
            shared_rnn,
            tagger_rnn,
            tag_heads,
            parser,
        })
    }

    /// Loads an existing validated [`Udpipe2Weights`] into trainable `candle_core::Var`s on `device`.
    #[cfg(test)]
    pub(crate) fn from_weights(
        manifest: &Udpipe2Manifest,
        mappings: &DatasetMappings,
        weights: &Udpipe2Weights,
        device: &Device,
    ) -> UdpipeResult<Self> {
        // Reuse udpipe-resf-neural's exhaustive component validation before copying onto candle Vars.
        let _validated = udpipe_resf_neural::Udpipe2Network::new(
            manifest.clone(),
            mappings.clone(),
            weights.clone(),
        )?;
        let dims = compute_graph_dimensions(manifest, mappings)?;

        let word_embeddings = match &weights.word_embeddings {
            Some(t) => Some(var_from_f32(t.as_slice().to_vec(), t.shape(), device)?),
            None => None,
        };
        let char_embeddings = match &weights.char_embeddings {
            Some(t) => Some(var_from_f32(t.as_slice().to_vec(), t.shape(), device)?),
            None => None,
        };
        let cle_gru = match &weights.cle_gru {
            Some((fwd, bwd)) => Some((
                GruCellVars::from_weights(fwd, device)?,
                GruCellVars::from_weights(bwd, device)?,
            )),
            None => None,
        };
        let variant_embeddings = match &weights.variant_embeddings {
            Some(t) => Some(var_from_f32(t.as_slice().to_vec(), t.shape(), device)?),
            None => None,
        };

        let mut shared_rnn = Vec::with_capacity(weights.shared_rnn.len());
        for layer in &weights.shared_rnn {
            shared_rnn.push(RnnLayerVars::from_weights(layer, device)?);
        }
        let mut tagger_rnn = Vec::with_capacity(weights.tagger_rnn.len());
        for layer in &weights.tagger_rnn {
            tagger_rnn.push(RnnLayerVars::from_weights(layer, device)?);
        }

        let mut tag_heads = BTreeMap::new();
        for &tag in &dims.active_tags {
            let head = weights.tag_heads.get(&tag).ok_or_else(|| {
                UdpipeError::Model(format!("missing tag head weights for '{}'", tag.as_str()))
            })?;
            let mut dense_layers = Vec::with_capacity(head.dense_layers.len());
            for dense in &head.dense_layers {
                dense_layers.push(DenseVars::from_weights(dense, device)?);
            }
            let output = DenseVars::from_weights(&head.output, device)?;
            tag_heads.insert(
                tag,
                TagHeadVars {
                    dense_layers,
                    output,
                },
            );
        }

        let parser = match &weights.parser {
            Some(pw) => {
                let tag_embeddings = match &pw.tag_embeddings {
                    Some(te) => Some(ParserTagEmbedVars {
                        upos: var_from_f32(te.upos.as_slice().to_vec(), te.upos.shape(), device)?,
                        xpos: var_from_f32(te.xpos.as_slice().to_vec(), te.xpos.shape(), device)?,
                        feats: var_from_f32(
                            te.feats.as_slice().to_vec(),
                            te.feats.shape(),
                            device,
                        )?,
                    }),
                    None => None,
                };
                let mut rnn_layers = Vec::with_capacity(pw.rnn_layers.len());
                for layer in &pw.rnn_layers {
                    rnn_layers.push(RnnLayerVars::from_weights(layer, device)?);
                }
                let mut arc_dep_layers = Vec::with_capacity(pw.arc_dep_layers.len());
                for dense in &pw.arc_dep_layers {
                    arc_dep_layers.push(DenseVars::from_weights(dense, device)?);
                }
                let mut arc_head_layers = Vec::with_capacity(pw.arc_head_layers.len());
                for dense in &pw.arc_head_layers {
                    arc_head_layers.push(DenseVars::from_weights(dense, device)?);
                }
                let arc_biaffine = BiaffineArcVars::from_weights(&pw.arc_biaffine, device)?;

                let mut deprel_dep_layers = Vec::with_capacity(pw.deprel_dep_layers.len());
                for dense in &pw.deprel_dep_layers {
                    deprel_dep_layers.push(DenseVars::from_weights(dense, device)?);
                }
                let mut deprel_head_layers = Vec::with_capacity(pw.deprel_head_layers.len());
                for dense in &pw.deprel_head_layers {
                    deprel_head_layers.push(DenseVars::from_weights(dense, device)?);
                }
                let deprel_biaffine = BiaffineLabelVars::from_weights(&pw.deprel_biaffine, device)?;

                Some(ParserVars {
                    tag_embeddings,
                    rnn_layers,
                    arc_dep_layers,
                    arc_head_layers,
                    arc_biaffine,
                    deprel_dep_layers,
                    deprel_head_layers,
                    deprel_biaffine,
                })
            }
            None => None,
        };

        Ok(Self {
            manifest: manifest.clone(),
            mappings: mappings.clone(),
            dims,
            device: device.clone(),
            word_embeddings,
            char_embeddings,
            cle_gru,
            variant_embeddings,
            shared_rnn,
            tagger_rnn,
            tag_heads,
            parser,
        })
    }

    /// Exports all current `candle_core::Var` weights to canonical pure-Rust [`Udpipe2Weights`].
    pub(crate) fn export_weights(&self) -> UdpipeResult<Udpipe2Weights> {
        let mut out = Udpipe2Weights::new();
        if let Some(we) = &self.word_embeddings {
            out = out.with_word_embeddings(var_to_neural_tensor(we)?);
        }
        if let (Some(ce), Some((fwd, bwd))) = (&self.char_embeddings, &self.cle_gru) {
            out = out.with_cle(var_to_neural_tensor(ce)?, fwd.export()?, bwd.export()?);
        }
        if let Some(ve) = &self.variant_embeddings {
            out = out.with_variant_embeddings(var_to_neural_tensor(ve)?);
        }
        let mut shared = Vec::with_capacity(self.shared_rnn.len());
        for layer in &self.shared_rnn {
            shared.push(layer.export()?);
        }
        out = out.with_shared_rnn(shared);

        let mut tagger = Vec::with_capacity(self.tagger_rnn.len());
        for layer in &self.tagger_rnn {
            tagger.push(layer.export()?);
        }
        out = out.with_tagger_rnn(tagger);

        for (&tag, head) in &self.tag_heads {
            out = out.with_tag_head(tag, head.export()?);
        }
        if let Some(parser) = &self.parser {
            out = out.with_parser(parser.export()?);
        }
        Ok(out)
    }

    /// Returns all trainable parameters in deterministic order, tagging embedding tables for LazyAdam.
    pub(crate) fn param_specs(&self) -> Vec<ParamSpec> {
        let mut out = Vec::new();
        if let Some(we) = &self.word_embeddings {
            out.push(ParamSpec::embedding(we.clone()));
        }
        if let Some(ce) = &self.char_embeddings {
            out.push(ParamSpec::embedding(ce.clone()));
        }
        if let Some((fwd, bwd)) = &self.cle_gru {
            fwd.collect_params(&mut out);
            bwd.collect_params(&mut out);
        }
        if let Some(ve) = &self.variant_embeddings {
            out.push(ParamSpec::embedding(ve.clone()));
        }
        for layer in &self.shared_rnn {
            layer.collect_params(&mut out);
        }
        for layer in &self.tagger_rnn {
            layer.collect_params(&mut out);
        }
        for &tag in &self.dims.active_tags {
            if let Some(head) = self.tag_heads.get(&tag) {
                head.collect_params(&mut out);
            }
        }
        if let Some(parser) = &self.parser {
            parser.collect_params(&mut out);
        }
        out
    }

    /// Executes the forward pass over `batch` and optional contextual embeddings `[B, max_len + 1, E]`.
    ///
    /// When `deprel_heads_override` is `Some`, uses those head indices (e.g., MST-decoded heads
    /// during evaluation parity tests) for the deprel gather step; otherwise uses `batch.heads`
    /// with negative (unset) heads safely clamped to `0`.
    pub(crate) fn forward(
        &self,
        batch: &DatasetBatch,
        contextual_embeddings: Option<&[f32]>,
        opts: ForwardTrainOptions,
        rng: &mut TrainRng,
        deprel_heads_override: Option<&[usize]>,
    ) -> UdpipeResult<ForwardOutputs> {
        let batch_size = batch.batch_size;
        let max_word_len = batch.max_word_len;
        let form_stride = max_word_len + 1;

        if batch_size == 0 || max_word_len == 0 {
            return Ok(ForwardOutputs {
                tag_logits: BTreeMap::new(),
                arc_scores: None,
                #[cfg(test)]
                arc_log_probs: None,
                deprel_logits: None,
            });
        }

        // Apply input-level word_dropout and char_dropout during training, preserving special tokens.
        let mut form_ids = batch.form_ids.clone();
        if opts.training && opts.word_dropout > 0.0 {
            for (b, &len) in batch.sentence_lengths.iter().enumerate() {
                let row = b * form_stride;
                for col in 1..=len {
                    if rng.bernoulli(opts.word_dropout) {
                        form_ids[row + col] = UNK_ID;
                    }
                }
            }
        }

        let mut charseqs = batch.charseqs.clone();
        if opts.training && opts.char_dropout > 0.0 && batch.max_char_len > 0 {
            for (seq_idx, &seq_len) in batch.charseq_lengths.iter().enumerate() {
                let row = seq_idx * batch.max_char_len;
                for col in 0..seq_len {
                    let id = charseqs[row + col];
                    // Preserve PAD_ID (0), UNK_ID (1), and ROOT_ID (2).
                    if id > ROOT_ID && rng.bernoulli(opts.char_dropout) {
                        charseqs[row + col] = UNK_ID;
                    }
                }
            }
        }

        let seq_lens_plus_one: Vec<usize> = batch.sentence_lengths.iter().map(|&l| l + 1).collect();
        let mut input_parts: Vec<CandleTensor> = Vec::new();

        // 1. Word embeddings (we_dim > 0).
        if let Some(we_var) = &self.word_embeddings {
            let we = embedding_lookup_3d(
                we_var.as_tensor(),
                &form_ids,
                batch_size,
                form_stride,
                &self.device,
            )?;
            input_parts.push(we);
        }

        // 2. Character-level BiGRU embeddings (cle_dim > 0).
        let cle_inputs = if let (Some(char_var), Some((cle_fwd, cle_bwd))) =
            (&self.char_embeddings, &self.cle_gru)
        {
            let num_unique = batch.charseq_lengths.len();
            let chars_embedded = embedding_lookup_3d(
                char_var.as_tensor(),
                &charseqs,
                num_unique,
                batch.max_char_len,
                &self.device,
            )?;
            // Dropout site 1 (udpipe2.py:92): characters_embedded before CLE BiGRU.
            let chars_embedded = apply_dropout(
                chars_embedded,
                opts.training,
                opts.dropout,
                rng,
                &self.device,
            )?;
            let (_, state_fwd) = run_gru_dir(
                &chars_embedded,
                &batch.charseq_lengths,
                cle_fwd,
                false,
                &self.device,
            )?;
            let (_, state_bwd) = run_gru_dir(
                &chars_embedded,
                &batch.charseq_lengths,
                cle_bwd,
                true,
                &self.device,
            )?;
            let cle_table = CandleTensor::cat(&[&state_fwd, &state_bwd], 1)
                .map_err(|err| map_candle_err("CLE cat [fwd, bwd]", err))?;
            let cle_batch = embedding_lookup_3d(
                &cle_table,
                &batch.charseq_ids,
                batch_size,
                form_stride,
                &self.device,
            )?;
            if self.dims.add_we_cle {
                if let Some(we_part) = input_parts.last_mut() {
                    *we_part = we_part
                        .add(&cle_batch)
                        .map_err(|err| map_candle_err("WE + CLE add", err))?;
                }
            } else {
                input_parts.push(cle_batch.clone());
            }
            Some(cle_batch)
        } else {
            None
        };

        // 3. Variant embeddings (num_variants > 1 && variant_dim > 0).
        if let Some(var_emb) = &self.variant_embeddings {
            let var_dim = self.manifest.variant_dim;
            let idx = ids_to_tensor(&batch.variant_ids, &self.device)?;
            let looked = var_emb
                .as_tensor()
                .index_select(&idx, 0)
                .and_then(|t| t.unsqueeze(1))
                .and_then(|t| t.broadcast_as((batch_size, form_stride, var_dim)))
                .and_then(|t| t.contiguous())
                .map_err(|err| map_candle_err("variant embedding broadcast", err))?;
            input_parts.push(looked);
        }

        // 4. Contextual word embeddings (embeddings_size > 0).
        let emb_size = self.mappings.embeddings_size;
        if emb_size > 0 {
            let raw_emb = contextual_embeddings.ok_or_else(|| {
                UdpipeError::Model(format!(
                    "model requires contextual embeddings of dim {emb_size}, but none were supplied"
                ))
            })?;
            let expected_len = batch_size * form_stride * emb_size;
            if raw_emb.len() != expected_len {
                return Err(UdpipeError::Tensor(format!(
                    "contextual embedding buffer length {} does not match expected {expected_len}",
                    raw_emb.len()
                )));
            }
            let mut emb_buf = raw_emb.to_vec();
            if opts.training && opts.word_dropout > 0.0 {
                // Independent [B, T+1, 1] word_dropout mask on real tokens (1..=sentence_len).
                for (b, &len) in batch.sentence_lengths.iter().enumerate() {
                    for col in 1..=len {
                        if rng.bernoulli(opts.word_dropout) {
                            let off = (b * form_stride + col) * emb_size;
                            for val in &mut emb_buf[off..off + emb_size] {
                                *val = 0.0;
                            }
                        }
                    }
                }
            }
            let emb_tensor =
                CandleTensor::from_vec(emb_buf, (batch_size, form_stride, emb_size), &self.device)
                    .map_err(|err| map_candle_err("contextual embeddings tensor", err))?;
            input_parts.push(emb_tensor);
        }

        let inputs = if input_parts.len() == 1 {
            input_parts.into_iter().next().ok_or_else(|| {
                UdpipeError::Internal("expected single input embedding tensor".to_string())
            })?
        } else {
            let refs: Vec<&CandleTensor> = input_parts.iter().collect();
            CandleTensor::cat(&refs, 2).map_err(|err| map_candle_err("concat input parts", err))?
        };

        // 5. Shared BiRNN stack.
        // Dropout site 2 (udpipe2.py:121): inputs before shared BiRNN.
        let mut shared_hidden = apply_dropout(
            inputs.clone(),
            opts.training,
            opts.dropout,
            rng,
            &self.device,
        )?;
        for (layer_idx, layer) in self.shared_rnn.iter().enumerate() {
            let sum_out = layer.forward_sum(&shared_hidden, &seq_lens_plus_one, &self.device)?;
            // Dropout site 3 (udpipe2.py:128): shared BiRNN output before residual add.
            let dropped = apply_dropout(sum_out, opts.training, opts.dropout, rng, &self.device)?;
            shared_hidden = if layer_idx > 0 {
                dropped
                    .add(&shared_hidden)
                    .map_err(|err| map_candle_err("shared BiRNN residual", err))?
            } else {
                dropped
            };
        }

        // 6. Tagger BiRNN and heads.
        let mut tag_logits = BTreeMap::new();
        let mut raw_tag_preds: BTreeMap<FactorKind, Vec<usize>> = BTreeMap::new();

        if !self.dims.active_tags.is_empty() {
            let mut tag_hidden = shared_hidden
                .narrow(1, 1, max_word_len)
                .map_err(|err| map_candle_err("tag_hidden slice [:, 1:]", err))?;
            for (layer_idx, layer) in self.tagger_rnn.iter().enumerate() {
                let sum_out =
                    layer.forward_sum(&tag_hidden, &batch.sentence_lengths, &self.device)?;
                // Dropout site 4 (udpipe2.py:143): tagger BiRNN output before residual add.
                let dropped =
                    apply_dropout(sum_out, opts.training, opts.dropout, rng, &self.device)?;
                tag_hidden = if layer_idx > 0 {
                    dropped
                        .add(&tag_hidden)
                        .map_err(|err| map_candle_err("tagger BiRNN residual", err))?
                } else {
                    dropped
                };
            }

            let cle_without_root = match &cle_inputs {
                Some(cle) => Some(
                    cle.narrow(1, 1, max_word_len)
                        .map_err(|err| map_candle_err("CLE slice [:, 1:]", err))?,
                ),
                None => None,
            };

            let need_tag_preds = self.manifest.parse && self.manifest.rnn_layers == 0;
            for &tag in &self.dims.active_tags {
                let head = self.tag_heads.get(&tag).ok_or_else(|| {
                    UdpipeError::Internal(format!("missing tag head '{}'", tag.as_str()))
                })?;
                let mut layer_out = tag_hidden.clone();
                for dense in &head.dense_layers {
                    let act = dense
                        .forward_3d(&layer_out)?
                        .tanh()
                        .map_err(|err| map_candle_err("tag dense tanh", err))?;
                    // Dropout site 5 (udpipe2.py:148): tag dense tanh before residual add.
                    let dropped =
                        apply_dropout(act, opts.training, opts.dropout, rng, &self.device)?;
                    layer_out = layer_out
                        .add(&dropped)
                        .map_err(|err| map_candle_err("tag dense residual", err))?;
                }
                if tag == FactorKind::Lemmas
                    && let Some(cle_no_root) = &cle_without_root
                {
                    layer_out = CandleTensor::cat(&[&layer_out, cle_no_root], 2)
                        .map_err(|err| map_candle_err("LEMMAS concat CLE", err))?;
                }
                let logits = head.output.forward_3d(&layer_out)?;
                if need_tag_preds
                    && matches!(tag, FactorKind::Upos | FactorKind::Xpos | FactorKind::Feats)
                {
                    let preds = argmax_3d_deterministic(&logits)?;
                    raw_tag_preds.insert(tag, preds);
                }
                tag_logits.insert(tag, logits);
            }
        }

        // 7. Parser head (if enabled).
        #[cfg(test)]
        let (arc_scores, arc_log_probs, deprel_logits) = if let Some(parser) = &self.parser {
            let (arcs, deprels) = self.forward_parser_head(
                parser,
                &inputs,
                &shared_hidden,
                &raw_tag_preds,
                batch,
                &seq_lens_plus_one,
                opts,
                rng,
                deprel_heads_override,
            )?;
            let arc_logs = tensor_log_softmax(&arcs, 2)?;
            (Some(arcs), Some(arc_logs), Some(deprels))
        } else {
            (None, None, None)
        };
        #[cfg(not(test))]
        let (arc_scores, deprel_logits) = if let Some(parser) = &self.parser {
            let (arcs, deprels) = self.forward_parser_head(
                parser,
                &inputs,
                &shared_hidden,
                &raw_tag_preds,
                batch,
                &seq_lens_plus_one,
                opts,
                rng,
                deprel_heads_override,
            )?;
            (Some(arcs), Some(deprels))
        } else {
            (None, None)
        };

        Ok(ForwardOutputs {
            tag_logits,
            arc_scores,
            #[cfg(test)]
            arc_log_probs,
            deprel_logits,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_parser_head(
        &self,
        parser: &ParserVars,
        inputs: &CandleTensor,
        shared_hidden: &CandleTensor,
        raw_tag_preds: &BTreeMap<FactorKind, Vec<usize>>,
        batch: &DatasetBatch,
        seq_lens_plus_one: &[usize],
        opts: ForwardTrainOptions,
        rng: &mut TrainRng,
        deprel_heads_override: Option<&[usize]>,
    ) -> UdpipeResult<(CandleTensor, CandleTensor)> {
        let batch_size = batch.batch_size;
        let max_word_len = batch.max_word_len;
        let form_stride = max_word_len + 1;

        let mut parser_hidden = if self.manifest.rnn_layers == 0 {
            let tag_embeds = parser.tag_embeddings.as_ref().ok_or_else(|| {
                UdpipeError::Internal("rnn_layers == 0 parser missing tag_embeddings".to_string())
            })?;
            let upos_padded = pad_left_root(
                raw_tag_preds.get(&FactorKind::Upos).ok_or_else(|| {
                    UdpipeError::Internal("missing UPOS preds for rnn_layers == 0".to_string())
                })?,
                batch_size,
                max_word_len,
            );
            let xpos_padded = pad_left_root(
                raw_tag_preds.get(&FactorKind::Xpos).ok_or_else(|| {
                    UdpipeError::Internal("missing XPOS preds for rnn_layers == 0".to_string())
                })?,
                batch_size,
                max_word_len,
            );
            let feats_padded = pad_left_root(
                raw_tag_preds.get(&FactorKind::Feats).ok_or_else(|| {
                    UdpipeError::Internal("missing FEATS preds for rnn_layers == 0".to_string())
                })?,
                batch_size,
                max_word_len,
            );
            // Natural stop-gradient via predicted integer argmax indices (udpipe2.py:166-170).
            let u_emb = embedding_lookup_3d(
                tag_embeds.upos.as_tensor(),
                &upos_padded,
                batch_size,
                form_stride,
                &self.device,
            )?;
            let x_emb = embedding_lookup_3d(
                tag_embeds.xpos.as_tensor(),
                &xpos_padded,
                batch_size,
                form_stride,
                &self.device,
            )?;
            let f_emb = embedding_lookup_3d(
                tag_embeds.feats.as_tensor(),
                &feats_padded,
                batch_size,
                form_stride,
                &self.device,
            )?;
            let parser_in = CandleTensor::cat(&[inputs, &u_emb, &x_emb, &f_emb], 2)
                .map_err(|err| map_candle_err("rnn_layers==0 parser concat", err))?;
            // Dropout site 6 (udpipe2.py:170): parser_inputs dropout.
            apply_dropout(parser_in, opts.training, opts.dropout, rng, &self.device)?
        } else {
            shared_hidden.clone()
        };

        for (layer_idx, layer) in parser.rnn_layers.iter().enumerate() {
            let sum_out = layer.forward_sum(&parser_hidden, seq_lens_plus_one, &self.device)?;
            // Dropout site 7 (udpipe2.py:178): parser BiRNN output before residual add.
            let dropped = apply_dropout(sum_out, opts.training, opts.dropout, rng, &self.device)?;
            parser_hidden = if layer_idx > 0 {
                dropped
                    .add(&parser_hidden)
                    .map_err(|err| map_candle_err("parser BiRNN residual", err))?
            } else {
                dropped
            };
        }

        // Arc scoring.
        let mut head_deps = parser_hidden
            .narrow(1, 1, max_word_len)
            .map_err(|err| map_candle_err("head_deps slice [:, 1:]", err))?;
        for dense in &parser.arc_dep_layers {
            let act = dense
                .forward_3d(&head_deps)?
                .tanh()
                .map_err(|err| map_candle_err("arc dep dense tanh", err))?;
            // Dropout site 8a (udpipe2.py:184): arc dep dense before residual add.
            let dropped = apply_dropout(act, opts.training, opts.dropout, rng, &self.device)?;
            head_deps = head_deps
                .add(&dropped)
                .map_err(|err| map_candle_err("arc dep residual", err))?;
        }

        let mut head_roots = parser_hidden.clone();
        for dense in &parser.arc_head_layers {
            let act = dense
                .forward_3d(&head_roots)?
                .tanh()
                .map_err(|err| map_candle_err("arc head dense tanh", err))?;
            // Dropout site 8b (udpipe2.py:187): arc head dense before residual add.
            let dropped = apply_dropout(act, opts.training, opts.dropout, rng, &self.device)?;
            head_roots = head_roots
                .add(&dropped)
                .map_err(|err| map_candle_err("arc head residual", err))?;
        }

        let arcs = parser.arc_biaffine.forward(&head_deps, &head_roots)?;

        // Deprel scoring using override heads (eval) or validated gold heads (train).
        let gather_heads: Vec<usize> = match deprel_heads_override {
            Some(override_heads) => {
                if override_heads.len() != batch_size * max_word_len {
                    return Err(UdpipeError::Tensor(format!(
                        "deprel_heads_override length {} does not match batch*max_len {}",
                        override_heads.len(),
                        batch_size * max_word_len
                    )));
                }
                override_heads.to_vec()
            }
            None => sanitize_gold_heads(batch)?,
        };

        let deprel_deps_in = parser_hidden
            .narrow(1, 1, max_word_len)
            .map_err(|err| map_candle_err("deprel_deps slice [:, 1:]", err))?;
        // Dropout site 9 (udpipe2.py:208, 210): deprel_deps first layer + residual layers.
        let first_dep = parser.deprel_dep_layers[0]
            .forward_3d(&deprel_deps_in)?
            .tanh()
            .map_err(|err| map_candle_err("deprel_deps[0] tanh", err))?;
        let mut deprel_deps =
            apply_dropout(first_dep, opts.training, opts.dropout, rng, &self.device)?;
        for dense in &parser.deprel_dep_layers[1..] {
            let act = dense
                .forward_3d(&deprel_deps)?
                .tanh()
                .map_err(|err| map_candle_err("deprel_deps[l] tanh", err))?;
            let dropped = apply_dropout(act, opts.training, opts.dropout, rng, &self.device)?;
            deprel_deps = deprel_deps
                .add(&dropped)
                .map_err(|err| map_candle_err("deprel_deps residual", err))?;
        }

        let deprel_roots_in = gather_heads_3d(
            &parser_hidden,
            &gather_heads,
            batch_size,
            max_word_len,
            &self.device,
        )?;
        // Dropout site 10 (udpipe2.py:216, 218): deprel_roots first layer + residual layers.
        let first_root = parser.deprel_head_layers[0]
            .forward_3d(&deprel_roots_in)?
            .tanh()
            .map_err(|err| map_candle_err("deprel_roots[0] tanh", err))?;
        let mut deprel_roots =
            apply_dropout(first_root, opts.training, opts.dropout, rng, &self.device)?;
        for dense in &parser.deprel_head_layers[1..] {
            let act = dense
                .forward_3d(&deprel_roots)?
                .tanh()
                .map_err(|err| map_candle_err("deprel_roots[l] tanh", err))?;
            let dropped = apply_dropout(act, opts.training, opts.dropout, rng, &self.device)?;
            deprel_roots = deprel_roots
                .add(&dropped)
                .map_err(|err| map_candle_err("deprel_roots residual", err))?;
        }

        let deprels = parser
            .deprel_biaffine
            .forward(&deprel_deps, &deprel_roots)?;
        Ok((arcs, deprels))
    }

    /// Runs the training forward pass and computes the summed multi-task loss (`SUM_BY_NONZERO_WEIGHTS`).
    ///
    /// Returns `Ok(None)` when the batch has zero valid tokens across all active heads.
    pub(crate) fn forward_and_loss(
        &self,
        batch: &DatasetBatch,
        contextual_embeddings: Option<&[f32]>,
        opts: ForwardTrainOptions,
        rng: &mut TrainRng,
    ) -> UdpipeResult<Option<CandleTensor>> {
        if batch.batch_size == 0 || batch.max_word_len == 0 {
            return Ok(None);
        }

        let outputs = self.forward(batch, contextual_embeddings, opts, rng, None)?;
        let n = batch.batch_size * batch.max_word_len;
        let mut token_mask = vec![0.0_f32; n];
        for (b, &len) in batch.sentence_lengths.iter().enumerate() {
            let row = b * batch.max_word_len;
            for col in 0..len {
                token_mask[row + col] = 1.0;
            }
        }

        let mut total_loss: Option<CandleTensor> = None;

        for &tag in &self.dims.active_tags {
            let logits = outputs.tag_logits.get(&tag).ok_or_else(|| {
                UdpipeError::Internal(format!("missing tag logits for '{}'", tag.as_str()))
            })?;
            let targets: &[usize] = match tag {
                FactorKind::Upos => &batch.upos_ids,
                FactorKind::Xpos => &batch.xpos_ids,
                FactorKind::Feats => &batch.feats_ids,
                FactorKind::Lemmas => &batch.lemma_rule_ids,
                _ => {
                    return Err(UdpipeError::Internal(format!(
                        "unexpected active tag '{}'",
                        tag.as_str()
                    )));
                }
            };
            if let Some(head_loss) = weighted_cross_entropy_loss(
                logits,
                targets,
                &token_mask,
                opts.label_smoothing,
                &self.device,
            )? {
                total_loss = Some(accumulate_loss(total_loss, head_loss)?);
            }
        }

        if self.manifest.parse {
            let mut parser_mask = vec![0.0_f32; n];
            let mut safe_heads = vec![0usize; n];
            for (b, &len) in batch.sentence_lengths.iter().enumerate() {
                let row = b * batch.max_word_len;
                for col in 0..len {
                    let raw_head = batch.heads[row + col];
                    if raw_head < 0 {
                        // Exclude unset HEAD (-1) from parser losses and clamp gather index to 0.
                        safe_heads[row + col] = 0;
                        parser_mask[row + col] = 0.0;
                    } else {
                        let head_u = raw_head as usize;
                        if head_u > len {
                            return Err(UdpipeError::Format {
                                format: "conllu".to_string(),
                                line: None,
                                message: format!(
                                    "sentence {} word {} has head {head_u} exceeding sentence length {len}",
                                    batch.sentence_indices[b],
                                    col + 1
                                ),
                            });
                        }
                        safe_heads[row + col] = head_u;
                        parser_mask[row + col] = 1.0;
                    }
                }
            }

            if let Some(arc_scores) = &outputs.arc_scores
                && let Some(arc_loss) = weighted_cross_entropy_loss(
                    arc_scores,
                    &safe_heads,
                    &parser_mask,
                    opts.label_smoothing,
                    &self.device,
                )?
            {
                total_loss = Some(accumulate_loss(total_loss, arc_loss)?);
            }

            if let Some(deprel_logits) = &outputs.deprel_logits
                && let Some(deprel_loss) = weighted_cross_entropy_loss(
                    deprel_logits,
                    &batch.deprel_ids,
                    &parser_mask,
                    opts.label_smoothing,
                    &self.device,
                )?
            {
                total_loss = Some(accumulate_loss(total_loss, deprel_loss)?);
            }
        }

        Ok(total_loss)
    }
}

fn accumulate_loss(acc: Option<CandleTensor>, next: CandleTensor) -> UdpipeResult<CandleTensor> {
    match acc {
        None => Ok(next),
        Some(prev) => prev
            .add(&next)
            .map_err(|err| map_candle_err("accumulate multi-task loss", err)),
    }
}

fn weighted_cross_entropy_loss(
    logits: &CandleTensor,
    targets: &[usize],
    mask: &[f32],
    label_smoothing: f32,
    device: &Device,
) -> UdpipeResult<Option<CandleTensor>> {
    let (b, t, c) = logits
        .dims3()
        .map_err(|err| map_candle_err("cross_entropy logits dims3", err))?;
    let n = b * t;
    if targets.len() != n || mask.len() != n {
        return Err(UdpipeError::Tensor(format!(
            "cross_entropy target/mask length mismatch: logits [{b}, {t}, {c}], targets {}, mask {}",
            targets.len(),
            mask.len()
        )));
    }
    let mask_sum: f64 = mask.iter().map(|&v| f64::from(v)).sum();
    if mask_sum == 0.0 {
        return Ok(None);
    }

    let mut targets_u32 = Vec::with_capacity(n);
    for (idx, (&target, &w)) in targets.iter().zip(mask.iter()).enumerate() {
        let clamped = if w == 0.0 { 0 } else { target };
        if w > 0.0 && clamped >= c {
            return Err(UdpipeError::Tensor(format!(
                "cross_entropy target {clamped} at flat index {idx} out of bounds for {c} classes"
            )));
        }
        let t_u32 = u32::try_from(clamped).map_err(|_| {
            UdpipeError::Tensor(format!("cross_entropy target {clamped} exceeds u32"))
        })?;
        targets_u32.push(t_u32);
    }

    let flat_logits = logits
        .contiguous()
        .and_then(|x| x.reshape((n, c)))
        .map_err(|err| map_candle_err("cross_entropy reshape logits", err))?;
    let log_probs = tensor_log_softmax(&flat_logits, 1)?;
    let target_tensor = CandleTensor::from_vec(targets_u32, (n, 1), device)
        .map_err(|err| map_candle_err("cross_entropy target tensor", err))?;
    let nll = log_probs
        .gather(&target_tensor, 1)
        .and_then(|g| g.squeeze(1))
        .and_then(|g| g.neg())
        .map_err(|err| map_candle_err("cross_entropy gather nll", err))?;

    let per_token = if label_smoothing > 0.0 {
        let eps = f64::from(label_smoothing);
        let smooth_term = log_probs
            .mean(1)
            .and_then(|m| m.neg())
            .and_then(|m| m.affine(eps, 0.0))
            .map_err(|err| map_candle_err("cross_entropy smooth term", err))?;
        nll.affine(1.0 - eps, 0.0)
            .and_then(|t| t.add(&smooth_term))
            .map_err(|err| map_candle_err("cross_entropy combine smooth", err))?
    } else {
        nll
    };

    let mask_tensor = CandleTensor::from_vec(mask.to_vec(), (n,), device)
        .map_err(|err| map_candle_err("cross_entropy mask tensor", err))?;
    let loss = per_token
        .mul(&mask_tensor)
        .and_then(|m| m.sum_all())
        .and_then(|s| s.affine(1.0 / mask_sum, 0.0))
        .map_err(|err| map_candle_err("cross_entropy SUM_BY_NONZERO_WEIGHTS", err))?;
    Ok(Some(loss))
}

fn run_lstm_dir(
    input: &CandleTensor,
    seq_lens: &[usize],
    cell: &LstmCellVars,
    reverse: bool,
    device: &Device,
) -> UdpipeResult<(CandleTensor, CandleTensor)> {
    let (batch, max_t, _) = input
        .dims3()
        .map_err(|err| map_candle_err("LSTM input dims3", err))?;
    let hidden = cell.hidden_dim;
    let mut h = CandleTensor::zeros((batch, hidden), candle_core::DType::F32, device)
        .map_err(|err| map_candle_err("LSTM init h", err))?;
    let mut c = CandleTensor::zeros((batch, hidden), candle_core::DType::F32, device)
        .map_err(|err| map_candle_err("LSTM init c", err))?;

    let mut steps = Vec::with_capacity(max_t);
    let time_iter: Vec<usize> = if reverse {
        (0..max_t).rev().collect()
    } else {
        (0..max_t).collect()
    };

    for t in time_iter {
        let x_t = input
            .narrow(1, t, 1)
            .and_then(|s| s.squeeze(1))
            .map_err(|err| map_candle_err("LSTM narrow x_t", err))?;
        let (h_cand, c_cand) = cell.step(&x_t, &h, &c)?;
        let (active, inactive) = step_active_masks(seq_lens, t, device)?;
        c = active
            .broadcast_mul(&c_cand)
            .and_then(|a| a.add(&inactive.broadcast_mul(&c)?))
            .map_err(|err| map_candle_err("LSTM mask c", err))?;
        h = active
            .broadcast_mul(&h_cand)
            .and_then(|a| a.add(&inactive.broadcast_mul(&h)?))
            .map_err(|err| map_candle_err("LSTM mask h", err))?;
        let out_t = active
            .broadcast_mul(&h_cand)
            .map_err(|err| map_candle_err("LSTM mask out_t", err))?;
        steps.push(out_t);
    }

    if reverse {
        steps.reverse();
    }
    let outputs =
        CandleTensor::stack(&steps, 1).map_err(|err| map_candle_err("LSTM stack outputs", err))?;
    Ok((outputs, h))
}

fn run_gru_dir(
    input: &CandleTensor,
    seq_lens: &[usize],
    cell: &GruCellVars,
    reverse: bool,
    device: &Device,
) -> UdpipeResult<(CandleTensor, CandleTensor)> {
    let (batch, max_t, _) = input
        .dims3()
        .map_err(|err| map_candle_err("GRU input dims3", err))?;
    let hidden = cell.hidden_dim;
    let mut h = CandleTensor::zeros((batch, hidden), candle_core::DType::F32, device)
        .map_err(|err| map_candle_err("GRU init h", err))?;

    let mut steps = Vec::with_capacity(max_t);
    let time_iter: Vec<usize> = if reverse {
        (0..max_t).rev().collect()
    } else {
        (0..max_t).collect()
    };

    for t in time_iter {
        let x_t = input
            .narrow(1, t, 1)
            .and_then(|s| s.squeeze(1))
            .map_err(|err| map_candle_err("GRU narrow x_t", err))?;
        let h_cand = cell.step(&x_t, &h)?;
        let (active, inactive) = step_active_masks(seq_lens, t, device)?;
        h = active
            .broadcast_mul(&h_cand)
            .and_then(|a| a.add(&inactive.broadcast_mul(&h)?))
            .map_err(|err| map_candle_err("GRU mask h", err))?;
        let out_t = active
            .broadcast_mul(&h_cand)
            .map_err(|err| map_candle_err("GRU mask out_t", err))?;
        steps.push(out_t);
    }

    if reverse {
        steps.reverse();
    }
    let outputs =
        CandleTensor::stack(&steps, 1).map_err(|err| map_candle_err("GRU stack outputs", err))?;
    Ok((outputs, h))
}

fn step_active_masks(
    seq_lens: &[usize],
    t: usize,
    device: &Device,
) -> UdpipeResult<(CandleTensor, CandleTensor)> {
    let batch = seq_lens.len();
    let mut act = Vec::with_capacity(batch);
    let mut inact = Vec::with_capacity(batch);
    for &len in seq_lens {
        if t < len {
            act.push(1.0_f32);
            inact.push(0.0_f32);
        } else {
            act.push(0.0_f32);
            inact.push(1.0_f32);
        }
    }
    let act_t = CandleTensor::from_vec(act, (batch, 1), device)
        .map_err(|err| map_candle_err("RNN active mask", err))?;
    let inact_t = CandleTensor::from_vec(inact, (batch, 1), device)
        .map_err(|err| map_candle_err("RNN inactive mask", err))?;
    Ok((act_t, inact_t))
}

fn apply_dropout(
    x: CandleTensor,
    training: bool,
    dropout: f32,
    rng: &mut TrainRng,
    device: &Device,
) -> UdpipeResult<CandleTensor> {
    if !training || dropout == 0.0 {
        return Ok(x);
    }
    let mask_vec = rng.dropout_mask(x.elem_count(), dropout)?;
    let mask = CandleTensor::from_vec(mask_vec, x.shape(), device)
        .map_err(|err| map_candle_err("dropout mask tensor", err))?;
    x.mul(&mask)
        .map_err(|err| map_candle_err("apply dropout", err))
}

fn ids_to_tensor(ids: &[usize], device: &Device) -> UdpipeResult<CandleTensor> {
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        let id_u32 = u32::try_from(id)
            .map_err(|_| UdpipeError::Tensor(format!("index {id} exceeds u32")))?;
        out.push(id_u32);
    }
    CandleTensor::from_vec(out, (ids.len(),), device)
        .map_err(|err| map_candle_err("ids_to_tensor", err))
}

fn embedding_lookup_3d(
    table: &CandleTensor,
    ids: &[usize],
    batch: usize,
    seq_len: usize,
    device: &Device,
) -> UdpipeResult<CandleTensor> {
    let (_, dim) = table
        .dims2()
        .map_err(|err| map_candle_err("embedding table dims2", err))?;
    let idx = ids_to_tensor(ids, device)?;
    table
        .index_select(&idx, 0)
        .and_then(|t| t.reshape((batch, seq_len, dim)))
        .map_err(|err| map_candle_err("embedding_lookup_3d", err))
}

fn gather_heads_3d(
    hidden: &CandleTensor,
    heads: &[usize],
    batch_size: usize,
    max_word_len: usize,
    device: &Device,
) -> UdpipeResult<CandleTensor> {
    let (_, time, dim) = hidden
        .dims3()
        .map_err(|err| map_candle_err("gather_heads_3d dims3", err))?;
    if time != max_word_len + 1 {
        return Err(UdpipeError::Tensor(format!(
            "gather_heads_3d time dim {time} != max_word_len + 1 ({})",
            max_word_len + 1
        )));
    }
    let mut flat_indices = Vec::with_capacity(batch_size * max_word_len);
    for b in 0..batch_size {
        for t in 0..max_word_len {
            let head = heads[b * max_word_len + t];
            if head >= time {
                return Err(UdpipeError::Tensor(format!(
                    "deprel head index {head} out of bounds for time {time}"
                )));
            }
            let flat = b * time + head;
            let flat_u32 = u32::try_from(flat).map_err(|_| {
                UdpipeError::Tensor(format!("gather_heads flat index {flat} exceeds u32"))
            })?;
            flat_indices.push(flat_u32);
        }
    }
    let idx_tensor = CandleTensor::from_vec(flat_indices, (batch_size * max_word_len,), device)
        .map_err(|err| map_candle_err("gather_heads_3d idx", err))?;
    hidden
        .contiguous()
        .and_then(|h| h.reshape((batch_size * time, dim)))
        .and_then(|h| h.index_select(&idx_tensor, 0))
        .and_then(|h| h.reshape((batch_size, max_word_len, dim)))
        .map_err(|err| map_candle_err("gather_heads_3d index_select", err))
}

fn sanitize_gold_heads(batch: &DatasetBatch) -> UdpipeResult<Vec<usize>> {
    let mut out = vec![0usize; batch.batch_size * batch.max_word_len];
    for (b, &len) in batch.sentence_lengths.iter().enumerate() {
        let row = b * batch.max_word_len;
        for col in 0..len {
            let raw = batch.heads[row + col];
            if raw < 0 {
                out[row + col] = 0;
            } else {
                let head = raw as usize;
                if head > len {
                    return Err(UdpipeError::Format {
                        format: "conllu".to_string(),
                        line: None,
                        message: format!(
                            "sentence {} word {} has head {head} exceeding sentence length {len}",
                            batch.sentence_indices[b],
                            col + 1
                        ),
                    });
                }
                out[row + col] = head;
            }
        }
    }
    Ok(out)
}

fn pad_left_root(preds: &[usize], batch_size: usize, max_word_len: usize) -> Vec<usize> {
    let stride = max_word_len + 1;
    let mut out = vec![ROOT_ID; batch_size * stride];
    for b in 0..batch_size {
        let src = b * max_word_len;
        let dst = b * stride + 1;
        out[dst..dst + max_word_len].copy_from_slice(&preds[src..src + max_word_len]);
    }
    out
}

fn argmax_3d_deterministic(logits: &CandleTensor) -> UdpipeResult<Vec<usize>> {
    let (b, t, c) = logits
        .dims3()
        .map_err(|err| map_candle_err("argmax_3d dims3", err))?;
    if c == 0 {
        return Err(UdpipeError::Tensor(
            "argmax_3d requires positive class dimension".to_string(),
        ));
    }
    let flat = logits
        .detach()
        .flatten_all()
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|err| map_candle_err("argmax_3d to_vec1", err))?;
    let mut out = Vec::with_capacity(b * t);
    for row in flat.chunks_exact(c) {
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

fn var_to_neural_tensor(var: &Var) -> UdpipeResult<NeuralTensor> {
    let shape = var.dims().to_vec();
    let data = var
        .as_tensor()
        .detach()
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|err| map_candle_err("Var to_vec1<f32>", err))?;
    NeuralTensor::from_vec(shape, data)
}

/// Helper for assembling a `[B, max_word_len + 1, E]` contextual embedding buffer from cached sentence tensors.
pub(crate) fn pack_batch_contextual_embeddings(
    batch: &DatasetBatch,
    cache: &[NeuralTensor],
    emb_dim: usize,
) -> UdpipeResult<Vec<f32>> {
    let form_stride = batch.max_word_len + 1;
    let mut out = vec![0.0_f32; batch.batch_size * form_stride * emb_dim];
    for (b, (&sent_idx, &len)) in batch
        .sentence_indices
        .iter()
        .zip(batch.sentence_lengths.iter())
        .enumerate()
    {
        if len == 0 {
            continue;
        }
        let sent_tensor = cache.get(sent_idx).ok_or_else(|| {
            UdpipeError::Internal(format!(
                "contextual embedding cache missing sentence index {sent_idx}"
            ))
        })?;
        let (rows, cols) = (sent_tensor.shape()[0], sent_tensor.shape()[1]);
        if cols != emb_dim || rows < len {
            return Err(UdpipeError::Tensor(format!(
                "cached contextual embedding for sentence {sent_idx} has shape [{rows}, {cols}], expected [>= {len}, {emb_dim}]"
            )));
        }
        // Position 0 is virtual <root> (zeros); words occupy 1..=len.
        let dst_start = (b * form_stride + 1) * emb_dim;
        let copy_len = len * emb_dim;
        out[dst_start..dst_start + copy_len].copy_from_slice(&sent_tensor.as_slice()[..copy_len]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_core::{AnnotationTasks, Dataset, DatasetOptions, Sentence};
    use udpipe_resf_neural::{NoneProvider, PrecomputedProvider, PredictOptions, Udpipe2Network};

    use crate::optim::{AdamConfig, AdamOptimizer, GradClip};

    fn sample_sentences(with_variants: bool) -> Vec<Sentence> {
        let mut s1 = Sentence::new();
        if with_variants {
            s1.comments.push("# variant = news".to_string());
        }
        {
            let w = s1.add_word("The");
            w.lemma = "the".to_string();
            w.upostag = "DET".to_string();
            w.xpostag = "DT".to_string();
            w.feats = "Definite=Def".to_string();
        }
        {
            let w = s1.add_word("dogs");
            w.lemma = "dog".to_string();
            w.upostag = "NOUN".to_string();
            w.xpostag = "NNS".to_string();
            w.feats = "Number=Plur".to_string();
        }
        {
            let w = s1.add_word("ran");
            w.lemma = "run".to_string();
            w.upostag = "VERB".to_string();
            w.xpostag = "VBD".to_string();
            w.feats = "Tense=Past".to_string();
        }
        s1.set_head(1, Some(2), "det").unwrap();
        s1.set_head(2, Some(3), "nsubj").unwrap();
        s1.set_head(3, Some(0), "root").unwrap();

        let mut s2 = Sentence::new();
        if with_variants {
            s2.comments.push("# variant = blog".to_string());
        }
        {
            let w = s2.add_word("dogs");
            w.lemma = "dog".to_string();
            w.upostag = "NOUN".to_string();
            w.xpostag = "NNS".to_string();
            w.feats = "Number=Plur".to_string();
        }
        {
            let w = s2.add_word("sleep");
            w.lemma = "sleep".to_string();
            w.upostag = "VERB".to_string();
            w.xpostag = "VBP".to_string();
            w.feats = String::new();
        }
        s2.set_head(1, Some(2), "nsubj").unwrap();
        s2.set_head(2, Some(0), "root").unwrap();

        vec![s1, s2]
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn make_nonzero_weights(
        manifest: &Udpipe2Manifest,
        mappings: &DatasetMappings,
        seed: u64,
    ) -> Udpipe2Weights {
        let mut rng = TrainRng::new(seed);
        let graph =
            Udpipe2Graph::new_initialized(manifest, mappings, &Device::Cpu, &mut rng).unwrap();
        let mut weights = graph.export_weights().unwrap();
        // Give Biaffine weights non-zero values so parity tests exercise non-trivial bilinear scores
        // and every variable receives non-zero gradients on the first backward pass.
        if let Some(parser) = &mut weights.parser {
            let d = parser.arc_biaffine.dim();
            parser.arc_biaffine = BiaffineArcWeights::new(
                NeuralTensor::from_vec(vec![d], rng.init_uniform_range(d, 0.2).unwrap()).unwrap(),
                NeuralTensor::from_vec(vec![d], rng.init_uniform_range(d, 0.2).unwrap()).unwrap(),
                NeuralTensor::from_vec(vec![d, d], rng.init_uniform_range(d * d, 0.2).unwrap())
                    .unwrap(),
            )
            .unwrap();
            let p = parser.deprel_biaffine.dim();
            let l = parser.deprel_biaffine.num_labels();
            parser.deprel_biaffine = BiaffineLabelWeights::new(
                l,
                NeuralTensor::from_vec(vec![p], rng.init_uniform_range(p, 0.2).unwrap()).unwrap(),
                NeuralTensor::from_vec(vec![p], rng.init_uniform_range(p, 0.2).unwrap()).unwrap(),
                NeuralTensor::from_vec(
                    vec![p, l * p],
                    rng.init_uniform_range(p * l * p, 0.2).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        }
        weights
    }

    fn verify_architecture_parity(
        label: &str,
        manifest: &Udpipe2Manifest,
        sentences: &[Sentence],
        emb_dim: usize,
        seed: u64,
    ) -> f32 {
        let ds_opts = DatasetOptions::new().with_min_form_frequency(1);
        let dataset = Dataset::from_sentences(sentences, None, &ds_opts).unwrap();
        let mut mappings = dataset.mappings().clone();
        mappings.embeddings_size = emb_dim;

        let weights = make_nonzero_weights(manifest, &mappings, seed);

        // 1. Round-trip from_weights -> export_weights losslessly.
        let graph = Udpipe2Graph::from_weights(manifest, &mappings, &weights, &Device::Cpu)
            .expect("from_weights should succeed");
        let exported = graph.export_weights().unwrap();
        assert_eq!(exported, weights, "{label}: weights round-trip mismatch");

        // 2. Build optional deterministic contextual embeddings.
        let mut emb_rng = TrainRng::new(seed + 100);
        let mut cached_embs = Vec::new();
        if emb_dim > 0 {
            for s in sentences {
                let len = s.real_words().len();
                let vals = emb_rng.init_uniform_range(len * emb_dim, 0.5).unwrap();
                cached_embs.push(NeuralTensor::from_vec(vec![len, emb_dim], vals).unwrap());
            }
        }

        // 3. Run pure-Rust Udpipe2Network inference with include_logits = true.
        let net = Udpipe2Network::new(manifest.clone(), mappings.clone(), weights).unwrap();
        let tasks = AnnotationTasks::new(
            true,
            manifest.tag_list().contains(&"LEMMAS"),
            manifest.parse,
        );
        let pred_opts = PredictOptions::new().with_include_logits(true);
        let batch_pred = if emb_dim > 0 {
            let provider = PrecomputedProvider::from_sentences(cached_embs.clone()).unwrap();
            net.predict_sentences_with_options(sentences, tasks, &provider, None, &pred_opts)
                .unwrap()
        } else {
            net.predict_sentences_with_options(
                sentences,
                tasks,
                &NoneProvider::new(),
                None,
                &pred_opts,
            )
            .unwrap()
        };

        // 4. Build matching batch in original sentence order (matching predict_sentences_with_options).
        let eval_batches = dataset.batches(sentences.len(), None).unwrap();
        assert_eq!(eval_batches.len(), 1);
        let batch = &eval_batches[0];

        // Map MST-chosen heads into batch row order for deprel parity comparison.
        let mut override_heads = vec![0usize; batch.batch_size * batch.max_word_len];
        if manifest.parse {
            for (b, &sent_idx) in batch.sentence_indices.iter().enumerate() {
                let chosen = batch_pred.sentences[sent_idx].heads.as_ref().unwrap();
                let row = b * batch.max_word_len;
                override_heads[row..row + chosen.len()].copy_from_slice(chosen);
            }
        }

        let batch_emb = if emb_dim > 0 {
            Some(pack_batch_contextual_embeddings(batch, &cached_embs, emb_dim).unwrap())
        } else {
            None
        };

        let eval_opts = ForwardTrainOptions {
            training: false,
            dropout: 0.0,
            word_dropout: 0.0,
            char_dropout: 0.0,
            label_smoothing: 0.0,
        };
        let mut dummy_rng = TrainRng::new(0);
        let candle_out = graph
            .forward(
                batch,
                batch_emb.as_deref(),
                eval_opts,
                &mut dummy_rng,
                if manifest.parse {
                    Some(&override_heads)
                } else {
                    None
                },
            )
            .unwrap();

        let mut worst_diff = 0.0_f32;

        // Compare all active tag raw logits.
        for (&tag, c_tensor) in &candle_out.tag_logits {
            let c_vals = c_tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let vocab_len = c_tensor.dims()[2];
            for (b, (&sent_idx, &len)) in batch
                .sentence_indices
                .iter()
                .zip(batch.sentence_lengths.iter())
                .enumerate()
            {
                let ref_tensor = batch_pred.sentences[sent_idx]
                    .tag_logits
                    .get(&tag)
                    .expect("missing reference tag logits");
                let start = (b * batch.max_word_len) * vocab_len;
                let end = start + len * vocab_len;
                let diff = max_abs_diff(&c_vals[start..end], ref_tensor.as_slice());
                assert!(
                    diff < 1e-5,
                    "{label}: tag {:?} sent {sent_idx} logit diff {diff} >= 1e-5",
                    tag
                );
                worst_diff = worst_diff.max(diff);
            }
        }

        // Compare arc_log_probs and MST-head deprel_logits.
        if manifest.parse {
            let c_arc = candle_out
                .arc_log_probs
                .as_ref()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let stride = batch.max_word_len + 1;
            for (b, (&sent_idx, &len)) in batch
                .sentence_indices
                .iter()
                .zip(batch.sentence_lengths.iter())
                .enumerate()
            {
                let ref_arc = batch_pred.sentences[sent_idx]
                    .arc_log_probs
                    .as_ref()
                    .unwrap();
                let mut cropped = Vec::with_capacity(len * (len + 1));
                for t in 0..len {
                    let off = (b * batch.max_word_len + t) * stride;
                    cropped.extend_from_slice(&c_arc[off..off + len + 1]);
                }
                let diff = max_abs_diff(&cropped, ref_arc.as_slice());
                assert!(
                    diff < 1e-5,
                    "{label}: arc_log_probs sent {sent_idx} diff {diff} >= 1e-5"
                );
                worst_diff = worst_diff.max(diff);
            }

            let c_dep = candle_out
                .deprel_logits
                .as_ref()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let num_deprels = candle_out.deprel_logits.as_ref().unwrap().dims()[2];
            for (b, (&sent_idx, &len)) in batch
                .sentence_indices
                .iter()
                .zip(batch.sentence_lengths.iter())
                .enumerate()
            {
                let ref_dep = batch_pred.sentences[sent_idx]
                    .deprel_logits
                    .as_ref()
                    .unwrap();
                let start = (b * batch.max_word_len) * num_deprels;
                let end = start + len * num_deprels;
                let diff = max_abs_diff(&c_dep[start..end], ref_dep.as_slice());
                assert!(
                    diff < 1e-5,
                    "{label}: deprel_logits sent {sent_idx} diff {diff} >= 1e-5"
                );
                worst_diff = worst_diff.max(diff);
            }
        }

        // 5. Verify finite backward gradients reach every trainable variable.
        let train_opts = ForwardTrainOptions {
            training: true,
            dropout: 0.1,
            word_dropout: 0.1,
            char_dropout: 0.1,
            label_smoothing: 0.03,
        };
        let mut train_rng = TrainRng::new(seed + 777);
        let loss = graph
            .forward_and_loss(batch, batch_emb.as_deref(), train_opts, &mut train_rng)
            .unwrap()
            .expect("loss must be Some for non-empty batch");
        let loss_val = loss.to_scalar::<f32>().unwrap();
        assert!(loss_val.is_finite() && loss_val > 0.0);
        let grads = loss.backward().unwrap();
        let specs = graph.param_specs();
        for (idx, spec) in specs.iter().enumerate() {
            let g = grads
                .get(spec.var.as_tensor())
                .unwrap_or_else(|| panic!("{label}: missing gradient for param {idx}"));
            let vals = g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "{label}: non-finite gradient for param {idx}"
            );
        }

        worst_diff
    }

    #[test]
    fn matches_pure_rust_inference_logits_across_three_architectures_and_backpropagates() {
        // Config 1: LSTM, WE+CLE sum (2*cle_dim == we_dim), variants > 1, contextual embeddings,
        // UPOS+XPOS+FEATS+LEMMAS, parse = 1.
        let mut m1 = Udpipe2Manifest::new("cfg1-lstm-sum");
        m1.we_dim = 16;
        m1.cle_dim = 8;
        m1.variant_dim = 6;
        m1.rnn_cell = "LSTM".to_string();
        m1.rnn_cell_dim = 12;
        m1.rnn_layers = 2;
        m1.rnn_layers_tagger = 0;
        m1.rnn_layers_parser = 1;
        m1.tag_layers = 1;
        m1.parser_layers = 1;
        m1.parser_deprel_dim = 8;
        m1.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
        m1.parse = true;
        let d1 = verify_architecture_parity("cfg1-lstm-sum", &m1, &sample_sentences(true), 6, 11);

        // Config 2: GRU, WE+CLE concat (2*cle_dim != we_dim), rnn_layers_tagger=1, rnn_layers_parser=1,
        // tag_layers=2, parser_layers=2.
        let mut m2 = Udpipe2Manifest::new("cfg2-gru-concat");
        m2.we_dim = 10;
        m2.cle_dim = 6;
        m2.variant_dim = 0;
        m2.rnn_cell = "GRU".to_string();
        m2.rnn_cell_dim = 12;
        m2.rnn_layers = 1;
        m2.rnn_layers_tagger = 1;
        m2.rnn_layers_parser = 1;
        m2.tag_layers = 2;
        m2.parser_layers = 2;
        m2.parser_deprel_dim = 8;
        m2.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
        m2.parse = true;
        let d2 =
            verify_architecture_parity("cfg2-gru-concat", &m2, &sample_sentences(false), 0, 22);

        // Config 3: rnn_layers = 0, parser_layers = 0, cle_dim = 0, UPOS+XPOS+FEATS + parse = 1.
        let mut m3 = Udpipe2Manifest::new("cfg3-rnn0-parser0");
        m3.we_dim = 12;
        m3.cle_dim = 0;
        m3.variant_dim = 0;
        m3.rnn_cell = "LSTM".to_string();
        m3.rnn_cell_dim = 12;
        m3.rnn_layers = 0;
        m3.rnn_layers_tagger = 0;
        m3.rnn_layers_parser = 1;
        m3.tag_layers = 1;
        m3.parser_layers = 0;
        m3.parser_deprel_dim = 8;
        m3.tags = "UPOS,XPOS,FEATS".to_string();
        m3.parse = true;
        let d3 =
            verify_architecture_parity("cfg3-rnn0-parser0", &m3, &sample_sentences(false), 0, 33);

        eprintln!(
            "UDPipe 2 logit parity max abs diffs: cfg1_lstm_sum={d1:.3e}, cfg2_gru_concat={d2:.3e}, cfg3_rnn0_parser0={d3:.3e}"
        );
        assert!(d1 < 1e-5 && d2 < 1e-5 && d3 < 1e-5);
    }

    #[test]
    fn masks_unset_heads_rejects_out_of_range_heads_and_initializes_tf1_biases() {
        let mut s = Sentence::new();
        {
            let w = s.add_word("hello");
            w.lemma = "hello".to_string();
            w.upostag = "INTJ".to_string();
            w.xpostag = "UH".to_string();
            w.feats = String::new();
            // Leave head as None (-1 in DatasetBatch).
        }
        let sentences = vec![s];
        let dataset = Dataset::from_sentences(
            &sentences,
            None,
            &DatasetOptions::new().with_min_form_frequency(1),
        )
        .unwrap();
        let batch = &dataset.batches(4, None).unwrap()[0];
        assert_eq!(batch.heads[0], -1);

        let mut manifest = Udpipe2Manifest::new("unset-head-test");
        manifest.we_dim = 8;
        manifest.cle_dim = 4;
        manifest.rnn_cell = "GRU".to_string();
        manifest.rnn_cell_dim = 8;
        manifest.rnn_layers = 1;
        manifest.rnn_layers_parser = 1;
        manifest.tag_layers = 0;
        manifest.parser_layers = 0;
        manifest.parser_deprel_dim = 6;
        manifest.tags = "UPOS".to_string();
        manifest.parse = true;

        let mut rng = TrainRng::new(42);
        let graph =
            Udpipe2Graph::new_initialized(&manifest, dataset.mappings(), &Device::Cpu, &mut rng)
                .unwrap();

        // Check TF 1.x GRU gates_bias == 1.0 and Biaffine weights == 0.0.
        let exported = graph.export_weights().unwrap();
        let (cle_fwd, _) = exported.cle_gru.as_ref().unwrap();
        assert!(cle_fwd.gates_bias().as_slice().iter().all(|&v| v == 1.0));
        assert!(
            cle_fwd
                .candidate_bias()
                .as_slice()
                .iter()
                .all(|&v| v == 0.0)
        );
        let pw = exported.parser.as_ref().unwrap();
        assert!(
            pw.arc_biaffine
                .biaffine()
                .as_slice()
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(
            pw.deprel_biaffine
                .biaffine()
                .as_slice()
                .iter()
                .all(|&v| v == 0.0)
        );

        // Unset head (-1) must compute finite tag loss without failing parser gather/loss.
        let opts = ForwardTrainOptions {
            training: true,
            dropout: 0.0,
            word_dropout: 0.0,
            char_dropout: 0.0,
            label_smoothing: 0.03,
        };
        let loss = graph
            .forward_and_loss(batch, None, opts, &mut rng)
            .unwrap()
            .unwrap();
        assert!(loss.to_scalar::<f32>().unwrap().is_finite());

        // Two optimization steps from TF 1.x zero-initialized Biaffine must update weights cleanly.
        let mut opt = AdamOptimizer::new(
            graph.param_specs(),
            AdamConfig::lazy_adam(1e-2, 0.99).with_grad_clip(GradClip::GlobalNorm(2.0)),
        )
        .unwrap();
        let grads = loss.backward().unwrap();
        opt.step(&grads, 1e-2).unwrap();

        // Out-of-range positive head (> sentence_len) must be rejected with UdpipeError::Format.
        let mut bad_batch = batch.clone();
        bad_batch.heads[0] = 5;
        let err = graph
            .forward_and_loss(&bad_batch, None, opts, &mut rng)
            .unwrap_err();
        assert!(matches!(err, UdpipeError::Format { .. }));
    }
}
