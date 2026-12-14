//! UDPipe 2 multi-task neural `f32` inference network (`Udpipe2Network`).
//!
//! Combines the pure-Rust `f32` primitives (`tensor`, `ops`, `rnn`, `mst`,
//! `wembedding`) with `morpho` post-processing disambiguation and `udpipe-resf-core`
//! sentence/dataset/lemma contracts to execute `udpipe2.py`'s canonical
//! shared-encoder multi-task inference graph in pure safe Rust.

// DD:DQ-5 — Run shared BiRNN encoder once per batch and decode only requested AnnotationTasks heads.
// DD:DQ-40 — Execute UDPipe 2 inference in canonical pure safe Rust f32 without external ML frameworks.
// DD:DQ-46 — Implement Udpipe2Network, Udpipe2Weights, and sentence batch inference matching udpipe2.py.
// DD:DQ-50 — Enforce STOP-0 tag/CLE/rnn0/parser0/consistent_feats/lemma-fallback/PredictOptions boundary rules.
// DD:DQ-47 — Connect optional MorphoDictionary post-processing disambiguation to XPOS and LEMMAS heads.
// DD:DQ-14 — Mark extensible weight, option, and prediction types #[non_exhaustive] with explicit constructors.
// DD:F-1 — Validate all dimensions, vocabularies, shapes, and finite values explicitly without panics.

use std::collections::{BTreeMap, BTreeSet};

use udpipe_resf_core::{
    AnnotationTasks, DEFAULT_MAX_FORM_LENGTH, DatasetMappings, FactorKind, PAD_ID, ROOT_ID,
    Sentence, Vocabulary, apply_lemma_rule,
};
use udpipe_resf_infra::json::Udpipe2Manifest;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::morpho::{MorphoDictionary, disambiguate_token};
use crate::mst::{MstOptions, RootConstraint, chu_liu_edmonds_with_options};
use crate::ops::{
    BiaffineArcWeights, BiaffineLabelWeights, add, argmax_last_dim, biaffine_arc, biaffine_label,
    concat_last_dim, embedding_lookup_nd, linear, log_softmax_last_dim, softmax_last_dim, tanh,
};
use crate::rnn::{BiRnnMerge, GruWeights, LstmWeights, bi_gru, bi_lstm};
use crate::tensor::{Tensor, checked_numel};
use crate::wembedding::WEmbeddingProvider;

/// Fixed embedding dimension (`128`) used for `UPOS`/`XPOS`/`FEATS` tag embeddings
/// in the `rnn_layers == 0` parser path (`udpipe2.py:167`).
pub const PARSER_TAG_EMBED_DIM: usize = 128;

/// Affine projection parameters (`input @ kernel + bias`) matching `tf.layers.dense`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DenseWeights {
    kernel: Tensor,
    bias: Tensor,
    in_dim: usize,
    out_dim: usize,
}

impl DenseWeights {
    /// Creates validated dense layer parameters (`kernel: [in_dim, out_dim]`, `bias: [out_dim]`).
    pub fn new(kernel: Tensor, bias: Tensor) -> UdpipeResult<Self> {
        kernel.validate_finite()?;
        bias.validate_finite()?;
        let (in_dim, out_dim) = kernel.expect_2d()?;
        let bias_dim = bias.expect_1d()?;
        if in_dim == 0 || out_dim == 0 || bias_dim != out_dim {
            return Err(UdpipeError::Tensor(format!(
                "invalid DenseWeights shapes: kernel {:?}, bias {:?}",
                kernel.shape(),
                bias.shape()
            )));
        }
        Ok(Self {
            kernel,
            bias,
            in_dim,
            out_dim,
        })
    }

    /// Creates zero-initialized dense layer parameters of shape `[in_dim, out_dim]` and `[out_dim]`.
    pub fn zeros(in_dim: usize, out_dim: usize) -> UdpipeResult<Self> {
        Self::new(
            Tensor::zeros(vec![in_dim, out_dim])?,
            Tensor::zeros(vec![out_dim])?,
        )
    }

    /// Returns the input feature dimension.
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Returns the output feature dimension.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Returns the 2D kernel matrix `[in_dim, out_dim]`.
    #[must_use]
    pub fn kernel(&self) -> &Tensor {
        &self.kernel
    }

    /// Returns the 1D bias vector `[out_dim]`.
    #[must_use]
    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    /// Applies the affine transformation `[..., in_dim] -> [..., out_dim]`.
    pub fn forward(&self, input: &Tensor) -> UdpipeResult<Tensor> {
        linear(input, &self.kernel, Some(&self.bias))
    }
}

/// Forward and backward weights for one bidirectional RNN layer (`LSTM` or `GRU`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum RnnLayerWeights {
    /// Bidirectional `tf.nn.rnn_cell.LSTMCell` layer.
    Lstm {
        /// Forward LSTM cell weights.
        fwd: LstmWeights,
        /// Backward LSTM cell weights.
        bwd: LstmWeights,
    },
    /// Bidirectional `tf.nn.rnn_cell.GRUCell` layer.
    Gru {
        /// Forward GRU cell weights.
        fwd: GruWeights,
        /// Backward GRU cell weights.
        bwd: GruWeights,
    },
}

impl RnnLayerWeights {
    /// Creates a validated bidirectional LSTM layer requiring matching input and hidden dims.
    pub fn lstm(fwd: LstmWeights, bwd: LstmWeights) -> UdpipeResult<Self> {
        if fwd.input_dim() != bwd.input_dim() || fwd.hidden_dim() != bwd.hidden_dim() {
            return Err(UdpipeError::Tensor(format!(
                "bidirectional LSTM dimension mismatch: fwd ({}, {}) vs bwd ({}, {})",
                fwd.input_dim(),
                fwd.hidden_dim(),
                bwd.input_dim(),
                bwd.hidden_dim()
            )));
        }
        Ok(Self::Lstm { fwd, bwd })
    }

    /// Creates a validated bidirectional GRU layer requiring matching input and hidden dims.
    pub fn gru(fwd: GruWeights, bwd: GruWeights) -> UdpipeResult<Self> {
        if fwd.input_dim() != bwd.input_dim() || fwd.hidden_dim() != bwd.hidden_dim() {
            return Err(UdpipeError::Tensor(format!(
                "bidirectional GRU dimension mismatch: fwd ({}, {}) vs bwd ({}, {})",
                fwd.input_dim(),
                fwd.hidden_dim(),
                bwd.input_dim(),
                bwd.hidden_dim()
            )));
        }
        Ok(Self::Gru { fwd, bwd })
    }

    /// Returns the input feature dimension of this layer.
    #[must_use]
    pub fn input_dim(&self) -> usize {
        match self {
            Self::Lstm { fwd, .. } => fwd.input_dim(),
            Self::Gru { fwd, .. } => fwd.input_dim(),
        }
    }

    /// Returns the per-direction hidden unit dimension of this layer.
    #[must_use]
    pub fn hidden_dim(&self) -> usize {
        match self {
            Self::Lstm { fwd, .. } => fwd.hidden_dim(),
            Self::Gru { fwd, .. } => fwd.hidden_dim(),
        }
    }

    /// Returns the canonical manifest RNN cell name (`"LSTM"` or `"GRU"`).
    #[must_use]
    pub const fn cell_name(&self) -> &'static str {
        match self {
            Self::Lstm { .. } => "LSTM",
            Self::Gru { .. } => "GRU",
        }
    }

    fn forward_sum(&self, input: &Tensor, seq_lens: &[usize]) -> UdpipeResult<Tensor> {
        let out = match self {
            Self::Lstm { fwd, bwd } => bi_lstm(input, seq_lens, fwd, bwd, BiRnnMerge::Sum)?,
            Self::Gru { fwd, bwd } => bi_gru(input, seq_lens, fwd, bwd, BiRnnMerge::Sum)?,
        };
        Ok(out.outputs)
    }
}

/// Parameters for a single UDPipe 2 tagging head (`UPOS`, `XPOS`, `FEATS`, or `LEMMAS`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TagHeadWeights {
    /// Residual `tanh` projection layers (`tag_layers` entries).
    pub dense_layers: Vec<DenseWeights>,
    /// Final linear classification projection layer.
    pub output: DenseWeights,
}

impl TagHeadWeights {
    /// Creates tag head weights from residual dense layers and a final output projection.
    #[must_use]
    pub fn new(dense_layers: Vec<DenseWeights>, output: DenseWeights) -> Self {
        Self {
            dense_layers,
            output,
        }
    }
}

/// Predicted tag embedding tables (`[num_tags, 128]`) used by the `rnn_layers == 0`
/// dependency parser path (`udpipe2.py:164-170`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ParserTagEmbeddings {
    /// UPOS tag embeddings `[num_upos, 128]`.
    pub upos: Tensor,
    /// XPOS tag embeddings `[num_xpos, 128]`.
    pub xpos: Tensor,
    /// FEATS tag embeddings `[num_feats, 128]`.
    pub feats: Tensor,
}

impl ParserTagEmbeddings {
    /// Creates validated `[num_tags, 128]` tag embedding tables for the `rnn_layers == 0` parser.
    pub fn new(upos: Tensor, xpos: Tensor, feats: Tensor) -> UdpipeResult<Self> {
        for (label, tensor) in [("upos", &upos), ("xpos", &xpos), ("feats", &feats)] {
            tensor.validate_finite()?;
            let (rows, cols) = tensor.expect_2d()?;
            if rows == 0 || cols != PARSER_TAG_EMBED_DIM {
                return Err(UdpipeError::Tensor(format!(
                    "parser.tag_embed.{label} must have shape [vocab > 0, {PARSER_TAG_EMBED_DIM}], got {:?}",
                    tensor.shape()
                )));
            }
        }
        Ok(Self { upos, xpos, feats })
    }
}

/// Parameters for the UDPipe 2 Biaffine dependency parser head.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ParserWeights {
    /// Optional predicted tag embeddings present if and only if `rnn_layers == 0`.
    pub tag_embeddings: Option<ParserTagEmbeddings>,
    /// Parser-specific BiRNN stack (`rnn_layers_parser` entries).
    pub rnn_layers: Vec<RnnLayerWeights>,
    /// Residual `tanh` dense projections for arc dependents (`parser_layers` entries).
    pub arc_dep_layers: Vec<DenseWeights>,
    /// Residual `tanh` dense projections for arc heads/roots (`parser_layers` entries).
    pub arc_head_layers: Vec<DenseWeights>,
    /// Additive-bias Biaffine arc scoring weights.
    pub arc_biaffine: BiaffineArcWeights,
    /// Dense projections for deprel dependents (`max(1, parser_layers)` entries; index 0 non-residual).
    pub deprel_dep_layers: Vec<DenseWeights>,
    /// Dense projections for deprel heads (`max(1, parser_layers)` entries; index 0 non-residual).
    pub deprel_head_layers: Vec<DenseWeights>,
    /// Additive-bias Biaffine dependency relation scoring weights.
    pub deprel_biaffine: BiaffineLabelWeights,
}

impl ParserWeights {
    /// Creates a new [`ParserWeights`] container.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        tag_embeddings: Option<ParserTagEmbeddings>,
        rnn_layers: Vec<RnnLayerWeights>,
        arc_dep_layers: Vec<DenseWeights>,
        arc_head_layers: Vec<DenseWeights>,
        arc_biaffine: BiaffineArcWeights,
        deprel_dep_layers: Vec<DenseWeights>,
        deprel_head_layers: Vec<DenseWeights>,
        deprel_biaffine: BiaffineLabelWeights,
    ) -> Self {
        Self {
            tag_embeddings,
            rnn_layers,
            arc_dep_layers,
            arc_head_layers,
            arc_biaffine,
            deprel_dep_layers,
            deprel_head_layers,
            deprel_biaffine,
        }
    }
}

/// Boolean compatibility matrix `[num_upos, num_feats]` matching UDPipe 2's
/// `consistent_feats.table` (`gen_consistent_feats_tables.py:34`, `udpipe2.py:297-307`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsistentFeatsTable {
    num_upos: usize,
    num_feats: usize,
    allowed: Vec<bool>,
}

impl ConsistentFeatsTable {
    /// Creates a validated `[num_upos, num_feats]` row-major compatibility table.
    pub fn new(num_upos: usize, num_feats: usize, allowed: Vec<bool>) -> UdpipeResult<Self> {
        let expected = checked_numel(&[num_upos, num_feats])?;
        if num_upos == 0 || num_feats == 0 || allowed.len() != expected {
            return Err(UdpipeError::Model(format!(
                "consistent_feats table length {} does not match shape [{num_upos}, {num_feats}]",
                allowed.len()
            )));
        }
        Ok(Self {
            num_upos,
            num_feats,
            allowed,
        })
    }

    /// Returns the number of `UPOS` rows.
    #[must_use]
    pub const fn num_upos(&self) -> usize {
        self.num_upos
    }

    /// Returns the number of `FEATS` columns.
    #[must_use]
    pub const fn num_feats(&self) -> usize {
        self.num_feats
    }

    /// Returns the row-major flat boolean slice (`upos_id * num_feats + feat_id`).
    #[must_use]
    pub fn as_slice(&self) -> &[bool] {
        &self.allowed
    }

    /// Returns whether `(upos_id, feat_id)` is allowed, or `None` if out of bounds.
    #[must_use]
    pub fn is_allowed(&self, upos_id: usize, feat_id: usize) -> Option<bool> {
        if upos_id < self.num_upos && feat_id < self.num_feats {
            Some(self.allowed[upos_id * self.num_feats + feat_id])
        } else {
            None
        }
    }
}

/// Canonical collection of pure safe Rust `f32` weights for a UDPipe 2 neural network.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Udpipe2Weights {
    /// Word embedding table `[num_words, we_dim]` (present iff `we_dim > 0`).
    pub word_embeddings: Option<Tensor>,
    /// Character embedding table `[num_chars, cle_dim]` (present iff `cle_dim > 0`).
    pub char_embeddings: Option<Tensor>,
    /// Character-level bidirectional GRU `(fwd, bwd)` (present iff `cle_dim > 0`).
    pub cle_gru: Option<(GruWeights, GruWeights)>,
    /// Variant embedding table `[num_variants, variant_dim]` (present iff `num_variants > 1 && variant_dim > 0`).
    pub variant_embeddings: Option<Tensor>,
    /// Shared word-level BiRNN layers (`rnn_layers` entries).
    pub shared_rnn: Vec<RnnLayerWeights>,
    /// Tagger-specific BiRNN layers (`rnn_layers_tagger` entries).
    pub tagger_rnn: Vec<RnnLayerWeights>,
    /// Tagging heads keyed by [`FactorKind`] (`Upos`, `Xpos`, `Feats`, `Lemmas`).
    pub tag_heads: BTreeMap<FactorKind, TagHeadWeights>,
    /// Optional Biaffine dependency parser head (present iff `manifest.parse`).
    pub parser: Option<ParserWeights>,
    /// Optional `[num_upos, num_feats]` feature consistency table.
    pub consistent_feats: Option<ConsistentFeatsTable>,
}

impl Udpipe2Weights {
    /// Creates an empty [`Udpipe2Weights`] container to populate via builder methods or fields.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets word embeddings (`embeddings.word`).
    #[must_use]
    pub fn with_word_embeddings(mut self, tensor: Tensor) -> Self {
        self.word_embeddings = Some(tensor);
        self
    }

    /// Sets character embeddings (`embeddings.char`) and CLE bidirectional GRU weights.
    #[must_use]
    pub fn with_cle(mut self, char_embeddings: Tensor, fwd: GruWeights, bwd: GruWeights) -> Self {
        self.char_embeddings = Some(char_embeddings);
        self.cle_gru = Some((fwd, bwd));
        self
    }

    /// Sets variant embeddings (`embeddings.variant`).
    #[must_use]
    pub fn with_variant_embeddings(mut self, tensor: Tensor) -> Self {
        self.variant_embeddings = Some(tensor);
        self
    }

    /// Sets the shared word-level BiRNN stack.
    #[must_use]
    pub fn with_shared_rnn(mut self, layers: Vec<RnnLayerWeights>) -> Self {
        self.shared_rnn = layers;
        self
    }

    /// Sets the tagger-specific BiRNN stack.
    #[must_use]
    pub fn with_tagger_rnn(mut self, layers: Vec<RnnLayerWeights>) -> Self {
        self.tagger_rnn = layers;
        self
    }

    /// Inserts a tagging head for `kind`.
    #[must_use]
    pub fn with_tag_head(mut self, kind: FactorKind, head: TagHeadWeights) -> Self {
        self.tag_heads.insert(kind, head);
        self
    }

    /// Sets the dependency parser head weights.
    #[must_use]
    pub fn with_parser(mut self, parser: ParserWeights) -> Self {
        self.parser = Some(parser);
        self
    }

    /// Sets the optional `consistent_feats` compatibility table.
    #[must_use]
    pub fn with_consistent_feats(mut self, table: ConsistentFeatsTable) -> Self {
        self.consistent_feats = Some(table);
        self
    }
}

/// Inference-time options for [`Udpipe2Network::predict_sentences_with_options`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictOptions {
    /// Maximum number of characters retained per word form for CLE encoding (default `64`).
    pub max_form_length: usize,
    /// Optional override for MST root constraint (`None` uses `manifest.single_root` ->
    /// [`RootConstraint::Udpipe2SingleRoot`] or [`RootConstraint::MultiRoot`]).
    pub root_constraint: Option<RootConstraint>,
    /// Optional variant name overriding sentence `# variant = ...` comments.
    pub override_variant: Option<String>,
    /// Whether to attach raw per-sentence tag/arc/deprel logits to [`SentencePrediction`].
    pub include_logits: bool,
}

impl Default for PredictOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl PredictOptions {
    /// Creates default UDPipe 2 inference options.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_form_length: DEFAULT_MAX_FORM_LENGTH,
            root_constraint: None,
            override_variant: None,
            include_logits: false,
        }
    }

    /// Sets `max_form_length`.
    #[must_use]
    pub const fn with_max_form_length(mut self, max_form_length: usize) -> Self {
        self.max_form_length = max_form_length;
        self
    }

    /// Sets an explicit MST [`RootConstraint`] override.
    #[must_use]
    pub const fn with_root_constraint(mut self, constraint: Option<RootConstraint>) -> Self {
        self.root_constraint = constraint;
        self
    }

    /// Sets `override_variant`.
    #[must_use]
    pub fn with_override_variant(mut self, variant: Option<String>) -> Self {
        self.override_variant = variant;
        self
    }

    /// Enables or disables storing raw logits/scores in [`SentencePrediction`].
    #[must_use]
    pub const fn with_include_logits(mut self, include_logits: bool) -> Self {
        self.include_logits = include_logits;
        self
    }
}

/// Per-sentence neural prediction produced by [`Udpipe2Network`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SentencePrediction {
    /// Predicted `UPOS` tags (`len == word_count`) when requested and supported.
    pub upos: Option<Vec<String>>,
    /// Predicted `XPOS` tags (`len == word_count`) when requested and supported.
    pub xpos: Option<Vec<String>>,
    /// Predicted `FEATS` strings (`len == word_count`) when requested and supported.
    pub feats: Option<Vec<String>>,
    /// Restored `LEMMA` strings (`len == word_count`) when requested and supported.
    pub lemmas: Option<Vec<String>>,
    /// Predicted 0-based head indices (`len == word_count`) when parsing is requested.
    pub heads: Option<Vec<usize>>,
    /// Predicted `DEPREL` labels (`len == word_count`) when parsing is requested.
    pub deprels: Option<Vec<String>>,
    /// Optional raw tag logits (`[word_count, vocab_size]`) populated when `include_logits` is true.
    pub tag_logits: BTreeMap<FactorKind, Tensor>,
    /// Optional arc log-probabilities (`[word_count, word_count + 1]`) when `include_logits` is true.
    pub arc_log_probs: Option<Tensor>,
    /// Optional deprel logits (`[word_count, num_deprels]`) when `include_logits` is true.
    pub deprel_logits: Option<Tensor>,
}

impl SentencePrediction {
    /// Creates an empty prediction with all task outputs unset.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            upos: None,
            xpos: None,
            feats: None,
            lemmas: None,
            heads: None,
            deprels: None,
            tag_logits: BTreeMap::new(),
            arc_log_probs: None,
            deprel_logits: None,
        }
    }

    /// Applies predicted fields enabled in `tasks` directly onto `sentence`.
    pub fn apply_to_sentence(
        &self,
        sentence: &mut Sentence,
        tasks: AnnotationTasks,
    ) -> UdpipeResult<()> {
        let word_count = sentence.real_words().len();
        if tasks.tag {
            if let Some(upos) = &self.upos {
                if upos.len() != word_count {
                    return Err(UdpipeError::Model(format!(
                        "UPOS prediction length {} does not match sentence word count {word_count}",
                        upos.len()
                    )));
                }
                for (word, val) in sentence.real_words_mut().iter_mut().zip(upos.iter()) {
                    word.upostag = normalize_conllu_tag(val);
                }
            }
            if let Some(xpos) = &self.xpos {
                if xpos.len() != word_count {
                    return Err(UdpipeError::Model(format!(
                        "XPOS prediction length {} does not match sentence word count {word_count}",
                        xpos.len()
                    )));
                }
                for (word, val) in sentence.real_words_mut().iter_mut().zip(xpos.iter()) {
                    word.xpostag = normalize_conllu_tag(val);
                }
            }
            if let Some(feats) = &self.feats {
                if feats.len() != word_count {
                    return Err(UdpipeError::Model(format!(
                        "FEATS prediction length {} does not match sentence word count {word_count}",
                        feats.len()
                    )));
                }
                for (word, val) in sentence.real_words_mut().iter_mut().zip(feats.iter()) {
                    word.feats = normalize_conllu_tag(val);
                }
            }
        }
        if tasks.lemma
            && let Some(lemmas) = &self.lemmas
        {
            if lemmas.len() != word_count {
                return Err(UdpipeError::Model(format!(
                    "LEMMA prediction length {} does not match sentence word count {word_count}",
                    lemmas.len()
                )));
            }
            for (word, val) in sentence.real_words_mut().iter_mut().zip(lemmas.iter()) {
                word.lemma = val.clone();
            }
        }
        if tasks.parse
            && let (Some(heads), Some(deprels)) = (&self.heads, &self.deprels)
        {
            if heads.len() != word_count || deprels.len() != word_count {
                return Err(UdpipeError::Model(format!(
                    "parse prediction lengths (heads={}, deprels={}) do not match word count {word_count}",
                    heads.len(),
                    deprels.len()
                )));
            }
            sentence.unlink_all_words();
            for (idx, (&head, deprel)) in heads.iter().zip(deprels.iter()).enumerate() {
                let word_id = idx + 1;
                sentence.set_head(word_id, Some(head), normalize_conllu_tag(deprel))?;
            }
        }
        Ok(())
    }
}

/// Batch of per-sentence predictions returned by [`Udpipe2Network`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BatchPrediction {
    /// One [`SentencePrediction`] per input sentence in original order.
    pub sentences: Vec<SentencePrediction>,
}

impl BatchPrediction {
    /// Creates an empty batch prediction.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            sentences: Vec::new(),
        }
    }

    /// Returns the number of sentence predictions in this batch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sentences.len()
    }

    /// Returns `true` if this batch contains no sentence predictions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty()
    }

    /// Applies predictions for all sentences in place according to `tasks`.
    pub fn apply_to_sentences(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
    ) -> UdpipeResult<()> {
        if self.sentences.len() != sentences.len() {
            return Err(UdpipeError::Model(format!(
                "batch prediction count {} does not match sentence slice length {}",
                self.sentences.len(),
                sentences.len()
            )));
        }
        for (pred, sent) in self.sentences.iter().zip(sentences.iter_mut()) {
            pred.apply_to_sentence(sent, tasks)?;
        }
        Ok(())
    }
}

/// Validated, thread-safe (`Send + Sync`) UDPipe 2 multi-task neural `f32` inference engine.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Udpipe2Network {
    manifest: Udpipe2Manifest,
    mappings: DatasetMappings,
    weights: Udpipe2Weights,
    active_tags: Vec<FactorKind>,
}

impl Udpipe2Network {
    /// Constructs and exhaustively validates a [`Udpipe2Network`] from its manifest,
    /// vocabulary mappings, and canonical `f32` weights.
    pub fn new(
        manifest: Udpipe2Manifest,
        mappings: DatasetMappings,
        weights: Udpipe2Weights,
    ) -> UdpipeResult<Self> {
        let active_tags = validate_network_components(&manifest, &mappings, &weights)?;
        Ok(Self {
            manifest,
            mappings,
            weights,
            active_tags,
        })
    }

    /// Returns the UDPipe 2 manifest (`options.json` schema).
    #[must_use]
    pub fn manifest(&self) -> &Udpipe2Manifest {
        &self.manifest
    }

    /// Returns the dataset vocabulary and factor mappings.
    #[must_use]
    pub fn mappings(&self) -> &DatasetMappings {
        &self.mappings
    }

    /// Returns the validated canonical `f32` weight container.
    #[must_use]
    pub fn weights(&self) -> &Udpipe2Weights {
        &self.weights
    }

    /// Returns the ordered list of active tagging targets parsed from `manifest.tags`.
    #[must_use]
    pub fn active_tags(&self) -> &[FactorKind] {
        &self.active_tags
    }

    /// Consumes the network and returns its `(manifest, mappings, weights)` parts.
    #[must_use]
    pub fn into_parts(self) -> (Udpipe2Manifest, DatasetMappings, Udpipe2Weights) {
        (self.manifest, self.mappings, self.weights)
    }

    /// Returns `true` if this network has at least one POS/morphological tagging head
    /// (`UPOS`, `XPOS`, or `FEATS`).
    #[must_use]
    pub fn supports_tagging(&self) -> bool {
        self.active_tags
            .iter()
            .any(|k| matches!(k, FactorKind::Upos | FactorKind::Xpos | FactorKind::Feats))
    }

    /// Returns `true` if this network has a `LEMMAS` tagging head.
    #[must_use]
    pub fn supports_lemmatization(&self) -> bool {
        self.active_tags.contains(&FactorKind::Lemmas)
    }

    /// Returns `true` if this network has an enabled dependency parser head.
    #[must_use]
    pub fn supports_parsing(&self) -> bool {
        self.manifest.parse && self.weights.parser.is_some()
    }

    /// Returns `true` if this network supports every task flag enabled in `tasks`.
    #[must_use]
    pub fn supports_tasks(&self, tasks: AnnotationTasks) -> bool {
        (!tasks.tag || self.supports_tagging())
            && (!tasks.lemma || self.supports_lemmatization())
            && (!tasks.parse || self.supports_parsing())
    }

    /// Runs single-pass shared-encoder inference over `sentences` using default [`PredictOptions`].
    pub fn predict_sentences(
        &self,
        sentences: &[Sentence],
        tasks: AnnotationTasks,
        wembeddings: &dyn WEmbeddingProvider,
        morpho: Option<&dyn MorphoDictionary>,
    ) -> UdpipeResult<BatchPrediction> {
        self.predict_sentences_with_options(
            sentences,
            tasks,
            wembeddings,
            morpho,
            &PredictOptions::default(),
        )
    }

    /// Runs single-pass shared-encoder inference over `sentences` with explicit [`PredictOptions`].
    pub fn predict_sentences_with_options(
        &self,
        sentences: &[Sentence],
        tasks: AnnotationTasks,
        wembeddings: &dyn WEmbeddingProvider,
        morpho: Option<&dyn MorphoDictionary>,
        options: &PredictOptions,
    ) -> UdpipeResult<BatchPrediction> {
        if options.max_form_length == 0 {
            return Err(UdpipeError::InvalidOption(
                "PredictOptions::max_form_length must be greater than zero".to_string(),
            ));
        }
        if tasks.tag && !self.supports_tagging() {
            return Err(UdpipeError::Model(
                "tagging requested, but model has no UPOS/XPOS/FEATS heads".to_string(),
            ));
        }
        if tasks.lemma && !self.supports_lemmatization() {
            return Err(UdpipeError::Model(
                "lemmatization requested, but model has no LEMMAS head".to_string(),
            ));
        }
        if tasks.parse && !self.supports_parsing() {
            return Err(UdpipeError::Model(
                "dependency parsing requested, but model has parse=0".to_string(),
            ));
        }
        if morpho.is_some()
            && (!self.active_tags.contains(&FactorKind::Xpos)
                || !self.active_tags.contains(&FactorKind::Lemmas))
        {
            return Err(UdpipeError::Model(
                "MorphoDictionary requires both XPOS and LEMMAS heads in the model".to_string(),
            ));
        }

        if sentences.is_empty() {
            return Ok(BatchPrediction::empty());
        }
        if tasks.is_empty() {
            return Ok(BatchPrediction {
                sentences: vec![SentencePrediction::empty(); sentences.len()],
            });
        }

        let batch_size = sentences.len();
        let sent_lens: Vec<usize> = sentences.iter().map(|s| s.real_words().len()).collect();
        let max_word_len = sent_lens.iter().copied().max().unwrap_or(0);
        if max_word_len == 0 {
            return Ok(BatchPrediction {
                sentences: vec![SentencePrediction::empty(); batch_size],
            });
        }

        let encoded = self.encode_batch(sentences, &sent_lens, max_word_len, options)?;
        let seq_lens_plus_one: Vec<usize> = sent_lens.iter().map(|&l| l + 1).collect();

        // 1. Input embeddings (WE, CLE BiGRU, Variant, Contextual embeddings).
        let (inputs, cle_inputs) =
            self.compute_input_embeddings(sentences, &sent_lens, &encoded, wembeddings)?;

        // 2. Shared word-level BiRNN (executed once per batch).
        let mut shared_hidden = inputs.clone();
        for (layer_idx, layer) in self.weights.shared_rnn.iter().enumerate() {
            let out = layer.forward_sum(&shared_hidden, &seq_lens_plus_one)?;
            shared_hidden = if layer_idx > 0 {
                add(&out, &shared_hidden)?
            } else {
                out
            };
        }

        // 3. Determine which tag heads must be evaluated.
        let parser_needs_tags = tasks.parse && self.manifest.rnn_layers == 0;
        let morpho_active = morpho.is_some() && (tasks.tag || tasks.lemma);
        let need_upos = self.has_tag(FactorKind::Upos) && (tasks.tag || parser_needs_tags);
        let need_xpos =
            self.has_tag(FactorKind::Xpos) && (tasks.tag || parser_needs_tags || morpho_active);
        let need_feats = self.has_tag(FactorKind::Feats) && (tasks.tag || parser_needs_tags);
        let need_lemmas = self.has_tag(FactorKind::Lemmas) && (tasks.lemma || morpho_active);

        let mut tag_logits_map: BTreeMap<FactorKind, Tensor> = BTreeMap::new();
        let mut raw_tag_preds: BTreeMap<FactorKind, Vec<usize>> = BTreeMap::new();

        if need_upos || need_xpos || need_feats || need_lemmas {
            let mut tag_hidden = slice_time_from_one(&shared_hidden)?;
            for (layer_idx, layer) in self.weights.tagger_rnn.iter().enumerate() {
                let out = layer.forward_sum(&tag_hidden, &sent_lens)?;
                tag_hidden = if layer_idx > 0 {
                    add(&out, &tag_hidden)?
                } else {
                    out
                };
            }

            let cle_without_root = match &cle_inputs {
                Some(cle) => Some(slice_time_from_one(cle)?),
                None => None,
            };

            for &tag in &self.active_tags {
                let needed = match tag {
                    FactorKind::Upos => need_upos,
                    FactorKind::Xpos => need_xpos,
                    FactorKind::Feats => need_feats,
                    FactorKind::Lemmas => need_lemmas,
                    _ => false,
                };
                if !needed {
                    continue;
                }
                let head = self.weights.tag_heads.get(&tag).ok_or_else(|| {
                    UdpipeError::Internal(format!(
                        "validated network missing tag head '{}'",
                        tag.as_str()
                    ))
                })?;

                let mut layer_out = tag_hidden.clone();
                for dense in &head.dense_layers {
                    let proj = tanh(&dense.forward(&layer_out)?)?;
                    layer_out = add(&layer_out, &proj)?;
                }
                if tag == FactorKind::Lemmas
                    && let Some(cle_no_root) = &cle_without_root
                {
                    layer_out = concat_last_dim(&[&layer_out, cle_no_root])?;
                }
                let logits = head.output.forward(&layer_out)?;
                let preds = argmax_last_dim(&logits)?;
                raw_tag_preds.insert(tag, preds);
                tag_logits_map.insert(tag, logits);
            }
        }

        // Apply consistent_feats table on FEATS logits using predicted UPOS (for final FEATS output;
        // rnn_layers == 0 parser inputs keep raw pre-table FEATS argmax matching udpipe2.py).
        let final_feats_preds = if tasks.tag && need_feats {
            if let Some(table) = &self.weights.consistent_feats {
                let feats_logits = tag_logits_map.get(&FactorKind::Feats).ok_or_else(|| {
                    UdpipeError::Internal("FEATS logits missing for consistent_feats".to_string())
                })?;
                let upos_preds = raw_tag_preds.get(&FactorKind::Upos).ok_or_else(|| {
                    UdpipeError::Internal(
                        "UPOS predictions missing for consistent_feats".to_string(),
                    )
                })?;
                Some(apply_consistent_feats(feats_logits, upos_preds, table)?)
            } else {
                raw_tag_preds.get(&FactorKind::Feats).cloned()
            }
        } else {
            None
        };

        // 4. Dependency parser head (if requested).
        let mut parsed_heads: Option<Vec<Vec<usize>>> = None;
        let mut parsed_deprel_ids: Option<Vec<usize>> = None;
        let mut arc_logs_batch: Option<Tensor> = None;
        let mut deprel_logits_batch: Option<Tensor> = None;

        if tasks.parse {
            let parser = self.weights.parser.as_ref().ok_or_else(|| {
                UdpipeError::Internal("validated parser model missing ParserWeights".to_string())
            })?;

            let mut parser_hidden = if self.manifest.rnn_layers == 0 {
                let tag_embeds = parser.tag_embeddings.as_ref().ok_or_else(|| {
                    UdpipeError::Internal(
                        "rnn_layers == 0 parser missing ParserTagEmbeddings".to_string(),
                    )
                })?;
                let upos_padded = pad_left_root(
                    raw_tag_preds.get(&FactorKind::Upos).ok_or_else(|| {
                        UdpipeError::Internal("missing raw UPOS predictions for parser".to_string())
                    })?,
                    batch_size,
                    max_word_len,
                );
                let xpos_padded = pad_left_root(
                    raw_tag_preds.get(&FactorKind::Xpos).ok_or_else(|| {
                        UdpipeError::Internal("missing raw XPOS predictions for parser".to_string())
                    })?,
                    batch_size,
                    max_word_len,
                );
                let feats_padded = pad_left_root(
                    raw_tag_preds.get(&FactorKind::Feats).ok_or_else(|| {
                        UdpipeError::Internal(
                            "missing raw FEATS predictions for parser".to_string(),
                        )
                    })?,
                    batch_size,
                    max_word_len,
                );
                let seq_shape = [batch_size, max_word_len + 1];
                let u_emb = embedding_lookup_nd(&tag_embeds.upos, &seq_shape, &upos_padded)?;
                let x_emb = embedding_lookup_nd(&tag_embeds.xpos, &seq_shape, &xpos_padded)?;
                let f_emb = embedding_lookup_nd(&tag_embeds.feats, &seq_shape, &feats_padded)?;
                concat_last_dim(&[&inputs, &u_emb, &x_emb, &f_emb])?
            } else {
                shared_hidden
            };

            for (layer_idx, layer) in parser.rnn_layers.iter().enumerate() {
                let out = layer.forward_sum(&parser_hidden, &seq_lens_plus_one)?;
                parser_hidden = if layer_idx > 0 {
                    add(&out, &parser_hidden)?
                } else {
                    out
                };
            }

            // Arc scoring + log_softmax + Chu-Liu-Edmonds MST.
            let mut head_deps = slice_time_from_one(&parser_hidden)?;
            for dense in &parser.arc_dep_layers {
                let proj = tanh(&dense.forward(&head_deps)?)?;
                head_deps = add(&head_deps, &proj)?;
            }
            let mut head_roots = parser_hidden.clone();
            for dense in &parser.arc_head_layers {
                let proj = tanh(&dense.forward(&head_roots)?)?;
                head_roots = add(&head_roots, &proj)?;
            }

            let arc_scores = biaffine_arc(&head_deps, &head_roots, &parser.arc_biaffine)?;
            let arc_logs = log_softmax_last_dim(&arc_scores)?;

            let root_constraint = options.root_constraint.unwrap_or({
                if self.manifest.single_root {
                    RootConstraint::Udpipe2SingleRoot
                } else {
                    RootConstraint::MultiRoot
                }
            });
            let mst_options = MstOptions::new(root_constraint);

            let arc_stride_t = max_word_len + 1;
            let arc_logs_slice = arc_logs.as_slice();
            let mut batch_heads = Vec::with_capacity(batch_size);
            let mut flat_chosen_heads = vec![0usize; batch_size * max_word_len];

            for (b, &len) in sent_lens.iter().enumerate() {
                if len == 0 {
                    batch_heads.push(Vec::new());
                    continue;
                }
                let n = len + 1;
                let mut square = vec![0.0f32; n * n];
                for dep in 0..len {
                    let src_start = (b * max_word_len + dep) * arc_stride_t;
                    let dst_start = (dep + 1) * n;
                    square[dst_start..dst_start + n]
                        .copy_from_slice(&arc_logs_slice[src_start..src_start + n]);
                }
                let score_mat = Tensor::from_vec(vec![n, n], square)?;
                let mst = chu_liu_edmonds_with_options(&score_mat, &mst_options)?;
                let word_heads = mst.word_heads().to_vec();
                flat_chosen_heads[b * max_word_len..b * max_word_len + len]
                    .copy_from_slice(&word_heads);
                batch_heads.push(word_heads);
            }

            // Deprel scoring using chosen heads.
            let deprel_deps_in = slice_time_from_one(&parser_hidden)?;
            let mut deprel_deps = tanh(&parser.deprel_dep_layers[0].forward(&deprel_deps_in)?)?;
            for dense in &parser.deprel_dep_layers[1..] {
                let proj = tanh(&dense.forward(&deprel_deps)?)?;
                deprel_deps = add(&deprel_deps, &proj)?;
            }

            let deprel_roots_in =
                gather_chosen_heads(&parser_hidden, &flat_chosen_heads, batch_size, max_word_len)?;
            let mut deprel_roots = tanh(&parser.deprel_head_layers[0].forward(&deprel_roots_in)?)?;
            for dense in &parser.deprel_head_layers[1..] {
                let proj = tanh(&dense.forward(&deprel_roots)?)?;
                deprel_roots = add(&deprel_roots, &proj)?;
            }

            let deprel_scores =
                biaffine_label(&deprel_deps, &deprel_roots, &parser.deprel_biaffine)?;
            let deprel_preds = argmax_last_dim(&deprel_scores)?;

            parsed_heads = Some(batch_heads);
            parsed_deprel_ids = Some(deprel_preds);
            if options.include_logits {
                arc_logs_batch = Some(arc_logs);
                deprel_logits_batch = Some(deprel_scores);
            }
        }

        // 5. Assemble per-sentence predictions and optional MorphoDiTa post-processing.
        let mut out_sentences = Vec::with_capacity(batch_size);
        let xpos_vocab = self.mappings.factor_vocab(FactorKind::Xpos);
        let lemma_vocab = self.mappings.factor_vocab(FactorKind::Lemmas);

        for (b, sentence) in sentences.iter().enumerate() {
            let len = sent_lens[b];
            if len == 0 {
                out_sentences.push(SentencePrediction::empty());
                continue;
            }
            let words = sentence.real_words();
            let row_start = b * max_word_len;
            let row_end = row_start + len;

            let mut pred = SentencePrediction::empty();

            if tasks.tag {
                if let Some(ids) = raw_tag_preds.get(&FactorKind::Upos) {
                    pred.upos = Some(decode_vocab_ids(
                        &ids[row_start..row_end],
                        self.vocab_required(FactorKind::Upos)?,
                    )?);
                }
                if let Some(ids) = raw_tag_preds.get(&FactorKind::Xpos) {
                    pred.xpos = Some(decode_vocab_ids(
                        &ids[row_start..row_end],
                        self.vocab_required(FactorKind::Xpos)?,
                    )?);
                }
                if let Some(ids) = &final_feats_preds {
                    pred.feats = Some(decode_vocab_ids(
                        &ids[row_start..row_end],
                        self.vocab_required(FactorKind::Feats)?,
                    )?);
                }
            }

            if tasks.lemma
                && let Some(ids) = raw_tag_preds.get(&FactorKind::Lemmas)
            {
                let vocab = self.vocab_required(FactorKind::Lemmas)?;
                let mut lemmas = Vec::with_capacity(len);
                for (tok_idx, &rule_id) in ids[row_start..row_end].iter().enumerate() {
                    let form = &words[tok_idx].form;
                    let rule = vocab.token(rule_id).ok_or_else(|| {
                        UdpipeError::Internal(format!(
                            "predicted LEMMAS id {rule_id} out of vocabulary bounds"
                        ))
                    })?;
                    let restored = match apply_lemma_rule(form, rule) {
                        Ok(val) if !val.is_empty() => val,
                        // Fallback to surface form on special tokens (<pad>/<unk>/<root>),
                        // out-of-range edit scripts, or empty results (udpipe2_dataset.py:333-340).
                        _ => form.clone(),
                    };
                    lemmas.push(restored);
                }
                pred.lemmas = Some(lemmas);
            }

            if let Some(dict) = morpho
                && morpho_active
            {
                let x_vocab = xpos_vocab.ok_or_else(|| {
                    UdpipeError::Internal("XPOS vocabulary missing during morpho step".to_string())
                })?;
                let l_vocab = lemma_vocab.ok_or_else(|| {
                    UdpipeError::Internal(
                        "LEMMAS vocabulary missing during morpho step".to_string(),
                    )
                })?;
                let x_logits = tag_logits_map.get(&FactorKind::Xpos).ok_or_else(|| {
                    UdpipeError::Internal("XPOS logits missing during morpho step".to_string())
                })?;
                let l_logits = tag_logits_map.get(&FactorKind::Lemmas).ok_or_else(|| {
                    UdpipeError::Internal("LEMMAS logits missing during morpho step".to_string())
                })?;
                let x_dim = x_vocab.len();
                let l_dim = l_vocab.len();
                let x_slice = x_logits.as_slice();
                let l_slice = l_logits.as_slice();

                for (tok_idx, word) in words.iter().enumerate() {
                    let x_off = (row_start + tok_idx) * x_dim;
                    let l_off = (row_start + tok_idx) * l_dim;
                    if let Some(disamb) = disambiguate_token(
                        &word.form,
                        dict,
                        x_vocab,
                        l_vocab,
                        self.mappings.allow_copy_lemma_rule,
                        &x_slice[x_off..x_off + x_dim],
                        &l_slice[l_off..l_off + l_dim],
                    )? {
                        if let Some(xpos_out) = &mut pred.xpos {
                            xpos_out[tok_idx] = disamb.xpos;
                        }
                        if let Some(lemma_out) = &mut pred.lemmas {
                            lemma_out[tok_idx] = disamb.lemma;
                        }
                    }
                }
            }

            if tasks.parse
                && let (Some(heads_all), Some(deprel_ids_all)) = (&parsed_heads, &parsed_deprel_ids)
            {
                pred.heads = Some(heads_all[b].clone());
                pred.deprels = Some(decode_vocab_ids(
                    &deprel_ids_all[row_start..row_end],
                    self.vocab_required(FactorKind::Deprel)?,
                )?);
            }

            if options.include_logits {
                for (&tag, tensor) in &tag_logits_map {
                    let vocab_len = tensor.shape()[2];
                    let start = row_start * vocab_len;
                    let end = row_end * vocab_len;
                    pred.tag_logits.insert(
                        tag,
                        Tensor::from_vec(
                            vec![len, vocab_len],
                            tensor.as_slice()[start..end].to_vec(),
                        )?,
                    );
                }
                if let Some(arc_logs) = &arc_logs_batch {
                    let stride = max_word_len + 1;
                    let mut cropped = Vec::with_capacity(len * (len + 1));
                    let data = arc_logs.as_slice();
                    for t in 0..len {
                        let off = (row_start + t) * stride;
                        cropped.extend_from_slice(&data[off..off + len + 1]);
                    }
                    pred.arc_log_probs = Some(Tensor::from_vec(vec![len, len + 1], cropped)?);
                }
                if let Some(deprel_logits) = &deprel_logits_batch {
                    let num_deprels = deprel_logits.shape()[2];
                    let start = row_start * num_deprels;
                    let end = row_end * num_deprels;
                    pred.deprel_logits = Some(Tensor::from_vec(
                        vec![len, num_deprels],
                        deprel_logits.as_slice()[start..end].to_vec(),
                    )?);
                }
            }

            out_sentences.push(pred);
        }

        Ok(BatchPrediction {
            sentences: out_sentences,
        })
    }

    fn has_tag(&self, kind: FactorKind) -> bool {
        self.active_tags.contains(&kind)
    }

    fn vocab_required(&self, kind: FactorKind) -> UdpipeResult<&Vocabulary> {
        self.mappings.factor_vocab(kind).ok_or_else(|| {
            UdpipeError::Model(format!(
                "dataset mappings missing required vocabulary '{}'",
                kind.as_str()
            ))
        })
    }

    fn encode_batch(
        &self,
        sentences: &[Sentence],
        sent_lens: &[usize],
        max_word_len: usize,
        options: &PredictOptions,
    ) -> UdpipeResult<EncodedInferenceBatch> {
        let batch_size = sentences.len();
        let form_stride = max_word_len + 1;
        let forms_vocab = self.vocab_required(FactorKind::Forms)?;
        let char_vocab = &self.mappings.char_vocab;

        let mut form_ids = vec![PAD_ID; batch_size * form_stride];
        let mut charseq_ids = vec![0usize; batch_size * form_stride];
        let mut variant_ids = Vec::with_capacity(batch_size);

        let mut unique_charseq_map: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        let mut unique_charseqs: Vec<Vec<usize>> = Vec::new();
        // Always register [ROOT_ID] at index 0 so padded charseq_ids (0) remain valid.
        let root_seq = vec![ROOT_ID];
        unique_charseq_map.insert(root_seq.clone(), 0);
        unique_charseqs.push(root_seq);

        let mut current_variant = String::new();
        for (b, sentence) in sentences.iter().enumerate() {
            if let Some(found) = extract_variant_comment(sentence) {
                current_variant = found.to_string();
            }
            let effective_variant = options
                .override_variant
                .as_deref()
                .unwrap_or(current_variant.as_str());
            let variant_id = self.mappings.variants.id_of(effective_variant).unwrap_or(0);
            variant_ids.push(variant_id);

            let row_start = b * form_stride;
            form_ids[row_start] = ROOT_ID;
            charseq_ids[row_start] = 0;

            let words = sentence.real_words();
            debug_assert_eq!(words.len(), sent_lens[b]);
            for (tok_idx, word) in words.iter().enumerate() {
                let col = tok_idx + 1;
                form_ids[row_start + col] = forms_vocab.id_or_unk(&word.form);

                let mut chars = Vec::new();
                for ch in word.form.chars().take(options.max_form_length) {
                    let mut buf = [0u8; 4];
                    let ch_str = ch.encode_utf8(&mut buf);
                    chars.push(char_vocab.id_or_unk(ch_str));
                }
                let seq_id = match unique_charseq_map.get(&chars) {
                    Some(&existing) => existing,
                    None => {
                        let next_id = unique_charseqs.len();
                        unique_charseq_map.insert(chars.clone(), next_id);
                        unique_charseqs.push(chars);
                        next_id
                    }
                };
                charseq_ids[row_start + col] = seq_id;
            }
        }

        let charseq_lens: Vec<usize> = unique_charseqs.iter().map(Vec::len).collect();
        let max_char_len = charseq_lens.iter().copied().max().unwrap_or(0);
        let mut charseqs = vec![PAD_ID; unique_charseqs.len() * max_char_len];
        for (seq_idx, seq) in unique_charseqs.iter().enumerate() {
            let start = seq_idx * max_char_len;
            charseqs[start..start + seq.len()].copy_from_slice(seq);
        }

        Ok(EncodedInferenceBatch {
            batch_size,
            form_stride,
            form_ids,
            variant_ids,
            charseq_ids,
            unique_charseq_count: unique_charseqs.len(),
            max_char_len,
            charseq_lens,
            charseqs,
        })
    }

    fn compute_input_embeddings(
        &self,
        sentences: &[Sentence],
        sent_lens: &[usize],
        encoded: &EncodedInferenceBatch,
        wembeddings: &dyn WEmbeddingProvider,
    ) -> UdpipeResult<(Tensor, Option<Tensor>)> {
        let mut parts: Vec<Tensor> = Vec::new();

        // 1. Word embeddings (we_dim > 0).
        if let Some(we_table) = &self.weights.word_embeddings {
            let we = embedding_lookup_nd(
                we_table,
                &[encoded.batch_size, encoded.form_stride],
                &encoded.form_ids,
            )?;
            parts.push(we);
        }

        // 2. Character-level BiGRU embeddings (cle_dim > 0).
        let cle_inputs = if let (Some(char_table), Some((cle_fwd, cle_bwd))) =
            (&self.weights.char_embeddings, &self.weights.cle_gru)
        {
            let chars_embedded = embedding_lookup_nd(
                char_table,
                &[encoded.unique_charseq_count, encoded.max_char_len],
                &encoded.charseqs,
            )?;
            let cle_out = bi_gru(
                &chars_embedded,
                &encoded.charseq_lens,
                cle_fwd,
                cle_bwd,
                BiRnnMerge::Concat,
            )?;
            let cle_table = cle_out.final_states_concat()?;
            let cle_batch = embedding_lookup_nd(
                &cle_table,
                &[encoded.batch_size, encoded.form_stride],
                &encoded.charseq_ids,
            )?;
            if self.manifest.we_dim > 0 && 2 * self.manifest.cle_dim == self.manifest.we_dim {
                if let Some(we_part) = parts.last_mut() {
                    *we_part = add(we_part, &cle_batch)?;
                }
            } else {
                parts.push(cle_batch.clone());
            }
            Some(cle_batch)
        } else {
            None
        };

        // 3. Variant embeddings (num_variants > 1 && variant_dim > 0).
        if let Some(var_table) = &self.weights.variant_embeddings {
            let var_dim = var_table.shape()[1];
            let var_lookup =
                embedding_lookup_nd(var_table, &[encoded.batch_size], &encoded.variant_ids)?;
            let src = var_lookup.as_slice();
            let mut tiled = Vec::with_capacity(encoded.batch_size * encoded.form_stride * var_dim);
            for b in 0..encoded.batch_size {
                let row = &src[b * var_dim..(b + 1) * var_dim];
                for _ in 0..encoded.form_stride {
                    tiled.extend_from_slice(row);
                }
            }
            parts.push(Tensor::from_vec(
                vec![encoded.batch_size, encoded.form_stride, var_dim],
                tiled,
            )?);
        }

        // 4. Contextual word embeddings (embeddings_size > 0).
        let emb_size = self.mappings.embeddings_size;
        if emb_size > 0 {
            let forms_per_sent: Vec<Vec<String>> = sentences
                .iter()
                .map(|s| s.real_words().iter().map(|w| w.form.clone()).collect())
                .collect();
            let emb_batch = wembeddings.compute_embeddings(&forms_per_sent)?;
            emb_batch.validate_against(sent_lens)?;
            if emb_batch.dim != emb_size {
                return Err(UdpipeError::Model(format!(
                    "WEmbeddingProvider returned dim {}, but model expects embeddings_size {emb_size}",
                    emb_batch.dim
                )));
            }
            let mut padded = vec![0.0f32; encoded.batch_size * encoded.form_stride * emb_size];
            for (b, sent_emb) in emb_batch.sentences.iter().enumerate() {
                let len = sent_lens[b];
                if len == 0 {
                    continue;
                }
                // Position 0 is virtual <root> (zeros); words occupy 1..=len.
                let dst_start = (b * encoded.form_stride + 1) * emb_size;
                let copy_len = len * emb_size;
                padded[dst_start..dst_start + copy_len].copy_from_slice(sent_emb.as_slice());
            }
            parts.push(Tensor::from_vec(
                vec![encoded.batch_size, encoded.form_stride, emb_size],
                padded,
            )?);
        }

        let refs: Vec<&Tensor> = parts.iter().collect();
        let combined = if refs.len() == 1 {
            parts.into_iter().next().ok_or_else(|| {
                UdpipeError::Internal("expected single input embedding tensor".to_string())
            })?
        } else {
            concat_last_dim(&refs)?
        };
        Ok((combined, cle_inputs))
    }
}

struct EncodedInferenceBatch {
    batch_size: usize,
    form_stride: usize,
    form_ids: Vec<usize>,
    variant_ids: Vec<usize>,
    charseq_ids: Vec<usize>,
    unique_charseq_count: usize,
    max_char_len: usize,
    charseq_lens: Vec<usize>,
    charseqs: Vec<usize>,
}

/// Parses and validates `manifest.tags` into canonical tag [`FactorKind`] entries.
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

/// Computes the expected network structural dimensions from `manifest` and `mappings`.
pub(crate) struct NetworkDimensions {
    pub active_tags: Vec<FactorKind>,
    pub num_words: usize,
    pub num_chars: usize,
    pub num_variants: usize,
    pub num_deprels: usize,
    pub input_dim: usize,
    pub shared_out_dim: usize,
    pub tag_hidden_dim: usize,
    pub parser_in_dim: usize,
    pub parser_hidden_dim: usize,
}

pub(crate) fn compute_network_dimensions(
    manifest: &Udpipe2Manifest,
    mappings: &DatasetMappings,
) -> UdpipeResult<NetworkDimensions> {
    if manifest.rnn_cell != "LSTM" && manifest.rnn_cell != "GRU" {
        return Err(UdpipeError::Model(format!(
            "unsupported manifest.rnn_cell '{}' (expected 'LSTM' or 'GRU')",
            manifest.rnn_cell
        )));
    }
    let active_tags = parse_manifest_tags(&manifest.tags)?;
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
            "total network input dimension is zero (enable we_dim, cle_dim, variants, or embeddings_size)".to_string(),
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

    Ok(NetworkDimensions {
        active_tags,
        num_words,
        num_chars,
        num_variants,
        num_deprels,
        input_dim,
        shared_out_dim,
        tag_hidden_dim,
        parser_in_dim,
        parser_hidden_dim,
    })
}

fn validate_network_components(
    manifest: &Udpipe2Manifest,
    mappings: &DatasetMappings,
    weights: &Udpipe2Weights,
) -> UdpipeResult<Vec<FactorKind>> {
    let dims = compute_network_dimensions(manifest, mappings)?;

    // Word embeddings
    if manifest.we_dim > 0 {
        let we = weights.word_embeddings.as_ref().ok_or_else(|| {
            UdpipeError::Model("missing word_embeddings tensor for we_dim > 0".to_string())
        })?;
        we.validate_finite()?;
        if we.shape() != [dims.num_words, manifest.we_dim] {
            return Err(UdpipeError::Model(format!(
                "word_embeddings shape {:?} does not match expected [{}, {}]",
                we.shape(),
                dims.num_words,
                manifest.we_dim
            )));
        }
    } else if weights.word_embeddings.is_some() {
        return Err(UdpipeError::Model(
            "unexpected word_embeddings tensor when we_dim == 0".to_string(),
        ));
    }

    // Character embeddings and CLE BiGRU
    if manifest.cle_dim > 0 {
        let ce = weights.char_embeddings.as_ref().ok_or_else(|| {
            UdpipeError::Model("missing char_embeddings tensor for cle_dim > 0".to_string())
        })?;
        ce.validate_finite()?;
        if ce.shape() != [dims.num_chars, manifest.cle_dim] {
            return Err(UdpipeError::Model(format!(
                "char_embeddings shape {:?} does not match expected [{}, {}]",
                ce.shape(),
                dims.num_chars,
                manifest.cle_dim
            )));
        }
        let (fwd, bwd) = weights.cle_gru.as_ref().ok_or_else(|| {
            UdpipeError::Model("missing cle_gru weights for cle_dim > 0".to_string())
        })?;
        if fwd.input_dim() != manifest.cle_dim
            || fwd.hidden_dim() != manifest.cle_dim
            || bwd.input_dim() != manifest.cle_dim
            || bwd.hidden_dim() != manifest.cle_dim
        {
            return Err(UdpipeError::Model(format!(
                "cle_gru dimensions do not match cle_dim {}",
                manifest.cle_dim
            )));
        }
    } else if weights.char_embeddings.is_some() || weights.cle_gru.is_some() {
        return Err(UdpipeError::Model(
            "unexpected CLE weights when cle_dim == 0".to_string(),
        ));
    }

    // Variant embeddings
    if dims.num_variants > 1 && manifest.variant_dim > 0 {
        let ve = weights.variant_embeddings.as_ref().ok_or_else(|| {
            UdpipeError::Model(
                "missing variant_embeddings tensor for multi-variant model".to_string(),
            )
        })?;
        ve.validate_finite()?;
        if ve.shape() != [dims.num_variants, manifest.variant_dim] {
            return Err(UdpipeError::Model(format!(
                "variant_embeddings shape {:?} does not match expected [{}, {}]",
                ve.shape(),
                dims.num_variants,
                manifest.variant_dim
            )));
        }
    } else if weights.variant_embeddings.is_some() {
        return Err(UdpipeError::Model(
            "unexpected variant_embeddings tensor when num_variants <= 1 or variant_dim == 0"
                .to_string(),
        ));
    }

    // Shared BiRNN stack
    validate_rnn_stack(
        "shared_rnn",
        &weights.shared_rnn,
        manifest.rnn_layers,
        &manifest.rnn_cell,
        dims.input_dim,
        manifest.rnn_cell_dim,
    )?;

    // Tagger BiRNN stack
    validate_rnn_stack(
        "tagger_rnn",
        &weights.tagger_rnn,
        manifest.rnn_layers_tagger,
        &manifest.rnn_cell,
        dims.shared_out_dim,
        manifest.rnn_cell_dim,
    )?;

    // Tag heads
    let expected_tags: BTreeSet<FactorKind> = dims.active_tags.iter().copied().collect();
    let actual_tags: BTreeSet<FactorKind> = weights.tag_heads.keys().copied().collect();
    if expected_tags != actual_tags {
        return Err(UdpipeError::Model(format!(
            "tag_heads keys {:?} do not match manifest.tags {:?}",
            actual_tags, expected_tags
        )));
    }
    for &tag in &dims.active_tags {
        let vocab = mappings.factor_vocab(tag).ok_or_else(|| {
            UdpipeError::Model(format!("missing vocabulary for tag '{}'", tag.as_str()))
        })?;
        if vocab.is_empty() {
            return Err(UdpipeError::Model(format!(
                "vocabulary for tag '{}' cannot be empty",
                tag.as_str()
            )));
        }
        let head = weights.tag_heads.get(&tag).ok_or_else(|| {
            UdpipeError::Model(format!("missing tag head weights for '{}'", tag.as_str()))
        })?;
        if head.dense_layers.len() != manifest.tag_layers {
            return Err(UdpipeError::Model(format!(
                "tag '{}' dense_layers count {} does not match manifest.tag_layers {}",
                tag.as_str(),
                head.dense_layers.len(),
                manifest.tag_layers
            )));
        }
        if manifest.tag_layers > 0 && dims.tag_hidden_dim != manifest.rnn_cell_dim {
            return Err(UdpipeError::Model(format!(
                "tag '{}' residual dense layers require tag_hidden_dim ({}) == rnn_cell_dim ({})",
                tag.as_str(),
                dims.tag_hidden_dim,
                manifest.rnn_cell_dim
            )));
        }
        for (l, dense) in head.dense_layers.iter().enumerate() {
            if dense.in_dim() != dims.tag_hidden_dim || dense.out_dim() != manifest.rnn_cell_dim {
                return Err(UdpipeError::Model(format!(
                    "tag '{}' dense.{l} shape [{}, {}] does not match expected [{}, {}]",
                    tag.as_str(),
                    dense.in_dim(),
                    dense.out_dim(),
                    dims.tag_hidden_dim,
                    manifest.rnn_cell_dim
                )));
            }
        }
        let cle_extra = if tag == FactorKind::Lemmas && manifest.cle_dim > 0 {
            2 * manifest.cle_dim
        } else {
            0
        };
        let expected_out_in = dims.tag_hidden_dim + cle_extra;
        if head.output.in_dim() != expected_out_in || head.output.out_dim() != vocab.len() {
            return Err(UdpipeError::Model(format!(
                "tag '{}' output shape [{}, {}] does not match expected [{expected_out_in}, {}]",
                tag.as_str(),
                head.output.in_dim(),
                head.output.out_dim(),
                vocab.len()
            )));
        }
    }

    // Consistent feats table
    if let Some(cf) = &weights.consistent_feats {
        if !expected_tags.contains(&FactorKind::Upos) || !expected_tags.contains(&FactorKind::Feats)
        {
            return Err(UdpipeError::Model(
                "consistent_feats table requires both UPOS and FEATS in manifest.tags".to_string(),
            ));
        }
        let num_upos = mappings
            .factor_vocab(FactorKind::Upos)
            .map(Vocabulary::len)
            .unwrap_or(0);
        let num_feats = mappings
            .factor_vocab(FactorKind::Feats)
            .map(Vocabulary::len)
            .unwrap_or(0);
        if cf.num_upos() != num_upos || cf.num_feats() != num_feats {
            return Err(UdpipeError::Model(format!(
                "consistent_feats shape [{}, {}] does not match vocab sizes [{num_upos}, {num_feats}]",
                cf.num_upos(),
                cf.num_feats()
            )));
        }
    }

    // Parser weights
    if manifest.parse {
        let pw = weights.parser.as_ref().ok_or_else(|| {
            UdpipeError::Model("manifest.parse is enabled, but ParserWeights is None".to_string())
        })?;
        if manifest.rnn_layers == 0 {
            let te = pw.tag_embeddings.as_ref().ok_or_else(|| {
                UdpipeError::Model(
                    "rnn_layers == 0 parser requires ParserTagEmbeddings".to_string(),
                )
            })?;
            let check_te = |kind: FactorKind, tensor: &Tensor| -> UdpipeResult<()> {
                let vocab_len = mappings
                    .factor_vocab(kind)
                    .map(Vocabulary::len)
                    .unwrap_or(0);
                tensor.validate_finite()?;
                if tensor.shape() != [vocab_len, PARSER_TAG_EMBED_DIM] {
                    return Err(UdpipeError::Model(format!(
                        "parser tag embedding '{}' shape {:?} does not match expected [{vocab_len}, {PARSER_TAG_EMBED_DIM}]",
                        kind.as_str(),
                        tensor.shape()
                    )));
                }
                Ok(())
            };
            check_te(FactorKind::Upos, &te.upos)?;
            check_te(FactorKind::Xpos, &te.xpos)?;
            check_te(FactorKind::Feats, &te.feats)?;
        } else if pw.tag_embeddings.is_some() {
            return Err(UdpipeError::Model(
                "unexpected ParserTagEmbeddings when rnn_layers > 0".to_string(),
            ));
        }

        validate_rnn_stack(
            "parser_rnn",
            &pw.rnn_layers,
            manifest.rnn_layers_parser,
            &manifest.rnn_cell,
            dims.parser_in_dim,
            manifest.rnn_cell_dim,
        )?;

        if pw.arc_dep_layers.len() != manifest.parser_layers
            || pw.arc_head_layers.len() != manifest.parser_layers
        {
            return Err(UdpipeError::Model(format!(
                "parser arc dense layer counts ({}, {}) do not match manifest.parser_layers {}",
                pw.arc_dep_layers.len(),
                pw.arc_head_layers.len(),
                manifest.parser_layers
            )));
        }
        if manifest.parser_layers > 0 && dims.parser_hidden_dim != manifest.rnn_cell_dim {
            return Err(UdpipeError::Model(format!(
                "parser residual arc layers require parser_hidden_dim ({}) == rnn_cell_dim ({})",
                dims.parser_hidden_dim, manifest.rnn_cell_dim
            )));
        }
        for (l, dense) in pw.arc_dep_layers.iter().enumerate() {
            if dense.in_dim() != dims.parser_hidden_dim || dense.out_dim() != manifest.rnn_cell_dim
            {
                return Err(UdpipeError::Model(format!(
                    "parser.arc.dep_dense.{l} shape [{}, {}] does not match expected [{}, {}]",
                    dense.in_dim(),
                    dense.out_dim(),
                    dims.parser_hidden_dim,
                    manifest.rnn_cell_dim
                )));
            }
        }
        for (l, dense) in pw.arc_head_layers.iter().enumerate() {
            if dense.in_dim() != dims.parser_hidden_dim || dense.out_dim() != manifest.rnn_cell_dim
            {
                return Err(UdpipeError::Model(format!(
                    "parser.arc.head_dense.{l} shape [{}, {}] does not match expected [{}, {}]",
                    dense.in_dim(),
                    dense.out_dim(),
                    dims.parser_hidden_dim,
                    manifest.rnn_cell_dim
                )));
            }
        }
        if pw.arc_biaffine.dim() != dims.parser_hidden_dim {
            return Err(UdpipeError::Model(format!(
                "parser.arc.biaffine dim {} does not match parser_hidden_dim {}",
                pw.arc_biaffine.dim(),
                dims.parser_hidden_dim
            )));
        }

        let expected_deprel_layers = manifest.parser_layers.max(1);
        if manifest.parser_deprel_dim == 0 {
            return Err(UdpipeError::Model(
                "manifest.parser_deprel_dim must be positive when parse is enabled".to_string(),
            ));
        }
        if pw.deprel_dep_layers.len() != expected_deprel_layers
            || pw.deprel_head_layers.len() != expected_deprel_layers
        {
            return Err(UdpipeError::Model(format!(
                "parser deprel dense layer counts ({}, {}) do not match expected max(1, parser_layers) = {expected_deprel_layers}",
                pw.deprel_dep_layers.len(),
                pw.deprel_head_layers.len()
            )));
        }
        for (side, layers) in [
            ("dep_dense", &pw.deprel_dep_layers),
            ("head_dense", &pw.deprel_head_layers),
        ] {
            for (l, dense) in layers.iter().enumerate() {
                let exp_in = if l == 0 {
                    dims.parser_hidden_dim
                } else {
                    manifest.parser_deprel_dim
                };
                if dense.in_dim() != exp_in || dense.out_dim() != manifest.parser_deprel_dim {
                    return Err(UdpipeError::Model(format!(
                        "parser.deprel.{side}.{l} shape [{}, {}] does not match expected [{exp_in}, {}]",
                        dense.in_dim(),
                        dense.out_dim(),
                        manifest.parser_deprel_dim
                    )));
                }
            }
        }
        if pw.deprel_biaffine.dim() != manifest.parser_deprel_dim
            || pw.deprel_biaffine.num_labels() != dims.num_deprels
        {
            return Err(UdpipeError::Model(format!(
                "parser.deprel.biaffine (dim={}, labels={}) does not match expected ({}, {})",
                pw.deprel_biaffine.dim(),
                pw.deprel_biaffine.num_labels(),
                manifest.parser_deprel_dim,
                dims.num_deprels
            )));
        }
    } else if weights.parser.is_some() {
        return Err(UdpipeError::Model(
            "unexpected ParserWeights when manifest.parse is false".to_string(),
        ));
    }

    Ok(dims.active_tags)
}

fn validate_rnn_stack(
    label: &str,
    layers: &[RnnLayerWeights],
    expected_count: usize,
    expected_cell: &str,
    first_input_dim: usize,
    hidden_dim: usize,
) -> UdpipeResult<()> {
    if layers.len() != expected_count {
        return Err(UdpipeError::Model(format!(
            "{label} layer count {} does not match manifest ({expected_count})",
            layers.len()
        )));
    }
    for (i, layer) in layers.iter().enumerate() {
        if layer.cell_name() != expected_cell {
            return Err(UdpipeError::Model(format!(
                "{label}[{i}] cell type '{}' does not match manifest.rnn_cell '{expected_cell}'",
                layer.cell_name()
            )));
        }
        let exp_in = if i == 0 { first_input_dim } else { hidden_dim };
        if layer.input_dim() != exp_in || layer.hidden_dim() != hidden_dim {
            return Err(UdpipeError::Model(format!(
                "{label}[{i}] dimensions ({}, {}) do not match expected ({exp_in}, {hidden_dim})",
                layer.input_dim(),
                layer.hidden_dim()
            )));
        }
    }
    Ok(())
}

fn slice_time_from_one(tensor: &Tensor) -> UdpipeResult<Tensor> {
    if tensor.ndim() != 3 {
        return Err(UdpipeError::Tensor(format!(
            "expected 3D tensor [B, T+1, D], got {:?}",
            tensor.shape()
        )));
    }
    let batch = tensor.shape()[0];
    let time = tensor.shape()[1];
    let dim = tensor.shape()[2];
    if time < 1 {
        return Err(UdpipeError::Tensor(
            "cannot drop virtual root from tensor with time dimension 0".to_string(),
        ));
    }
    let new_time = time - 1;
    let mut out = Vec::with_capacity(batch * new_time * dim);
    let src = tensor.as_slice();
    for b in 0..batch {
        let start = (b * time + 1) * dim;
        let end = (b * time + time) * dim;
        out.extend_from_slice(&src[start..end]);
    }
    Tensor::from_vec(vec![batch, new_time, dim], out)
}

fn pad_left_root(preds: &[usize], batch_size: usize, max_word_len: usize) -> Vec<usize> {
    let stride = max_word_len + 1;
    let mut out = vec![ROOT_ID; batch_size * stride];
    for b in 0..batch_size {
        let src_start = b * max_word_len;
        let dst_start = b * stride + 1;
        out[dst_start..dst_start + max_word_len]
            .copy_from_slice(&preds[src_start..src_start + max_word_len]);
    }
    out
}

fn gather_chosen_heads(
    hidden: &Tensor,
    chosen_heads: &[usize],
    batch_size: usize,
    max_word_len: usize,
) -> UdpipeResult<Tensor> {
    if hidden.ndim() != 3
        || hidden.shape()[0] != batch_size
        || hidden.shape()[1] != max_word_len + 1
    {
        return Err(UdpipeError::Tensor(format!(
            "gather_chosen_heads hidden shape {:?} does not match [{batch_size}, {}, D]",
            hidden.shape(),
            max_word_len + 1
        )));
    }
    let time = max_word_len + 1;
    let dim = hidden.shape()[2];
    let src = hidden.as_slice();
    let mut out = Vec::with_capacity(batch_size * max_word_len * dim);
    for b in 0..batch_size {
        for t in 0..max_word_len {
            let head = chosen_heads[b * max_word_len + t];
            if head >= time {
                return Err(UdpipeError::Tensor(format!(
                    "chosen head index {head} out of bounds for sequence time {time}"
                )));
            }
            let off = (b * time + head) * dim;
            out.extend_from_slice(&src[off..off + dim]);
        }
    }
    Tensor::from_vec(vec![batch_size, max_word_len, dim], out)
}

fn apply_consistent_feats(
    feats_logits: &Tensor,
    upos_preds: &[usize],
    table: &ConsistentFeatsTable,
) -> UdpipeResult<Vec<usize>> {
    let probs = softmax_last_dim(feats_logits)?;
    let num_feats = table.num_feats();
    let num_tokens = upos_preds.len();
    if probs.len() != num_tokens * num_feats {
        return Err(UdpipeError::Tensor(format!(
            "consistent_feats softmax length {} does not match {} * {num_feats}",
            probs.len(),
            num_tokens
        )));
    }
    let probs_slice = probs.as_slice();
    let allowed = table.as_slice();
    let mut out = Vec::with_capacity(num_tokens);

    for (tok_idx, &upos_id) in upos_preds.iter().enumerate() {
        if upos_id >= table.num_upos() {
            return Err(UdpipeError::Tensor(format!(
                "predicted UPOS id {upos_id} out of bounds for consistent_feats ({})",
                table.num_upos()
            )));
        }
        let prob_row = &probs_slice[tok_idx * num_feats..(tok_idx + 1) * num_feats];
        let mask_row = &allowed[upos_id * num_feats..(upos_id + 1) * num_feats];
        let mut best_idx = 0usize;
        let mut best_val = if mask_row[0] { prob_row[0] } else { 0.0 };
        for feat_idx in 1..num_feats {
            let score = if mask_row[feat_idx] {
                prob_row[feat_idx]
            } else {
                0.0
            };
            if score > best_val {
                best_val = score;
                best_idx = feat_idx;
            }
        }
        out.push(best_idx);
    }
    Ok(out)
}

fn decode_vocab_ids(ids: &[usize], vocab: &Vocabulary) -> UdpipeResult<Vec<String>> {
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        let token = vocab.token(id).ok_or_else(|| {
            UdpipeError::Internal(format!("predicted vocabulary id {id} out of bounds"))
        })?;
        out.push(token.to_string());
    }
    Ok(out)
}

fn extract_variant_comment(sentence: &Sentence) -> Option<&str> {
    let mut found = None;
    for comment in &sentence.comments {
        if let Some(after_hash) = comment.strip_prefix('#') {
            let trimmed = after_hash.trim_start();
            if let Some(after_kw) = trimmed.strip_prefix("variant") {
                let after_ws = after_kw.trim_start();
                if let Some(after_eq) = after_ws.strip_prefix('=') {
                    let val = after_eq.trim_start();
                    if let Some(first_tok) = val.split_whitespace().next() {
                        found = Some(first_tok);
                    }
                }
            }
        }
    }
    found
}

fn normalize_conllu_tag(val: &str) -> String {
    if val == "_" {
        String::new()
    } else {
        val.to_string()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::morpho::{InMemoryMorphoDictionary, MorphoAnalysis};
    use crate::wembedding::{NoneProvider, PrecomputedProvider};
    use udpipe_resf_core::{FactorMapping, generate_lemma_rule};

    fn assert_send_sync<T: Send + Sync>() {}

    fn det_tensor(shape: Vec<usize>, seed: u64, scale: f32) -> Tensor {
        let len = checked_numel(&shape).unwrap();
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let unit = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            data.push(unit * scale);
        }
        Tensor::from_vec(shape, data).unwrap()
    }

    fn det_dense(in_dim: usize, out_dim: usize, seed: u64) -> DenseWeights {
        DenseWeights::new(
            det_tensor(vec![in_dim, out_dim], seed, 0.25),
            det_tensor(vec![out_dim], seed + 1, 0.1),
        )
        .unwrap()
    }

    fn det_lstm(in_dim: usize, hidden_dim: usize, seed: u64) -> LstmWeights {
        LstmWeights::with_default_forget_bias(
            in_dim,
            hidden_dim,
            det_tensor(vec![in_dim + hidden_dim, 4 * hidden_dim], seed, 0.2),
            det_tensor(vec![4 * hidden_dim], seed + 1, 0.05),
        )
        .unwrap()
    }

    fn det_gru(in_dim: usize, hidden_dim: usize, seed: u64) -> GruWeights {
        GruWeights::new(
            in_dim,
            hidden_dim,
            det_tensor(vec![in_dim + hidden_dim, 2 * hidden_dim], seed, 0.2),
            det_tensor(vec![2 * hidden_dim], seed + 1, 0.05),
            det_tensor(vec![in_dim + hidden_dim, hidden_dim], seed + 2, 0.2),
            det_tensor(vec![hidden_dim], seed + 3, 0.05),
        )
        .unwrap()
    }

    fn sample_mappings(variants: &[&str], embeddings_size: usize) -> DatasetMappings {
        let mut mappings = DatasetMappings::new(true);
        mappings.embeddings_size = embeddings_size;
        for v in variants {
            mappings.variants.get_or_insert(v);
        }
        for ch in ["p", "e", "s", "b", "ě", "ž", "í", "ž", "n", "u", "a", "t"] {
            mappings.char_vocab.get_or_insert(ch);
        }
        let forms = mappings.factors.get_mut(&FactorKind::Forms).unwrap();
        for w in ["pes", "běží", "ženu", "rychle"] {
            forms.vocab.get_or_insert(w);
        }
        let upos = mappings.factors.get_mut(&FactorKind::Upos).unwrap();
        for t in ["NOUN", "VERB", "ADV"] {
            upos.vocab.get_or_insert(t);
        }
        let xpos = mappings.factors.get_mut(&FactorKind::Xpos).unwrap();
        for t in ["NNMS1", "VB-S", "NNFS4", "Dg"] {
            xpos.vocab.get_or_insert(t);
        }
        let feats = mappings.factors.get_mut(&FactorKind::Feats).unwrap();
        for f in ["_", "Case=Nom", "Tense=Pres", "Case=Acc"] {
            feats.vocab.get_or_insert(f);
        }
        let lemmas = mappings.factors.get_mut(&FactorKind::Lemmas).unwrap();
        for (form, lem) in [
            ("pes", "pes"),
            ("běží", "běžet"),
            ("ženu", "žena"),
            ("rychle", "rychle"),
        ] {
            let rule = generate_lemma_rule(form, lem, true);
            lemmas.vocab.get_or_insert(&rule);
        }
        let deprel = mappings.factors.get_mut(&FactorKind::Deprel).unwrap();
        for d in ["root", "nsubj", "advmod", "obj"] {
            deprel.vocab.get_or_insert(d);
        }
        mappings
    }

    pub(crate) fn build_synthetic_network(
        manifest: Udpipe2Manifest,
        mappings: DatasetMappings,
        with_consistent_feats: bool,
        seed: u64,
    ) -> Udpipe2Network {
        let dims = compute_network_dimensions(&manifest, &mappings).unwrap();
        let mut s = seed;
        let mut next_seed = || {
            s += 17;
            s
        };
        let mut w = Udpipe2Weights::new();

        if manifest.we_dim > 0 {
            w = w.with_word_embeddings(det_tensor(
                vec![dims.num_words, manifest.we_dim],
                next_seed(),
                0.3,
            ));
        }
        if manifest.cle_dim > 0 {
            let char_emb = det_tensor(vec![dims.num_chars, manifest.cle_dim], next_seed(), 0.3);
            let fwd = det_gru(manifest.cle_dim, manifest.cle_dim, next_seed());
            let bwd = det_gru(manifest.cle_dim, manifest.cle_dim, next_seed());
            w = w.with_cle(char_emb, fwd, bwd);
        }
        if dims.num_variants > 1 && manifest.variant_dim > 0 {
            w = w.with_variant_embeddings(det_tensor(
                vec![dims.num_variants, manifest.variant_dim],
                next_seed(),
                0.25,
            ));
        }

        let make_rnn_stack = |count: usize,
                              first_in: usize,
                              hidden: usize,
                              cell: &str,
                              ns: &mut dyn FnMut() -> u64|
         -> Vec<RnnLayerWeights> {
            let mut stack = Vec::new();
            for i in 0..count {
                let in_d = if i == 0 { first_in } else { hidden };
                if cell == "LSTM" {
                    stack.push(
                        RnnLayerWeights::lstm(
                            det_lstm(in_d, hidden, ns()),
                            det_lstm(in_d, hidden, ns()),
                        )
                        .unwrap(),
                    );
                } else {
                    stack.push(
                        RnnLayerWeights::gru(
                            det_gru(in_d, hidden, ns()),
                            det_gru(in_d, hidden, ns()),
                        )
                        .unwrap(),
                    );
                }
            }
            stack
        };

        let shared = make_rnn_stack(
            manifest.rnn_layers,
            dims.input_dim,
            manifest.rnn_cell_dim,
            &manifest.rnn_cell,
            &mut next_seed,
        );
        w = w.with_shared_rnn(shared);

        let tagger = make_rnn_stack(
            manifest.rnn_layers_tagger,
            dims.shared_out_dim,
            manifest.rnn_cell_dim,
            &manifest.rnn_cell,
            &mut next_seed,
        );
        w = w.with_tagger_rnn(tagger);

        for &tag in &dims.active_tags {
            let vocab_len = mappings.factor_vocab(tag).unwrap().len();
            let mut dense_layers = Vec::new();
            for _ in 0..manifest.tag_layers {
                dense_layers.push(det_dense(
                    dims.tag_hidden_dim,
                    manifest.rnn_cell_dim,
                    next_seed(),
                ));
            }
            let cle_extra = if tag == FactorKind::Lemmas && manifest.cle_dim > 0 {
                2 * manifest.cle_dim
            } else {
                0
            };
            let out = det_dense(dims.tag_hidden_dim + cle_extra, vocab_len, next_seed());
            w = w.with_tag_head(tag, TagHeadWeights::new(dense_layers, out));
        }

        if with_consistent_feats {
            let num_upos = mappings.factor_vocab(FactorKind::Upos).unwrap().len();
            let num_feats = mappings.factor_vocab(FactorKind::Feats).unwrap().len();
            let mut allowed = vec![true; num_upos * num_feats];
            // Disallow Case=Acc (last feat) for VERB (index 4) to exercise masking.
            if num_upos > 4 && num_feats > 1 {
                allowed[4 * num_feats + (num_feats - 1)] = false;
            }
            w = w.with_consistent_feats(
                ConsistentFeatsTable::new(num_upos, num_feats, allowed).unwrap(),
            );
        }

        if manifest.parse {
            let tag_embeddings = if manifest.rnn_layers == 0 {
                let u = det_tensor(
                    vec![
                        mappings.factor_vocab(FactorKind::Upos).unwrap().len(),
                        PARSER_TAG_EMBED_DIM,
                    ],
                    next_seed(),
                    0.2,
                );
                let x = det_tensor(
                    vec![
                        mappings.factor_vocab(FactorKind::Xpos).unwrap().len(),
                        PARSER_TAG_EMBED_DIM,
                    ],
                    next_seed(),
                    0.2,
                );
                let f = det_tensor(
                    vec![
                        mappings.factor_vocab(FactorKind::Feats).unwrap().len(),
                        PARSER_TAG_EMBED_DIM,
                    ],
                    next_seed(),
                    0.2,
                );
                Some(ParserTagEmbeddings::new(u, x, f).unwrap())
            } else {
                None
            };

            let parser_rnn = make_rnn_stack(
                manifest.rnn_layers_parser,
                dims.parser_in_dim,
                manifest.rnn_cell_dim,
                &manifest.rnn_cell,
                &mut next_seed,
            );
            let mut arc_dep = Vec::new();
            let mut arc_head = Vec::new();
            for _ in 0..manifest.parser_layers {
                arc_dep.push(det_dense(
                    dims.parser_hidden_dim,
                    manifest.rnn_cell_dim,
                    next_seed(),
                ));
                arc_head.push(det_dense(
                    dims.parser_hidden_dim,
                    manifest.rnn_cell_dim,
                    next_seed(),
                ));
            }
            let arc_biaffine = BiaffineArcWeights::new(
                det_tensor(vec![dims.parser_hidden_dim], next_seed(), 0.1),
                det_tensor(vec![dims.parser_hidden_dim], next_seed(), 0.1),
                det_tensor(
                    vec![dims.parser_hidden_dim, dims.parser_hidden_dim],
                    next_seed(),
                    0.2,
                ),
            )
            .unwrap();

            let deprel_count = manifest.parser_layers.max(1);
            let mut dep_l = Vec::new();
            let mut head_l = Vec::new();
            for l in 0..deprel_count {
                let in_d = if l == 0 {
                    dims.parser_hidden_dim
                } else {
                    manifest.parser_deprel_dim
                };
                dep_l.push(det_dense(in_d, manifest.parser_deprel_dim, next_seed()));
                head_l.push(det_dense(in_d, manifest.parser_deprel_dim, next_seed()));
            }
            let deprel_biaffine = BiaffineLabelWeights::new(
                dims.num_deprels,
                det_tensor(vec![manifest.parser_deprel_dim], next_seed(), 0.1),
                det_tensor(vec![manifest.parser_deprel_dim], next_seed(), 0.1),
                det_tensor(
                    vec![
                        manifest.parser_deprel_dim,
                        dims.num_deprels * manifest.parser_deprel_dim,
                    ],
                    next_seed(),
                    0.2,
                ),
            )
            .unwrap();

            w = w.with_parser(ParserWeights::new(
                tag_embeddings,
                parser_rnn,
                arc_dep,
                arc_head,
                arc_biaffine,
                dep_l,
                head_l,
                deprel_biaffine,
            ));
        }

        Udpipe2Network::new(manifest, mappings, w).unwrap()
    }

    fn make_sentence(words: &[&str], variant: Option<&str>) -> Sentence {
        let mut s = Sentence::new();
        if let Some(v) = variant {
            s.comments.push(format!("# variant = {v}"));
        }
        for w in words {
            s.add_word(*w);
        }
        s
    }

    #[test]
    fn predicts_lstm_we_cle_sum_variants_wembeddings_consistent_feats_and_applies_to_sentences() {
        assert_send_sync::<Udpipe2Network>();
        assert_send_sync::<Udpipe2Weights>();
        assert_send_sync::<PredictOptions>();
        assert_send_sync::<BatchPrediction>();

        let mut manifest = Udpipe2Manifest::new("synthetic-lstm");
        manifest.we_dim = 8;
        manifest.cle_dim = 4; // 2 * 4 == 8 -> WE + CLE sum
        manifest.variant_dim = 4;
        manifest.rnn_cell = "LSTM".to_string();
        manifest.rnn_cell_dim = 8;
        manifest.rnn_layers = 2;
        manifest.rnn_layers_tagger = 0;
        manifest.rnn_layers_parser = 1;
        manifest.tag_layers = 1;
        manifest.parser_layers = 1;
        manifest.parser_deprel_dim = 6;
        manifest.single_root = true;

        let mappings = sample_mappings(&["pdt", "cac"], 4);
        let net = build_synthetic_network(manifest, mappings, true, 100);

        let mut sentences = vec![
            make_sentence(&["pes", "běží", "rychle"], Some("pdt")),
            Sentence::new(), // empty sentence in mixed batch
            make_sentence(&["ženu", "pes"], Some("cac")),
        ];
        let provider = PrecomputedProvider::from_sentences(vec![
            det_tensor(vec![3, 4], 501, 0.5),
            Tensor::zeros(vec![0, 4]).unwrap(),
            det_tensor(vec![2, 4], 502, 0.5),
        ])
        .unwrap();

        let opts = PredictOptions::new().with_include_logits(true);
        let pred = net
            .predict_sentences_with_options(
                &sentences,
                AnnotationTasks::ALL,
                &provider,
                None,
                &opts,
            )
            .unwrap();
        assert_eq!(pred.len(), 3);
        assert!(pred.sentences[1].upos.is_none());
        assert_eq!(pred.sentences[0].upos.as_ref().unwrap().len(), 3);
        assert_eq!(pred.sentences[0].heads.as_ref().unwrap().len(), 3);
        assert_eq!(
            pred.sentences[0].arc_log_probs.as_ref().unwrap().shape(),
            &[3, 4]
        );
        // Single root constraint holds for non-empty sentences.
        let root_count = pred.sentences[0]
            .heads
            .as_ref()
            .unwrap()
            .iter()
            .filter(|&&h| h == 0)
            .count();
        assert_eq!(root_count, 1);

        // Deterministic repeat check.
        let pred2 = net
            .predict_sentences_with_options(
                &sentences,
                AnnotationTasks::ALL,
                &provider,
                None,
                &opts,
            )
            .unwrap();
        assert_eq!(pred, pred2);

        pred.apply_to_sentences(&mut sentences, AnnotationTasks::ALL)
            .unwrap();
        assert!(!sentences[0].real_words()[0].lemma.is_empty());
        assert!(sentences[0].real_words()[0].head.is_some());
        assert!(sentences[1].is_empty());
    }

    #[test]
    fn predicts_gru_concat_tagger_rnn_rnn_layers_zero_parser_and_morpho() {
        // 1. GRU + WE/CLE concat + rnn_layers_tagger = 1 + morpho disambiguation
        let mut m1 = Udpipe2Manifest::new("synthetic-gru");
        m1.we_dim = 6;
        m1.cle_dim = 4; // 2 * 4 != 6 -> concat
        m1.rnn_cell = "GRU".to_string();
        m1.rnn_cell_dim = 6;
        m1.rnn_layers = 1;
        m1.rnn_layers_tagger = 1;
        m1.rnn_layers_parser = 1;
        m1.tag_layers = 1;
        m1.parser_layers = 1;
        m1.parser_deprel_dim = 5;
        m1.single_root = false;

        let mappings = sample_mappings(&[""], 0);
        let net1 = build_synthetic_network(m1, mappings, false, 200);
        let sents = vec![make_sentence(&["ženu", "pes"], None)];

        let mut dict = InMemoryMorphoDictionary::new();
        dict.insert("ženu", vec![MorphoAnalysis::new("žena-1_;S", "NNFS4")]);

        let pred_morpho = net1
            .predict_sentences(
                &sents,
                AnnotationTasks::TAG_AND_LEMMA,
                &NoneProvider::new(),
                Some(&dict),
            )
            .unwrap();
        assert_eq!(pred_morpho.sentences[0].xpos.as_ref().unwrap()[0], "NNFS4");
        assert_eq!(
            pred_morpho.sentences[0].lemmas.as_ref().unwrap()[0],
            "žena-1_;S"
        );
        assert!(pred_morpho.sentences[0].heads.is_none());

        // 2. rnn_layers == 0 special parser + parser_layers == 0 + parse-only task mask
        let mut m2 = Udpipe2Manifest::new("synthetic-rnn0");
        m2.we_dim = 4;
        m2.cle_dim = 0; // CLE disabled
        m2.rnn_cell = "LSTM".to_string();
        m2.rnn_cell_dim = 6;
        m2.rnn_layers = 0;
        m2.rnn_layers_tagger = 0;
        m2.rnn_layers_parser = 1;
        m2.tag_layers = 0;
        m2.parser_layers = 0; // Arc dense = 0, Deprel dense = 1 (non-residual)
        m2.parser_deprel_dim = 5;

        let mappings2 = sample_mappings(&[""], 0);
        let net2 = build_synthetic_network(m2, mappings2, false, 300);

        let pred_parse_only = net2
            .predict_sentences(&sents, AnnotationTasks::PARSE, &NoneProvider::new(), None)
            .unwrap();
        assert!(pred_parse_only.sentences[0].upos.is_none());
        assert!(pred_parse_only.sentences[0].lemmas.is_none());
        assert_eq!(
            pred_parse_only.sentences[0].heads.as_ref().unwrap().len(),
            2
        );
        assert_eq!(
            pred_parse_only.sentences[0].deprels.as_ref().unwrap().len(),
            2
        );
    }

    #[test]
    fn rejects_invalid_manifests_dimensions_and_unsupported_requests() {
        let mappings = sample_mappings(&[""], 0);

        // Duplicate tag
        let mut m = Udpipe2Manifest::new("bad");
        m.tags = "UPOS,UPOS".to_string();
        assert!(matches!(
            Udpipe2Network::new(m, mappings.clone(), Udpipe2Weights::new()),
            Err(UdpipeError::Model(_))
        ));

        // Unknown tag
        let mut m = Udpipe2Manifest::new("bad");
        m.tags = "UPOS,UNKNOWN".to_string();
        assert!(matches!(
            Udpipe2Network::new(m, mappings.clone(), Udpipe2Weights::new()),
            Err(UdpipeError::Model(_))
        ));

        // Empty tags with rnn_layers_tagger > 0
        let mut m = Udpipe2Manifest::new("bad");
        m.tags = String::new();
        m.rnn_layers_tagger = 1;
        assert!(matches!(
            Udpipe2Network::new(m, mappings.clone(), Udpipe2Weights::new()),
            Err(UdpipeError::Model(_))
        ));

        // Zero total input_dim
        let mut m = Udpipe2Manifest::new("bad");
        m.we_dim = 0;
        m.cle_dim = 0;
        assert!(matches!(
            Udpipe2Network::new(m, mappings.clone(), Udpipe2Weights::new()),
            Err(UdpipeError::Model(_))
        ));

        // Tag-only model rejects parse request and morpho without LEMMAS
        let mut m = Udpipe2Manifest::new("tag-only");
        m.we_dim = 4;
        m.cle_dim = 0;
        m.rnn_layers = 0;
        m.rnn_layers_tagger = 0;
        m.tag_layers = 0;
        m.parse = false;
        m.tags = "UPOS".to_string();
        let mut mappings_upos = DatasetMappings::new(true);
        mappings_upos
            .factors
            .get_mut(&FactorKind::Forms)
            .unwrap()
            .vocab
            .get_or_insert("pes");
        mappings_upos
            .factors
            .get_mut(&FactorKind::Upos)
            .unwrap()
            .vocab
            .get_or_insert("NOUN");
        let _ = FactorMapping::new(FactorKind::Upos);
        let net = build_synthetic_network(m, mappings_upos, false, 400);
        let sents = vec![make_sentence(&["pes"], None)];
        assert!(matches!(
            net.predict_sentences(&sents, AnnotationTasks::PARSE, &NoneProvider::new(), None),
            Err(UdpipeError::Model(_))
        ));
        let dict = InMemoryMorphoDictionary::new();
        assert!(matches!(
            net.predict_sentences(
                &sents,
                AnnotationTasks::TAG_AND_LEMMA,
                &NoneProvider::new(),
                Some(&dict)
            ),
            Err(UdpipeError::Model(_))
        ));
    }

    #[test]
    fn matches_golden_numpy_2_4_4_reference_logits_and_predictions() {
        // Golden values computed independently by Python 3.13.13 + numpy 2.4.4
        // matching udpipe2.py forward equations and udpipe2_dataset.py lemma rules.
        let mut manifest = Udpipe2Manifest::new("golden-tiny");
        manifest.we_dim = 4;
        manifest.cle_dim = 2; // 2 * 2 == 4 -> WE + CLE sum
        manifest.variant_dim = 0;
        manifest.rnn_cell = "LSTM".to_string();
        manifest.rnn_cell_dim = 4;
        manifest.rnn_layers = 1;
        manifest.rnn_layers_tagger = 0;
        manifest.rnn_layers_parser = 1;
        manifest.tag_layers = 1;
        manifest.parse = true;
        manifest.parser_layers = 1;
        manifest.parser_deprel_dim = 3;
        manifest.single_root = true;

        let mut mappings = DatasetMappings::new(true);
        mappings.variants.get_or_insert("");
        let words = ["pes", "běží", "ženu", "rychle", "vidí"];
        let mut chars: Vec<char> = words.iter().flat_map(|w| w.chars()).collect();
        chars.sort_unstable();
        chars.dedup();
        for ch in chars {
            mappings.char_vocab.get_or_insert(&ch.to_string());
        }
        for w in words {
            mappings
                .factors
                .get_mut(&FactorKind::Forms)
                .unwrap()
                .vocab
                .get_or_insert(w);
        }
        for t in ["NOUN", "VERB", "ADV"] {
            mappings
                .factors
                .get_mut(&FactorKind::Upos)
                .unwrap()
                .vocab
                .get_or_insert(t);
        }
        for t in ["NNMS1", "VB-S", "NNFS4", "Dg"] {
            mappings
                .factors
                .get_mut(&FactorKind::Xpos)
                .unwrap()
                .vocab
                .get_or_insert(t);
        }
        for f in ["_", "Case=Nom", "Tense=Pres", "Case=Acc"] {
            mappings
                .factors
                .get_mut(&FactorKind::Feats)
                .unwrap()
                .vocab
                .get_or_insert(f);
        }
        for (f, l) in [
            ("pes", "pes"),
            ("běží", "běžet"),
            ("ženu", "žena"),
            ("rychle", "rychle"),
            ("vidí", "vidět"),
        ] {
            let r = generate_lemma_rule(f, l, true);
            mappings
                .factors
                .get_mut(&FactorKind::Lemmas)
                .unwrap()
                .vocab
                .get_or_insert(&r);
        }
        for d in ["root", "nsubj", "obj", "advmod"] {
            mappings
                .factors
                .get_mut(&FactorKind::Deprel)
                .unwrap()
                .vocab
                .get_or_insert(d);
        }

        let fill = |shape: Vec<usize>, offset: usize| -> Tensor {
            let n = checked_numel(&shape).unwrap();
            let data: Vec<f32> = (0..n)
                .map(|i| (((offset + i) as f64 * 0.37).sin() * 0.3) as f32)
                .collect();
            Tensor::from_vec(shape, data).unwrap()
        };

        let num_words = mappings.factor_vocab(FactorKind::Forms).unwrap().len();
        let num_chars = mappings.char_vocab.len();
        let num_deprels = mappings.factor_vocab(FactorKind::Deprel).unwrap().len();

        let mut w = Udpipe2Weights::new()
            .with_word_embeddings(fill(vec![num_words, 4], 1))
            .with_cle(
                fill(vec![num_chars, 2], 50),
                GruWeights::new(
                    2,
                    2,
                    fill(vec![4, 4], 100),
                    fill(vec![4], 120),
                    fill(vec![4, 2], 130),
                    fill(vec![2], 140),
                )
                .unwrap(),
                GruWeights::new(
                    2,
                    2,
                    fill(vec![4, 4], 150),
                    fill(vec![4], 170),
                    fill(vec![4, 2], 180),
                    fill(vec![2], 190),
                )
                .unwrap(),
            )
            .with_shared_rnn(vec![
                RnnLayerWeights::lstm(
                    LstmWeights::with_default_forget_bias(
                        4,
                        4,
                        fill(vec![8, 16], 200),
                        fill(vec![16], 330),
                    )
                    .unwrap(),
                    LstmWeights::with_default_forget_bias(
                        4,
                        4,
                        fill(vec![8, 16], 350),
                        fill(vec![16], 480),
                    )
                    .unwrap(),
                )
                .unwrap(),
            ]);

        let mut off = 1100usize;
        for kind in [
            FactorKind::Upos,
            FactorKind::Xpos,
            FactorKind::Feats,
            FactorKind::Lemmas,
        ] {
            let dk = fill(vec![4, 4], off);
            off += 20;
            let db = fill(vec![4], off);
            off += 10;
            let in_d = if kind == FactorKind::Lemmas { 8 } else { 4 };
            let vlen = mappings.factor_vocab(kind).unwrap().len();
            let ok = fill(vec![in_d, vlen], off);
            off += 100;
            let ob = fill(vec![vlen], off);
            off += 20;
            w = w.with_tag_head(
                kind,
                TagHeadWeights::new(
                    vec![DenseWeights::new(dk, db).unwrap()],
                    DenseWeights::new(ok, ob).unwrap(),
                ),
            );
        }

        let parser = ParserWeights::new(
            None,
            vec![
                RnnLayerWeights::lstm(
                    LstmWeights::with_default_forget_bias(
                        4,
                        4,
                        fill(vec![8, 16], 500),
                        fill(vec![16], 630),
                    )
                    .unwrap(),
                    LstmWeights::with_default_forget_bias(
                        4,
                        4,
                        fill(vec![8, 16], 650),
                        fill(vec![16], 780),
                    )
                    .unwrap(),
                )
                .unwrap(),
            ],
            vec![DenseWeights::new(fill(vec![4, 4], 800), fill(vec![4], 820)).unwrap()],
            vec![DenseWeights::new(fill(vec![4, 4], 830), fill(vec![4], 850)).unwrap()],
            BiaffineArcWeights::new(
                fill(vec![4], 880),
                fill(vec![4], 890),
                fill(vec![4, 4], 860),
            )
            .unwrap(),
            vec![DenseWeights::new(fill(vec![4, 3], 900), fill(vec![3], 920)).unwrap()],
            vec![DenseWeights::new(fill(vec![4, 3], 930), fill(vec![3], 950)).unwrap()],
            BiaffineLabelWeights::new(
                num_deprels,
                fill(vec![3], 1050),
                fill(vec![3], 1060),
                fill(vec![3, num_deprels * 3], 960),
            )
            .unwrap(),
        );
        w = w.with_parser(parser);

        let net = Udpipe2Network::new(manifest, mappings, w).unwrap();
        let sents = vec![make_sentence(&["pes", "běží", "ženu"], None)];
        let opts = PredictOptions::new().with_include_logits(true);
        let batch = net
            .predict_sentences_with_options(
                &sents,
                AnnotationTasks::ALL,
                &NoneProvider::new(),
                None,
                &opts,
            )
            .unwrap();
        let sp = &batch.sentences[0];

        assert_eq!(
            sp.upos.as_deref(),
            Some(
                &[
                    "<pad>".to_string(),
                    "<pad>".to_string(),
                    "<pad>".to_string()
                ][..]
            )
        );
        assert_eq!(
            sp.feats.as_deref(),
            Some(
                &[
                    "Case=Nom".to_string(),
                    "Case=Nom".to_string(),
                    "Case=Nom".to_string()
                ][..]
            )
        );
        assert_eq!(
            sp.lemmas.as_deref(),
            Some(&["peět".to_string(), "běžět".to_string(), "ženět".to_string()][..])
        );
        assert_eq!(sp.heads.as_deref(), Some(&[2usize, 3, 0][..]));

        let exp_upos0 = [
            0.1569287f32,
            0.0621953,
            -0.0409559,
            -0.1385639,
            -0.217418,
            -0.2668455,
        ];
        let got_upos0 = &sp.tag_logits[&FactorKind::Upos].as_slice()[..6];
        for (a, b) in got_upos0.iter().zip(exp_upos0.iter()) {
            assert!((a - b).abs() < 1e-5, "upos logit diff: {a} vs {b}");
        }

        let exp_arc0 = [-1.3884165f32, -1.3850182, -1.3844147, -1.3873333];
        let got_arc0 = &sp.arc_log_probs.as_ref().unwrap().as_slice()[..4];
        for (a, b) in got_arc0.iter().zip(exp_arc0.iter()) {
            assert!((a - b).abs() < 1e-5, "arc log_prob diff: {a} vs {b}");
        }

        let exp_rel0 = [
            -0.010765f32,
            0.0157452,
            0.0247676,
            0.0062812,
            -0.0191816,
            -0.0233398,
            -0.001575,
        ];
        let got_rel0 = &sp.deprel_logits.as_ref().unwrap().as_slice()[..7];
        for (a, b) in got_rel0.iter().zip(exp_rel0.iter()) {
            assert!((a - b).abs() < 1e-5, "deprel logit diff: {a} vs {b}");
        }
    }
}
