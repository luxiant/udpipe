//! Pure safe Rust Layer 4 `f32` neural inference engine for `udpipe-resf`.
//!
//! Forms Layer 4 of the unidirectional workspace hierarchy
//! (`udpipe-resf-infra -> udpipe-resf-core -> udpipe-resf-tokenizer -> udpipe-resf-neural`)
//! without external machine-learning runtimes. Most callers should use the top-level
//! `udpipe-resf` facade crate, which re-exports these modules under `udpipe_resf::neural`.
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`bundle`] | Dependency-free `UDPipe Native Bundle` v1 archive reader and writer ([`Udpipe2Bundle`]) |
//! | [`model`] | Unified [`Udpipe2Model`] backend and magic-byte auto-detecting [`Model`] |
//! | [`morpho`] | Optional Czech PDT-C MorphoDiTa post-processing disambiguation ([`MorphoDictionary`]) |
//! | [`mst`] | Chu-Liu-Edmonds maximum spanning arborescence decoder ([`chu_liu_edmonds`]) |
//! | [`network`] | UDPipe 2 multi-task `f32` inference network ([`Udpipe2Network`]) and weights |
//! | [`ops`] | Linear algebra, activation, softmax, embedding lookup, and Biaffine kernels |
//! | [`rnn`] | TensorFlow `compat.v1`-compatible `LSTM` and `GRU` kernels |
//! | [`tensor`] | Row-major `f32` [`Tensor`] container and [`TensorView`] |
//! | [`wembedding`] | Contextual word embedding [`WEmbeddingProvider`] trait and 3 built-in providers |

// DD:DQ-40 — Standardize inference core on pure safe Rust f32 without external ML frameworks.
// DD:DQ-41 — Admit crates/udpipe-neural into the unidirectional workspace with deny(unsafe_code).
// DD:DQ-42 — Expose pure safe Rust Chu-Liu-Edmonds MST decoder.
// DD:DQ-43 — Expose WEmbeddingProvider boundary and three built-in providers.
// DD:DQ-44 — Maintain zero new external dependencies while exposing layer 4 neural modules.
// DD:DQ-46 — Expose UDPipe 2 multi-task neural f32 inference network and weights.
// DD:DQ-47 — Expose optional Czech PDT-C MorphoDiTa post-processing disambiguation module.
// DD:DQ-48 — Expose dependency-free UDPipe Native Bundle v1 archive reader and writer.
// DD:DQ-49 — Re-export neural-2 public types with zero new external dependencies.
// DD:DQ-51 — Expose unified Udpipe2Model implementing Tokenizer, Annotator, and ModelBackend.
// DD:DQ-52 — Expose magic-byte auto-detecting Model entry point and ModelLimits.
// DD:DQ-54 — Re-export neural-3 public model types with zero new external dependencies.
// DD:DQ-90 — Document Layer 4 module navigation and facade relationship for docs.rs.
#![deny(unsafe_code)]
#![warn(missing_docs)]

/// Dependency-free `UDPipe Native Bundle` v1 archive reader and writer.
pub mod bundle;
/// Unified UDPipe 2 model backend ([`Udpipe2Model`]) and auto-detecting [`Model`].
pub mod model;
/// Optional Czech PDT-C MorphoDiTa post-processing disambiguation boundary.
pub mod morpho;
/// Pure safe Rust Chu-Liu-Edmonds maximum spanning arborescence (MST) decoder.
pub mod mst;
/// UDPipe 2 multi-task neural `f32` inference engine and weight containers.
pub mod network;
/// Linear algebra, activation, softmax, embedding lookup, and Biaffine kernels.
pub mod ops;
/// TensorFlow `compat.v1`-compatible `LSTM` and `GRU` cell and bidirectional kernels.
pub mod rnn;
/// Row-major `f32` tensor container and immutable view.
pub mod tensor;
/// Contextual word embedding provider boundary and built-in providers.
pub mod wembedding;

pub use bundle::{
    BUNDLE_FORMAT_VERSION, BUNDLE_HEADER_BYTES, BUNDLE_MAGIC, BundleLimits,
    DEFAULT_MAX_BUNDLE_JSON_BYTES, DEFAULT_MAX_BUNDLE_PAYLOAD_BYTES,
    DEFAULT_MAX_BUNDLE_TENSOR_ELEMENTS, DEFAULT_MAX_BUNDLE_TENSORS,
    DEFAULT_MAX_BUNDLE_TOKENIZER_BYTES, Udpipe2Bundle,
};
pub use model::{Model, ModelLimits, Udpipe2Model};
pub use morpho::{
    InMemoryMorphoDictionary, MORPHO_DICTIONARY_FORMAT, MORPHO_DICTIONARY_VERSION,
    MORPHO_UNKNOWN_LEMMA_LOGIT_MARGIN, MorphoAnalysis, MorphoDictionary, MorphoDisambiguation,
    czech_lemma_id, disambiguate_sentence, disambiguate_token,
};
pub use mst::{
    MstOptions, MstResult, RootConstraint, chu_liu_edmonds, chu_liu_edmonds_with_options,
};
pub use network::{
    BatchPrediction, ConsistentFeatsTable, DenseWeights, PARSER_TAG_EMBED_DIM, ParserTagEmbeddings,
    ParserWeights, PredictOptions, RnnLayerWeights, SentencePrediction, TagHeadWeights,
    Udpipe2Network, Udpipe2Weights,
};
pub use ops::{
    BiaffineArcWeights, BiaffineLabelWeights, add, add_bias, argmax_last_dim, biaffine_arc,
    biaffine_label, concat_last_dim, embedding_lookup, embedding_lookup_nd, leaky_relu, linear,
    log_softmax_last_dim, matmul_2d, matmul_2d_transpose_rhs, mul, relu, sigmoid, softmax_last_dim,
    tanh,
};
pub use rnn::{
    BiRnnMerge, BiRnnOutput, DEFAULT_LSTM_FORGET_BIAS, GruWeights, LstmWeights, RnnOutput, bi_gru,
    bi_lstm, gru_forward, gru_step, lstm_forward, lstm_step,
};
pub use tensor::{Tensor, TensorView};
pub use wembedding::{
    DEFAULT_HTTP_TIMEOUT_MS, DEFAULT_MAX_RESPONSE_BYTES, HttpWEmbeddingConfig,
    HttpWEmbeddingProvider, NoneProvider, PrecomputedProvider, WEmbeddingBatch, WEmbeddingProvider,
};
