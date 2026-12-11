//! Pure safe Rust `f32` neural inference primitives for UDPipe 2.
//!
//! This crate forms layer 4 of the unidirectional workspace hierarchy
//! (`udpipe-infra -> udpipe-core -> udpipe-tokenizer -> udpipe-neural`) and
//! provides tensor operations, TensorFlow `compat.v1`-compatible RNN kernels,
//! Chu-Liu-Edmonds MST decoding, and contextual word embedding provider
//! boundaries without external ML frameworks.

// DD:DQ-40 — Standardize inference core on pure safe Rust f32 without external ML frameworks.
// DD:DQ-41 — Admit crates/udpipe-neural into the unidirectional workspace with deny(unsafe_code).
// DD:DQ-42 — Expose pure safe Rust Chu-Liu-Edmonds MST decoder.
// DD:DQ-43 — Expose WEmbeddingProvider boundary and three built-in providers.
// DD:DQ-44 — Maintain zero new external dependencies while exposing layer 4 neural modules.
#![deny(unsafe_code)]
#![warn(missing_docs)]

/// Pure safe Rust Chu-Liu-Edmonds maximum spanning arborescence (MST) decoder.
pub mod mst;
/// Linear algebra, activation, softmax, embedding lookup, and Biaffine kernels.
pub mod ops;
/// TensorFlow `compat.v1`-compatible `LSTM` and `GRU` cell and bidirectional kernels.
pub mod rnn;
/// Row-major `f32` tensor container and immutable view.
pub mod tensor;
/// Contextual word embedding provider boundary and built-in providers.
pub mod wembedding;

pub use mst::{
    MstOptions, MstResult, RootConstraint, chu_liu_edmonds, chu_liu_edmonds_with_options,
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
