//! Pure Rust UDPipe library facade.
//!
//! This crate provides the public entry point aligned with the UDPipe pipeline
//! architecture and re-exports foundational infrastructure and core domain types.

// DD:DQ-1 — Expose root udpipe facade crate with deny(unsafe_code).
// DD:DQ-3 — Enforce edition 2024 and time-neutral workspace conventions.
// DD:DQ-6 — Re-export stable top-level facade types for ergonomic Rust usage.
// DD:DQ-9 — Re-export unified UdpipeError and UdpipeResult<T> at crate root.
// DD:DQ-18 — Re-export binary, lzma, and container infrastructure at top-level facade.
// DD:DQ-23 — Re-export udpipe-core sentence, format, and pipeline types at top-level facade.
// DD:DQ-28 — Re-export core-2 lemma, dataset, and evaluator APIs at top-level facade.
// DD:DQ-33 — Re-export udpipe-tokenizer facade and promote top-level new_input_format.
// DD:DQ-38 — Re-export GruTokenizer, MultiwordSplitter, TokenizerModel, and MultiwordExpander at top-level facade.
// DD:DQ-44 — Re-export udpipe-neural tensor, MST decoder, and WEmbeddingProvider APIs at top-level facade.
// DD:DQ-49 — Re-export neural-2 network, morpho disambiguation, and native bundle v1 APIs at top-level facade.
// DD:DQ-52 — Re-export auto-detecting top-level Model and ModelLimits entry points.
// DD:DQ-54 — Complete top-level udpipe facade with Model, ModelLimits, and Udpipe2Model.
// DD:DQ-60 — Expose optional udpipe::train module gated behind the train feature.
// DD:DQ-71 — Complete udpipe::train facade with bundle_pack and convert offline conversion APIs.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub use udpipe_core::{
    AnnotationTasks, Annotator, AnnotatorOptions, Dataset, DatasetBatch, DatasetMappings,
    DatasetOptions, EmptyNode, EncodedSentence, EvaluationOptions, EvaluationReport, Evaluator,
    FactorKind, FactorMapping, InputFormat, MetricScore, ModelBackend, MultiwordToken,
    NoopModelBackend, OutputFormat, PAD_ID, Pipeline, ROOT_ID, Sentence, TokenMisc, Tokenizer,
    UNK_ID, Vocabulary, Word, apply_lemma_rule, generate_lemma_rule, new_output_format,
};
pub use udpipe_infra::{
    BinaryDecoder, BinaryEncoder, BinaryLimits, LzmaLimits, NamedValues, UdpipeContainer,
    UdpipeError, UdpipeResult,
};
pub use udpipe_neural::{
    BUNDLE_FORMAT_VERSION, BUNDLE_MAGIC, BatchPrediction, BundleLimits, ConsistentFeatsTable,
    DenseWeights, HttpWEmbeddingConfig, HttpWEmbeddingProvider, InMemoryMorphoDictionary, Model,
    ModelLimits, MorphoAnalysis, MorphoDictionary, MorphoDisambiguation, MstOptions, MstResult,
    NoneProvider, ParserTagEmbeddings, ParserWeights, PrecomputedProvider, PredictOptions,
    RnnLayerWeights, RootConstraint, SentencePrediction, TagHeadWeights, Tensor, TensorView,
    Udpipe2Bundle, Udpipe2Model, Udpipe2Network, Udpipe2Weights, WEmbeddingBatch,
    WEmbeddingProvider, chu_liu_edmonds, chu_liu_edmonds_with_options,
};
pub use udpipe_tokenizer::{
    CzechTokenizer, Detokenizer, GenericTokenizer, GruCellWeights, GruMatrix, GruTokenizer,
    GruTokenizerParams, MultiwordExpander, MultiwordSplitter, TokenizerModel, TokenizerOptions,
    new_generic_tokenizer, new_input_format,
};

/// Foundational infrastructure utilities re-exported from `udpipe-infra`.
pub mod infra {
    pub use udpipe_infra::*;
}

/// Core sentence model, I/O formats, and pipeline contracts re-exported from `udpipe-core`.
pub mod core {
    pub use udpipe_core::*;
}

/// Rule/GRU tokenizers, multiword splitter, `.udpipe` tokenizer model, and detokenizer re-exported from `udpipe-tokenizer`.
pub mod tokenizer {
    pub use udpipe_tokenizer::*;
}

/// Pure safe Rust `f32` tensor kernels, RNN cells, MST decoder, and contextual embedding providers re-exported from `udpipe-neural`.
pub mod neural {
    pub use udpipe_neural::*;
}

/// Pure safe Rust training infrastructure and model trainers re-exported from `udpipe-train`.
#[cfg(feature = "train")]
pub mod train {
    pub use udpipe_train::*;
}
