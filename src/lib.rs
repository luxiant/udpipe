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
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub use udpipe_core::{
    AnnotationTasks, Annotator, AnnotatorOptions, Dataset, DatasetBatch, DatasetMappings,
    DatasetOptions, EmptyNode, EncodedSentence, EvaluationOptions, EvaluationReport, Evaluator,
    FactorKind, FactorMapping, InputFormat, MetricScore, ModelBackend, MultiwordToken,
    NoopModelBackend, OutputFormat, PAD_ID, Pipeline, ROOT_ID, Sentence, TokenMisc, Tokenizer,
    UNK_ID, Vocabulary, Word, apply_lemma_rule, generate_lemma_rule, new_input_format,
    new_output_format,
};
pub use udpipe_infra::{
    BinaryDecoder, BinaryEncoder, BinaryLimits, LzmaLimits, NamedValues, UdpipeContainer,
    UdpipeError, UdpipeResult,
};

/// Foundational infrastructure utilities re-exported from `udpipe-infra`.
pub mod infra {
    pub use udpipe_infra::*;
}

/// Core sentence model, I/O formats, and pipeline contracts re-exported from `udpipe-core`.
pub mod core {
    pub use udpipe_core::*;
}
