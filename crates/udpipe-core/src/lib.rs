//! Core domain types, I/O formats, and unidirectional pipeline contracts for UDPipe.
//!
//! This layer depends strictly on `udpipe-resf-infra` and defines the lossless sentence
//! model, streaming input/output format traits, and batch-aligned pipeline
//! orchestration traits shared by downstream tokenizer and neural crates.

// DD:DQ-1 — Establish udpipe-core as Layer 2 crate with deny(unsafe_code).
// DD:DQ-14 — Inherit workspace time-neutral lints and #[non_exhaustive] discipline.
// DD:DQ-20 — Expose lossless sentence data model crate in unidirectional hierarchy.
// DD:DQ-23 — Keep udpipe-core free of new external crates and isolate serde internally.
// DD:DQ-28 — Register core-2 lemma, dataset, and evaluator modules without adding external crates.
#![deny(unsafe_code)]
#![warn(missing_docs)]

/// UDPipe 2 dataset encoding, vocabulary mappings, and length-bucket micro-batching.
pub mod dataset;
/// Official Universal Dependencies CoNLL-18 / UDPipe 2 evaluator and table formatter.
pub mod evaluator;
/// Streaming input formats for CoNLL-U, horizontal, and vertical text.
pub mod input_format;
/// Edit-script-based lemma rule generation and application engine.
pub mod lemma;
/// Streaming output formats for CoNLL-U, EPE, Matxin, horizontal, plaintext, and vertical text.
pub mod output_format;
/// Unidirectional batch-aligned pipeline orchestration and backend traits.
pub mod pipeline;
/// Lossless sentence, word, multiword token, empty node, and MISC representation.
pub mod sentence;

pub use dataset::{
    DATASET_MAPPINGS_FORMAT, DATASET_MAPPINGS_VERSION, DEFAULT_MAX_FORM_LENGTH,
    DEFAULT_MIN_FORM_FREQUENCY, Dataset, DatasetBatch, DatasetMappings, DatasetOptions,
    EncodedSentence, FactorKind, FactorMapping, PAD_ID, PAD_TOKEN, ROOT_ID, ROOT_TOKEN, UNK_ID,
    UNK_TOKEN, Vocabulary,
};
pub use evaluator::{EvaluationOptions, EvaluationReport, Evaluator, METRIC_NAMES, MetricScore};
pub use input_format::{
    InputFormat, new_conllu_input_format, new_horizontal_input_format, new_input_format,
    new_presegmented_tokenizer, new_vertical_input_format,
};
pub use lemma::{apply_lemma_rule, generate_lemma_rule};
pub use output_format::{
    OutputFormat, new_conllu_output_format, new_epe_output_format, new_horizontal_output_format,
    new_matxin_output_format, new_output_format, new_plaintext_output_format,
    new_vertical_output_format,
};
pub use pipeline::{
    AnnotationTasks, Annotator, AnnotatorOptions, ModelBackend, NoopModelBackend, Pipeline,
    Tokenizer,
};
pub use sentence::{EmptyNode, MultiwordToken, ROOT_FORM, Sentence, TokenMisc, Word};
