//! Pure safe Rust UDPipe library facade.
//!
//! `udpipe-resf` unifies UDPipe 1 tokenization/detokenization/I/O formats and UDPipe 2
//! multi-task neural tagging, lemmatization, dependency parsing, dataset encoding,
//! and Universal Dependencies evaluation into a single thread-safe (`Send + Sync`)
//! unidirectional pipeline without C++ FFI, Python `pickle`, or heavy ML runtime
//! dependencies in the default inference profile.
//!
//! # Quick Start (Inference & Evaluation)
//!
//! ```rust
//! use udpipe_resf::{
//!     Evaluator, NoopModelBackend, Pipeline, new_input_format, new_output_format,
//! };
//!
//! // Tokenize raw text with the built-in generic rule tokenizer and serialize to CoNLL-U.
//! let mut reader = new_input_format("generic_tokenizer")?;
//! let sentences = reader.read_sentences("Hello world.")?;
//! let mut writer = new_output_format("conllu")?;
//! let mut conllu = Vec::new();
//! for sentence in &sentences {
//!     writer.write_sentence(sentence, &mut conllu)?;
//! }
//! writer.finish_document(&mut conllu)?;
//! let conllu_text = String::from_utf8(conllu)
//!     .map_err(|err| udpipe_resf::UdpipeError::Unicode(err.to_string()))?;
//!
//! // Run a Pipeline format conversion (CoNLL-U -> horizontal) and evaluate against gold.
//! let backend = NoopModelBackend;
//! let pipeline = Pipeline::new(&backend, "conllu", Pipeline::NONE, Pipeline::NONE, "horizontal")?;
//! let horizontal = pipeline.process(&conllu_text)?;
//! assert_eq!(horizontal.trim(), "Hello world .");
//!
//! let report = Evaluator::evaluate_conllu(&conllu_text, &conllu_text)?;
//! assert!((report.tokens.f1 - 1.0).abs() < 1e-12);
//! # Ok::<(), udpipe_resf::UdpipeError>(())
//! ```
//!
//! # Optional Training & Offline Conversion (`feature = "train"`)
//!
//! Enable `features = ["train"]` (or `"train-cuda"` / `"train-metal"`) to access
//! `udpipe_resf::train` for GRU tokenizer training, multiword splitter training,
//! UDPipe 2 multi-task neural training, native bundle packaging, and offline
//! TensorFlow v2 / `.npz` conversion.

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
// DD:DQ-82 — Finalize top-level facade re-exports (Udpipe2Manifest, JsonValue, METRIC_NAMES) and runnable doctests.
// DD:DQ-84 — Promote Udpipe2Manifest, JsonValue, and METRIC_NAMES to crate root while keeping lower-level factories in submodules.
// DD:DQ-85 — Rename top-level public facade crate and workspace dependencies to the udpipe-resf namespace.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub use udpipe_resf_core::{
    AnnotationTasks, Annotator, AnnotatorOptions, Dataset, DatasetBatch, DatasetMappings,
    DatasetOptions, EmptyNode, EncodedSentence, EvaluationOptions, EvaluationReport, Evaluator,
    FactorKind, FactorMapping, InputFormat, METRIC_NAMES, MetricScore, ModelBackend,
    MultiwordToken, NoopModelBackend, OutputFormat, PAD_ID, Pipeline, ROOT_ID, Sentence, TokenMisc,
    Tokenizer, UNK_ID, Vocabulary, Word, apply_lemma_rule, generate_lemma_rule, new_output_format,
};
pub use udpipe_resf_infra::json::{JsonValue, Udpipe2Manifest};
pub use udpipe_resf_infra::{
    BinaryDecoder, BinaryEncoder, BinaryLimits, LzmaLimits, NamedValues, UdpipeContainer,
    UdpipeError, UdpipeResult,
};
pub use udpipe_resf_neural::{
    BUNDLE_FORMAT_VERSION, BUNDLE_MAGIC, BatchPrediction, BundleLimits, ConsistentFeatsTable,
    DenseWeights, HttpWEmbeddingConfig, HttpWEmbeddingProvider, InMemoryMorphoDictionary, Model,
    ModelLimits, MorphoAnalysis, MorphoDictionary, MorphoDisambiguation, MstOptions, MstResult,
    NoneProvider, ParserTagEmbeddings, ParserWeights, PrecomputedProvider, PredictOptions,
    RnnLayerWeights, RootConstraint, SentencePrediction, TagHeadWeights, Tensor, TensorView,
    Udpipe2Bundle, Udpipe2Model, Udpipe2Network, Udpipe2Weights, WEmbeddingBatch,
    WEmbeddingProvider, chu_liu_edmonds, chu_liu_edmonds_with_options,
};
pub use udpipe_resf_tokenizer::{
    CzechTokenizer, Detokenizer, GenericTokenizer, GruCellWeights, GruMatrix, GruTokenizer,
    GruTokenizerParams, MultiwordExpander, MultiwordSplitter, TokenizerModel, TokenizerOptions,
    new_generic_tokenizer, new_input_format,
};

/// Foundational infrastructure utilities re-exported from `udpipe-resf-infra`.
pub mod infra {
    pub use udpipe_resf_infra::*;
}

/// Core sentence model, I/O formats, and pipeline contracts re-exported from `udpipe-resf-core`.
pub mod core {
    pub use udpipe_resf_core::*;
}

/// Rule/GRU tokenizers, multiword splitter, `.udpipe` tokenizer model, and detokenizer re-exported from `udpipe-resf-tokenizer`.
pub mod tokenizer {
    pub use udpipe_resf_tokenizer::*;
}

/// Pure safe Rust `f32` tensor kernels, RNN cells, MST decoder, and contextual embedding providers re-exported from `udpipe-resf-neural`.
pub mod neural {
    pub use udpipe_resf_neural::*;
}

/// Pure safe Rust training infrastructure and model trainers re-exported from `udpipe-resf-train`.
///
/// # Example
///
/// ```rust
/// use udpipe_resf::train::{MultiwordSplitterTrainer, MultiwordSplitterTrainerConfig, TrainDevice};
/// use udpipe_resf::{MultiwordToken, Sentence};
///
/// let mut sent = Sentence::new();
/// sent.add_word("de");
/// sent.add_word("el");
/// sent.multiword_tokens.push(MultiwordToken::new(1, 2, "del", ""));
///
/// let splitter = MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::new())?
///     .train(&[sent])?;
/// assert_eq!(TrainDevice::Cpu.resolved_description()?, "cpu");
/// assert!(!splitter.to_payload_bytes()?.is_empty());
/// # Ok::<(), udpipe_resf::UdpipeError>(())
/// ```
#[cfg(feature = "train")]
pub mod train {
    pub use udpipe_resf_train::*;
}
