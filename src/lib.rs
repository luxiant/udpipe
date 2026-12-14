//! Pure safe Rust implementation of UDPipe 1 and UDPipe 2 for tokenization,
//! tagging, lemmatization, dependency parsing, evaluation, and optional neural training.
//!
//! `udpipe-resf` is the top-level library facade combining six unidirectional workspace
//! layers into a single public API. Default builds contain pure-Rust inference only and
//! exclude all training and neural-framework dependencies.
//!
//! # Design Guarantees
//!
//! - **Safe Rust only:** All production crates enforce `#![deny(unsafe_code)]` with no
//!   C++ FFI and no runtime Python `pickle` execution.
//! - **Deterministic execution:** Ordered collections, deterministic FNV-1a hashing, and
//!   explicit PRNG seeds produce reproducible outputs across runs and threads.
//! - **Thread-safe inference:** Loaded models ([`Model`], [`Udpipe2Model`],
//!   [`TokenizerModel`]) and [`Pipeline`] are `Send + Sync` for lock-free concurrent use.
//! - **Bounded untrusted inputs:** Binary `.udpipe` archives, `UDPipe Native Bundle` v1
//!   files, raw LZMA1 streams, and external embedding responses are validated against
//!   explicit size and count limits ([`ModelLimits`], [`BundleLimits`], [`LzmaLimits`]).
//!
//! # Feature Flags & Dependency Impact
//!
//! | Feature | Default | Enabled Capabilities | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | Inference, tokenization, I/O formats, detokenization, dataset encoding, 13-metric evaluation | Pure-Rust core crates only (`udpipe-resf-train` and `candle-core` excluded) |
//! | `train` | No | Exposes `udpipe_resf::train` for GRU tokenizer training, multiword splitter training, UDPipe 2 training, native bundle packaging, and offline TF v2 / `.npz` conversion | Adds `udpipe-resf-train` and `candle-core` (CPU) |
//! | `train-cuda` | No | Enables CUDA GPU acceleration in `udpipe_resf::train` | Enables `train` and `udpipe-resf-train/cuda` |
//! | `train-metal` | No | Enables Apple Metal acceleration in `udpipe_resf::train` | Enables `train` and `udpipe-resf-train/metal` |
//!
//! # Quick Start
//!
//! ## Offline Tokenization, Pipeline Formatting, and Evaluation
//!
//! ```rust
//! use udpipe_resf::{
//!     Evaluator, NoopModelBackend, Pipeline, UdpipeError, new_input_format, new_output_format,
//! };
//!
//! # fn main() -> udpipe_resf::UdpipeResult<()> {
//! let mut reader = new_input_format("generic_tokenizer")?;
//! let sentences = reader.read_sentences("Hello world.")?;
//! let mut writer = new_output_format("conllu")?;
//! let mut conllu = Vec::new();
//! for sentence in &sentences {
//!     writer.write_sentence(sentence, &mut conllu)?;
//! }
//! writer.finish_document(&mut conllu)?;
//! let conllu_text = String::from_utf8(conllu)
//!     .map_err(|err| UdpipeError::Unicode(err.to_string()))?;
//!
//! let backend = NoopModelBackend;
//! let pipeline = Pipeline::new(&backend, "conllu", Pipeline::NONE, Pipeline::NONE, "horizontal")?;
//! let horizontal = pipeline.process(&conllu_text)?;
//! assert_eq!(horizontal.trim(), "Hello world .");
//!
//! let report = Evaluator::evaluate_conllu(&conllu_text, &conllu_text)?;
//! assert!((report.tokens.f1 - 1.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! ## Loading a Model File and Running a Full Pipeline
//!
//! ```rust,no_run
//! use udpipe_resf::{Model, Pipeline};
//!
//! # fn main() -> udpipe_resf::UdpipeResult<()> {
//! // Auto-detects UDPipe Native Bundle v1 (.udpipe2) or legacy .udpipe tokenizer files.
//! let model = Model::load("model.udpipe2")?;
//! let pipeline = Pipeline::new(
//!     &model,
//!     "tokenizer",
//!     Pipeline::DEFAULT,
//!     Pipeline::DEFAULT,
//!     "conllu",
//! )?;
//! let conllu = pipeline.process("Karel Čapek lived in Prague.")?;
//! assert!(!conllu.is_empty());
//! # Ok(())
//! # }
//! ```
//!
//! When built with `--features train`, see the `train` module for runnable training and
//! offline conversion examples.
//!
//! # Module & Re-export Navigation
//!
//! Common entry points are re-exported at the crate root: [`Model`], [`Udpipe2Model`],
//! [`ModelLimits`], [`Pipeline`], [`Sentence`], [`Word`], [`MultiwordToken`],
//! [`EmptyNode`], [`InputFormat`], [`OutputFormat`], [`new_input_format`],
//! [`new_output_format`], [`Evaluator`], [`EvaluationReport`], [`METRIC_NAMES`],
//! [`UdpipeError`], [`UdpipeResult`], [`WEmbeddingProvider`], [`Udpipe2Manifest`], and
//! [`JsonValue`].
//!
//! | Module | Layer / Responsibility |
//! | --- | --- |
//! | [`infra`] | Layer 1: unified errors, Unicode utilities, option parsing, FNV-1a hashing, JSON manifests, binary codec, raw LZMA1, `.udpipe` container reader |
//! | [`core`] | Layer 2: lossless CoNLL-U sentence types, streaming I/O formats, pipeline contracts, lemma rules, dataset encoding, 13-metric UD evaluator |
//! | [`tokenizer`] | Layer 3: rule and GRU neural tokenizers, multiword splitter, `.udpipe` Section 1 [`TokenizerModel`], suffix-array [`Detokenizer`] |
//! | [`neural`] | Layer 4: pure-Rust `f32` tensor/RNN/Biaffine kernels, Chu-Liu-Edmonds MST decoder, contextual embedding providers, optional Czech PDT-C morpho disambiguation, `UDPipe Native Bundle` v1, [`Model`] |
//! | `train` *(feature `train`)* | Layer 5: `candle-core`-isolated tokenizer and UDPipe 2 trainers, bundle packaging, and offline TensorFlow v2 / `.npz` conversion |
//!
//! Individual streaming format factories (`new_conllu_input_format`,
//! `new_horizontal_input_format`, `new_vertical_input_format`,
//! `new_presegmented_tokenizer`, `new_conllu_output_format`, `new_epe_output_format`,
//! `new_matxin_output_format`, `new_horizontal_output_format`,
//! `new_plaintext_output_format`, `new_vertical_output_format`) live under [`core`].
//! Low-level tokenizer traits and wrappers (`RawTokenizer`, `TokenSpan`,
//! `TokenizerInputFormat`) live under [`tokenizer`].
//!
//! # Migration from Python UDPipe (`ufal.udpipe` / `udpipe2`) & Context Embeddings Scope
//!
//! - **Error propagation:** Out-parameter `ProcessingError` objects become typed
//!   [`UdpipeResult<T>`] values propagated with `?`.
//! - **Naming and thread safety:** Methods follow Rust `snake_case` conventions. Loaded
//!   [`Model`] handles are immutable and `Send + Sync`, allowing `Arc<Model>` sharing
//!   across worker threads without a GIL.
//! - **Unified model loading:** [`Model::load`] inspects magic bytes to distinguish
//!   `UDPipe Native Bundle` v1 (`b"UDPIPE2\0"`) from legacy `.udpipe` tokenizer archives
//!   (`b"\x12morphodita_parsito"`).
//! - **Single-batch annotation:** [`Pipeline::new`] runs requested tagging and parsing
//!   in one shared neural encoder pass per batch through [`AnnotationTasks`].
//! - **Input format boundary:** Top-level [`new_input_format`] supports
//!   `"generic_tokenizer"` in addition to `"conllu"`, `"horizontal"`, and `"vertical"`,
//!   whereas [`core::new_input_format`] covers only Layer 2 text formats.
//!
//! Python (`ufal.udpipe`):
//!
//! ```python
//! from ufal.udpipe import Model, Pipeline, ProcessingError
//! model = Model.load("model.udpipe")
//! pipeline = Pipeline(model, "tokenize", Pipeline.DEFAULT, Pipeline.DEFAULT, "conllu")
//! error = ProcessingError()
//! conllu = pipeline.process("Hello world.", error)
//! ```
//!
//! Rust (`udpipe-resf`):
//!
//! ```rust,no_run
//! use udpipe_resf::{Model, Pipeline};
//!
//! # fn main() -> udpipe_resf::UdpipeResult<()> {
//! let model = Model::load("model.udpipe2")?;
//! let pipeline = Pipeline::new(&model, "tokenizer", Pipeline::DEFAULT, Pipeline::DEFAULT, "conllu")?;
//! let conllu = pipeline.process("Hello world.")?;
//! # let _ = conllu;
//! # Ok(())
//! # }
//! ```
//!
//! ## Contextual Word Embeddings Scope (`1.0.0`)
//!
//! `1.0.0` provides three [`WEmbeddingProvider`] implementations: [`NoneProvider`] for
//! models without contextual embeddings, [`HttpWEmbeddingProvider`] for querying an
//! external `wembedding_service`, and [`PrecomputedProvider`] for offline `.npz`
//! embeddings. An in-process local Transformer provider is deferred to a subsequent
//! `1.x` release.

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
// DD:DQ-90 — Organize crate root into five docs.rs sections with runnable/no_run doctests and migration guidance.
// DD:DQ-94 — Finalize release-2 v1.0.0 packaging exclude, single LICENSE, metadata, and public doc audit contracts.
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
