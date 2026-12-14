//! Pure-Rust tokenization, sentence segmentation, multiword splitting, and detokenization.
//!
//! This Layer 3 crate depends strictly on `udpipe-resf-core` and `udpipe-resf-infra` with zero
//! new external dependencies. It provides the two-layer tokenizer wrapper
//! (`RawTokenizer` + `TokenizerInputFormat`), pure-Rust rule tokenizers
//! (`GenericTokenizer`, `CzechTokenizer`), a pure-Rust `f32` bidirectional GRU neural
//! tokenizer (`GruTokenizer`), a deterministic multiword splitter (`MultiwordSplitter`),
//! a direct `.udpipe` Section 1 model backend (`TokenizerModel`), a shared internal
//! URL/email detector, a unified `InputFormat` factory supporting `generic_tokenizer`,
//! and a suffix-array statistical `Detokenizer`.

// DD:DQ-1 — Establish udpipe-tokenizer as Layer 3 crate with deny(unsafe_code).
// DD:DQ-14 — Inherit workspace time-neutral lints and #[non_exhaustive] discipline.
// DD:DQ-30 — Incorporate crates/udpipe-tokenizer in unidirectional hierarchy with two-layer tokenizer contract.
// DD:DQ-31 — Expose GenericTokenizer, CzechTokenizer, and unified InputFormat factories.
// DD:DQ-32 — Expose pure-Rust suffix-array statistical Detokenizer.
// DD:DQ-33 — Keep udpipe-tokenizer free of new external crates.
// DD:DQ-35 — Expose pure-Rust f32 GruTokenizer and structured parameter types.
// DD:DQ-36 — Expose pure-Rust MultiwordSplitter implementing MultiwordExpander.
// DD:DQ-37 — Expose direct .udpipe TokenizerModel implementing Tokenizer and ModelBackend.
// DD:DQ-38 — Complete udpipe-tokenizer public surface with zero new external crates.
#![deny(unsafe_code)]
#![warn(missing_docs)]

/// Pure-Rust rule-based Czech and Slovak tokenizer (`CzechTokenizer`).
pub mod czech;
/// Pure-Rust suffix-array statistical detokenizer (`Detokenizer`).
pub mod detokenizer;
/// Unified `InputFormat` factories supporting `generic_tokenizer` alongside Layer 2 formats.
pub mod factory;
/// Pure-Rust rule-based generic tokenizer (`GenericTokenizer`).
pub mod generic;
/// Pure-Rust bidirectional GRU neural tokenizer (`GruTokenizer`) and parameter codecs.
pub mod gru;
/// Direct `.udpipe` Section 1 tokenizer model loader and `ModelBackend` (`TokenizerModel`).
pub mod model;
/// Pure-Rust deterministic multiword token splitter (`MultiwordSplitter`).
pub mod multiword;
/// Low-level `RawTokenizer`, `TokenSpan`, and `MultiwordExpander` contracts.
pub mod raw;
/// Shared pure-Rust URL and email detector (`ragel_url_email`).
pub(crate) mod url_detector;
/// High-level `TokenizerOptions` and `TokenizerInputFormat` streaming wrapper.
pub mod wrapper;

pub use czech::CzechTokenizer;
pub use detokenizer::Detokenizer;
pub use factory::{new_generic_tokenizer, new_input_format};
pub use generic::GenericTokenizer;
pub use gru::{GruCellWeights, GruMatrix, GruTokenizer, GruTokenizerParams};
pub use model::TokenizerModel;
pub use multiword::MultiwordSplitter;
pub use raw::{MultiwordExpander, RawTokenizer, TokenSpan};
pub use wrapper::{TokenizerInputFormat, TokenizerOptions};
