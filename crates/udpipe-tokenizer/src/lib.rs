//! Pure-Rust tokenization, sentence segmentation, and detokenization for UDPipe.
//!
//! This Layer 3 crate depends strictly on `udpipe-core` and `udpipe-infra` with zero
//! new external dependencies. It provides the two-layer tokenizer wrapper
//! (`RawTokenizer` + `TokenizerInputFormat`), pure-Rust rule tokenizers
//! (`GenericTokenizer`, `CzechTokenizer`), a shared internal URL/email detector,
//! a unified `InputFormat` factory supporting `generic_tokenizer`, and a suffix-array
//! statistical `Detokenizer`.

// DD:DQ-1 — Establish udpipe-tokenizer as Layer 3 crate with deny(unsafe_code).
// DD:DQ-14 — Inherit workspace time-neutral lints and #[non_exhaustive] discipline.
// DD:DQ-30 — Incorporate crates/udpipe-tokenizer in unidirectional hierarchy with two-layer tokenizer contract.
// DD:DQ-31 — Expose GenericTokenizer, CzechTokenizer, and unified InputFormat factories.
// DD:DQ-32 — Expose pure-Rust suffix-array statistical Detokenizer.
// DD:DQ-33 — Keep udpipe-tokenizer free of new external crates.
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
pub use raw::{MultiwordExpander, RawTokenizer, TokenSpan};
pub use wrapper::{TokenizerInputFormat, TokenizerOptions};
