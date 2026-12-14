//! Unified `InputFormat` factories supporting `generic_tokenizer` alongside Layer 2 formats.
//!
//! Resolves `generic_tokenizer` and `generic_tokenizer=<opts>` via [`crate::GenericTokenizer`]
//! and delegates `conllu`, `horizontal`, and `vertical` to [`udpipe_resf_core::new_input_format`].

// DD:DQ-31 — Provide unified new_input_format and new_generic_tokenizer factories in udpipe-tokenizer.
// DD:F-1 — Reject unknown format names and unknown options explicitly via UdpipeError::InvalidOption.

use udpipe_resf_core::{InputFormat, Tokenizer};
use udpipe_resf_infra::UdpipeResult;

use crate::generic::GenericTokenizer;

/// Creates a streaming [`InputFormat`] backed by [`GenericTokenizer`] with `options`.
///
/// Accepts `normalized_spaces`, `presegmented`, and `ranges`; unknown options return
/// [`udpipe_resf_infra::UdpipeError::InvalidOption`].
pub fn new_generic_tokenizer(options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
    GenericTokenizer::new().new_tokenizer(options)
}

// DD:DQ-90 — Document unified new_input_format contract, options, errors, and runnable example.
/// Creates a streaming [`InputFormat`] from a UDPipe format specification string.
///
/// Supports `"generic_tokenizer"` and `"generic_tokenizer=<opts>"` in addition to
/// Layer 2 formats (`"conllu"`, `"horizontal"`, `"vertical"`).
///
/// # Arguments
///
/// * `name` — Format identifier, optionally followed by `=<named_values>`
///   (for `"generic_tokenizer"`, supported options are `normalized_spaces`,
///   `presegmented`, and `ranges`).
///
/// # Errors
///
/// Returns [`udpipe_resf_infra::UdpipeError::InvalidOption`] if the format name or
/// any option key is unrecognized or syntactically invalid.
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_tokenizer::new_input_format;
///
/// # fn main() -> udpipe_resf_infra::UdpipeResult<()> {
/// let mut reader = new_input_format("generic_tokenizer=ranges")?;
/// let sentences = reader.read_sentences("Hello, world.")?;
/// assert_eq!(sentences.len(), 1);
/// assert_eq!(sentences[0].real_words().len(), 4);
/// # Ok(())
/// # }
/// ```
pub fn new_input_format(name: &str) -> UdpipeResult<Box<dyn InputFormat>> {
    let (format_name, options) = match name.split_once('=') {
        Some((fmt, opts)) => (fmt, opts),
        None => (name, ""),
    };

    if format_name == "generic_tokenizer" {
        new_generic_tokenizer(options)
    } else {
        udpipe_resf_core::new_input_format(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_infra::UdpipeError;

    #[test]
    fn routes_generic_tokenizer_and_delegates_core_formats() {
        let mut tok = new_input_format("generic_tokenizer=ranges;normalized_spaces").unwrap();
        let sents = tok.read_sentences("Hello, world!").unwrap();
        assert_eq!(sents.len(), 1);
        assert_eq!(sents[0].words.len(), 5);
        assert_eq!(sents[0].words[1].misc, "SpaceAfter=No|TokenRange=0:5");

        let mut preseg = new_input_format("generic_tokenizer=presegmented").unwrap();
        let psents = preseg.read_sentences("One. Two.\nThree.").unwrap();
        assert_eq!(psents.len(), 2);
        assert_eq!(psents[0].real_words().len(), 4);
        assert_eq!(psents[1].real_words().len(), 2);

        let mut horiz = new_input_format("horizontal").unwrap();
        let hsents = horiz.read_sentences("a b c\n").unwrap();
        assert_eq!(hsents.len(), 1);
        assert_eq!(hsents[0].real_words().len(), 3);

        let err = new_input_format("generic_tokenizer=bad_opt").err().unwrap();
        assert!(matches!(err, UdpipeError::InvalidOption(_)));

        let err2 = new_input_format("plaintext").err().unwrap();
        assert!(matches!(err2, UdpipeError::InvalidOption(_)));
    }
}
