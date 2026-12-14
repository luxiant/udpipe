//! Unified error hierarchy and result alias for UDPipe.

// DD:DQ-9 — Define unified UdpipeError with 10 variants and isolate external error types.
// DD:F-1 — Propagate all recoverable failures explicitly without panics or silent fallbacks.
// DD:F-2 — Keep external crate error types out of public API signatures.

use std::fmt;

// DD:DQ-14 — Mark UdpipeError as #[non_exhaustive] for forward API compatibility.
// DD:DQ-90 — Document UdpipeError contract, non-exhaustive guarantee, and public wording without internal terms.
/// Unified error enum shared across all `udpipe-resf` workspace crates.
///
/// Every recoverable failure in I/O, binary decoding, Unicode validation, format
/// parsing, model loading, neural inference, training, and REST transport is mapped
/// to a variant of this enum without exposing third-party error types in public APIs.
///
/// # Differences from Upstream
///
/// Replaces the mutable `ProcessingError` out-parameter used in C++ and Python
/// `ufal.udpipe` bindings with typed Rust [`Result`] values.
///
/// # Examples
///
/// ```rust
/// use udpipe_resf_infra::{BinaryDecoder, UdpipeError};
///
/// let mut decoder = BinaryDecoder::new(&[]);
/// let err = decoder.next_u32().unwrap_err();
/// assert!(matches!(err, UdpipeError::BinaryCodec(_)));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UdpipeError {
    /// Filesystem or stream I/O failure.
    #[error("I/O error{}: {message}", OptionalPathDisplay(.path))]
    Io {
        /// Optional path associated with the failed I/O operation.
        path: Option<String>,
        /// Human-readable error detail captured from the underlying I/O error.
        message: String,
    },

    /// Binary container, codec, or decompression failure.
    #[error("binary codec error: {0}")]
    BinaryCodec(String),

    /// UTF-8 validation or Unicode processing failure.
    #[error("unicode error: {0}")]
    Unicode(String),

    /// Input or output data format parsing/serialization failure.
    #[error("format error ({format}{}): {message}", OptionalLineDisplay(*.line))]
    Format {
        /// Format identifier such as `conllu`, `json`, or `jsonl`.
        format: String,
        /// Optional 1-based line number where the error occurred.
        line: Option<usize>,
        /// Human-readable failure description.
        message: String,
    },

    /// Invalid option syntax or option value conversion failure.
    #[error("invalid option: {0}")]
    InvalidOption(String),

    /// Configuration or manifest schema error.
    #[error("configuration error: {0}")]
    Config(String),

    /// Model loading, compatibility, or execution error.
    #[error("model error: {0}")]
    Model(String),

    /// Tensor shape, dtype, or numerical kernel error.
    #[error("tensor error: {0}")]
    Tensor(String),

    /// Capability deferred beyond the current release.
    #[error("unimplemented feature (deferred item {deferred_id})")]
    Unimplemented {
        /// Stable identifier of the deferred capability.
        deferred_id: &'static str,
    },

    /// Unexpected internal invariant failure propagated as an error.
    #[error("internal error: {0}")]
    Internal(String),
}

/// Standard result alias returning [`UdpipeError`].
pub type UdpipeResult<T> = Result<T, UdpipeError>;

impl UdpipeError {
    /// Constructs an [`UdpipeError::Io`] annotated with a file path.
    pub fn io_with_path(path: impl Into<String>, err: &std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            message: err.to_string(),
        }
    }

    /// Constructs an [`UdpipeError::Unimplemented`] identifying a deferred capability.
    pub const fn unimplemented(deferred_id: &'static str) -> Self {
        Self::Unimplemented { deferred_id }
    }
}

impl From<std::io::Error> for UdpipeError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            path: None,
            message: err.to_string(),
        }
    }
}

impl From<serde_json::Error> for UdpipeError {
    fn from(err: serde_json::Error) -> Self {
        let line = if err.line() > 0 {
            Some(err.line())
        } else {
            None
        };
        Self::Format {
            format: "json".to_string(),
            line,
            message: err.to_string(),
        }
    }
}

struct OptionalPathDisplay<'a>(&'a Option<String>);

impl fmt::Display for OptionalPathDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(path) = self.0 {
            write!(f, " for '{path}'")
        } else {
            Ok(())
        }
    }
}

struct OptionalLineDisplay(Option<usize>);

impl fmt::Display for OptionalLineDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(line) = self.0 {
            write!(f, " at line {line}")
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn io_with_path_formats_path_and_message() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing file");
        let err = UdpipeError::io_with_path("models/en.udpipe", &io_err);
        assert_eq!(
            err,
            UdpipeError::Io {
                path: Some("models/en.udpipe".to_string()),
                message: "missing file".to_string(),
            }
        );
        let rendered = err.to_string();
        assert!(rendered.contains("models/en.udpipe"));
        assert!(rendered.contains("missing file"));
    }

    #[test]
    fn from_io_error_has_no_path() {
        let io_err = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
        let err: UdpipeError = io_err.into();
        assert_eq!(
            err,
            UdpipeError::Io {
                path: None,
                message: "denied".to_string(),
            }
        );
        assert_eq!(err.to_string(), "I/O error: denied");
    }

    #[test]
    fn from_serde_json_error_maps_to_format_error() {
        let json_err = serde_json::from_str::<serde_json::Value>("{bad").unwrap_err();
        let err: UdpipeError = json_err.into();
        match err {
            UdpipeError::Format { format, line, .. } => {
                assert_eq!(format, "json");
                assert_eq!(line, Some(1));
            }
            other => panic!("expected Format error, got {other:?}"),
        }
    }

    #[test]
    fn unimplemented_carries_deferred_id() {
        let err = UdpipeError::unimplemented("O-1");
        assert_eq!(err, UdpipeError::Unimplemented { deferred_id: "O-1" });
        assert!(err.to_string().contains("O-1"));
        assert!(!err.to_string().contains("DD:"));
    }
}
