//! Zero-dependency pure safe Rust CLI argument parsing helpers and error types.

// DD:DQ-79 — Parse CLI arguments without external CLI parser crates.
// DD:DQ-80 — Enforce consistent exit codes (0 success, 1 runtime error, 2 usage error).
// DD:F-1 — Reject unknown flags, missing values, and malformed numeric options explicitly.
// DD:rej:external-cli-parsers — Implement deterministic std::env::args parsing directly.

use std::fmt;
use std::process::ExitCode;

use udpipe_resf::UdpipeError;

/// Exit code returned on successful execution (`0`).
pub const EXIT_SUCCESS: u8 = 0;

/// Exit code returned on runtime, I/O, model, network, or training errors (`1`).
pub const EXIT_RUNTIME_ERROR: u8 = 1;

/// Exit code returned on CLI usage, argument syntax, or unavailable subcommand errors (`2`).
pub const EXIT_USAGE_ERROR: u8 = 2;

/// Structured CLI execution error distinguishing usage errors from runtime errors.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliError {
    /// Invalid CLI syntax, unknown subcommand/flag, missing required argument, or disabled feature command.
    Usage(String),
    /// Runtime, I/O, model loading, inference, HTTP, or training failure.
    Runtime(String),
}

impl CliError {
    /// Creates a usage error (maps to exit code `2`).
    #[must_use]
    pub fn usage(message: impl Into<String>) -> Self {
        Self::Usage(message.into())
    }

    /// Creates a runtime error (maps to exit code `1`).
    #[must_use]
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::Runtime(message.into())
    }

    /// Returns the process [`ExitCode`] associated with this error.
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        match self {
            Self::Usage(_) => ExitCode::from(EXIT_USAGE_ERROR),
            Self::Runtime(_) => ExitCode::from(EXIT_RUNTIME_ERROR),
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) | Self::Runtime(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CliError {}

impl From<UdpipeError> for CliError {
    fn from(err: UdpipeError) -> Self {
        Self::Runtime(err.to_string())
    }
}

/// Result alias used across `udpipe-resf-cli` command handlers.
pub type CliResult<T> = Result<T, CliError>;

/// Parsed action returned by any subcommand argument parser.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedAction<T> {
    /// Print help text for the command and exit with code `0`.
    Help,
    /// Execute the command with validated options.
    Run(T),
}

/// Stateful cursor over a command's argument slice supporting `--key=val`, `--key val`,
/// short flags, and `--` positional termination.
#[derive(Debug)]
pub struct ArgCursor<'a> {
    args: &'a [String],
    index: usize,
    positional_only: bool,
}

/// One token produced by [`ArgCursor::next_item`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArgItem<'a> {
    /// Positional argument (either not starting with `-`, equal to `"-"`, or after `--`).
    Positional(&'a str),
    /// Long or short flag with an optional inline `=value`.
    Flag {
        /// Flag name including leading dashes (e.g. `"--input"`, `"-c"`).
        name: &'a str,
        /// Inline value when passed as `--flag=value`.
        inline_value: Option<&'a str>,
    },
}

impl<'a> ArgCursor<'a> {
    /// Creates a new [`ArgCursor`] positioned at the start of `args`.
    #[must_use]
    pub const fn new(args: &'a [String]) -> Self {
        Self {
            args,
            index: 0,
            positional_only: false,
        }
    }

    /// Advances to the next flag or positional item, returning `None` when exhausted.
    pub fn next_item(&mut self) -> Option<ArgItem<'a>> {
        let raw = self.args.get(self.index)?.as_str();
        self.index += 1;

        if self.positional_only {
            return Some(ArgItem::Positional(raw));
        }

        if raw == "--" {
            self.positional_only = true;
            return self.next_item();
        }

        if raw == "-" || !raw.starts_with('-') {
            return Some(ArgItem::Positional(raw));
        }

        if raw.starts_with("--") {
            let (name, inline_value) = match raw.split_once('=') {
                Some((f, v)) => (f, Some(v)),
                None => (raw, None),
            };
            return Some(ArgItem::Flag { name, inline_value });
        }

        Some(ArgItem::Flag {
            name: raw,
            inline_value: None,
        })
    }

    /// Consumes a required flag value from `inline_value` or the next argument token.
    pub fn require_value(
        &mut self,
        flag_name: &str,
        inline_value: Option<&'a str>,
    ) -> CliResult<&'a str> {
        if let Some(val) = inline_value {
            return Ok(val);
        }
        let Some(val) = self.args.get(self.index).map(String::as_str) else {
            return Err(CliError::usage(format!(
                "flag '{flag_name}' requires a value"
            )));
        };
        self.index += 1;
        Ok(val)
    }

    /// Rejects an unexpected `=value` attached to a boolean flag.
    pub fn forbid_inline_value(flag_name: &str, inline_value: Option<&str>) -> CliResult<()> {
        if let Some(val) = inline_value {
            return Err(CliError::usage(format!(
                "flag '{flag_name}' does not accept a value (got '{val}')"
            )));
        }
        Ok(())
    }
}

/// Parses a non-negative `usize` flag value.
pub fn parse_usize(flag: &str, value: &str) -> CliResult<usize> {
    value.parse::<usize>().map_err(|_| {
        CliError::usage(format!(
            "invalid value '{value}' for {flag} (expected non-negative integer)"
        ))
    })
}

/// Parses a strictly positive (`>= 1`) `usize` flag value.
pub fn parse_positive_usize(flag: &str, value: &str) -> CliResult<usize> {
    let parsed = parse_usize(flag, value)?;
    if parsed == 0 {
        return Err(CliError::usage(format!("{flag} must be at least 1")));
    }
    Ok(parsed)
}

/// Parses a non-negative `u64` flag value.
pub fn parse_u64(flag: &str, value: &str) -> CliResult<u64> {
    value.parse::<u64>().map_err(|_| {
        CliError::usage(format!(
            "invalid value '{value}' for {flag} (expected non-negative integer)"
        ))
    })
}

/// Parses a `u8` flag value.
pub fn parse_u8(flag: &str, value: &str) -> CliResult<u8> {
    value.parse::<u8>().map_err(|_| {
        CliError::usage(format!(
            "invalid value '{value}' for {flag} (expected integer in 0..=255)"
        ))
    })
}

/// Parses a finite `f32` flag value.
pub fn parse_f32(flag: &str, value: &str) -> CliResult<f32> {
    let parsed = value.parse::<f32>().map_err(|_| {
        CliError::usage(format!(
            "invalid value '{value}' for {flag} (expected floating-point number)"
        ))
    })?;
    if !parsed.is_finite() {
        return Err(CliError::usage(format!(
            "invalid value '{value}' for {flag} (must be finite)"
        )));
    }
    Ok(parsed)
}

/// Parses a non-empty string flag value.
pub fn parse_non_empty<'a>(flag: &str, value: &'a str) -> CliResult<&'a str> {
    if value.is_empty() {
        return Err(CliError::usage(format!("{flag} must not be empty")));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn cursor_parses_flags_inline_values_dash_and_terminator() {
        let args = s(&["--input=conllu", "--output", "epe", "-", "--", "--literal"]);
        let mut cursor = ArgCursor::new(&args);

        assert_eq!(
            cursor.next_item(),
            Some(ArgItem::Flag {
                name: "--input",
                inline_value: Some("conllu")
            })
        );
        assert_eq!(
            cursor.next_item(),
            Some(ArgItem::Flag {
                name: "--output",
                inline_value: None
            })
        );
        assert_eq!(cursor.require_value("--output", None).unwrap(), "epe");
        assert_eq!(cursor.next_item(), Some(ArgItem::Positional("-")));
        assert_eq!(cursor.next_item(), Some(ArgItem::Positional("--literal")));
        assert_eq!(cursor.next_item(), None);
    }

    #[test]
    fn numeric_parsers_reject_invalid_values_with_usage_exit_code() {
        let err = parse_positive_usize("--threads", "0").unwrap_err();
        assert_eq!(err.exit_code(), ExitCode::from(2));
        assert!(parse_f32("--dropout", "nan").is_err());
        assert!(parse_non_empty("--bind", "").is_err());
    }
}
