//! Unified Layer 6 command-line interface library (`udpipe_resf_cli`) backing the
//! `udpipe-resf` binary.
//!
//! Depends on `udpipe-resf` and `udpipe-resf-server` with pure safe Rust argument
//! parsing and optional `train` feature isolation. Default builds include inference,
//! evaluation, and REST subcommands only (`run`, `detokenize`, `evaluate`, `serve`,
//! `client`); enabling `train` adds `train` and `convert`.
//!
//! # Feature Flags
//!
//! | Feature | Default | Enabled Subcommands | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | `run`, `detokenize`, `evaluate`, `serve`, `client` | Pure inference (`udpipe-resf-train` and `candle-core` excluded) |
//! | `train` | No | Adds `train` and `convert` | Enables `udpipe-resf/train` |
//! | `train-cuda` | No | CUDA GPU acceleration for `train` | Enables `train` and `udpipe-resf/train-cuda` |
//! | `train-metal` | No | Apple Metal acceleration for `train` | Enables `train` and `udpipe-resf/train-metal` |
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`args`] | Pure safe Rust CLI argument cursor and structured [`CliError`] |
//! | [`cmd_client`] | `udpipe-resf client` REST query handler |
//! | `cmd_convert` *(feature `train`)* | `udpipe-resf convert` offline TF v2 / `.npz` converter handler |
//! | [`cmd_detokenize`] | `udpipe-resf detokenize` `SpaceAfter=No` restoration handler |
//! | [`cmd_evaluate`] | `udpipe-resf evaluate` 13-metric UD evaluation handler |
//! | [`cmd_run`] | `udpipe-resf run` inference pipeline handler |
//! | [`cmd_serve`] | `udpipe-resf serve` HTTP/1.1 REST server launcher |
//! | `cmd_train` *(feature `train`)* | `udpipe-resf train` (`tokenizer`, `udpipe2`, `full`) handler |
//! | [`io_util`] | `--outfile {}` template resolution and file/stdin I/O helpers |

// DD:DQ-79 — Incorporate crates/udpipe-cli into the 9-member workspace with optional train isolation and zero external CLI crates.
// DD:DQ-80 — Expose explicit subcommand CLI (run, detokenize, evaluate, serve, client) with consistent exit codes (0/1/2).
// DD:DQ-81 — Expose optional train and convert subcommands behind the train feature and guide rebuild when disabled.
// DD:DQ-84 — Return exit code 2 with --features train rebuild guidance when train or convert is invoked without feature train.
// DD:DQ-85 — Rename unified CLI crate to udpipe-resf-cli (library udpipe_resf_cli) and binary to udpipe-resf.
// DD:DQ-90 — Document Layer 6 CLI feature flags, module navigation, and facade relationship for docs.rs.
// DD:rej:external-cli-parsers — Parse CLI arguments directly with pure safe Rust instead of external CLI parser crates.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod args;
pub mod cmd_client;
#[cfg(feature = "train")]
pub mod cmd_convert;
pub mod cmd_detokenize;
pub mod cmd_evaluate;
pub mod cmd_run;
pub mod cmd_serve;
#[cfg(feature = "train")]
pub mod cmd_train;
pub mod io_util;

use std::process::ExitCode;

use crate::args::{CliError, CliResult};

/// Version string printed by `udpipe-resf --version` / `udpipe-resf -V`.
pub const CLI_VERSION_LINE: &str = concat!("udpipe-resf ", env!("CARGO_PKG_VERSION"));

/// Top-level help text printed by `udpipe-resf --help` / `udpipe-resf -h`.
pub const ROOT_HELP: &str = "\
udpipe-resf - Unified pure safe Rust UDPipe CLI

USAGE:
    udpipe-resf <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    run                     Tokenize, tag, lemmatize, and parse text using a model
    detokenize              Restore SpaceAfter=No in CoNLL-U files from reference plain text
    evaluate                Compute official Universal Dependencies 13-metric evaluation scores
    serve                   Launch the cross-platform multithreaded HTTP/1.1 REST server
    client                  Query a remote UDPipe HTTP/1.1 REST server (/models, /process)
    train                   Train GRU tokenizers, UDPipe 2 models, or full bundles (--features train)
    convert                 Convert legacy UDPipe 2 artifacts into Native Bundle v1 (--features train)

OPTIONS:
    -h, --help              Print help information and exit
    -V, --version           Print version information and exit

Run 'udpipe-resf <SUBCOMMAND> --help' for subcommand-specific usage.
";

/// Dispatches the unified `udpipe-resf` CLI and returns a structured [`CliResult`].
pub fn dispatch_cli(args: &[String]) -> CliResult<()> {
    let Some((first, rest)) = args.split_first() else {
        print!("{ROOT_HELP}");
        return Ok(());
    };

    match first.as_str() {
        "-h" | "--help" => {
            print!("{ROOT_HELP}");
            Ok(())
        }
        "-V" | "--version" => {
            println!("{CLI_VERSION_LINE}");
            Ok(())
        }
        "run" => cmd_run::execute_run(rest),
        "detokenize" => cmd_detokenize::execute_detokenize(rest),
        "evaluate" => cmd_evaluate::execute_evaluate(rest),
        "serve" => cmd_serve::execute_serve(rest),
        "client" => cmd_client::execute_client(rest),
        "train" => dispatch_train(rest),
        "convert" => dispatch_convert(rest),
        other => Err(CliError::usage(format!(
            "unknown subcommand '{other}' (expected one of: run, detokenize, evaluate, serve, client, train, convert)"
        ))),
    }
}

#[cfg(feature = "train")]
fn dispatch_train(args: &[String]) -> CliResult<()> {
    cmd_train::execute_train(args)
}

#[cfg(not(feature = "train"))]
fn dispatch_train(_args: &[String]) -> CliResult<()> {
    Err(CliError::usage(
        "'udpipe-resf train' requires the optional 'train' feature; rebuild with `cargo build -p udpipe-resf-cli --features train`",
    ))
}

#[cfg(feature = "train")]
fn dispatch_convert(args: &[String]) -> CliResult<()> {
    cmd_convert::execute_convert(args)
}

#[cfg(not(feature = "train"))]
fn dispatch_convert(_args: &[String]) -> CliResult<()> {
    Err(CliError::usage(
        "'udpipe-resf convert' requires the optional 'train' feature; rebuild with `cargo build -p udpipe-resf-cli --features train`",
    ))
}

/// Executes the unified `udpipe-resf` CLI for the supplied argument slice (excluding argv\[0\]),
/// printing errors to stderr and returning process exit codes (`0`, `1`, or `2`).
pub fn run_cli(args: &[String]) -> ExitCode {
    match dispatch_cli(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            err.exit_code()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn help_version_and_unknown_subcommand_return_expected_exit_codes() {
        assert_eq!(run_cli(&s(&["--help"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["-h"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["--version"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["-V"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["run", "--help"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["detokenize", "--help"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["evaluate", "--help"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["serve", "--help"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["client", "--help"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["unknown"])), ExitCode::from(2));
        assert_eq!(run_cli(&s(&["--unknown-flag"])), ExitCode::from(2));
    }

    #[cfg(not(feature = "train"))]
    #[test]
    fn train_and_convert_return_usage_error_when_train_feature_disabled() {
        let train_err = dispatch_cli(&s(&["train"])).unwrap_err();
        assert_eq!(train_err.exit_code(), ExitCode::from(2));
        assert!(train_err.to_string().contains("--features train"));

        let conv_err = dispatch_cli(&s(&["convert"])).unwrap_err();
        assert_eq!(conv_err.exit_code(), ExitCode::from(2));
        assert!(conv_err.to_string().contains("--features train"));
    }

    #[cfg(feature = "train")]
    #[test]
    fn train_and_convert_help_succeed_when_train_feature_enabled() {
        assert_eq!(run_cli(&s(&["train", "--help"])), ExitCode::SUCCESS);
        assert_eq!(
            run_cli(&s(&["train", "tokenizer", "--help"])),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_cli(&s(&["train", "udpipe2", "--help"])),
            ExitCode::SUCCESS
        );
        assert_eq!(run_cli(&s(&["train", "full", "--help"])), ExitCode::SUCCESS);
        assert_eq!(run_cli(&s(&["convert", "--help"])), ExitCode::SUCCESS);
    }
}
