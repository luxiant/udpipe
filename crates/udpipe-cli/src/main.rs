//! Thin binary entry point for the unified `udpipe-resf` CLI.
//!
//! Delegates all command parsing and execution to [`udpipe_resf_cli::run_cli`].

// DD:DQ-79 — Expose thin udpipe binary target delegating to udpipe_cli with deny(unsafe_code).
// DD:DQ-85 — Expose unified udpipe-resf binary delegating to udpipe_resf_cli.
// DD:rej:external-cli-parsers — Avoid external CLI parser crates in favor of pure safe Rust parsing.
#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    udpipe_resf_cli::run_cli(&args)
}
