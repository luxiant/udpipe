//! Implementation of the `udpipe-resf serve` REST server subcommand.
//!
//! Reuses exclusively the public API of `udpipe_resf_server` and `udpipe-resf` without
//! modifying `crates/udpipe-server/src/`.

// DD:DQ-74 — Reuse ModelRegistryBuilder, ServerConfig, ServerLimits, and UdpipeServer from udpipe_server.
// DD:DQ-78 — Share the canonical explicit-flag surface (--bind, --threads, --default-model, --model, limits, --wembedding-server).
// DD:DQ-80 — Implement udpipe serve delegating to udpipe_server public APIs.
// DD:DQ-84 — Bind via public udpipe_server APIs, flush listening banner to stderr, and wait in foreground via serve_until.
// DD:F-1 — Reject positional argument tuples, unknown flags, and malformed model specs with exit code 2.

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use udpipe_resf::{HttpWEmbeddingConfig, HttpWEmbeddingProvider, Model};
use udpipe_resf_server::{
    DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_HEADER_BYTES, DEFAULT_MAX_QUEUED_CONNECTIONS,
    DEFAULT_MAX_SENTENCE_WORDS, DEFAULT_TIMEOUT_MS, DEFAULT_WORKER_THREADS, ModelRegistry,
    ModelSource, ModelSpec, ServerConfig, ServerLimits, UdpipeServer,
};

use crate::args::{
    ArgCursor, ArgItem, CliError, CliResult, ParsedAction, parse_non_empty, parse_positive_usize,
    parse_u64, parse_usize,
};

/// Help text printed by `udpipe-resf serve --help`.
pub const SERVE_HELP: &str = "\
udpipe-resf serve - Launch the cross-platform multithreaded UDPipe HTTP/1.1 REST server

USAGE:
    udpipe-resf serve --model <ids>=<path>[|<ack>]... [OPTIONS]

OPTIONS:
    --bind <addr>                  TCP bind address (default: 127.0.0.1:8080)
    --threads <n>                  Fixed worker thread count >= 1 (default: 4)
    --default-model <name>         Default model canonical ID, alias, or prefix
    --model <ids>=<path>[|<ack>]   Register model (colon-separated canonical ID and aliases,
                                   path to .udpipe or Native Bundle v1, optional |<ack>; repeatable)
    --max-body-bytes <n>           Maximum HTTP request body size in bytes (default: 67108864)
    --max-header-bytes <n>         Maximum HTTP header size in bytes (default: 65536)
    --max-queued <n>               Maximum queued connections before HTTP 503 (default: 128)
    --max-sentence-words <n|none>  Maximum words per sentence, or 'none' for unlimited (default: 1000)
    --timeout-ms <n>               Socket read/write timeout in ms; 0 disables timeout (default: 30000)
    --wembedding-server <url>      Optional http:// wembedding service URL for models requiring wembeddings
    -h, --help                     Print help information and exit
";

/// Parsed `--model <ids>=<path>[|<ack>]` specification.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeModelArg {
    /// Canonical model ID.
    pub id: String,
    /// Optional explicit aliases.
    pub aliases: Vec<String>,
    /// Path to `.udpipe` or `UDPipe Native Bundle` v1 file.
    pub path: PathBuf,
    /// Optional model-specific acknowledgements.
    pub acknowledgements: Vec<String>,
}

/// Validated options for `udpipe-resf serve`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeOptions {
    /// Socket bind address (default `"127.0.0.1:8080"`).
    pub bind_addr: String,
    /// Worker thread count (`>= 1`).
    pub threads: usize,
    /// Optional default model name/alias/prefix.
    pub default_model: Option<String>,
    /// Registered model specifications (at least one).
    pub models: Vec<ServeModelArg>,
    /// Maximum HTTP request body size in bytes.
    pub max_body_bytes: usize,
    /// Maximum HTTP header size in bytes.
    pub max_header_bytes: usize,
    /// Maximum queued connections before HTTP `503`.
    pub max_queued: usize,
    /// Maximum words per sentence (`None` = unlimited).
    pub max_sentence_words: Option<usize>,
    /// Socket read/write timeout in milliseconds (`0` disables timeout).
    pub timeout_ms: u64,
    /// Optional `http://` wembedding service URL.
    pub wembedding_server: Option<String>,
}

/// Parses CLI arguments for `udpipe-resf serve`.
pub fn parse_serve_args(args: &[String]) -> CliResult<ParsedAction<ServeOptions>> {
    let mut bind_addr = "127.0.0.1:8080".to_string();
    let mut threads = DEFAULT_WORKER_THREADS;
    let mut default_model: Option<String> = None;
    let mut models: Vec<ServeModelArg> = Vec::new();
    let mut max_body_bytes = DEFAULT_MAX_BODY_BYTES;
    let mut max_header_bytes = DEFAULT_MAX_HEADER_BYTES;
    let mut max_queued = DEFAULT_MAX_QUEUED_CONNECTIONS;
    let mut max_sentence_words = Some(DEFAULT_MAX_SENTENCE_WORDS);
    let mut timeout_ms = DEFAULT_TIMEOUT_MS;
    let mut wembedding_server: Option<String> = None;

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => {
                return Err(CliError::usage(format!(
                    "unexpected positional argument '{pos}' for 'udpipe-resf serve' (positional tuples are not accepted; use explicit flags such as --bind and --model <ids>=<path>[|<ack>])"
                )));
            }
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "--bind" => {
                    let val = cursor.require_value("--bind", inline_value)?;
                    bind_addr = parse_non_empty("--bind", val)?.to_string();
                }
                "--threads" => {
                    let val = cursor.require_value("--threads", inline_value)?;
                    threads = parse_positive_usize("--threads", val)?;
                }
                "--default-model" => {
                    let val = cursor.require_value("--default-model", inline_value)?;
                    default_model = Some(parse_non_empty("--default-model", val)?.to_string());
                }
                "--model" => {
                    let val = cursor.require_value("--model", inline_value)?;
                    models.push(parse_model_arg(val)?);
                }
                "--max-body-bytes" => {
                    let val = cursor.require_value("--max-body-bytes", inline_value)?;
                    max_body_bytes = parse_usize("--max-body-bytes", val)?;
                }
                "--max-header-bytes" => {
                    let val = cursor.require_value("--max-header-bytes", inline_value)?;
                    max_header_bytes = parse_positive_usize("--max-header-bytes", val)?;
                }
                "--max-queued" => {
                    let val = cursor.require_value("--max-queued", inline_value)?;
                    max_queued = parse_positive_usize("--max-queued", val)?;
                }
                "--max-sentence-words" => {
                    let val = cursor.require_value("--max-sentence-words", inline_value)?;
                    if val.eq_ignore_ascii_case("none") || val.eq_ignore_ascii_case("unlimited") {
                        max_sentence_words = None;
                    } else {
                        max_sentence_words = Some(parse_usize("--max-sentence-words", val)?);
                    }
                }
                "--timeout-ms" => {
                    let val = cursor.require_value("--timeout-ms", inline_value)?;
                    timeout_ms = parse_u64("--timeout-ms", val)?;
                }
                "--wembedding-server" => {
                    let val = cursor.require_value("--wembedding-server", inline_value)?;
                    if !val.starts_with("http://") {
                        return Err(CliError::usage(format!(
                            "invalid --wembedding-server '{val}': only 'http://' URLs are supported"
                        )));
                    }
                    wembedding_server = Some(val.to_string());
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for 'udpipe-resf serve'"
                    )));
                }
            },
        }
    }

    if models.is_empty() {
        return Err(CliError::usage(
            "at least one --model <ids>=<path>[|<ack>] specification is required for 'udpipe-resf serve'",
        ));
    }

    Ok(ParsedAction::Run(ServeOptions {
        bind_addr,
        threads,
        default_model,
        models,
        max_body_bytes,
        max_header_bytes,
        max_queued,
        max_sentence_words,
        timeout_ms,
        wembedding_server,
    }))
}

fn parse_model_arg(spec: &str) -> CliResult<ServeModelArg> {
    let Some((ids_part, rhs)) = spec.split_once('=') else {
        return Err(CliError::usage(format!(
            "invalid --model specification '{spec}': expected '<ids>=<path>[|<ack>]'"
        )));
    };
    if ids_part.is_empty() {
        return Err(CliError::usage(format!(
            "invalid --model specification '{spec}': model IDs before '=' must not be empty"
        )));
    }
    let id_tokens: Vec<&str> = ids_part.split(':').collect();
    if id_tokens.iter().any(|t| t.is_empty()) {
        return Err(CliError::usage(format!(
            "invalid --model specification '{spec}': empty model ID or alias in '{ids_part}'"
        )));
    }
    let id = id_tokens[0].to_string();
    let aliases: Vec<String> = id_tokens[1..].iter().map(|s| (*s).to_string()).collect();

    let mut rhs_parts = rhs.split('|');
    let path_str = rhs_parts.next().unwrap_or("");
    if path_str.is_empty() {
        return Err(CliError::usage(format!(
            "invalid --model specification '{spec}': model path must not be empty"
        )));
    }
    let acknowledgements: Vec<String> = rhs_parts
        .filter(|ack| !ack.is_empty())
        .map(str::to_string)
        .collect();

    Ok(ServeModelArg {
        id,
        aliases,
        path: PathBuf::from(path_str),
        acknowledgements,
    })
}

/// Executes `udpipe-resf serve`, printing the bound address to stderr and serving in the foreground.
pub fn execute_serve(args: &[String]) -> CliResult<()> {
    let opts = match parse_serve_args(args)? {
        ParsedAction::Help => {
            print!("{SERVE_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let mut builder = ModelRegistry::builder();
    let timeout = if opts.timeout_ms == 0 {
        None
    } else {
        Some(Duration::from_millis(opts.timeout_ms))
    };

    for m in &opts.models {
        let loaded = Model::load(&m.path)?;
        let mut spec = ModelSpec::from_model(&m.id, loaded)
            .with_aliases(m.aliases.iter().cloned())
            .with_acknowledgements(m.acknowledgements.iter().cloned());

        if let Some(wemb_url) = &opts.wembedding_server
            && let Some(u2) = match &spec.source {
                ModelSource::Loaded(model) => model.as_udpipe2(),
                _ => None,
            }
            && !u2.manifest().wembedding_model.is_empty()
        {
            let mut wemb_cfg =
                HttpWEmbeddingConfig::new(wemb_url.clone(), u2.manifest().wembedding_model.clone());
            if let Some(dur) = timeout {
                wemb_cfg = wemb_cfg.with_timeout(dur);
            }
            let provider = HttpWEmbeddingProvider::new(wemb_cfg)?;
            spec = spec.with_wembedding_provider(Arc::new(provider));
        }

        builder = builder.add_model(spec);
    }

    if let Some(default_model) = &opts.default_model {
        builder = builder.default_model(default_model.clone());
    }

    let registry = Arc::new(builder.build()?);

    let limits = ServerLimits::new()
        .with_max_body_bytes(opts.max_body_bytes)
        .with_max_header_bytes(opts.max_header_bytes)
        .with_max_queued_connections(opts.max_queued)
        .with_max_sentence_words(opts.max_sentence_words)
        .with_read_timeout(timeout)
        .with_write_timeout(timeout);

    let config = ServerConfig::new(opts.bind_addr)
        .with_worker_threads(opts.threads)
        .with_limits(limits);

    let server = UdpipeServer::bind(config, Arc::clone(&registry))?;
    let local_addr = server.local_addr();
    let mut stderr = io::stderr();
    writeln!(
        stderr,
        "listening on http://{local_addr} (models={}, default='{}', threads={})",
        registry.len(),
        registry.default_model_id(),
        opts.threads
    )
    .map_err(|err| CliError::runtime(format!("failed to write server banner to stderr: {err}")))?;
    stderr
        .flush()
        .map_err(|err| CliError::runtime(format!("failed to flush stderr: {err}")))?;

    let stop = Arc::new(AtomicBool::new(false));
    server.serve_until(stop)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_serve_flags_and_rejects_positional_tuples() {
        let ParsedAction::Run(opts) = parse_serve_args(&s(&[
            "--bind",
            "127.0.0.1:0",
            "--threads=2",
            "--default-model",
            "en",
            "--model",
            "english-ewt:en=/models/en.udpipe2|https://ack.example",
            "--max-sentence-words",
            "none",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(opts.bind_addr, "127.0.0.1:0");
        assert_eq!(opts.threads, 2);
        assert_eq!(opts.default_model.as_deref(), Some("en"));
        assert_eq!(opts.models.len(), 1);
        assert_eq!(opts.models[0].id, "english-ewt");
        assert_eq!(opts.models[0].aliases, vec!["en"]);
        assert_eq!(opts.max_sentence_words, None);

        assert!(matches!(
            parse_serve_args(&s(&["8080", "en", "en", "/m.udpipe", "default", "ack"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_serve_args(&s(&["--bind", "127.0.0.1:8080"])),
            Err(CliError::Usage(_))
        ));
    }
}
