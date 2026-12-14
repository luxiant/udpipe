//! Standalone `udpipe-resf-server` binary with a zero-dependency explicit-flag CLI parser.
//!
//! Launches a cross-platform multithreaded [`udpipe_resf_server::UdpipeServer`] from
//! explicit CLI flags without accepting legacy positional argument tuples.

// DD:DQ-73 — Enforce deny(unsafe_code) and zero new external crates in standalone udpipe-server binary.
// DD:DQ-76 — Implement thin standalone udpipe-server binary with explicit-flag parser and unit tests.
// DD:DQ-78 — Adopt canonical explicit flags (--bind, --threads, --default-model, --model, limits, --wembedding-server) and reject legacy positional tuples.
// DD:DQ-85 — Rename standalone REST server package and binary to udpipe-resf-server.
// DD:F-1 — Reject positional argument tuples, unknown flags, and malformed model specs explicitly.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use udpipe_resf::{HttpWEmbeddingConfig, HttpWEmbeddingProvider, Model, UdpipeError, UdpipeResult};
use udpipe_resf_server::{
    DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_HEADER_BYTES, DEFAULT_MAX_QUEUED_CONNECTIONS,
    DEFAULT_MAX_SENTENCE_WORDS, DEFAULT_TIMEOUT_MS, DEFAULT_WORKER_THREADS, ModelRegistry,
    ModelSpec, ServerConfig, ServerLimits, UdpipeServer,
};

const VERSION_LINE: &str = concat!("udpipe-resf-server ", env!("CARGO_PKG_VERSION"));

const HELP_TEXT: &str = "\
udpipe-resf-server - Cross-platform multithreaded UDPipe HTTP/1.1 REST server

USAGE:
    udpipe-resf-server --model <ids>=<path>[|<ack>]... [OPTIONS]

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
    -V, --version                  Print version information and exit
";

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliModelArg {
    id: String,
    aliases: Vec<String>,
    path: PathBuf,
    acknowledgements: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CliOptions {
    bind_addr: String,
    threads: usize,
    default_model: Option<String>,
    models: Vec<CliModelArg>,
    max_body_bytes: usize,
    max_header_bytes: usize,
    max_queued: usize,
    max_sentence_words: Option<usize>,
    timeout_ms: u64,
    wembedding_server: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CliAction {
    Help,
    Version,
    Run(CliOptions),
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let action = match parse_cli_args(&args) {
        Ok(action) => action,
        Err(err) => {
            eprintln!("error: {err}\n\nRun 'udpipe-resf-server --help' for usage.");
            return ExitCode::from(2);
        }
    };

    match action {
        CliAction::Help => {
            print!("{HELP_TEXT}");
            ExitCode::SUCCESS
        }
        CliAction::Version => {
            println!("{VERSION_LINE}");
            ExitCode::SUCCESS
        }
        CliAction::Run(opts) => match run_server(opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::from(1)
            }
        },
    }
}

fn parse_cli_args(args: &[String]) -> UdpipeResult<CliAction> {
    let mut bind_addr = "127.0.0.1:8080".to_string();
    let mut threads = DEFAULT_WORKER_THREADS;
    let mut default_model: Option<String> = None;
    let mut models: Vec<CliModelArg> = Vec::new();
    let mut max_body_bytes = DEFAULT_MAX_BODY_BYTES;
    let mut max_header_bytes = DEFAULT_MAX_HEADER_BYTES;
    let mut max_queued = DEFAULT_MAX_QUEUED_CONNECTIONS;
    let mut max_sentence_words = Some(DEFAULT_MAX_SENTENCE_WORDS);
    let mut timeout_ms = DEFAULT_TIMEOUT_MS;
    let mut wembedding_server: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "-h" || arg == "--help" {
            return Ok(CliAction::Help);
        }
        if arg == "-V" || arg == "--version" {
            return Ok(CliAction::Version);
        }

        if !arg.starts_with('-') {
            return Err(UdpipeError::InvalidOption(format!(
                "unexpected positional argument '{arg}' (positional argument tuples are not accepted; use explicit flags such as --bind, --default-model, and --model <ids>=<path>[|<ack>])"
            )));
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (arg, None),
        };

        let mut next_value = |flag_name: &str| -> UdpipeResult<&str> {
            if let Some(v) = inline_val {
                Ok(v)
            } else {
                i += 1;
                args.get(i).map(String::as_str).ok_or_else(|| {
                    UdpipeError::InvalidOption(format!("flag '{flag_name}' requires a value"))
                })
            }
        };

        match flag {
            "--bind" => {
                let val = next_value("--bind")?;
                if val.is_empty() {
                    return Err(UdpipeError::InvalidOption(
                        "--bind address must not be empty".to_string(),
                    ));
                }
                bind_addr = val.to_string();
            }
            "--threads" => {
                let val = next_value("--threads")?;
                threads = parse_positive_usize("--threads", val)?;
            }
            "--default-model" => {
                let val = next_value("--default-model")?;
                if val.is_empty() {
                    return Err(UdpipeError::InvalidOption(
                        "--default-model must not be empty".to_string(),
                    ));
                }
                default_model = Some(val.to_string());
            }
            "--model" => {
                let val = next_value("--model")?;
                models.push(parse_model_arg(val)?);
            }
            "--max-body-bytes" => {
                let val = next_value("--max-body-bytes")?;
                max_body_bytes = parse_usize("--max-body-bytes", val)?;
            }
            "--max-header-bytes" => {
                let val = next_value("--max-header-bytes")?;
                max_header_bytes = parse_positive_usize("--max-header-bytes", val)?;
            }
            "--max-queued" => {
                let val = next_value("--max-queued")?;
                max_queued = parse_positive_usize("--max-queued", val)?;
            }
            "--max-sentence-words" => {
                let val = next_value("--max-sentence-words")?;
                if val.eq_ignore_ascii_case("none") || val.eq_ignore_ascii_case("unlimited") {
                    max_sentence_words = None;
                } else {
                    max_sentence_words = Some(parse_usize("--max-sentence-words", val)?);
                }
            }
            "--timeout-ms" => {
                let val = next_value("--timeout-ms")?;
                timeout_ms = val.parse::<u64>().map_err(|_| {
                    UdpipeError::InvalidOption(format!(
                        "invalid value '{val}' for --timeout-ms (expected non-negative integer)"
                    ))
                })?;
            }
            "--wembedding-server" => {
                let val = next_value("--wembedding-server")?;
                if !val.starts_with("http://") {
                    return Err(UdpipeError::InvalidOption(format!(
                        "invalid --wembedding-server '{val}': only 'http://' URLs are supported"
                    )));
                }
                wembedding_server = Some(val.to_string());
            }
            other => {
                return Err(UdpipeError::InvalidOption(format!(
                    "unknown flag '{other}'"
                )));
            }
        }

        i += 1;
    }

    if models.is_empty() {
        return Err(UdpipeError::InvalidOption(
            "at least one --model <ids>=<path>[|<ack>] specification is required".to_string(),
        ));
    }

    Ok(CliAction::Run(CliOptions {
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

fn parse_usize(flag: &str, value: &str) -> UdpipeResult<usize> {
    value.parse::<usize>().map_err(|_| {
        UdpipeError::InvalidOption(format!(
            "invalid value '{value}' for {flag} (expected non-negative integer)"
        ))
    })
}

fn parse_positive_usize(flag: &str, value: &str) -> UdpipeResult<usize> {
    let parsed = parse_usize(flag, value)?;
    if parsed == 0 {
        return Err(UdpipeError::InvalidOption(format!(
            "{flag} must be at least 1"
        )));
    }
    Ok(parsed)
}

fn parse_model_arg(spec: &str) -> UdpipeResult<CliModelArg> {
    let Some((ids_part, rhs)) = spec.split_once('=') else {
        return Err(UdpipeError::InvalidOption(format!(
            "invalid --model specification '{spec}': expected '<ids>=<path>[|<ack>]'"
        )));
    };
    if ids_part.is_empty() {
        return Err(UdpipeError::InvalidOption(format!(
            "invalid --model specification '{spec}': model IDs before '=' must not be empty"
        )));
    }
    let id_tokens: Vec<&str> = ids_part.split(':').collect();
    if id_tokens.iter().any(|t| t.is_empty()) {
        return Err(UdpipeError::InvalidOption(format!(
            "invalid --model specification '{spec}': empty model ID or alias in '{ids_part}'"
        )));
    }
    let id = id_tokens[0].to_string();
    let aliases: Vec<String> = id_tokens[1..].iter().map(|s| (*s).to_string()).collect();

    let mut rhs_parts = rhs.split('|');
    let path_str = rhs_parts.next().unwrap_or("");
    if path_str.is_empty() {
        return Err(UdpipeError::InvalidOption(format!(
            "invalid --model specification '{spec}': model path must not be empty"
        )));
    }
    let acknowledgements: Vec<String> = rhs_parts
        .filter(|ack| !ack.is_empty())
        .map(str::to_string)
        .collect();

    Ok(CliModelArg {
        id,
        aliases,
        path: PathBuf::from(path_str),
        acknowledgements,
    })
}

fn run_server(opts: CliOptions) -> UdpipeResult<()> {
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
                udpipe_resf_server::ModelSource::Loaded(model) => model.as_udpipe2(),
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
    eprintln!(
        "udpipe-resf-server listening on http://{local_addr} (models={}, default='{}', threads={})",
        registry.len(),
        registry.default_model_id(),
        opts.threads
    );

    let stop = Arc::new(AtomicBool::new(false));
    server.serve_until(stop)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_help_and_version_flags() {
        assert_eq!(parse_cli_args(&s(&["--help"])).unwrap(), CliAction::Help);
        assert_eq!(parse_cli_args(&s(&["-h"])).unwrap(), CliAction::Help);
        assert_eq!(
            parse_cli_args(&s(&["--version"])).unwrap(),
            CliAction::Version
        );
        assert_eq!(parse_cli_args(&s(&["-V"])).unwrap(), CliAction::Version);
    }

    #[test]
    fn parses_all_explicit_flags_and_repeated_models() {
        let action = parse_cli_args(&s(&[
            "--bind",
            "127.0.0.1:9090",
            "--threads=8",
            "--default-model",
            "en",
            "--model",
            "english-ewt:en-ewt:en=/models/en.udpipe2|https://example.org/en",
            "--model=czech-pdt:cs=/models/cs.udpipe",
            "--max-body-bytes",
            "1048576",
            "--max-header-bytes",
            "16384",
            "--max-queued",
            "64",
            "--max-sentence-words",
            "none",
            "--timeout-ms",
            "5000",
            "--wembedding-server",
            "http://127.0.0.1:8001",
        ]))
        .unwrap();

        let CliAction::Run(opts) = action else {
            panic!("expected Run action");
        };
        assert_eq!(opts.bind_addr, "127.0.0.1:9090");
        assert_eq!(opts.threads, 8);
        assert_eq!(opts.default_model.as_deref(), Some("en"));
        assert_eq!(opts.models.len(), 2);
        assert_eq!(opts.models[0].id, "english-ewt");
        assert_eq!(opts.models[0].aliases, vec!["en-ewt", "en"]);
        assert_eq!(opts.models[0].path, PathBuf::from("/models/en.udpipe2"));
        assert_eq!(
            opts.models[0].acknowledgements,
            vec!["https://example.org/en"]
        );
        assert_eq!(opts.models[1].id, "czech-pdt");
        assert_eq!(opts.models[1].aliases, vec!["cs"]);
        assert!(opts.models[1].acknowledgements.is_empty());
        assert_eq!(opts.max_body_bytes, 1_048_576);
        assert_eq!(opts.max_header_bytes, 16_384);
        assert_eq!(opts.max_queued, 64);
        assert_eq!(opts.max_sentence_words, None);
        assert_eq!(opts.timeout_ms, 5000);
        assert_eq!(
            opts.wembedding_server.as_deref(),
            Some("http://127.0.0.1:8001")
        );
    }

    #[test]
    fn rejects_positional_tuples_unknown_flags_and_invalid_specs() {
        // Legacy udpipe2_server.py positional tuple must be rejected.
        assert!(matches!(
            parse_cli_args(&s(&["8080", "en", "en", "/m.udpipe", "default", "ack"])),
            Err(UdpipeError::InvalidOption(_))
        ));

        // Missing --model
        assert!(matches!(
            parse_cli_args(&s(&["--bind", "127.0.0.1:8080"])),
            Err(UdpipeError::InvalidOption(_))
        ));

        // Unknown flag
        assert!(matches!(
            parse_cli_args(&s(&["--unknown-flag", "1"])),
            Err(UdpipeError::InvalidOption(_))
        ));

        // Zero threads / zero queued / bad wembedding scheme / malformed model spec
        assert!(matches!(
            parse_cli_args(&s(&["--threads", "0", "--model", "en=/a"])),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            parse_cli_args(&s(&["--max-queued", "0", "--model", "en=/a"])),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            parse_cli_args(&s(&[
                "--wembedding-server",
                "https://bad",
                "--model",
                "en=/a"
            ])),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            parse_cli_args(&s(&["--model", "missing-equals"])),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            parse_cli_args(&s(&["--model", "en:=/a"])),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            parse_cli_args(&s(&["--model", "en="])),
            Err(UdpipeError::InvalidOption(_))
        ));
    }
}
