//! Implementation of the `udpipe-resf client` REST client subcommand.

// DD:DQ-76 — Reuse UdpipeClient, ClientConfig, RequestEncoding, and ProcessRequest from udpipe_server.
// DD:DQ-80 — Implement udpipe client supporting --list-models, /process, chunked batching, and --outfile templates.
// DD:DQ-84 — Default --service to http://127.0.0.1:8080, support 3 encodings and shorthands, and enforce deterministic --list-models guards.
// DD:F-1 — Reject invalid encoding names, conflicting --list-models arguments, and stdin + {} explicitly.

use std::time::Duration;

use udpipe_resf_server::{
    ClientConfig, DEFAULT_CLIENT_TIMEOUT_MS, DEFAULT_MAX_RESPONSE_BYTES, ProcessRequest,
    RequestEncoding, UdpipeClient,
};

use crate::args::{
    ArgCursor, ArgItem, CliError, CliResult, ParsedAction, parse_non_empty, parse_positive_usize,
    parse_u64,
};
use crate::io_util::{process_with_outfile, resolve_inputs};

/// Default HTTP service URL used by `udpipe-resf client`.
pub const DEFAULT_SERVICE_URL: &str = "http://127.0.0.1:8080";

/// Help text printed by `udpipe-resf client --help`.
pub const CLIENT_HELP: &str = "\
udpipe-resf client - Query a remote UDPipe HTTP/1.1 REST server

USAGE:
    udpipe-resf client --list-models [OPTIONS]
    udpipe-resf client [OPTIONS] [inputs...]

ARGS:
    [inputs...]             Optional input files for /process (reads stdin if omitted or '-')

OPTIONS:
    --service <url>         Base http:// service URL (default: http://127.0.0.1:8080)
    --list-models           List available models and default model from GET /models
    --model <name>          Model canonical ID, alias, or prefix (default: server default)
    --tokenize              Enable tokenizer with default options (sets tokenizer='')
    --tokenizer <opts>      Pass tokenizer parameter (e.g. '' or 'presegmented' or 'none')
    --tag                   Enable tagger with default options (sets tagger='')
    --tagger <opts>         Pass tagger parameter (e.g. '' or 'none')
    --parse                 Enable parser with default options (sets parser='')
    --parser <opts>         Pass parser parameter (e.g. '' or 'none')
    --input <fmt>           Input format parameter (e.g. conllu, horizontal, generic_tokenizer)
    --output <fmt>          Output format parameter (e.g. conllu, horizontal, vertical, plaintext)
    --outfile <template>    Output path or template with '{}' for input file stem
    --chunk-bytes <n>       Split large inputs via process_batched using chunks up to <n> bytes
    --encoding <mode>       Request wire encoding: multipart (default), form|urlencoded, get|query
    --timeout-ms <n>        HTTP connect/read/write timeout in ms (default: 30000)
    --max-response-bytes <n> Maximum HTTP response size in bytes (default: 268435456)
    -h, --help              Print help information and exit
";

/// Validated options for `udpipe-resf client`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientOptions {
    /// Base `http://` service URL.
    pub service_url: String,
    /// Query `GET /models` instead of `/process`.
    pub list_models: bool,
    /// Optional model selector.
    pub model: Option<String>,
    /// Whether `--tokenize` shorthand was specified.
    pub tokenize: bool,
    /// Explicit `--tokenizer <opts>` value.
    pub tokenizer: Option<String>,
    /// Whether `--tag` shorthand was specified.
    pub tag: bool,
    /// Explicit `--tagger <opts>` value.
    pub tagger: Option<String>,
    /// Whether `--parse` shorthand was specified.
    pub parse: bool,
    /// Explicit `--parser <opts>` value.
    pub parser: Option<String>,
    /// Optional `--input <fmt>` value.
    pub input: Option<String>,
    /// Optional `--output <fmt>` value.
    pub output: Option<String>,
    /// Optional `--outfile` path or `{}` template.
    pub outfile: Option<String>,
    /// Optional chunk size in bytes for `process_batched`.
    pub chunk_bytes: Option<usize>,
    /// Request wire encoding.
    pub encoding: RequestEncoding,
    /// Socket timeout in milliseconds.
    pub timeout_ms: u64,
    /// Maximum HTTP response body size in bytes.
    pub max_response_bytes: usize,
    /// Optional input files (empty means stdin when not `--list-models`).
    pub inputs: Vec<String>,
}

/// Parses CLI arguments for `udpipe-resf client`.
pub fn parse_client_args(args: &[String]) -> CliResult<ParsedAction<ClientOptions>> {
    let mut service_url = DEFAULT_SERVICE_URL.to_string();
    let mut list_models = false;
    let mut model: Option<String> = None;
    let mut tokenize = false;
    let mut tokenizer: Option<String> = None;
    let mut tag = false;
    let mut tagger: Option<String> = None;
    let mut parse = false;
    let mut parser: Option<String> = None;
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut outfile: Option<String> = None;
    let mut chunk_bytes: Option<usize> = None;
    let mut encoding = RequestEncoding::MultipartFormData;
    let mut timeout_ms = DEFAULT_CLIENT_TIMEOUT_MS;
    let mut max_response_bytes = DEFAULT_MAX_RESPONSE_BYTES;
    let mut inputs: Vec<String> = Vec::new();

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => inputs.push(pos.to_string()),
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "--service" => {
                    let val = cursor.require_value("--service", inline_value)?;
                    service_url = parse_non_empty("--service", val)?.to_string();
                }
                "--list-models" => {
                    ArgCursor::forbid_inline_value("--list-models", inline_value)?;
                    list_models = true;
                }
                "--model" => {
                    let val = cursor.require_value("--model", inline_value)?;
                    model = Some(val.to_string());
                }
                "--tokenize" => {
                    ArgCursor::forbid_inline_value("--tokenize", inline_value)?;
                    tokenize = true;
                }
                "--tokenizer" => {
                    let val = cursor.require_value("--tokenizer", inline_value)?;
                    tokenizer = Some(val.to_string());
                }
                "--tag" => {
                    ArgCursor::forbid_inline_value("--tag", inline_value)?;
                    tag = true;
                }
                "--tagger" => {
                    let val = cursor.require_value("--tagger", inline_value)?;
                    tagger = Some(val.to_string());
                }
                "--parse" => {
                    ArgCursor::forbid_inline_value("--parse", inline_value)?;
                    parse = true;
                }
                "--parser" => {
                    let val = cursor.require_value("--parser", inline_value)?;
                    parser = Some(val.to_string());
                }
                "--input" => {
                    let val = cursor.require_value("--input", inline_value)?;
                    input = Some(val.to_string());
                }
                "--output" => {
                    let val = cursor.require_value("--output", inline_value)?;
                    output = Some(val.to_string());
                }
                "--outfile" => {
                    let val = cursor.require_value("--outfile", inline_value)?;
                    outfile = Some(parse_non_empty("--outfile", val)?.to_string());
                }
                "--chunk-bytes" => {
                    let val = cursor.require_value("--chunk-bytes", inline_value)?;
                    chunk_bytes = Some(parse_positive_usize("--chunk-bytes", val)?);
                }
                "--encoding" => {
                    let val = cursor.require_value("--encoding", inline_value)?;
                    encoding = parse_encoding(val)?;
                }
                "--timeout-ms" => {
                    let val = cursor.require_value("--timeout-ms", inline_value)?;
                    timeout_ms = parse_u64("--timeout-ms", val)?;
                }
                "--max-response-bytes" => {
                    let val = cursor.require_value("--max-response-bytes", inline_value)?;
                    max_response_bytes = parse_positive_usize("--max-response-bytes", val)?;
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for 'udpipe-resf client'"
                    )));
                }
            },
        }
    }

    if list_models {
        if !inputs.is_empty() {
            return Err(CliError::usage(
                "--list-models cannot be combined with input files",
            ));
        }
        if outfile.is_some() {
            return Err(CliError::usage(
                "--list-models cannot be combined with --outfile",
            ));
        }
    } else {
        let _ = resolve_inputs(&inputs, outfile.as_deref())?;
    }

    Ok(ParsedAction::Run(ClientOptions {
        service_url,
        list_models,
        model,
        tokenize,
        tokenizer,
        tag,
        tagger,
        parse,
        parser,
        input,
        output,
        outfile,
        chunk_bytes,
        encoding,
        timeout_ms,
        max_response_bytes,
        inputs,
    }))
}

fn parse_encoding(raw: &str) -> CliResult<RequestEncoding> {
    match raw.to_ascii_lowercase().as_str() {
        "multipart" => Ok(RequestEncoding::MultipartFormData),
        "form" | "urlencoded" => Ok(RequestEncoding::FormUrlEncoded),
        "get" | "query" => Ok(RequestEncoding::QueryGet),
        other => Err(CliError::usage(format!(
            "unsupported --encoding '{other}' (expected multipart, form, urlencoded, get, or query)"
        ))),
    }
}

/// Executes `udpipe-resf client`.
pub fn execute_client(args: &[String]) -> CliResult<()> {
    let opts = match parse_client_args(args)? {
        ParsedAction::Help => {
            print!("{CLIENT_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let cfg = ClientConfig::new(opts.service_url.clone())
        .with_timeout(Duration::from_millis(opts.timeout_ms))
        .with_max_response_bytes(opts.max_response_bytes)
        .with_encoding(opts.encoding);
    let client = UdpipeClient::new(cfg)?;

    if opts.list_models {
        let resp = client.list_models()?;
        for (model_id, caps) in &resp.models {
            println!("{model_id}\t{}", caps.join(","));
        }
        println!("Default model: {}", resp.default_model);
        return Ok(());
    }

    let tok_param: Option<String> = match &opts.tokenizer {
        Some(v) => Some(v.clone()),
        None if opts.tokenize => Some(String::new()),
        None => None,
    };
    let tag_param: Option<String> = match &opts.tagger {
        Some(v) => Some(v.clone()),
        None if opts.tag => Some(String::new()),
        None => None,
    };
    let parse_param: Option<String> = match &opts.parser {
        Some(v) => Some(v.clone()),
        None if opts.parse => Some(String::new()),
        None => None,
    };

    process_with_outfile(
        &opts.inputs,
        opts.outfile.as_deref(),
        |_source, text, out| {
            let mut req = ProcessRequest::new(text);
            if let Some(m) = &opts.model {
                req = req.with_model(m.clone());
            }
            if let Some(t) = &tok_param {
                req = req.with_tokenizer(t.clone());
            }
            if let Some(t) = &tag_param {
                req = req.with_tagger(t.clone());
            }
            if let Some(p) = &parse_param {
                req = req.with_parser(p.clone());
            }
            if let Some(i) = &opts.input {
                req = req.with_input(i.clone());
            }
            if let Some(o) = &opts.output {
                req = req.with_output(o.clone());
            }

            let resp = match opts.chunk_bytes {
                Some(max_chunk) => client.process_batched(&req, max_chunk)?,
                None => client.process(&req)?,
            };
            out.write_all(resp.result.as_bytes()).map_err(|err| {
                CliError::runtime(format!("failed to write client output: {err}"))
            })?;
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_client_encodings_shorthands_and_list_models_guards() {
        let ParsedAction::Run(opts) = parse_client_args(&s(&[
            "--service",
            "http://127.0.0.1:9999",
            "--encoding=urlencoded",
            "--tokenize",
            "--tag",
            "--parse",
            "--chunk-bytes",
            "4096",
            "doc.txt",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(opts.service_url, "http://127.0.0.1:9999");
        assert_eq!(opts.encoding, RequestEncoding::FormUrlEncoded);
        assert!(opts.tokenize && opts.tag && opts.parse);
        assert_eq!(opts.chunk_bytes, Some(4096));

        assert!(matches!(
            parse_client_args(&s(&["--encoding", "xml"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_client_args(&s(&["--list-models", "doc.txt"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_client_args(&s(&["--list-models", "--outfile", "out.txt"])),
            Err(CliError::Usage(_))
        ));
    }
}
