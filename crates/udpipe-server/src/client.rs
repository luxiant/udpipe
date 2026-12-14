//! Pure safe Rust HTTP/1.1 REST client (`UdpipeClient`) for UDPipe web services.
//!
//! Uses `std::net::TcpStream` with strict `http://` scheme validation, socket
//! timeouts, response size limits, `Content-Length` / `Transfer-Encoding: chunked`
//! / EOF framing, deterministic request encoding (`MultipartFormData`,
//! `FormUrlEncoded`, `QueryGet`), and `InputFormat::split_immediate_blocks`-aligned
//! chunked batching (`process_batched`).

// DD:DQ-14 — Mark public client configuration, encoding, request, and response types #[non_exhaustive].
// DD:DQ-76 — Implement pure safe Rust UdpipeClient with http:// validation, encodings, and process_batched.
// DD:DQ-78 — Default to deterministic multipart/form-data with RequestEncoding selection and split_immediate_blocks greedy process_batched without truncating oversized blocks.
// DD:F-1 — Reject unsupported schemes, oversized responses, unsupported encodings, and zero chunk size explicitly.
// DD:F-2 — Keep serde/serde_json strictly internal behind private DTO types.
// DD:rej:async-http-stack — Build HTTP/1.1 client directly on std::net::TcpStream without external HTTP crates.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::time::Duration;

use serde::Deserialize;
use udpipe_resf::{NamedValues, Pipeline, UdpipeError, UdpipeResult, new_input_format};

use crate::http::{DEFAULT_MAX_HEADER_BYTES, percent_encode};

/// Default HTTP client connect/read/write timeout in milliseconds (`30_000 ms`).
pub const DEFAULT_CLIENT_TIMEOUT_MS: u64 = 30_000;

/// Default maximum HTTP response body size accepted by [`UdpipeClient`] (`256 MiB`).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 256 * 1024 * 1024;

/// HTTP wire encoding used by [`UdpipeClient::process`] and [`UdpipeClient::process_batched`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RequestEncoding {
    /// `POST /process` with `multipart/form-data` and a deterministic collision-avoiding boundary (default).
    #[default]
    MultipartFormData,
    /// `POST /process` with `application/x-www-form-urlencoded; charset=utf-8`.
    FormUrlEncoded,
    /// `GET /process?...` with percent-encoded query parameters.
    QueryGet,
}

/// Configuration for [`UdpipeClient`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientConfig {
    /// Base service URL using the `http://` scheme (e.g. `"http://127.0.0.1:8080"` or `"http://127.0.0.1:8080/api"`).
    pub base_url: String,
    /// Socket connect, read, and write timeout.
    pub timeout: Duration,
    /// Maximum allowed HTTP response body size in bytes (default `256 MiB`).
    pub max_response_bytes: usize,
    /// Request wire encoding for `/process` calls (default [`RequestEncoding::MultipartFormData`]).
    pub encoding: RequestEncoding,
}

impl ClientConfig {
    /// Creates a [`ClientConfig`] targeting `base_url` with default timeout, size cap, and encoding.
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            timeout: Duration::from_millis(DEFAULT_CLIENT_TIMEOUT_MS),
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            encoding: RequestEncoding::MultipartFormData,
        }
    }

    /// Overrides the socket connect/read/write timeout.
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Overrides the maximum response body size in bytes.
    #[must_use]
    pub const fn with_max_response_bytes(mut self, max_response_bytes: usize) -> Self {
        self.max_response_bytes = max_response_bytes;
        self
    }

    /// Overrides the `/process` request encoding.
    #[must_use]
    pub const fn with_encoding(mut self, encoding: RequestEncoding) -> Self {
        self.encoding = encoding;
        self
    }
}

/// Parameters sent to `/process` via [`UdpipeClient::process`] or [`UdpipeClient::process_batched`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessRequest {
    /// Optional model name or alias (`None` or `Some("")` selects the server's default model).
    pub model: Option<String>,
    /// Input text or formatted sentences to process.
    pub data: String,
    /// Optional `tokenizer` parameter (`Some("")` enables default tokenization; `Some("none")` disables).
    pub tokenizer: Option<String>,
    /// Optional `tagger` parameter (`Some("")` enables tagging+lemmatization; `Some("none")` disables).
    pub tagger: Option<String>,
    /// Optional `parser` parameter (`Some("")` enables dependency parsing; `Some("none")` disables).
    pub parser: Option<String>,
    /// Optional `input` format specification (e.g. `"conllu"`, `"horizontal"`, `"generic_tokenizer"`).
    pub input: Option<String>,
    /// Optional `output` format specification (e.g. `"conllu"`, `"horizontal"`, `"vertical"`, `"plaintext"`).
    pub output: Option<String>,
}

impl ProcessRequest {
    /// Creates a [`ProcessRequest`] with `data` and all optional stage parameters unset.
    #[must_use]
    pub fn new(data: impl Into<String>) -> Self {
        Self {
            model: None,
            data: data.into(),
            tokenizer: None,
            tagger: None,
            parser: None,
            input: None,
            output: None,
        }
    }

    /// Sets the `model` parameter.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets the `tokenizer` parameter (pass `""` to enable default tokenization).
    #[must_use]
    pub fn with_tokenizer(mut self, tokenizer: impl Into<String>) -> Self {
        self.tokenizer = Some(tokenizer.into());
        self
    }

    /// Sets the `tagger` parameter (pass `""` to enable tagging and lemmatization).
    #[must_use]
    pub fn with_tagger(mut self, tagger: impl Into<String>) -> Self {
        self.tagger = Some(tagger.into());
        self
    }

    /// Sets the `parser` parameter (pass `""` to enable dependency parsing).
    #[must_use]
    pub fn with_parser(mut self, parser: impl Into<String>) -> Self {
        self.parser = Some(parser.into());
        self
    }

    /// Sets the `input` format specification.
    #[must_use]
    pub fn with_input(mut self, input: impl Into<String>) -> Self {
        self.input = Some(input.into());
        self
    }

    /// Sets the `output` format specification.
    #[must_use]
    pub fn with_output(mut self, output: impl Into<String>) -> Self {
        self.output = Some(output.into());
        self
    }

    fn ordered_params(&self) -> Vec<(&'static str, &str)> {
        let mut params = Vec::with_capacity(7);
        if let Some(model) = &self.model {
            params.push(("model", model.as_str()));
        }
        if let Some(tokenizer) = &self.tokenizer {
            params.push(("tokenizer", tokenizer.as_str()));
        }
        if let Some(tagger) = &self.tagger {
            params.push(("tagger", tagger.as_str()));
        }
        if let Some(parser) = &self.parser {
            params.push(("parser", parser.as_str()));
        }
        if let Some(input) = &self.input {
            params.push(("input", input.as_str()));
        }
        if let Some(output) = &self.output {
            params.push(("output", output.as_str()));
        }
        params.push(("data", self.data.as_str()));
        params
    }
}

/// Decoded response returned by `/process`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessResponse {
    /// Canonical model ID reported by the server.
    pub model: String,
    /// Acknowledgements list reported by the server.
    pub acknowledgements: Vec<String>,
    /// Processed output text in the requested output format.
    pub result: String,
    /// Optional value of the `X-Billing-Input-NFC-Len` response header (summed across batches).
    pub billing_input_nfc_len: Option<usize>,
}

/// Description of a single model entry returned by `/models`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescription {
    /// Canonical model identifier.
    pub id: String,
    /// Capabilities advertised by the server (subset of `["tokenizer", "tagger", "parser"]`).
    pub capabilities: Vec<String>,
}

/// Decoded response returned by `GET /models`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsResponse {
    /// Map of canonical model ID -> advertised capabilities in deterministic [`BTreeMap`] order.
    pub models: BTreeMap<String, Vec<String>>,
    /// Resolved canonical ID of the server's default model.
    pub default_model: String,
}

impl ModelsResponse {
    /// Returns the models as an ordered list of [`ModelDescription`] values.
    #[must_use]
    pub fn descriptions(&self) -> Vec<ModelDescription> {
        self.models
            .iter()
            .map(|(id, capabilities)| ModelDescription {
                id: id.clone(),
                capabilities: capabilities.clone(),
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedBaseUrl {
    host: String,
    port: u16,
    host_header: String,
    base_path: String,
}

impl ParsedBaseUrl {
    fn parse(raw: &str) -> UdpipeResult<Self> {
        let trimmed = raw.trim();
        let Some(rest) = strip_http_scheme(trimmed) else {
            return Err(UdpipeError::InvalidOption(format!(
                "unsupported URL scheme in '{raw}': UdpipeClient only supports 'http://'"
            )));
        };

        if rest.contains('?') || rest.contains('#') {
            return Err(UdpipeError::InvalidOption(format!(
                "base URL '{raw}' must not contain query or fragment components"
            )));
        }

        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };

        if authority.is_empty() || authority.contains('@') {
            return Err(UdpipeError::InvalidOption(format!(
                "invalid authority in base URL '{raw}'"
            )));
        }

        let (host, port, is_ipv6) = if let Some(after_open) = authority.strip_prefix('[') {
            let Some((ipv6_host, tail)) = after_open.split_once(']') else {
                return Err(UdpipeError::InvalidOption(format!(
                    "unterminated IPv6 bracket in base URL '{raw}'"
                )));
            };
            if ipv6_host.is_empty() {
                return Err(UdpipeError::InvalidOption(format!(
                    "empty IPv6 host in base URL '{raw}'"
                )));
            }
            let port = if tail.is_empty() {
                80u16
            } else if let Some(port_str) = tail.strip_prefix(':') {
                parse_port(port_str, raw)?
            } else {
                return Err(UdpipeError::InvalidOption(format!(
                    "invalid suffix '{tail}' after IPv6 host in '{raw}'"
                )));
            };
            (ipv6_host.to_string(), port, true)
        } else if let Some((h, port_str)) = authority.rsplit_once(':') {
            if h.is_empty() || h.contains(':') {
                return Err(UdpipeError::InvalidOption(format!(
                    "invalid host/port in base URL '{raw}'"
                )));
            }
            let port = parse_port(port_str, raw)?;
            (h.to_string(), port, false)
        } else {
            (authority.to_string(), 80u16, false)
        };

        if host.is_empty() || host.bytes().any(|b| b <= 0x20 || b == 0x7F) {
            return Err(UdpipeError::InvalidOption(format!(
                "invalid host '{host}' in base URL '{raw}'"
            )));
        }

        let host_header = if is_ipv6 {
            if port == 80 {
                format!("[{host}]")
            } else {
                format!("[{host}]:{port}")
            }
        } else if port == 80 {
            host.clone()
        } else {
            format!("{host}:{port}")
        };

        let base_path = path_part.trim_end_matches('/').to_string();

        Ok(Self {
            host,
            port,
            host_header,
            base_path,
        })
    }

    fn endpoint_path(&self, endpoint: &str) -> String {
        if self.base_path.is_empty() {
            endpoint.to_string()
        } else {
            format!("{}{}", self.base_path, endpoint)
        }
    }
}

fn strip_http_scheme(url: &str) -> Option<&str> {
    if url.len() < 7 {
        return None;
    }
    let prefix = &url[..7];
    if prefix.eq_ignore_ascii_case("http://") {
        Some(&url[7..])
    } else {
        None
    }
}

fn parse_port(port_str: &str, raw: &str) -> UdpipeResult<u16> {
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(UdpipeError::InvalidOption(format!(
            "invalid port '{port_str}' in base URL '{raw}'"
        )));
    }
    let port = port_str.parse::<u16>().map_err(|_| {
        UdpipeError::InvalidOption(format!("port '{port_str}' out of range in '{raw}'"))
    })?;
    if port == 0 {
        return Err(UdpipeError::InvalidOption(format!(
            "port 0 is not valid in client base URL '{raw}'"
        )));
    }
    Ok(port)
}

/// Pure safe Rust HTTP/1.1 client for UDPipe REST servers.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct UdpipeClient {
    config: ClientConfig,
    parsed: ParsedBaseUrl,
}

impl UdpipeClient {
    /// Creates and validates a new [`UdpipeClient`].
    pub fn new(config: ClientConfig) -> UdpipeResult<Self> {
        if config.max_response_bytes == 0 {
            return Err(UdpipeError::InvalidOption(
                "ClientConfig::max_response_bytes must be at least 1".to_string(),
            ));
        }
        let parsed = ParsedBaseUrl::parse(&config.base_url)?;
        Ok(Self { config, parsed })
    }

    /// Borrows the active [`ClientConfig`].
    #[must_use]
    pub const fn config(&self) -> &ClientConfig {
        &self.config
    }

    /// Queries `GET /models` and returns the available models and default model ID.
    pub fn list_models(&self) -> UdpipeResult<ModelsResponse> {
        let target = self.parsed.endpoint_path("/models");
        let head = format!(
            "GET {target} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
            self.parsed.host_header
        );
        let raw_resp = self.send_request(head.as_bytes(), &[])?;
        ensure_http_ok(&raw_resp)?;
        let dto: ModelsResponseDto = serde_json::from_slice(&raw_resp.body)?;
        Ok(ModelsResponse {
            models: dto.models,
            default_model: dto.default_model,
        })
    }

    /// Sends a single `/process` request using the configured [`RequestEncoding`].
    pub fn process(&self, request: &ProcessRequest) -> UdpipeResult<ProcessResponse> {
        let params = request.ordered_params();
        let target_base = self.parsed.endpoint_path("/process");

        let (head, body) = match self.config.encoding {
            RequestEncoding::MultipartFormData => {
                let boundary = choose_deterministic_boundary(&params);
                let body = encode_multipart(&params, &boundary);
                let head = format!(
                    "POST {target_base} HTTP/1.1\r\n\
                     Host: {}\r\n\
                     Content-Type: multipart/form-data; boundary=\"{boundary}\"\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\
                     \r\n",
                    self.parsed.host_header,
                    body.len()
                );
                (head, body)
            }
            RequestEncoding::FormUrlEncoded => {
                let body = encode_urlencoded(&params).into_bytes();
                let head = format!(
                    "POST {target_base} HTTP/1.1\r\n\
                     Host: {}\r\n\
                     Content-Type: application/x-www-form-urlencoded; charset=utf-8\r\n\
                     Content-Length: {}\r\n\
                     Connection: close\r\n\
                     \r\n",
                    self.parsed.host_header,
                    body.len()
                );
                (head, body)
            }
            RequestEncoding::QueryGet => {
                let query = encode_urlencoded(&params);
                let head = format!(
                    "GET {target_base}?{query} HTTP/1.1\r\n\
                     Host: {}\r\n\
                     Connection: close\r\n\
                     \r\n",
                    self.parsed.host_header
                );
                (head, Vec::new())
            }
        };

        let raw_resp = self.send_request(head.as_bytes(), &body)?;
        ensure_http_ok(&raw_resp)?;
        let dto: ProcessResponseDto = serde_json::from_slice(&raw_resp.body)?;
        let billing_input_nfc_len = raw_resp
            .headers
            .get("x-billing-input-nfc-len")
            .and_then(|v| v.parse::<usize>().ok());

        Ok(ProcessResponse {
            model: dto.model,
            acknowledgements: dto.acknowledgements,
            result: dto.result,
            billing_input_nfc_len,
        })
    }

    /// Splits `request.data` along the same boundaries as [`udpipe_resf::InputFormat::split_immediate_blocks`],
    /// greedily merges adjacent blocks up to `max_chunk_bytes` (sending any single indivisible
    /// block exceeding `max_chunk_bytes` intact as one chunk without truncating), and joins
    /// the resulting outputs in order.
    ///
    /// Returns [`UdpipeError::InvalidOption`] if `max_chunk_bytes == 0`.
    pub fn process_batched(
        &self,
        request: &ProcessRequest,
        max_chunk_bytes: usize,
    ) -> UdpipeResult<ProcessResponse> {
        if max_chunk_bytes == 0 {
            return Err(UdpipeError::InvalidOption(
                "max_chunk_bytes must be at least 1".to_string(),
            ));
        }

        let chunks = split_request_into_chunks(request, max_chunk_bytes)?;
        if chunks.is_empty() {
            return self.process(request);
        }

        let mut combined_result = String::new();
        let mut model_id = String::new();
        let mut acknowledgements = Vec::new();
        let mut total_billing: Option<usize> = None;

        for (idx, chunk) in chunks.into_iter().enumerate() {
            let mut sub_req = request.clone();
            sub_req.data = chunk;
            let resp = self.process(&sub_req)?;
            if idx == 0 {
                model_id = resp.model;
                acknowledgements = resp.acknowledgements;
            }
            combined_result.push_str(&resp.result);
            if let Some(len) = resp.billing_input_nfc_len {
                total_billing = Some(total_billing.unwrap_or(0).saturating_add(len));
            }
        }

        Ok(ProcessResponse {
            model: model_id,
            acknowledgements,
            result: combined_result,
            billing_input_nfc_len: total_billing,
        })
    }

    fn send_request(&self, head: &[u8], body: &[u8]) -> UdpipeResult<RawHttpResponse> {
        let mut stream =
            connect_with_timeout(&self.parsed.host, self.parsed.port, self.config.timeout)?;
        stream.set_read_timeout(Some(self.config.timeout))?;
        stream.set_write_timeout(Some(self.config.timeout))?;

        stream.write_all(head)?;
        if !body.is_empty() {
            stream.write_all(body)?;
        }
        stream.flush()?;
        let _ = stream.shutdown(Shutdown::Write);

        read_http_response(&mut stream, self.config.max_response_bytes)
    }
}

#[derive(Deserialize)]
struct ModelsResponseDto {
    models: BTreeMap<String, Vec<String>>,
    default_model: String,
}

#[derive(Deserialize)]
struct ProcessResponseDto {
    model: String,
    #[serde(default)]
    acknowledgements: Vec<String>,
    result: String,
}

struct RawHttpResponse {
    status_code: u16,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

fn ensure_http_ok(resp: &RawHttpResponse) -> UdpipeResult<()> {
    if resp.status_code == 200 {
        return Ok(());
    }
    let detail = String::from_utf8_lossy(&resp.body).trim().to_string();
    let msg = if detail.is_empty() {
        format!("HTTP error status {}", resp.status_code)
    } else {
        format!("HTTP error status {}: {detail}", resp.status_code)
    };
    Err(UdpipeError::Format {
        format: "http".to_string(),
        line: None,
        message: msg,
    })
}

fn connect_with_timeout(host: &str, port: u16, timeout: Duration) -> UdpipeResult<TcpStream> {
    let addrs: Vec<_> = (host, port).to_socket_addrs()?.collect();
    if addrs.is_empty() {
        return Err(UdpipeError::Io {
            path: None,
            message: format!("failed to resolve address '{host}:{port}'"),
        });
    }
    let mut last_err: Option<std::io::Error> = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(err) => last_err = Some(err),
        }
    }
    Err(match last_err {
        Some(err) => err.into(),
        None => UdpipeError::Io {
            path: None,
            message: format!("failed to connect to '{host}:{port}'"),
        },
    })
}

fn read_http_response<R: Read>(
    reader: &mut R,
    max_body_bytes: usize,
) -> UdpipeResult<RawHttpResponse> {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let header_end;

    loop {
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            if pos > DEFAULT_MAX_HEADER_BYTES {
                return Err(UdpipeError::Format {
                    format: "http".to_string(),
                    line: None,
                    message: "HTTP response headers exceed maximum allowed size".to_string(),
                });
            }
            header_end = pos;
            break;
        }
        if raw.len() > DEFAULT_MAX_HEADER_BYTES + 4 {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "HTTP response headers exceed maximum allowed size".to_string(),
            });
        }
        let n = reader.read(&mut buf)?;
        if n == 0 {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "unexpected EOF before end of HTTP response headers".to_string(),
            });
        }
        raw.extend_from_slice(&buf[..n]);
    }

    let header_str = std::str::from_utf8(&raw[..header_end]).map_err(|_| UdpipeError::Format {
        format: "http".to_string(),
        line: None,
        message: "HTTP response headers are not valid UTF-8".to_string(),
    })?;
    let leftover = &raw[header_end + 4..];

    let mut lines = header_str.split("\r\n");
    let status_line = lines.next().ok_or_else(|| UdpipeError::Format {
        format: "http".to_string(),
        line: None,
        message: "empty HTTP response status line".to_string(),
    })?;
    let mut status_parts = status_line.split_whitespace();
    let http_ver = status_parts.next().unwrap_or("");
    let code_str = status_parts.next().unwrap_or("");
    if !http_ver.starts_with("HTTP/1.") {
        return Err(UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: format!("unsupported HTTP response status line '{status_line}'"),
        });
    }
    let status_code = code_str.parse::<u16>().map_err(|_| UdpipeError::Format {
        format: "http".to_string(),
        line: None,
        message: format!("invalid HTTP status code '{code_str}'"),
    })?;

    let mut headers = BTreeMap::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, val)) = line.split_once(':') else {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!("malformed HTTP response header '{line}'"),
            });
        };
        let key = name.trim().to_ascii_lowercase();
        let value = val.trim();

        match key.as_str() {
            "content-encoding" => {
                for token in value.split(',') {
                    let t = token.trim();
                    if !t.is_empty() && !t.eq_ignore_ascii_case("identity") {
                        return Err(UdpipeError::Format {
                            format: "http".to_string(),
                            line: None,
                            message: format!("unsupported HTTP response Content-Encoding '{t}'"),
                        });
                    }
                }
            }
            "transfer-encoding" => {
                let lower = value.to_ascii_lowercase();
                let parts: Vec<&str> = lower
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if parts.last() == Some(&"chunked")
                    && parts[..parts.len() - 1].iter().all(|&p| p == "identity")
                {
                    is_chunked = true;
                } else if !parts.iter().all(|&p| p == "identity") {
                    return Err(UdpipeError::Format {
                        format: "http".to_string(),
                        line: None,
                        message: format!("unsupported HTTP response Transfer-Encoding '{value}'"),
                    });
                }
            }
            "content-length" => {
                let parsed = value.parse::<usize>().map_err(|_| UdpipeError::Format {
                    format: "http".to_string(),
                    line: None,
                    message: format!("invalid HTTP response Content-Length '{value}'"),
                })?;
                content_length = Some(parsed);
            }
            _ => {}
        }

        headers.insert(key, value.to_string());
    }

    let body = if is_chunked {
        read_chunked_response_body(reader, leftover, max_body_bytes)?
    } else if let Some(len) = content_length {
        if len > max_body_bytes {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!(
                    "HTTP response body ({len} bytes) exceeds max_response_bytes ({max_body_bytes})"
                ),
            });
        }
        read_exact_response_body(reader, leftover, len)?
    } else {
        read_eof_response_body(reader, leftover, max_body_bytes)?
    };

    Ok(RawHttpResponse {
        status_code,
        headers,
        body,
    })
}

fn read_exact_response_body<R: Read>(
    reader: &mut R,
    leftover: &[u8],
    content_length: usize,
) -> UdpipeResult<Vec<u8>> {
    let mut body = Vec::with_capacity(content_length.min(64 * 1024));
    let take = leftover.len().min(content_length);
    body.extend_from_slice(&leftover[..take]);
    let mut remaining = content_length - take;
    let mut buf = [0u8; 8192];
    while remaining > 0 {
        let to_read = remaining.min(buf.len());
        let n = reader.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "unexpected EOF before receiving full HTTP response body".to_string(),
            });
        }
        body.extend_from_slice(&buf[..n]);
        remaining -= n;
    }
    Ok(body)
}

fn read_eof_response_body<R: Read>(
    reader: &mut R,
    leftover: &[u8],
    max_body_bytes: usize,
) -> UdpipeResult<Vec<u8>> {
    if leftover.len() > max_body_bytes {
        return Err(UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: format!("HTTP response body exceeds max_response_bytes ({max_body_bytes})"),
        });
    }
    let mut body = leftover.to_vec();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if body.len().saturating_add(n) > max_body_bytes {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!(
                    "HTTP response body exceeds max_response_bytes ({max_body_bytes})"
                ),
            });
        }
        body.extend_from_slice(&buf[..n]);
    }
    Ok(body)
}

fn read_chunked_response_body<R: Read>(
    reader: &mut R,
    leftover: &[u8],
    max_body_bytes: usize,
) -> UdpipeResult<Vec<u8>> {
    let mut buf = leftover.to_vec();
    let mut pos = 0usize;
    let mut body = Vec::new();

    let read_line = |reader: &mut R, buf: &mut Vec<u8>, pos: &mut usize| -> UdpipeResult<String> {
        let mut line = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            while *pos < buf.len() {
                let b = buf[*pos];
                *pos += 1;
                line.push(b);
                if line.len() >= 2 && line[line.len() - 2] == b'\r' && line[line.len() - 1] == b'\n'
                {
                    line.truncate(line.len() - 2);
                    return String::from_utf8(line).map_err(|_| UdpipeError::Format {
                        format: "http".to_string(),
                        line: None,
                        message: "chunked response line is not valid UTF-8".to_string(),
                    });
                }
                if line.len() > DEFAULT_MAX_HEADER_BYTES {
                    return Err(UdpipeError::Format {
                        format: "http".to_string(),
                        line: None,
                        message: "chunked response header line exceeds limit".to_string(),
                    });
                }
            }
            buf.clear();
            *pos = 0;
            let n = reader.read(&mut tmp)?;
            if n == 0 {
                return Err(UdpipeError::Format {
                    format: "http".to_string(),
                    line: None,
                    message: "unexpected EOF inside chunked HTTP response".to_string(),
                });
            }
            buf.extend_from_slice(&tmp[..n]);
        }
    };

    let read_exact = |reader: &mut R,
                      buf: &mut Vec<u8>,
                      pos: &mut usize,
                      dest: &mut Vec<u8>,
                      mut count: usize|
     -> UdpipeResult<()> {
        let mut tmp = [0u8; 8192];
        while count > 0 {
            if *pos < buf.len() {
                let avail = buf.len() - *pos;
                let take = avail.min(count);
                dest.extend_from_slice(&buf[*pos..*pos + take]);
                *pos += take;
                count -= take;
            } else {
                buf.clear();
                *pos = 0;
                let n = reader.read(&mut tmp)?;
                if n == 0 {
                    return Err(UdpipeError::Format {
                        format: "http".to_string(),
                        line: None,
                        message: "unexpected EOF inside chunked HTTP response payload".to_string(),
                    });
                }
                buf.extend_from_slice(&tmp[..n]);
            }
        }
        Ok(())
    };

    loop {
        let size_line = read_line(reader, &mut buf, &mut pos)?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!("invalid chunk size '{hex_part}' in HTTP response"),
            });
        }
        let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|_| UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: "chunk size overflow in HTTP response".to_string(),
        })?;

        if chunk_size == 0 {
            loop {
                let trailer = read_line(reader, &mut buf, &mut pos)?;
                if trailer.is_empty() {
                    break;
                }
            }
            break;
        }

        let new_len = body
            .len()
            .checked_add(chunk_size)
            .ok_or_else(|| UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "chunked HTTP response size overflow".to_string(),
            })?;
        if new_len > max_body_bytes {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!(
                    "chunked HTTP response exceeds max_response_bytes ({max_body_bytes})"
                ),
            });
        }

        read_exact(reader, &mut buf, &mut pos, &mut body, chunk_size)?;
        let mut crlf = Vec::with_capacity(2);
        read_exact(reader, &mut buf, &mut pos, &mut crlf, 2)?;
        if crlf != b"\r\n" {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "missing CRLF after chunk payload in HTTP response".to_string(),
            });
        }
    }

    Ok(body)
}

fn choose_deterministic_boundary(params: &[(&str, &str)]) -> String {
    let base = "----udpipe-rust-boundary";
    let mut candidate = base.to_string();
    let mut suffix = 0u64;
    while params
        .iter()
        .any(|(k, v)| k.contains(&candidate) || v.contains(&candidate))
    {
        suffix += 1;
        candidate = format!("{base}-{suffix}");
    }
    candidate
}

fn encode_multipart(params: &[(&str, &str)], boundary: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, value) in params {
        out.extend_from_slice(b"--");
        out.extend_from_slice(boundary.as_bytes());
        out.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(
            b"\"\r\nContent-Transfer-Encoding: 8bit\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n",
        );
        out.extend_from_slice(value.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"--");
    out.extend_from_slice(boundary.as_bytes());
    out.extend_from_slice(b"--\r\n");
    out
}

fn encode_urlencoded(params: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (idx, (name, value)) in params.iter().enumerate() {
        if idx > 0 {
            out.push('&');
        }
        out.push_str(&percent_encode(name));
        out.push('=');
        out.push_str(&percent_encode(value));
    }
    out
}

fn split_request_into_chunks(
    request: &ProcessRequest,
    max_chunk_bytes: usize,
) -> UdpipeResult<Vec<String>> {
    if request.data.is_empty() {
        return Ok(Vec::new());
    }

    let splitter_format = match request.tokenizer.as_deref() {
        Some(tok_opts) if tok_opts != Pipeline::NONE => {
            let parsed = NamedValues::parse(tok_opts)?;
            if parsed.contains_key("presegmented") {
                new_input_format("generic_tokenizer=presegmented")?
            } else {
                new_input_format("generic_tokenizer")?
            }
        }
        _ => {
            let input_spec = match request.input.as_deref() {
                None | Some("") => "conllu",
                Some(spec) => spec,
            };
            new_input_format(input_spec)?
        }
    };

    let blocks = splitter_format.split_immediate_blocks(&request.data);
    let mut chunks = Vec::new();
    let mut current = String::new();
    for block in blocks {
        if current.is_empty() || current.len().saturating_add(block.len()) <= max_chunk_bytes {
            current.push_str(block);
        } else {
            chunks.push(std::mem::take(&mut current));
            current.push_str(block);
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_client_types_are_send_and_sync() {
        assert_send_sync::<RequestEncoding>();
        assert_send_sync::<ClientConfig>();
        assert_send_sync::<ProcessRequest>();
        assert_send_sync::<ProcessResponse>();
        assert_send_sync::<ModelDescription>();
        assert_send_sync::<ModelsResponse>();
        assert_send_sync::<UdpipeClient>();
    }

    #[test]
    fn parses_http_urls_and_rejects_unsupported_schemes() {
        let v4 = ParsedBaseUrl::parse("http://127.0.0.1:8080/api/").unwrap();
        assert_eq!(v4.host, "127.0.0.1");
        assert_eq!(v4.port, 8080);
        assert_eq!(v4.host_header, "127.0.0.1:8080");
        assert_eq!(v4.endpoint_path("/process"), "/api/process");

        let v6 = ParsedBaseUrl::parse("http://[::1]:9000").unwrap();
        assert_eq!(v6.host, "::1");
        assert_eq!(v6.port, 9000);
        assert_eq!(v6.host_header, "[::1]:9000");
        assert_eq!(v6.endpoint_path("/models"), "/models");

        let default_port = ParsedBaseUrl::parse("http://localhost").unwrap();
        assert_eq!(default_port.port, 80);
        assert_eq!(default_port.host_header, "localhost");

        assert!(matches!(
            UdpipeClient::new(ClientConfig::new("https://example.com")),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            UdpipeClient::new(ClientConfig::new("ftp://example.com")),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            UdpipeClient::new(
                ClientConfig::new("http://127.0.0.1:8080").with_max_response_bytes(0)
            ),
            Err(UdpipeError::InvalidOption(_))
        ));
    }

    #[test]
    fn chooses_deterministic_collision_avoiding_boundary() {
        let b0 = choose_deterministic_boundary(&[("data", "hello")]);
        assert_eq!(b0, "----udpipe-rust-boundary");

        let b1 =
            choose_deterministic_boundary(&[("data", "contains ----udpipe-rust-boundary here")]);
        assert_eq!(b1, "----udpipe-rust-boundary-1");

        let b2 = choose_deterministic_boundary(&[(
            "data",
            "----udpipe-rust-boundary and ----udpipe-rust-boundary-1",
        )]);
        assert_eq!(b2, "----udpipe-rust-boundary-2");
    }

    #[test]
    fn splits_and_greedily_merges_immediate_blocks_without_truncating_oversized_block() {
        // Horizontal format splits line-by-line.
        let req = ProcessRequest::new("a b\nc d\nvery long single line exceeding cap\ne f\n")
            .with_input("horizontal");
        let chunks = split_request_into_chunks(&req, 10).unwrap();
        assert_eq!(
            chunks,
            vec![
                "a b\nc d\n",
                "very long single line exceeding cap\n",
                "e f\n"
            ]
        );

        // Paragraph-based splitting for tokenizer (default).
        let para_req = ProcessRequest::new("P1.\n\nP2.\n\nP3.\n").with_tokenizer("");
        let para_chunks = split_request_into_chunks(&para_req, 10).unwrap();
        assert_eq!(para_chunks, vec!["P1.\n\nP2.\n\n", "P3.\n"]);
    }

    #[test]
    fn decodes_content_length_chunked_eof_and_rejects_gzip_response() {
        // Content-Length
        let mut cur = Cursor::new(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello");
        let r = read_http_response(&mut cur, 1024).unwrap();
        assert_eq!(r.body, b"hello");

        // Chunked
        let mut cur = Cursor::new(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n3\r\n!!!\r\n0\r\n\r\n",
        );
        let r = read_http_response(&mut cur, 1024).unwrap();
        assert_eq!(r.body, b"hi!!!");

        // EOF-delimited
        let mut cur = Cursor::new(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\neof-body");
        let r = read_http_response(&mut cur, 1024).unwrap();
        assert_eq!(r.body, b"eof-body");

        // Reject gzip Content-Encoding
        let mut cur = Cursor::new(
            b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\n\r\nhi",
        );
        assert!(matches!(
            read_http_response(&mut cur, 1024),
            Err(UdpipeError::Format { .. })
        ));

        // Reject response exceeding max_response_bytes
        let mut cur = Cursor::new(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n0123456789");
        assert!(matches!(
            read_http_response(&mut cur, 5),
            Err(UdpipeError::Format { .. })
        ));
    }
}
