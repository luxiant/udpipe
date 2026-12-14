//! Pure safe Rust HTTP/1.1 transport layer (request parser, parameter decoders,
//! and response writer) for `udpipe-resf-server`.
//!
//! Supports `GET`, `POST`, `OPTIONS`, and `HEAD` requests, `Content-Length` and
//! `Transfer-Encoding: chunked` framing, URL query strings,
//! `application/x-www-form-urlencoded`, and `multipart/form-data` bodies with
//! strict header/body size caps and explicit HTTP error mapping.

// DD:DQ-14 — Mark extensible HTTP config, request, and response types #[non_exhaustive].
// DD:DQ-75 — Implement pure safe Rust HTTP/1.1 parser, multipart/form decoder, and response writer.
// DD:DQ-78 — Enforce plain-text CORS error responses, 400/413/415 status mapping, multipart CTE validation, and POST-over-query precedence.
// DD:F-1 — Reject oversized headers/bodies, unsupported encodings, malformed boundaries, and invalid UTF-8 explicitly.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};

use udpipe_resf::{UdpipeError, UdpipeResult};

/// Default maximum total size (in bytes) of the HTTP request line and headers (`64 KiB`).
pub const DEFAULT_MAX_HEADER_BYTES: usize = 64 * 1024;

/// Default maximum size (in bytes) of an HTTP request body (`64 MiB`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// HTTP request method parsed from the request line.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HttpMethod {
    /// `GET`
    Get,
    /// `POST`
    Post,
    /// `OPTIONS`
    Options,
    /// `HEAD`
    Head,
    /// Any other syntactically valid HTTP method token (rejected with `405`).
    Other(String),
}

impl HttpMethod {
    /// Returns the uppercase ASCII wire token for this method.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Options => "OPTIONS",
            Self::Head => "HEAD",
            Self::Other(token) => token.as_str(),
        }
    }

    fn parse(token: &str) -> Result<Self, HttpError> {
        if token.is_empty() || !token.bytes().all(is_http_tchar) {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                "invalid HTTP method token",
            ));
        }
        Ok(match token {
            "GET" => Self::Get,
            "POST" => Self::Post,
            "OPTIONS" => Self::Options,
            "HEAD" => Self::Head,
            other => Self::Other(other.to_string()),
        })
    }
}

/// HTTP response status codes emitted by `udpipe-resf-server`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpStatus {
    /// `200 OK`
    Ok,
    /// `204 No Content`
    NoContent,
    /// `400 Bad Request`
    BadRequest,
    /// `404 Not Found`
    NotFound,
    /// `405 Method Not Allowed`
    MethodNotAllowed,
    /// `413 Payload Too Large`
    PayloadTooLarge,
    /// `415 Unsupported Media Type`
    UnsupportedMediaType,
    /// `500 Internal Server Error`
    InternalServerError,
    /// `503 Service Unavailable`
    ServiceUnavailable,
}

impl HttpStatus {
    /// Returns the numeric 3-digit HTTP status code.
    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::Ok => 200,
            Self::NoContent => 204,
            Self::BadRequest => 400,
            Self::NotFound => 404,
            Self::MethodNotAllowed => 405,
            Self::PayloadTooLarge => 413,
            Self::UnsupportedMediaType => 415,
            Self::InternalServerError => 500,
            Self::ServiceUnavailable => 503,
        }
    }

    /// Returns the standard HTTP/1.1 reason phrase for this status code.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::Ok => "OK",
            Self::NoContent => "No Content",
            Self::BadRequest => "Bad Request",
            Self::NotFound => "Not Found",
            Self::MethodNotAllowed => "Method Not Allowed",
            Self::PayloadTooLarge => "Payload Too Large",
            Self::UnsupportedMediaType => "Unsupported Media Type",
            Self::InternalServerError => "Internal Server Error",
            Self::ServiceUnavailable => "Service Unavailable",
        }
    }
}

/// Request parsing size limits enforced by the HTTP/1.1 parser.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HttpLimits {
    /// Maximum total bytes permitted for the request line and headers (excluding `\r\n\r\n`).
    pub max_header_bytes: usize,
    /// Maximum decoded request body size in bytes.
    pub max_body_bytes: usize,
}

impl Default for HttpLimits {
    fn default() -> Self {
        Self {
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

impl HttpLimits {
    /// Creates default [`HttpLimits`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides `max_header_bytes`.
    #[must_use]
    pub const fn with_max_header_bytes(mut self, max_header_bytes: usize) -> Self {
        self.max_header_bytes = max_header_bytes;
        self
    }

    /// Overrides `max_body_bytes`.
    #[must_use]
    pub const fn with_max_body_bytes(mut self, max_body_bytes: usize) -> Self {
        self.max_body_bytes = max_body_bytes;
        self
    }
}

/// Case-insensitive HTTP header map stored in deterministic [`BTreeMap`] order.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HttpHeaders {
    inner: BTreeMap<String, Vec<String>>,
}

impl HttpHeaders {
    /// Creates an empty [`HttpHeaders`] collection.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: BTreeMap::new(),
        }
    }

    /// Appends a header value under its ASCII-lowercased key.
    pub fn append(&mut self, name: impl AsRef<str>, value: impl Into<String>) {
        let key = name.as_ref().to_ascii_lowercase();
        self.inner.entry(key).or_default().push(value.into());
    }

    /// Replaces any existing values for `name` with a single value.
    pub fn set(&mut self, name: impl AsRef<str>, value: impl Into<String>) {
        let key = name.as_ref().to_ascii_lowercase();
        self.inner.insert(key, vec![value.into()]);
    }

    /// Returns the first value recorded for `name` (ASCII case-insensitive).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        let key = name.to_ascii_lowercase();
        self.inner
            .get(&key)
            .and_then(|vals| vals.first())
            .map(String::as_str)
    }

    /// Returns all values recorded for `name` (ASCII case-insensitive).
    #[must_use]
    pub fn get_all(&self, name: &str) -> Option<&[String]> {
        let key = name.to_ascii_lowercase();
        self.inner.get(&key).map(Vec::as_slice)
    }

    /// Iterates over all `(lowercase_name, values)` entries in deterministic order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[String])> {
        self.inner.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }
}

/// Parsed HTTP/1.1 request.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    /// HTTP method (`GET`, `POST`, `OPTIONS`, `HEAD`, or `Other`).
    pub method: HttpMethod,
    /// Raw request target as received on the wire (e.g. `"/process?model=en"`).
    pub target: String,
    /// Path component before `?`.
    pub path: String,
    /// Optional raw query component after `?`.
    pub query: Option<String>,
    /// HTTP protocol version token (`"HTTP/1.1"` or `"HTTP/1.0"`).
    pub version: String,
    /// Parsed request headers.
    pub headers: HttpHeaders,
    /// Decoded request body bytes (de-chunked when `Transfer-Encoding: chunked`).
    pub body: Vec<u8>,
}

/// HTTP/1.1 response ready to serialize to a stream.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    /// HTTP status code.
    pub status: HttpStatus,
    /// Response headers in wire order.
    pub headers: Vec<(String, String)>,
    /// Response body bytes.
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Creates a new [`HttpResponse`] with `status` and empty headers/body.
    #[must_use]
    pub fn new(status: HttpStatus) -> Self {
        Self {
            status,
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    /// Creates a `200 OK` JSON response with CORS and `Connection: close` headers.
    #[must_use]
    pub fn json(status: HttpStatus, body: Vec<u8>) -> Self {
        Self {
            status,
            headers: vec![
                (
                    "Content-Type".to_string(),
                    "application/json; charset=utf-8".to_string(),
                ),
                ("Access-Control-Allow-Origin".to_string(), "*".to_string()),
                ("Connection".to_string(), "close".to_string()),
            ],
            body,
        }
    }

    /// Creates a plain-text UTF-8 error response with CORS and `Connection: close` headers.
    #[must_use]
    pub fn plain_error(status: HttpStatus, message: impl Into<String>) -> Self {
        let mut text = message.into();
        if !text.ends_with('\n') {
            text.push('\n');
        }
        Self {
            status,
            headers: vec![
                (
                    "Content-Type".to_string(),
                    "text/plain; charset=utf-8".to_string(),
                ),
                ("Access-Control-Allow-Origin".to_string(), "*".to_string()),
                ("Connection".to_string(), "close".to_string()),
            ],
            body: text.into_bytes(),
        }
    }

    /// Creates a `204 No Content` CORS preflight response.
    #[must_use]
    pub fn cors_preflight(allow_methods: &str) -> Self {
        Self {
            status: HttpStatus::NoContent,
            headers: vec![
                ("Access-Control-Allow-Origin".to_string(), "*".to_string()),
                (
                    "Access-Control-Allow-Methods".to_string(),
                    allow_methods.to_string(),
                ),
                (
                    "Access-Control-Allow-Headers".to_string(),
                    "Content-Type".to_string(),
                ),
                ("Connection".to_string(), "close".to_string()),
            ],
            body: Vec::new(),
        }
    }

    /// Appends a header `(name, value)` pair to the response.
    #[must_use]
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Serializes this response to `writer` in HTTP/1.1 wire format.
    ///
    /// When `omit_body` is `true` (used for `HEAD` requests), `Content-Length` is
    /// still emitted for responses other than `204 No Content`, while the body
    /// payload is omitted.
    pub fn write_to(&self, writer: &mut dyn Write, omit_body: bool) -> UdpipeResult<()> {
        let mut head = String::new();
        head.push_str("HTTP/1.1 ");
        head.push_str(&self.status.code().to_string());
        head.push(' ');
        head.push_str(self.status.reason());
        head.push_str("\r\n");

        let mut has_content_length = false;
        for (name, value) in &self.headers {
            if name.eq_ignore_ascii_case("content-length") {
                has_content_length = true;
            }
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }

        if self.status != HttpStatus::NoContent && !has_content_length {
            head.push_str("Content-Length: ");
            head.push_str(&self.body.len().to_string());
            head.push_str("\r\n");
        }

        head.push_str("\r\n");
        writer.write_all(head.as_bytes())?;
        if !omit_body && self.status != HttpStatus::NoContent && !self.body.is_empty() {
            writer.write_all(&self.body)?;
        }
        writer.flush()?;
        Ok(())
    }
}

/// Structured HTTP protocol parsing or validation error mapped to an [`HttpStatus`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HttpError {
    pub(crate) status: HttpStatus,
    pub(crate) message: String,
}

impl HttpError {
    pub(crate) fn new(status: HttpStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {}: {}",
            self.status.code(),
            self.status.reason(),
            self.message
        )
    }
}

/// Outcome of reading a single HTTP/1.1 request from a stream.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ReadRequestResult {
    /// Successfully parsed request.
    Request(HttpRequest),
    /// Peer closed the connection before sending any bytes.
    Eof,
    /// Protocol or limit violation that should be answered with an HTTP error response.
    HttpError(HttpError),
    /// Underlying socket/stream I/O failure.
    IoError(String),
}

/// Reads and parses a single HTTP/1.1 request from `reader` enforcing `limits`.
pub(crate) fn read_http_request(reader: &mut dyn Read, limits: HttpLimits) -> ReadRequestResult {
    let header_cap = limits.max_header_bytes.saturating_add(4);
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end;

    loop {
        if let Some(pos) = find_crlf_crlf(&raw) {
            if pos > limits.max_header_bytes {
                return ReadRequestResult::HttpError(HttpError::new(
                    HttpStatus::PayloadTooLarge,
                    format!(
                        "request headers exceed maximum allowed size of {} bytes",
                        limits.max_header_bytes
                    ),
                ));
            }
            header_end = pos;
            break;
        }

        if raw.len() > header_cap {
            return ReadRequestResult::HttpError(HttpError::new(
                HttpStatus::PayloadTooLarge,
                format!(
                    "request headers exceed maximum allowed size of {} bytes",
                    limits.max_header_bytes
                ),
            ));
        }

        let remaining = (header_cap + 1).saturating_sub(raw.len());
        let to_read = remaining.min(chunk.len()).max(1);
        match reader.read(&mut chunk[..to_read]) {
            Ok(0) => {
                if raw.is_empty() {
                    return ReadRequestResult::Eof;
                }
                return ReadRequestResult::HttpError(HttpError::new(
                    HttpStatus::BadRequest,
                    "unexpected EOF while reading HTTP request headers",
                ));
            }
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(err) => return ReadRequestResult::IoError(err.to_string()),
        }
    }

    let header_bytes = &raw[..header_end];
    let leftover = &raw[header_end + 4..];

    let parsed_head = match parse_request_head(header_bytes) {
        Ok(head) => head,
        Err(err) => return ReadRequestResult::HttpError(err),
    };

    if let Err(err) = validate_content_encoding(&parsed_head.headers) {
        return ReadRequestResult::HttpError(err);
    }

    let body = match read_request_body(reader, leftover, &parsed_head.headers, limits) {
        Ok(body) => body,
        Err(BodyReadError::Http(err)) => return ReadRequestResult::HttpError(err),
        Err(BodyReadError::Io(msg)) => return ReadRequestResult::IoError(msg),
    };

    ReadRequestResult::Request(HttpRequest {
        method: parsed_head.method,
        target: parsed_head.target,
        path: parsed_head.path,
        query: parsed_head.query,
        version: parsed_head.version,
        headers: parsed_head.headers,
        body,
    })
}

/// Parses an HTTP/1.1 request directly from a complete in-memory byte slice.
pub fn parse_http_request_bytes(bytes: &[u8], limits: HttpLimits) -> UdpipeResult<HttpRequest> {
    let mut cursor = bytes;
    match read_http_request(&mut cursor, limits) {
        ReadRequestResult::Request(req) => Ok(req),
        ReadRequestResult::Eof => Err(UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: "empty HTTP request".to_string(),
        }),
        ReadRequestResult::HttpError(err) => Err(UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: err.to_string(),
        }),
        ReadRequestResult::IoError(msg) => Err(UdpipeError::Io {
            path: None,
            message: msg,
        }),
    }
}

struct ParsedHead {
    method: HttpMethod,
    target: String,
    path: String,
    query: Option<String>,
    version: String,
    headers: HttpHeaders,
}

fn parse_request_head(header_bytes: &[u8]) -> Result<ParsedHead, HttpError> {
    let header_str = std::str::from_utf8(header_bytes).map_err(|_| {
        HttpError::new(
            HttpStatus::BadRequest,
            "HTTP request headers must be valid UTF-8",
        )
    })?;

    let mut lines = header_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpError::new(HttpStatus::BadRequest, "missing HTTP request line"))?;

    if request_line.contains('\r') || request_line.contains('\n') {
        return Err(HttpError::new(
            HttpStatus::BadRequest,
            "malformed line ending in HTTP request line",
        ));
    }

    let mut parts = request_line.split(' ');
    let method_str = parts.next().unwrap_or("");
    let target_str = parts.next().unwrap_or("");
    let version_str = parts.next().unwrap_or("");
    if parts.next().is_some()
        || method_str.is_empty()
        || target_str.is_empty()
        || version_str.is_empty()
    {
        return Err(HttpError::new(
            HttpStatus::BadRequest,
            "malformed HTTP request line",
        ));
    }

    let method = HttpMethod::parse(method_str)?;
    if version_str != "HTTP/1.1" && version_str != "HTTP/1.0" {
        return Err(HttpError::new(
            HttpStatus::BadRequest,
            format!("unsupported HTTP version '{version_str}'"),
        ));
    }

    if !target_str.starts_with('/') || target_str.bytes().any(|b| b <= 0x20 || b == 0x7F) {
        return Err(HttpError::new(
            HttpStatus::BadRequest,
            format!("invalid HTTP request target '{target_str}'"),
        ));
    }

    let (path, query) = match target_str.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q.to_string())),
        None => (target_str.to_string(), None),
    };

    let mut headers = HttpHeaders::new();
    for line in lines {
        if line.is_empty() {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                "unexpected empty line in HTTP headers",
            ));
        }
        if line.contains('\r') || line.contains('\n') {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                "bare CR or LF in HTTP header",
            ));
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                "malformed HTTP header missing ':'",
            ));
        };
        if name.is_empty() || !name.bytes().all(is_http_tchar) {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                format!("invalid HTTP header name '{name}'"),
            ));
        }
        headers.append(name, value.trim().to_string());
    }

    Ok(ParsedHead {
        method,
        target: target_str.to_string(),
        path,
        query,
        version: version_str.to_string(),
        headers,
    })
}

fn validate_content_encoding(headers: &HttpHeaders) -> Result<(), HttpError> {
    let Some(values) = headers.get_all("content-encoding") else {
        return Ok(());
    };
    for raw in values {
        for token in raw.split(',') {
            let trimmed = token.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !trimmed.eq_ignore_ascii_case("identity") {
                return Err(HttpError::new(
                    HttpStatus::UnsupportedMediaType,
                    format!("unsupported Content-Encoding '{trimmed}'"),
                ));
            }
        }
    }
    Ok(())
}

enum BodyReadError {
    Http(HttpError),
    Io(String),
}

fn read_request_body(
    reader: &mut dyn Read,
    leftover: &[u8],
    headers: &HttpHeaders,
    limits: HttpLimits,
) -> Result<Vec<u8>, BodyReadError> {
    let has_te = headers.get_all("transfer-encoding").is_some();
    let has_cl = headers.get_all("content-length").is_some();

    if has_te && has_cl {
        return Err(BodyReadError::Http(HttpError::new(
            HttpStatus::BadRequest,
            "request must not specify both Transfer-Encoding and Content-Length",
        )));
    }

    if let Some(te_values) = headers.get_all("transfer-encoding") {
        let mut codings: Vec<String> = Vec::new();
        for raw in te_values {
            for part in raw.split(',') {
                let trimmed = part.trim().to_ascii_lowercase();
                if !trimmed.is_empty() {
                    codings.push(trimmed);
                }
            }
        }
        let is_chunked_only = !codings.is_empty()
            && codings.last().map(String::as_str) == Some("chunked")
            && codings[..codings.len() - 1].iter().all(|c| c == "identity");
        if !is_chunked_only {
            return Err(BodyReadError::Http(HttpError::new(
                HttpStatus::BadRequest,
                "unsupported Transfer-Encoding header",
            )));
        }
        return read_chunked_body(reader, leftover, limits);
    }

    if let Some(cl_values) = headers.get_all("content-length") {
        let mut parsed_len: Option<usize> = None;
        for raw in cl_values {
            for part in raw.split(',') {
                let trimmed = part.trim();
                if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(BodyReadError::Http(HttpError::new(
                        HttpStatus::BadRequest,
                        format!("invalid Content-Length '{trimmed}'"),
                    )));
                }
                let len = trimmed.parse::<usize>().map_err(|_| {
                    BodyReadError::Http(HttpError::new(
                        HttpStatus::PayloadTooLarge,
                        "Content-Length exceeds supported size",
                    ))
                })?;
                if let Some(prev) = parsed_len {
                    if prev != len {
                        return Err(BodyReadError::Http(HttpError::new(
                            HttpStatus::BadRequest,
                            "conflicting Content-Length headers",
                        )));
                    }
                } else {
                    parsed_len = Some(len);
                }
            }
        }
        let content_length = parsed_len.ok_or_else(|| {
            BodyReadError::Http(HttpError::new(
                HttpStatus::BadRequest,
                "empty Content-Length header",
            ))
        })?;
        if content_length > limits.max_body_bytes {
            return Err(BodyReadError::Http(HttpError::new(
                HttpStatus::PayloadTooLarge,
                format!(
                    "request body of {content_length} bytes exceeds maximum allowed size of {} bytes",
                    limits.max_body_bytes
                ),
            )));
        }
        return read_exact_body(reader, leftover, content_length);
    }

    Ok(Vec::new())
}

fn read_exact_body(
    reader: &mut dyn Read,
    leftover: &[u8],
    content_length: usize,
) -> Result<Vec<u8>, BodyReadError> {
    let mut body = Vec::with_capacity(content_length.min(64 * 1024));
    let take_from_leftover = leftover.len().min(content_length);
    body.extend_from_slice(&leftover[..take_from_leftover]);

    let mut remaining = content_length - take_from_leftover;
    let mut buf = [0u8; 8192];
    while remaining > 0 {
        let to_read = remaining.min(buf.len());
        match reader.read(&mut buf[..to_read]) {
            Ok(0) => {
                return Err(BodyReadError::Http(HttpError::new(
                    HttpStatus::BadRequest,
                    "unexpected EOF before reading full Content-Length body",
                )));
            }
            Ok(n) => {
                body.extend_from_slice(&buf[..n]);
                remaining -= n;
            }
            Err(err) => return Err(BodyReadError::Io(err.to_string())),
        }
    }
    Ok(body)
}

struct StreamCursor<'a> {
    reader: &'a mut dyn Read,
    buf: Vec<u8>,
    pos: usize,
}

impl<'a> StreamCursor<'a> {
    fn new(reader: &'a mut dyn Read, leftover: &[u8]) -> Self {
        Self {
            reader,
            buf: leftover.to_vec(),
            pos: 0,
        }
    }

    fn read_crlf_line(&mut self, max_line_bytes: usize) -> Result<Vec<u8>, BodyReadError> {
        let mut line = Vec::new();
        loop {
            while self.pos < self.buf.len() {
                let b = self.buf[self.pos];
                self.pos += 1;
                line.push(b);
                if line.len() >= 2 && line[line.len() - 2] == b'\r' && line[line.len() - 1] == b'\n'
                {
                    line.truncate(line.len() - 2);
                    return Ok(line);
                }
                if line.len() > max_line_bytes + 2 {
                    return Err(BodyReadError::Http(HttpError::new(
                        HttpStatus::PayloadTooLarge,
                        "chunk header or trailer line exceeds header size limit",
                    )));
                }
            }
            if !self.refill()? {
                return Err(BodyReadError::Http(HttpError::new(
                    HttpStatus::BadRequest,
                    "unexpected EOF inside chunked request body",
                )));
            }
        }
    }

    fn read_exact_into(
        &mut self,
        dest: &mut Vec<u8>,
        mut count: usize,
    ) -> Result<(), BodyReadError> {
        while count > 0 {
            if self.pos < self.buf.len() {
                let avail = self.buf.len() - self.pos;
                let take = avail.min(count);
                dest.extend_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
                count -= take;
            } else if !self.refill()? {
                return Err(BodyReadError::Http(HttpError::new(
                    HttpStatus::BadRequest,
                    "unexpected EOF inside chunk payload",
                )));
            }
        }
        Ok(())
    }

    fn expect_crlf(&mut self) -> Result<(), BodyReadError> {
        let mut crlf = Vec::with_capacity(2);
        self.read_exact_into(&mut crlf, 2)?;
        if crlf != b"\r\n" {
            return Err(BodyReadError::Http(HttpError::new(
                HttpStatus::BadRequest,
                "missing CRLF delimiter after chunk payload",
            )));
        }
        Ok(())
    }

    fn refill(&mut self) -> Result<bool, BodyReadError> {
        self.buf.clear();
        self.pos = 0;
        let mut tmp = [0u8; 8192];
        match self.reader.read(&mut tmp) {
            Ok(0) => Ok(false),
            Ok(n) => {
                self.buf.extend_from_slice(&tmp[..n]);
                Ok(true)
            }
            Err(err) => Err(BodyReadError::Io(err.to_string())),
        }
    }
}

fn read_chunked_body(
    reader: &mut dyn Read,
    leftover: &[u8],
    limits: HttpLimits,
) -> Result<Vec<u8>, BodyReadError> {
    let mut cursor = StreamCursor::new(reader, leftover);
    let mut body = Vec::new();
    let max_line = limits.max_header_bytes.max(64);

    loop {
        let size_line_bytes = cursor.read_crlf_line(max_line)?;
        let size_line = std::str::from_utf8(&size_line_bytes).map_err(|_| {
            BodyReadError::Http(HttpError::new(
                HttpStatus::BadRequest,
                "chunk size line must be valid UTF-8",
            ))
        })?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(BodyReadError::Http(HttpError::new(
                HttpStatus::BadRequest,
                format!("invalid chunk size '{hex_part}'"),
            )));
        }
        let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|_| {
            BodyReadError::Http(HttpError::new(
                HttpStatus::PayloadTooLarge,
                "chunk size exceeds supported limit",
            ))
        })?;

        if chunk_size == 0 {
            // Consume optional trailer lines until empty line.
            let mut trailer_bytes = 0usize;
            loop {
                let trailer = cursor.read_crlf_line(max_line)?;
                if trailer.is_empty() {
                    break;
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len() + 2);
                if trailer_bytes > limits.max_header_bytes {
                    return Err(BodyReadError::Http(HttpError::new(
                        HttpStatus::PayloadTooLarge,
                        "chunked trailer section exceeds maximum header size",
                    )));
                }
            }
            break;
        }

        let new_len = body.len().checked_add(chunk_size).ok_or_else(|| {
            BodyReadError::Http(HttpError::new(
                HttpStatus::PayloadTooLarge,
                "chunked body size overflow",
            ))
        })?;
        if new_len > limits.max_body_bytes {
            return Err(BodyReadError::Http(HttpError::new(
                HttpStatus::PayloadTooLarge,
                format!(
                    "chunked request body exceeds maximum allowed size of {} bytes",
                    limits.max_body_bytes
                ),
            )));
        }

        cursor.read_exact_into(&mut body, chunk_size)?;
        cursor.expect_crlf()?;
    }

    Ok(body)
}

/// Extracts request parameters from query string and, for `POST` requests,
/// from `application/x-www-form-urlencoded` or `multipart/form-data` bodies.
///
/// On `POST`, body parameters take precedence over identical query keys.
pub(crate) fn extract_request_params(
    req: &HttpRequest,
) -> Result<BTreeMap<String, String>, HttpError> {
    let mut params = BTreeMap::new();
    if let Some(query) = &req.query {
        let query_params = parse_urlencoded(query.as_bytes())?;
        params.extend(query_params);
    }

    if req.method == HttpMethod::Post && !req.body.is_empty() {
        let raw_ct = req.headers.get("content-type").ok_or_else(|| {
            HttpError::new(
                HttpStatus::UnsupportedMediaType,
                "POST request with non-empty body requires Content-Type header",
            )
        })?;
        let media_type = raw_ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        let body_params = match media_type.as_str() {
            "application/x-www-form-urlencoded" => parse_urlencoded(&req.body)?,
            "multipart/form-data" => parse_multipart_form_data(raw_ct, &req.body)?,
            other => {
                return Err(HttpError::new(
                    HttpStatus::UnsupportedMediaType,
                    format!("unsupported POST Content-Type '{other}'"),
                ));
            }
        };

        // POST body parameters override identical query string keys.
        params.extend(body_params);
    }

    Ok(params)
}

/// Decodes a query string or `application/x-www-form-urlencoded` payload into a deterministic map.
pub(crate) fn parse_urlencoded(bytes: &[u8]) -> Result<BTreeMap<String, String>, HttpError> {
    let text = std::str::from_utf8(bytes).map_err(|_| {
        HttpError::new(
            HttpStatus::BadRequest,
            "URL-encoded payload must be valid UTF-8",
        )
    })?;
    let mut map = BTreeMap::new();
    for pair in text.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        let key = percent_decode(raw_k, true)?;
        let value = percent_decode(raw_v, true)?;
        map.insert(key, value);
    }
    Ok(map)
}

/// Percent-decodes a query or form-urlencoded component with strict UTF-8 validation.
pub(crate) fn percent_decode(input: &str, plus_as_space: bool) -> Result<String, HttpError> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' if plus_as_space => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err(HttpError::new(
                        HttpStatus::BadRequest,
                        "truncated percent-encoding escape",
                    ));
                }
                let hi = decode_hex_nibble(bytes[i + 1]).ok_or_else(|| {
                    HttpError::new(
                        HttpStatus::BadRequest,
                        "invalid hex digit in percent-encoding escape",
                    )
                })?;
                let lo = decode_hex_nibble(bytes[i + 2]).ok_or_else(|| {
                    HttpError::new(
                        HttpStatus::BadRequest,
                        "invalid hex digit in percent-encoding escape",
                    )
                })?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| {
        HttpError::new(
            HttpStatus::BadRequest,
            "percent-decoded string is not valid UTF-8",
        )
    })
}

/// Percent-encodes `input` for URL query strings and `application/x-www-form-urlencoded` bodies.
pub(crate) fn percent_encode(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Parses a `multipart/form-data` payload strictly validating boundaries, part headers,
/// `Content-Transfer-Encoding`, and UTF-8 part payloads.
pub(crate) fn parse_multipart_form_data(
    content_type: &str,
    body: &[u8],
) -> Result<BTreeMap<String, String>, HttpError> {
    let boundary = extract_header_param(content_type, "boundary")?.ok_or_else(|| {
        HttpError::new(
            HttpStatus::BadRequest,
            "multipart/form-data Content-Type missing boundary parameter",
        )
    })?;
    if boundary.is_empty() || boundary.contains('\r') || boundary.contains('\n') {
        return Err(HttpError::new(
            HttpStatus::BadRequest,
            "invalid empty or multiline multipart boundary",
        ));
    }

    let open_marker = format!("--{boundary}").into_bytes();
    let delim_marker = format!("\r\n--{boundary}").into_bytes();

    // Locate the first boundary delimiter.
    let mut pos = if body.starts_with(&open_marker) {
        open_marker.len()
    } else if let Some(idx) = find_subslice(body, &delim_marker) {
        idx + delim_marker.len()
    } else {
        return Err(HttpError::new(
            HttpStatus::BadRequest,
            "multipart/form-data body missing opening boundary",
        ));
    };

    let mut params = BTreeMap::new();

    loop {
        if pos + 2 <= body.len() && &body[pos..pos + 2] == b"--" {
            // Closing boundary reached.
            break;
        }
        if pos + 2 > body.len() || &body[pos..pos + 2] != b"\r\n" {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                "malformed multipart boundary delimiter",
            ));
        }
        pos += 2;

        let part_slice = &body[pos..];
        let header_rel_end = find_crlf_crlf(part_slice).ok_or_else(|| {
            HttpError::new(
                HttpStatus::BadRequest,
                "multipart part missing header/body CRLFCRLF separator",
            )
        })?;
        let part_header_bytes = &part_slice[..header_rel_end];
        let part_headers = parse_part_headers(part_header_bytes)?;

        // Validate Content-Transfer-Encoding: only 7bit, 8bit, binary allowed.
        if let Some(cte) = part_headers.get("content-transfer-encoding") {
            let norm = cte.trim().to_ascii_lowercase();
            if norm != "7bit" && norm != "8bit" && norm != "binary" {
                return Err(HttpError::new(
                    HttpStatus::UnsupportedMediaType,
                    format!("unsupported multipart Content-Transfer-Encoding '{cte}'"),
                ));
            }
        }

        let cd = part_headers.get("content-disposition").ok_or_else(|| {
            HttpError::new(
                HttpStatus::BadRequest,
                "multipart part missing Content-Disposition header",
            )
        })?;
        let cd_type = cd.split(';').next().unwrap_or("").trim();
        if !cd_type.eq_ignore_ascii_case("form-data") {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                format!("unsupported multipart Content-Disposition '{cd_type}'"),
            ));
        }
        let name = extract_header_param(cd, "name")?.ok_or_else(|| {
            HttpError::new(
                HttpStatus::BadRequest,
                "multipart Content-Disposition missing 'name' parameter",
            )
        })?;

        let data_start = pos + header_rel_end + 4;
        let next_delim_rel =
            find_subslice(&body[data_start..], &delim_marker).ok_or_else(|| {
                HttpError::new(
                    HttpStatus::BadRequest,
                    "unterminated multipart part missing closing boundary",
                )
            })?;
        let data_bytes = &body[data_start..data_start + next_delim_rel];
        let value = std::str::from_utf8(data_bytes)
            .map_err(|_| {
                HttpError::new(
                    HttpStatus::BadRequest,
                    format!("multipart field '{name}' contains invalid UTF-8"),
                )
            })?
            .to_string();
        params.insert(name, value);

        pos = data_start + next_delim_rel + delim_marker.len();
    }

    Ok(params)
}

fn parse_part_headers(bytes: &[u8]) -> Result<HttpHeaders, HttpError> {
    let text = std::str::from_utf8(bytes).map_err(|_| {
        HttpError::new(
            HttpStatus::BadRequest,
            "multipart part headers must be valid UTF-8",
        )
    })?;
    let mut headers = HttpHeaders::new();
    for line in text.split("\r\n") {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                "malformed multipart part header missing ':'",
            ));
        };
        if name.is_empty() || !name.bytes().all(is_http_tchar) {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                format!("invalid multipart part header name '{name}'"),
            ));
        }
        headers.append(name, value.trim().to_string());
    }
    Ok(headers)
}

fn extract_header_param(header_value: &str, target_key: &str) -> Result<Option<String>, HttpError> {
    let bytes = header_value.as_bytes();
    let mut i = 0usize;

    // Skip primary value up to first ';' outside quotes.
    while i < bytes.len() && bytes[i] != b';' {
        i += 1;
    }

    while i < bytes.len() {
        if bytes[i] == b';' {
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && bytes[i] != b';' {
            i += 1;
        }
        let key = header_value[key_start..i].trim();
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }

        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1; // skip opening '"'
            let mut unescaped = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'\\' {
                    if i + 1 >= bytes.len() {
                        return Err(HttpError::new(
                            HttpStatus::BadRequest,
                            "unterminated escape in quoted header parameter",
                        ));
                    }
                    let tail = &header_value[i + 1..];
                    let Some(ch) = tail.chars().next() else {
                        return Err(HttpError::new(
                            HttpStatus::BadRequest,
                            "unterminated escape in quoted header parameter",
                        ));
                    };
                    unescaped.push(ch);
                    i += 1 + ch.len_utf8();
                } else if b == b'"' {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    let tail = &header_value[i..];
                    let Some(ch) = tail.chars().next() else {
                        break;
                    };
                    unescaped.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(HttpError::new(
                    HttpStatus::BadRequest,
                    "unterminated quoted header parameter",
                ));
            }
            while i < bytes.len() && bytes[i] != b';' {
                i += 1;
            }
            unescaped
        } else {
            let val_start = i;
            while i < bytes.len() && bytes[i] != b';' {
                i += 1;
            }
            header_value[val_start..i].trim().to_string()
        };

        if key.eq_ignore_ascii_case(target_key) {
            return Ok(Some(val));
        }
    }

    Ok(None)
}

fn find_crlf_crlf(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|w| w == b"\r\n\r\n")
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SlowReader<'a> {
        data: &'a [u8],
        step: usize,
        pos: usize,
    }

    impl<'a> SlowReader<'a> {
        fn new(data: &'a [u8], step: usize) -> Self {
            Self {
                data,
                step: step.max(1),
                pos: 0,
            }
        }
    }

    impl Read for SlowReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let n = (self.data.len() - self.pos).min(self.step).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn parses_get_query_and_post_urlencoded_with_post_precedence() {
        let raw = concat!(
            "POST /process?model=from-query&tokenizer&data=old HTTP/1.1\r\n",
            "Host: localhost\r\n",
            "Content-Type: application/x-www-form-urlencoded; charset=utf-8\r\n",
            "Content-Length: 35\r\n",
            "\r\n",
            "model=from-body&data=Hello+world%21"
        );
        let req = parse_http_request_bytes(raw.as_bytes(), HttpLimits::default()).unwrap();
        assert_eq!(req.method, HttpMethod::Post);
        assert_eq!(req.path, "/process");
        let params = extract_request_params(&req).unwrap();
        assert_eq!(params.get("model").map(String::as_str), Some("from-body"));
        assert_eq!(params.get("tokenizer").map(String::as_str), Some(""));
        assert_eq!(params.get("data").map(String::as_str), Some("Hello world!"));
    }

    #[test]
    fn parses_split_chunked_multipart_with_quoted_boundary() {
        let boundary = "abc=123:xyz";
        let mp_body = format!(
            "--{boundary}\r\n\
             Content-Disposition: form-data; name=\"model\"\r\n\
             Content-Transfer-Encoding: 8bit\r\n\
             \r\n\
             en-ewt\r\n\
             --{boundary}\r\n\
             Content-Disposition: form-data; name=\"data\"\r\n\
             Content-Type: text/plain; charset=utf-8\r\n\
             \r\n\
             Ahoj světe!\r\n\
             --{boundary}--\r\n"
        );
        let mp_bytes = mp_body.as_bytes();
        let split = mp_bytes.len() / 2;
        let chunked = format!(
            "{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            split,
            std::str::from_utf8(&mp_bytes[..split]).unwrap(),
            mp_bytes.len() - split,
            std::str::from_utf8(&mp_bytes[split..]).unwrap()
        );
        let raw = format!(
            "POST /process HTTP/1.1\r\n\
             Host: localhost\r\n\
             Transfer-Encoding: chunked\r\n\
             Content-Type: multipart/form-data; boundary=\"{boundary}\"\r\n\
             \r\n\
             {chunked}"
        );

        let mut slow = SlowReader::new(raw.as_bytes(), 7);
        let req = match read_http_request(&mut slow, HttpLimits::default()) {
            ReadRequestResult::Request(r) => r,
            other => panic!("expected parsed request, got {other:?}"),
        };
        let params = extract_request_params(&req).unwrap();
        assert_eq!(params.get("model").map(String::as_str), Some("en-ewt"));
        assert_eq!(params.get("data").map(String::as_str), Some("Ahoj světe!"));
    }

    #[test]
    fn enforces_413_415_and_400_error_statuses() {
        // 413 header limit exceeded
        let big_hdr = format!("GET /models HTTP/1.1\r\nX-Big: {}\r\n\r\n", "a".repeat(200));
        let mut cursor = big_hdr.as_bytes();
        match read_http_request(&mut cursor, HttpLimits::new().with_max_header_bytes(64)) {
            ReadRequestResult::HttpError(e) => assert_eq!(e.status, HttpStatus::PayloadTooLarge),
            other => panic!("expected 413, got {other:?}"),
        }

        // 413 body limit exceeded (Content-Length and chunked)
        let big_body = "POST /process HTTP/1.1\r\nContent-Length: 100\r\n\r\n";
        let mut cursor = big_body.as_bytes();
        match read_http_request(&mut cursor, HttpLimits::new().with_max_body_bytes(32)) {
            ReadRequestResult::HttpError(e) => assert_eq!(e.status, HttpStatus::PayloadTooLarge),
            other => panic!("expected 413, got {other:?}"),
        }

        let big_chunked = "POST /process HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n21\r\n012345678901234567890123456789012\r\n0\r\n\r\n";
        let mut cursor = big_chunked.as_bytes();
        match read_http_request(&mut cursor, HttpLimits::new().with_max_body_bytes(32)) {
            ReadRequestResult::HttpError(e) => assert_eq!(e.status, HttpStatus::PayloadTooLarge),
            other => panic!("expected 413, got {other:?}"),
        }

        // 415 non-identity Content-Encoding
        let gzip_req =
            "POST /process HTTP/1.1\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\n\r\nhi";
        let mut cursor = gzip_req.as_bytes();
        match read_http_request(&mut cursor, HttpLimits::default()) {
            ReadRequestResult::HttpError(e) => {
                assert_eq!(e.status, HttpStatus::UnsupportedMediaType);
            }
            other => panic!("expected 415, got {other:?}"),
        }

        // 415 unsupported POST Content-Type with non-empty body
        let json_post = "POST /process HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}";
        let req = parse_http_request_bytes(json_post.as_bytes(), HttpLimits::default()).unwrap();
        assert_eq!(
            extract_request_params(&req).unwrap_err().status,
            HttpStatus::UnsupportedMediaType
        );

        // 415 unsupported multipart Content-Transfer-Encoding
        let bad_cte_body = "--B\r\nContent-Disposition: form-data; name=\"data\"\r\nContent-Transfer-Encoding: base64\r\n\r\nSGk=\r\n--B--\r\n";
        let bad_cte = format!(
            "POST /process HTTP/1.1\r\n\
             Content-Type: multipart/form-data; boundary=B\r\n\
             Content-Length: {}\r\n\
             \r\n\
             {bad_cte_body}",
            bad_cte_body.len()
        );
        let req = parse_http_request_bytes(bad_cte.as_bytes(), HttpLimits::default()).unwrap();
        assert_eq!(
            extract_request_params(&req).unwrap_err().status,
            HttpStatus::UnsupportedMediaType
        );

        // 400 invalid UTF-8 in multipart
        let mut bad_utf8_body = Vec::new();
        bad_utf8_body
            .extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"data\"\r\n\r\n");
        bad_utf8_body.extend_from_slice(&[0xFF, 0xFE]);
        bad_utf8_body.extend_from_slice(b"\r\n--B--\r\n");
        assert_eq!(
            parse_multipart_form_data("multipart/form-data; boundary=B", &bad_utf8_body)
                .unwrap_err()
                .status,
            HttpStatus::BadRequest
        );

        // 400 malformed percent-encoding and invalid UTF-8 in query
        assert_eq!(
            parse_urlencoded(b"data=%ZZ").unwrap_err().status,
            HttpStatus::BadRequest
        );
        assert_eq!(
            parse_urlencoded(b"data=%FF%FE").unwrap_err().status,
            HttpStatus::BadRequest
        );
    }

    #[test]
    fn serializes_head_cors_and_plain_error_responses() {
        let ok = HttpResponse::json(HttpStatus::Ok, b"{\"ok\":true}".to_vec());
        let mut full = Vec::new();
        ok.write_to(&mut full, false).unwrap();
        let full_str = String::from_utf8(full).unwrap();
        assert!(full_str.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(full_str.contains("Content-Length: 11\r\n"));
        assert!(full_str.ends_with("\r\n\r\n{\"ok\":true}"));

        let mut head_only = Vec::new();
        ok.write_to(&mut head_only, true).unwrap();
        let head_str = String::from_utf8(head_only).unwrap();
        assert!(head_str.contains("Content-Length: 11\r\n"));
        assert!(head_str.ends_with("\r\n\r\n"));

        let preflight = HttpResponse::cors_preflight("GET, POST, HEAD, OPTIONS");
        let mut pre_buf = Vec::new();
        preflight.write_to(&mut pre_buf, false).unwrap();
        let pre_str = String::from_utf8(pre_buf).unwrap();
        assert!(pre_str.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(pre_str.contains("Access-Control-Allow-Origin: *\r\n"));
        assert!(pre_str.contains("Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n"));
        assert!(pre_str.contains("Access-Control-Allow-Headers: Content-Type\r\n"));
        assert!(!pre_str.contains("Content-Length:"));

        let err = HttpResponse::plain_error(HttpStatus::BadRequest, "bad input");
        let mut err_buf = Vec::new();
        err.write_to(&mut err_buf, false).unwrap();
        let err_str = String::from_utf8(err_buf).unwrap();
        assert!(err_str.contains("Content-Type: text/plain; charset=utf-8\r\n"));
        assert!(err_str.contains("Access-Control-Allow-Origin: *\r\n"));
        assert!(err_str.contains("Connection: close\r\n"));
        assert!(err_str.ends_with("\r\n\r\nbad input\n"));
    }
}
