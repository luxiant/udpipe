//! Contextual word embedding provider boundary (`WEmbeddingProvider`) and the
//! three built-in providers (`NoneProvider`, `PrecomputedProvider`, and
//! `HttpWEmbeddingProvider`).
//!
//! Matches the `wembedding_service` HTTP/1.1 protocol (`POST /wembeddings`,
//! `GET /status`, concatenated `.npy` response stream) and `compute_wembeddings.py`
//! precomputed `.npz` (`ZIP_STORED`, `arr_<index>` entries, `<f2`/`<f4` `.npy`
//! payloads) without introducing any new external crates.

// DD:DQ-40 — Isolate contextual word embeddings behind WEmbeddingProvider with pure safe Rust f32 outputs.
// DD:DQ-43 — Implement NoneProvider, PrecomputedProvider (.npz/.npy), and HttpWEmbeddingProvider (TcpStream HTTP/1.1).
// DD:DQ-45 — Enforce EOCD ZIP_STORED .npz (<f2/<f4) decoding and http:// POST /wembeddings & GET /status framing rules.
// DD:DQ-14 — Mark extensible embedding batch and HTTP config/provider types as #[non_exhaustive].
// DD:F-1 — Reject unsupported schemes, corrupt archives, non-finite values, and mismatched shapes explicitly.
// DD:F-2 — Keep serde/serde_json strictly internal to the crate boundary.
// DD:term:wembedding-provider — Define the canonical WEmbeddingProvider trait boundary and three default providers.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::ops::concat_last_dim;
use crate::tensor::{Tensor, checked_numel};

/// Default HTTP connect/read/write timeout in milliseconds for [`HttpWEmbeddingConfig`].
pub const DEFAULT_HTTP_TIMEOUT_MS: u64 = 30_000;

/// Default maximum HTTP response body size (`256 MiB`) accepted by [`HttpWEmbeddingProvider`].
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 256 * 1024 * 1024;

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_CDH_SIG: u32 = 0x0201_4b50;
const ZIP_LFH_SIG: u32 = 0x0403_4b50;
const ZIP_METHOD_STORED: u16 = 0;

/// Batch of per-sentence contextual word embeddings (`[seq_len, dim]` per sentence).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct WEmbeddingBatch {
    /// One 2D `[seq_len, dim]` tensor per sentence in the batch.
    pub sentences: Vec<Tensor>,
    /// Shared embedding vector dimensionality (`0` when disabled or empty with no dimension).
    pub dim: usize,
}

impl WEmbeddingBatch {
    /// Creates an empty batch with the specified embedding dimension.
    pub const fn empty(dim: usize) -> Self {
        Self {
            sentences: Vec::new(),
            dim,
        }
    }

    /// Creates a validated batch ensuring every sentence tensor is 2D with width `dim` and finite values.
    pub fn new(dim: usize, sentences: Vec<Tensor>) -> UdpipeResult<Self> {
        for (idx, tensor) in sentences.iter().enumerate() {
            tensor.validate_finite()?;
            let (_, cols) = tensor.expect_2d()?;
            if cols != dim {
                return Err(UdpipeError::Tensor(format!(
                    "embedding dimension mismatch at sentence {idx}: expected {dim}, got {cols}"
                )));
            }
        }
        Ok(Self { sentences, dim })
    }

    /// Returns the number of sentences in this batch.
    pub fn len(&self) -> usize {
        self.sentences.len()
    }

    /// Returns `true` if the batch contains zero sentences.
    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty()
    }

    /// Verifies that sentence count, per-sentence token counts, dimension, and finite values
    /// match `expected_token_counts`.
    pub fn validate_against(&self, expected_token_counts: &[usize]) -> UdpipeResult<()> {
        if self.sentences.len() != expected_token_counts.len() {
            return Err(UdpipeError::Format {
                format: "wembedding".to_string(),
                line: None,
                message: format!(
                    "embedding sentence count {} does not match expected {}",
                    self.sentences.len(),
                    expected_token_counts.len()
                ),
            });
        }
        for (idx, (tensor, &expected_tokens)) in self
            .sentences
            .iter()
            .zip(expected_token_counts.iter())
            .enumerate()
        {
            tensor.validate_finite()?;
            let (rows, cols) = tensor.expect_2d()?;
            if rows != expected_tokens {
                return Err(UdpipeError::Format {
                    format: "wembedding".to_string(),
                    line: None,
                    message: format!(
                        "sentence {idx} token count mismatch: embedding has {rows} rows, expected {expected_tokens}"
                    ),
                });
            }
            if cols != self.dim {
                return Err(UdpipeError::Tensor(format!(
                    "sentence {idx} embedding dim {cols} does not match batch dim {}",
                    self.dim
                )));
            }
        }
        Ok(())
    }
}

// DD:DQ-90 — Document WEmbeddingProvider contract, built-in 1.0.0 providers, thread safety, and errors.
/// Supplies contextual word embeddings (`[seq_len, dim]` per sentence) to [`crate::Udpipe2Network`].
///
/// Built-in implementations in `1.0.0`:
/// - [`NoneProvider`] — zero-dimensional embeddings for models without contextual embeddings.
/// - [`PrecomputedProvider`] — offline in-memory or `.npz` precomputed embeddings.
/// - [`HttpWEmbeddingProvider`] — HTTP/1.1 client for an external `wembedding_service`.
///
/// An in-process local Transformer provider is deferred to a subsequent `1.x` release.
///
/// # Thread Safety
///
/// Implementations must be `Send + Sync` so a loaded [`crate::Udpipe2Model`] can invoke
/// [`Self::compute_embeddings`] safely across worker threads.
pub trait WEmbeddingProvider: Send + Sync {
    /// Returns the statically known embedding dimensionality if fixed before querying.
    fn embedding_dim(&self) -> Option<usize>;

    /// Computes or retrieves `[seq_len, dim]` contextual embeddings for each sentence in `sentences`.
    ///
    /// # Errors
    ///
    /// Returns [`UdpipeError::Tensor`] on shape/dimension mismatches or non-finite values,
    /// [`UdpipeError::Io`] on HTTP or transport failures, or [`UdpipeError::Format`] on
    /// malformed `.npz` or JSON responses.
    fn compute_embeddings(&self, sentences: &[Vec<String>]) -> UdpipeResult<WEmbeddingBatch>;

    /// Computes or retrieves contextual embeddings from borrowed string slices.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by [`Self::compute_embeddings`].
    fn compute_embeddings_str(&self, sentences: &[&[&str]]) -> UdpipeResult<WEmbeddingBatch> {
        let owned: Vec<Vec<String>> = sentences
            .iter()
            .map(|sent| sent.iter().map(|tok| (*tok).to_string()).collect())
            .collect();
        self.compute_embeddings(&owned)
    }
}

/// No-op provider for models that do not use contextual word embeddings (`dim == 0`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoneProvider;

impl NoneProvider {
    /// Creates a [`NoneProvider`].
    pub const fn new() -> Self {
        Self
    }
}

impl WEmbeddingProvider for NoneProvider {
    fn embedding_dim(&self) -> Option<usize> {
        Some(0)
    }

    fn compute_embeddings(&self, sentences: &[Vec<String>]) -> UdpipeResult<WEmbeddingBatch> {
        let mut out = Vec::with_capacity(sentences.len());
        for sent in sentences {
            out.push(Tensor::zeros(vec![sent.len(), 0])?);
        }
        Ok(WEmbeddingBatch {
            sentences: out,
            dim: 0,
        })
    }
}

/// Precomputed contextual embedding provider backed by in-memory tensors or
/// `compute_wembeddings.py`-compatible `.npz` archives (`ZIP_STORED`, `<f2`/`<f4`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PrecomputedProvider {
    sentences: Vec<Tensor>,
    dim: usize,
}

impl PrecomputedProvider {
    /// Constructs a provider directly from in-memory `[seq_len, dim]` sentence tensors.
    pub fn from_sentences(sentences: Vec<Tensor>) -> UdpipeResult<Self> {
        if sentences.is_empty() {
            return Ok(Self { sentences, dim: 0 });
        }
        let (_, dim) = sentences[0].expect_2d()?;
        let batch = WEmbeddingBatch::new(dim, sentences)?;
        Ok(Self {
            sentences: batch.sentences,
            dim: batch.dim,
        })
    }

    /// Parses a single `ZIP_STORED` `.npz` archive from memory.
    pub fn from_npz_bytes(bytes: &[u8]) -> UdpipeResult<Self> {
        let sentences = parse_npz_stored(bytes)?;
        Self::from_sentences(sentences)
    }

    /// Loads a single `ZIP_STORED` `.npz` file from disk.
    pub fn from_npz_file(path: impl AsRef<Path>) -> UdpipeResult<Self> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))?;
        Self::from_npz_bytes(&bytes)
    }

    /// Loads one or more `.npz` files and concatenates per-sentence embeddings along axis 1,
    /// matching `udpipe2_dataset.py` lines 77-84.
    pub fn from_npz_files<P: AsRef<Path>>(paths: &[P]) -> UdpipeResult<Self> {
        if paths.is_empty() {
            return Ok(Self {
                sentences: Vec::new(),
                dim: 0,
            });
        }
        let mut combined: Vec<Tensor> = Vec::new();
        for (file_idx, path) in paths.iter().enumerate() {
            let loaded = Self::from_npz_file(path)?;
            if file_idx == 0 {
                combined = loaded.sentences;
            } else {
                if loaded.sentences.len() != combined.len() {
                    return Err(UdpipeError::Format {
                        format: "npz".to_string(),
                        line: None,
                        message: format!(
                            "npz file {} has {} sentences, expected {} to match earlier files",
                            path.as_ref().display(),
                            loaded.sentences.len(),
                            combined.len()
                        ),
                    });
                }
                for (sent_idx, (acc, extra)) in
                    combined.iter_mut().zip(loaded.sentences.iter()).enumerate()
                {
                    if acc.shape()[0] != extra.shape()[0] {
                        return Err(UdpipeError::Format {
                            format: "npz".to_string(),
                            line: None,
                            message: format!(
                                "token count mismatch at sentence {sent_idx} in {}: {} vs {}",
                                path.as_ref().display(),
                                extra.shape()[0],
                                acc.shape()[0]
                            ),
                        });
                    }
                    *acc = concat_last_dim(&[acc, extra])?;
                }
            }
        }
        Self::from_sentences(combined)
    }

    /// Returns the number of precomputed sentences stored.
    pub fn len(&self) -> usize {
        self.sentences.len()
    }

    /// Returns `true` if no sentences are stored.
    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty()
    }

    /// Returns the embedding dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the embedding tensor for sentence `index`, if present.
    pub fn sentence(&self, index: usize) -> Option<&Tensor> {
        self.sentences.get(index)
    }

    /// Returns all stored sentence embedding tensors.
    pub fn sentences(&self) -> &[Tensor] {
        &self.sentences
    }

    /// Retrieves a contiguous slice of precomputed embeddings starting at `start_index`
    /// and validates token counts against `sentences`.
    pub fn get_batch(
        &self,
        start_index: usize,
        sentences: &[Vec<String>],
    ) -> UdpipeResult<WEmbeddingBatch> {
        if sentences.is_empty() {
            return Ok(WEmbeddingBatch::empty(self.dim));
        }
        let end_index =
            start_index
                .checked_add(sentences.len())
                .ok_or_else(|| UdpipeError::Format {
                    format: "wembedding".to_string(),
                    line: None,
                    message: "precomputed embedding slice range overflow".to_string(),
                })?;
        if end_index > self.sentences.len() {
            return Err(UdpipeError::Format {
                format: "wembedding".to_string(),
                line: None,
                message: format!(
                    "requested precomputed range {start_index}..{end_index} exceeds available {} sentences",
                    self.sentences.len()
                ),
            });
        }
        let expected_lens: Vec<usize> = sentences.iter().map(Vec::len).collect();
        let batch =
            WEmbeddingBatch::new(self.dim, self.sentences[start_index..end_index].to_vec())?;
        batch.validate_against(&expected_lens)?;
        Ok(batch)
    }
}

impl WEmbeddingProvider for PrecomputedProvider {
    fn embedding_dim(&self) -> Option<usize> {
        Some(self.dim)
    }

    fn compute_embeddings(&self, sentences: &[Vec<String>]) -> UdpipeResult<WEmbeddingBatch> {
        if sentences.is_empty() {
            return Ok(WEmbeddingBatch::empty(self.dim));
        }
        if sentences.len() != self.sentences.len() {
            return Err(UdpipeError::Format {
                format: "wembedding".to_string(),
                line: None,
                message: format!(
                    "precomputed provider has {} sentences, but {} were requested",
                    self.sentences.len(),
                    sentences.len()
                ),
            });
        }
        self.get_batch(0, sentences)
    }
}

/// Configuration for [`HttpWEmbeddingProvider`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpWEmbeddingConfig {
    /// Base HTTP endpoint (`http://host[:port][/base_path]`).
    pub endpoint: String,
    /// Remote wembedding model identifier (for example `"bert-base-multilingual-uncased-last4"`).
    pub model: String,
    /// Socket connect, read, and write timeout.
    pub timeout: Duration,
    /// Maximum allowed HTTP response body size in bytes.
    pub max_response_bytes: usize,
}

impl HttpWEmbeddingConfig {
    /// Creates a new HTTP provider configuration with default timeout (`30s`) and
    /// maximum response size (`256 MiB`).
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            timeout: Duration::from_millis(DEFAULT_HTTP_TIMEOUT_MS),
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }

    /// Sets the socket connect/read/write timeout.
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets the maximum accepted HTTP response body length in bytes.
    pub const fn with_max_response_bytes(mut self, max_response_bytes: usize) -> Self {
        self.max_response_bytes = max_response_bytes;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpEndpoint {
    host: String,
    port: u16,
    host_header: String,
    wembeddings_path: String,
    status_path: String,
}

fn parse_http_endpoint(raw: &str) -> UdpipeResult<ParsedHttpEndpoint> {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return Err(UdpipeError::InvalidOption(format!(
            "HttpWEmbeddingProvider only supports 'http://' endpoints, got '{raw}'"
        )));
    };
    if rest.is_empty() || rest.contains(['\r', '\n', ' ', '\t', '?', '#']) || rest.contains('@') {
        return Err(UdpipeError::InvalidOption(format!(
            "invalid HTTP endpoint URL '{raw}'"
        )));
    }

    let (authority, path_raw) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(UdpipeError::InvalidOption(format!(
            "HTTP endpoint '{raw}' is missing host"
        )));
    }

    let (host, port, host_header) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(UdpipeError::InvalidOption(format!(
                "unclosed IPv6 bracket in endpoint '{raw}'"
            )));
        };
        let ipv6 = &after_open[..close_idx];
        if ipv6.is_empty() {
            return Err(UdpipeError::InvalidOption(format!(
                "empty IPv6 host in endpoint '{raw}'"
            )));
        }
        let remainder = &after_open[close_idx + 1..];
        if remainder.is_empty() {
            (ipv6.to_string(), 80u16, format!("[{ipv6}]"))
        } else if let Some(port_str) = remainder.strip_prefix(':') {
            let port = parse_port(port_str, raw)?;
            (ipv6.to_string(), port, format!("[{ipv6}]:{port}"))
        } else {
            return Err(UdpipeError::InvalidOption(format!(
                "malformed authority in endpoint '{raw}'"
            )));
        }
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        if h.is_empty() || h.contains(':') {
            return Err(UdpipeError::InvalidOption(format!(
                "malformed host/port in endpoint '{raw}'"
            )));
        }
        let port = parse_port(port_str, raw)?;
        (h.to_string(), port, format!("{h}:{port}"))
    } else {
        (authority.to_string(), 80u16, authority.to_string())
    };

    let base_trimmed = path_raw.trim_end_matches('/');
    let (wembeddings_path, status_path) = if base_trimmed.is_empty() {
        ("/wembeddings".to_string(), "/status".to_string())
    } else if let Some(prefix) = base_trimmed.strip_suffix("/wembeddings") {
        let status = if prefix.is_empty() {
            "/status".to_string()
        } else {
            format!("{prefix}/status")
        };
        (base_trimmed.to_string(), status)
    } else {
        (
            format!("{base_trimmed}/wembeddings"),
            format!("{base_trimmed}/status"),
        )
    };

    Ok(ParsedHttpEndpoint {
        host,
        port,
        host_header,
        wembeddings_path,
        status_path,
    })
}

fn parse_port(port_str: &str, raw: &str) -> UdpipeResult<u16> {
    let port: u16 = port_str.parse().map_err(|_| {
        UdpipeError::InvalidOption(format!("invalid port '{port_str}' in endpoint '{raw}'"))
    })?;
    if port == 0 {
        return Err(UdpipeError::InvalidOption(format!(
            "port must be in 1..=65535 in endpoint '{raw}'"
        )));
    }
    Ok(port)
}

#[derive(Serialize)]
struct WEmbeddingHttpRequest<'a> {
    model: &'a str,
    sentences: &'a [Vec<String>],
}

#[derive(Deserialize)]
struct StatusResponse {
    status: String,
}

/// Minimal pure safe Rust HTTP/1.1 client for `wembedding_service`.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct HttpWEmbeddingProvider {
    config: HttpWEmbeddingConfig,
    parsed: ParsedHttpEndpoint,
}

impl HttpWEmbeddingProvider {
    /// Creates a validated HTTP contextual embedding provider.
    pub fn new(config: HttpWEmbeddingConfig) -> UdpipeResult<Self> {
        if config.model.trim().is_empty() {
            return Err(UdpipeError::InvalidOption(
                "HttpWEmbeddingConfig model name must not be empty".to_string(),
            ));
        }
        if config.max_response_bytes == 0 {
            return Err(UdpipeError::InvalidOption(
                "HttpWEmbeddingConfig max_response_bytes must be positive".to_string(),
            ));
        }
        if config.timeout.is_zero() {
            return Err(UdpipeError::InvalidOption(
                "HttpWEmbeddingConfig timeout must be non-zero".to_string(),
            ));
        }
        let parsed = parse_http_endpoint(&config.endpoint)?;
        Ok(Self { config, parsed })
    }

    /// Returns the provider configuration.
    pub fn config(&self) -> &HttpWEmbeddingConfig {
        &self.config
    }

    /// Queries `GET /status` on the configured `wembedding_service` server.
    ///
    /// Returns `Ok(true)` when the server responds with HTTP 200 and `{"status": "UP"}`.
    pub fn check_status(&self) -> UdpipeResult<bool> {
        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            self.parsed.status_path, self.parsed.host_header
        );
        let response = self.send_http_request(request.as_bytes(), &[])?;
        let parsed: StatusResponse = serde_json::from_slice(&response.body)?;
        Ok(parsed.status == "UP")
    }

    fn connect(&self) -> UdpipeResult<TcpStream> {
        let addrs: Vec<_> = (self.parsed.host.as_str(), self.parsed.port)
            .to_socket_addrs()
            .map_err(|err| UdpipeError::Io {
                path: Some(self.config.endpoint.clone()),
                message: format!("failed to resolve endpoint address: {err}"),
            })?
            .collect();
        let Some(&first_addr) = addrs.first() else {
            return Err(UdpipeError::Io {
                path: Some(self.config.endpoint.clone()),
                message: "endpoint resolved to no socket addresses".to_string(),
            });
        };

        let mut last_err: Option<std::io::Error> = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, self.config.timeout) {
                Ok(stream) => {
                    stream.set_read_timeout(Some(self.config.timeout))?;
                    stream.set_write_timeout(Some(self.config.timeout))?;
                    return Ok(stream);
                }
                Err(err) => last_err = Some(err),
            }
        }
        let msg = match last_err {
            Some(err) => format!("failed to connect to {first_addr}: {err}"),
            None => format!("failed to connect to {first_addr}"),
        };
        Err(UdpipeError::Io {
            path: Some(self.config.endpoint.clone()),
            message: msg,
        })
    }

    fn send_http_request(&self, headers: &[u8], body: &[u8]) -> UdpipeResult<HttpResponse> {
        let mut stream = self.connect()?;
        stream.write_all(headers)?;
        if !body.is_empty() {
            stream.write_all(body)?;
        }
        stream.flush()?;
        read_http_response(&mut stream, self.config.max_response_bytes)
    }
}

impl WEmbeddingProvider for HttpWEmbeddingProvider {
    fn embedding_dim(&self) -> Option<usize> {
        None
    }

    fn compute_embeddings(&self, sentences: &[Vec<String>]) -> UdpipeResult<WEmbeddingBatch> {
        if sentences.is_empty() {
            return Ok(WEmbeddingBatch::empty(0));
        }

        let payload = serde_json::to_vec(&WEmbeddingHttpRequest {
            model: &self.config.model,
            sentences,
        })?;
        let headers = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.parsed.wembeddings_path,
            self.parsed.host_header,
            payload.len()
        );
        let response = self.send_http_request(headers.as_bytes(), &payload)?;

        let mut tensors = Vec::with_capacity(sentences.len());
        let mut offset = 0usize;
        for sent_idx in 0..sentences.len() {
            if offset >= response.body.len() {
                return Err(UdpipeError::BinaryCodec(format!(
                    "HTTP wembedding response truncated before sentence {sent_idx} of {}",
                    sentences.len()
                )));
            }
            let (tensor, consumed) = parse_npy_2d_with_consumed(&response.body[offset..])?;
            offset += consumed;
            tensors.push(tensor);
        }
        if offset != response.body.len() {
            return Err(UdpipeError::BinaryCodec(format!(
                "HTTP wembedding response has {} trailing bytes after {} .npy arrays",
                response.body.len() - offset,
                sentences.len()
            )));
        }

        let dim = tensors[0].shape()[1];
        let batch = WEmbeddingBatch::new(dim, tensors)?;
        let expected_lens: Vec<usize> = sentences.iter().map(Vec::len).collect();
        batch.validate_against(&expected_lens)?;
        Ok(batch)
    }
}

struct HttpResponse {
    body: Vec<u8>,
}

fn read_http_response<R: Read>(
    reader: &mut R,
    max_body_bytes: usize,
) -> UdpipeResult<HttpResponse> {
    let mut header_buf = Vec::new();
    let mut byte = [0u8; 1];
    let mut header_end = None;

    while header_buf.len() < MAX_HTTP_HEADER_BYTES {
        let n = reader.read(&mut byte)?;
        if n == 0 {
            break;
        }
        header_buf.push(byte[0]);
        if header_buf.len() >= 4 && &header_buf[header_buf.len() - 4..] == b"\r\n\r\n" {
            header_end = Some(header_buf.len());
            break;
        }
    }

    let Some(end_idx) = header_end else {
        return Err(UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: "incomplete or oversized HTTP response headers".to_string(),
        });
    };

    let header_str =
        std::str::from_utf8(&header_buf[..end_idx - 4]).map_err(|_| UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: "HTTP response headers are not valid UTF-8".to_string(),
        })?;

    let mut lines = header_str.split("\r\n");
    let Some(status_line) = lines.next() else {
        return Err(UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: "empty HTTP response status line".to_string(),
        });
    };
    let mut status_parts = status_line.split_whitespace();
    let http_ver = status_parts.next().unwrap_or("");
    let status_code_str = status_parts.next().unwrap_or("");
    if !http_ver.starts_with("HTTP/1.") {
        return Err(UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: format!("unsupported HTTP status line '{status_line}'"),
        });
    }
    let status_code: u16 = status_code_str.parse().map_err(|_| UdpipeError::Format {
        format: "http".to_string(),
        line: None,
        message: format!("invalid HTTP status code '{status_code_str}'"),
    })?;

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
                message: format!("malformed HTTP header line '{line}'"),
            });
        };
        let key = name.trim().to_ascii_lowercase();
        let value = val.trim();
        match key.as_str() {
            "content-encoding" if !value.eq_ignore_ascii_case("identity") && !value.is_empty() => {
                return Err(UdpipeError::Format {
                    format: "http".to_string(),
                    line: None,
                    message: format!("unsupported HTTP Content-Encoding '{value}'"),
                });
            }
            "transfer-encoding" => {
                let lower = value.to_ascii_lowercase();
                if lower == "chunked" {
                    is_chunked = true;
                } else if lower != "identity" {
                    return Err(UdpipeError::Format {
                        format: "http".to_string(),
                        line: None,
                        message: format!("unsupported HTTP Transfer-Encoding '{value}'"),
                    });
                }
            }
            "content-length" => {
                let parsed: usize = value.parse().map_err(|_| UdpipeError::Format {
                    format: "http".to_string(),
                    line: None,
                    message: format!("invalid HTTP Content-Length '{value}'"),
                })?;
                if let Some(prev) = content_length
                    && prev != parsed
                {
                    return Err(UdpipeError::Format {
                        format: "http".to_string(),
                        line: None,
                        message: "conflicting duplicate HTTP Content-Length headers".to_string(),
                    });
                }
                content_length = Some(parsed);
            }
            _ => {}
        }
    }

    let body = if is_chunked {
        read_chunked_body(reader, max_body_bytes)?
    } else if let Some(len) = content_length {
        if len > max_body_bytes {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!(
                    "HTTP response Content-Length {len} exceeds max_response_bytes ({max_body_bytes})"
                ),
            });
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        read_until_eof_limited(reader, max_body_bytes)?
    };

    if status_code != 200 {
        let snippet_len = body.len().min(512);
        let snippet = String::from_utf8_lossy(&body[..snippet_len]);
        return Err(UdpipeError::Model(format!(
            "wembedding_service returned HTTP {status_code}: {}",
            snippet.trim()
        )));
    }

    Ok(HttpResponse { body })
}

fn read_until_eof_limited<R: Read>(reader: &mut R, max_bytes: usize) -> UdpipeResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        let new_len = out.len().saturating_add(n);
        if new_len > max_bytes {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!("HTTP response body exceeded max_response_bytes ({max_bytes})"),
            });
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

fn read_crlf_line<R: Read>(reader: &mut R, max_line_bytes: usize) -> UdpipeResult<String> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        let n = reader.read(&mut byte)?;
        if n == 0 {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "unexpected EOF while reading chunked HTTP framing".to_string(),
            });
        }
        buf.push(byte[0]);
        if buf.len() >= 2 && &buf[buf.len() - 2..] == b"\r\n" {
            let line =
                std::str::from_utf8(&buf[..buf.len() - 2]).map_err(|_| UdpipeError::Format {
                    format: "http".to_string(),
                    line: None,
                    message: "invalid UTF-8 in chunked HTTP framing".to_string(),
                })?;
            return Ok(line.to_string());
        }
        if buf.len() > max_line_bytes {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "oversized chunked HTTP framing line".to_string(),
            });
        }
    }
}

fn read_chunked_body<R: Read>(reader: &mut R, max_bytes: usize) -> UdpipeResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let size_line = read_crlf_line(reader, 1024)?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "empty HTTP chunk size".to_string(),
            });
        }
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| UdpipeError::Format {
            format: "http".to_string(),
            line: None,
            message: format!("invalid HTTP chunk size '{size_hex}'"),
        })?;
        if chunk_size == 0 {
            // Drain optional trailer headers until empty CRLF line.
            loop {
                let trailer = read_crlf_line(reader, 4096)?;
                if trailer.is_empty() {
                    break;
                }
            }
            break;
        }
        let new_len = out
            .len()
            .checked_add(chunk_size)
            .ok_or_else(|| UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "HTTP chunked response size overflow".to_string(),
            })?;
        if new_len > max_bytes {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: format!(
                    "HTTP chunked response body exceeded max_response_bytes ({max_bytes})"
                ),
            });
        }
        let old_len = out.len();
        out.resize(new_len, 0);
        reader.read_exact(&mut out[old_len..new_len])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if &crlf != b"\r\n" {
            return Err(UdpipeError::Format {
                format: "http".to_string(),
                line: None,
                message: "missing CRLF terminator after HTTP chunk data".to_string(),
            });
        }
    }
    Ok(out)
}

/// Converts an IEEE 754 binary16 (`<f2`) bit pattern to `f32`, rejecting `NaN`/`Inf`.
fn f16_bits_to_f32(bits: u16) -> UdpipeResult<f32> {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0x1F {
        return Err(UdpipeError::Tensor(format!(
            "non-finite IEEE 754 float16 value (bits=0x{bits:04x})"
        )));
    }
    if exp == 0 {
        if frac == 0 {
            return Ok(f32::from_bits(sign << 31));
        }
        // Subnormal binary16 -> normal binary32
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = (e + 127) as u32;
        return Ok(f32::from_bits((sign << 31) | (f32_exp << 23) | (f << 13)));
    }

    let f32_exp = exp + 112; // 127 - 15
    Ok(f32::from_bits(
        (sign << 31) | (f32_exp << 23) | (frac << 13),
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NpyDtype {
    F16Le,
    F32Le,
}

impl NpyDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::F16Le => 2,
            Self::F32Le => 4,
        }
    }
}

fn parse_npy_2d_with_consumed(bytes: &[u8]) -> UdpipeResult<(Tensor, usize)> {
    if bytes.len() < 10 {
        return Err(UdpipeError::BinaryCodec(
            "npy payload shorter than 10-byte minimum header".to_string(),
        ));
    }
    if &bytes[..6] != NPY_MAGIC {
        return Err(UdpipeError::BinaryCodec(
            "invalid npy magic bytes (expected \\x93NUMPY)".to_string(),
        ));
    }
    let major = bytes[6];
    let minor = bytes[7];
    let (header_len, header_start) = match (major, minor) {
        (1, 0) => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10usize)
        }
        (2, 0) | (3, 0) => {
            if bytes.len() < 12 {
                return Err(UdpipeError::BinaryCodec(
                    "npy v2/v3 payload shorter than 12-byte header prefix".to_string(),
                ));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12usize)
        }
        _ => {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported npy format version {major}.{minor}"
            )));
        }
    };

    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| UdpipeError::BinaryCodec("npy header length overflow".to_string()))?;
    if header_end > bytes.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "truncated npy header: need {header_end} bytes, have {}",
            bytes.len()
        )));
    }

    let header_str = std::str::from_utf8(&bytes[header_start..header_end]).map_err(|_| {
        UdpipeError::BinaryCodec("npy header dictionary is not valid UTF-8".to_string())
    })?;
    let (dtype, rows, cols) = parse_npy_header_dict(header_str)?;

    let numel = checked_numel(&[rows, cols])?;
    let data_bytes = numel
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| UdpipeError::BinaryCodec("npy payload byte length overflow".to_string()))?;
    let total_end = header_end
        .checked_add(data_bytes)
        .ok_or_else(|| UdpipeError::BinaryCodec("npy total size overflow".to_string()))?;
    if total_end > bytes.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "truncated npy array data: need {total_end} bytes, have {}",
            bytes.len()
        )));
    }

    let raw = &bytes[header_end..total_end];
    let mut values = Vec::with_capacity(numel);
    match dtype {
        NpyDtype::F16Le => {
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                values.push(f16_bits_to_f32(bits)?);
            }
        }
        NpyDtype::F32Le => {
            for chunk in raw.chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !val.is_finite() {
                    return Err(UdpipeError::Tensor(format!(
                        "non-finite float32 value ({val}) in npy array"
                    )));
                }
                values.push(val);
            }
        }
    }

    let tensor = Tensor::from_vec(vec![rows, cols], values)?;
    Ok((tensor, total_end))
}

fn parse_npy_header_dict(header: &str) -> UdpipeResult<(NpyDtype, usize, usize)> {
    let trimmed = header.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| {
            UdpipeError::BinaryCodec(format!("malformed npy header dict: '{trimmed}'"))
        })?;

    let mut descr: Option<String> = None;
    let mut fortran_order: Option<bool> = None;
    let mut shape: Option<(usize, usize)> = None;

    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        skip_ws_and_commas(bytes, &mut pos);
        if pos >= bytes.len() {
            break;
        }
        let key = parse_py_string(inner, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            return Err(UdpipeError::BinaryCodec(format!(
                "expected ':' after npy header key '{key}'"
            )));
        }
        pos += 1;
        skip_ws(bytes, &mut pos);

        match key.as_str() {
            "descr" => {
                descr = Some(parse_py_string(inner, &mut pos)?);
            }
            "fortran_order" => {
                let rest = &inner[pos..];
                if rest.starts_with("False") {
                    fortran_order = Some(false);
                    pos += 5;
                } else if rest.starts_with("True") {
                    fortran_order = Some(true);
                    pos += 4;
                } else {
                    return Err(UdpipeError::BinaryCodec(
                        "invalid fortran_order value in npy header".to_string(),
                    ));
                }
            }
            "shape" => {
                shape = Some(parse_py_shape_2d(inner, &mut pos)?);
            }
            other => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "unsupported npy header key '{other}'"
                )));
            }
        }
    }

    let dtype = match descr.as_deref() {
        Some("<f2") => NpyDtype::F16Le,
        Some("<f4") => NpyDtype::F32Le,
        Some(other) => {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported npy dtype '{other}' (expected '<f2' or '<f4')"
            )));
        }
        None => {
            return Err(UdpipeError::BinaryCodec(
                "missing 'descr' field in npy header".to_string(),
            ));
        }
    };

    match fortran_order {
        Some(false) => {}
        Some(true) => {
            return Err(UdpipeError::BinaryCodec(
                "Fortran-order npy arrays are not supported".to_string(),
            ));
        }
        None => {
            return Err(UdpipeError::BinaryCodec(
                "missing 'fortran_order' field in npy header".to_string(),
            ));
        }
    }

    let Some((rows, cols)) = shape else {
        return Err(UdpipeError::BinaryCodec(
            "missing 'shape' field in npy header".to_string(),
        ));
    };

    Ok((dtype, rows, cols))
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn skip_ws_and_commas(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && (bytes[*pos].is_ascii_whitespace() || bytes[*pos] == b',') {
        *pos += 1;
    }
}

fn parse_py_string(src: &str, pos: &mut usize) -> UdpipeResult<String> {
    let bytes = src.as_bytes();
    if *pos >= bytes.len() || (bytes[*pos] != b'\'' && bytes[*pos] != b'"') {
        return Err(UdpipeError::BinaryCodec(
            "expected quoted string in npy header".to_string(),
        ));
    }
    let quote = bytes[*pos];
    *pos += 1;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos] != quote {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return Err(UdpipeError::BinaryCodec(
            "unterminated quoted string in npy header".to_string(),
        ));
    }
    let val = src[start..*pos].to_string();
    *pos += 1;
    Ok(val)
}

fn parse_py_shape_2d(src: &str, pos: &mut usize) -> UdpipeResult<(usize, usize)> {
    let bytes = src.as_bytes();
    if *pos >= bytes.len() || bytes[*pos] != b'(' {
        return Err(UdpipeError::BinaryCodec(
            "expected '(' for shape tuple in npy header".to_string(),
        ));
    }
    *pos += 1;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos] != b')' {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return Err(UdpipeError::BinaryCodec(
            "unterminated shape tuple in npy header".to_string(),
        ));
    }
    let tuple_inner = &src[start..*pos];
    *pos += 1;

    let mut dims = Vec::new();
    for part in tuple_inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let dim: usize = p.parse().map_err(|_| {
            UdpipeError::BinaryCodec(format!("invalid dimension '{p}' in npy shape tuple"))
        })?;
        dims.push(dim);
    }
    if dims.len() != 2 {
        return Err(UdpipeError::Format {
            format: "npy".to_string(),
            line: None,
            message: format!("expected 2D npy embedding array, got shape {dims:?}"),
        });
    }
    Ok((dims[0], dims[1]))
}

fn parse_npz_entry_index(name: &str) -> UdpipeResult<usize> {
    let base = name.strip_suffix(".npy").unwrap_or(name);
    let Some(num_str) = base.strip_prefix("arr_") else {
        return Err(UdpipeError::Format {
            format: "npz".to_string(),
            line: None,
            message: format!(
                "unsupported npz entry name '{name}' (expected 'arr_<index>' or 'arr_<index>.npy')"
            ),
        });
    };
    if num_str.is_empty()
        || !num_str.bytes().all(|b| b.is_ascii_digit())
        || (num_str.len() > 1 && num_str.starts_with('0'))
    {
        return Err(UdpipeError::Format {
            format: "npz".to_string(),
            line: None,
            message: format!("invalid npz entry index in '{name}'"),
        });
    }
    num_str.parse().map_err(|_| UdpipeError::Format {
        format: "npz".to_string(),
        line: None,
        message: format!("npz entry index overflow in '{name}'"),
    })
}

fn read_u16_le(bytes: &[u8], offset: usize) -> UdpipeResult<u16> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| UdpipeError::BinaryCodec("zip offset overflow".to_string()))?;
    if end > bytes.len() {
        return Err(UdpipeError::BinaryCodec("truncated zip header".to_string()));
    }
    Ok(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> UdpipeResult<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| UdpipeError::BinaryCodec("zip offset overflow".to_string()))?;
    if end > bytes.len() {
        return Err(UdpipeError::BinaryCodec("truncated zip header".to_string()));
    }
    Ok(u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]))
}

fn parse_npz_stored(bytes: &[u8]) -> UdpipeResult<Vec<Tensor>> {
    if bytes.len() < 22 {
        return Err(UdpipeError::BinaryCodec(
            "npz archive shorter than 22-byte ZIP EOCD record".to_string(),
        ));
    }

    // Locate EOCD record from the end (comment length <= 65535).
    let search_start = bytes.len().saturating_sub(22 + 65535);
    let mut eocd_pos: Option<usize> = None;
    for pos in (search_start..=bytes.len() - 22).rev() {
        if read_u32_le(bytes, pos)? == ZIP_EOCD_SIG {
            let comment_len = usize::from(read_u16_le(bytes, pos + 20)?);
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let Some(eocd) = eocd_pos else {
        return Err(UdpipeError::BinaryCodec(
            "ZIP End of Central Directory (EOCD) record not found in npz archive".to_string(),
        ));
    };

    let disk_num = read_u16_le(bytes, eocd + 4)?;
    let cd_disk = read_u16_le(bytes, eocd + 6)?;
    let disk_entries = read_u16_le(bytes, eocd + 8)?;
    let total_entries = read_u16_le(bytes, eocd + 10)?;
    let cd_size = read_u32_le(bytes, eocd + 12)?;
    let cd_offset = read_u32_le(bytes, eocd + 16)?;

    if disk_num != 0 || cd_disk != 0 || disk_entries != total_entries {
        return Err(UdpipeError::BinaryCodec(
            "multi-disk ZIP archives are not supported".to_string(),
        ));
    }
    if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(UdpipeError::BinaryCodec(
            "ZIP64 archives are not supported".to_string(),
        ));
    }

    let cd_start = cd_offset as usize;
    let cd_end = cd_start.checked_add(cd_size as usize).ok_or_else(|| {
        UdpipeError::BinaryCodec("ZIP central directory size overflow".to_string())
    })?;
    if cd_end > eocd {
        return Err(UdpipeError::BinaryCodec(
            "ZIP central directory extends past EOCD record".to_string(),
        ));
    }

    let mut indexed: BTreeMap<usize, Tensor> = BTreeMap::new();
    let mut cursor = cd_start;
    for _ in 0..total_entries {
        if cursor + 46 > cd_end {
            return Err(UdpipeError::BinaryCodec(
                "truncated ZIP central directory header".to_string(),
            ));
        }
        if read_u32_le(bytes, cursor)? != ZIP_CDH_SIG {
            return Err(UdpipeError::BinaryCodec(
                "invalid ZIP central directory header signature".to_string(),
            ));
        }
        let compression = read_u16_le(bytes, cursor + 10)?;
        let comp_size = read_u32_le(bytes, cursor + 20)? as usize;
        let uncomp_size = read_u32_le(bytes, cursor + 24)? as usize;
        let name_len = usize::from(read_u16_le(bytes, cursor + 28)?);
        let extra_len = usize::from(read_u16_le(bytes, cursor + 30)?);
        let comment_len = usize::from(read_u16_le(bytes, cursor + 32)?);
        let local_offset = read_u32_le(bytes, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        let next_cursor = name_end + extra_len + comment_len;
        if next_cursor > cd_end {
            return Err(UdpipeError::BinaryCodec(
                "truncated ZIP central directory variable fields".to_string(),
            ));
        }
        let name = std::str::from_utf8(&bytes[name_start..name_end]).map_err(|_| {
            UdpipeError::BinaryCodec("ZIP entry name is not valid UTF-8".to_string())
        })?;
        cursor = next_cursor;

        if compression != ZIP_METHOD_STORED {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported ZIP compression method {compression} for entry '{name}' (only ZIP_STORED method 0 is supported)"
            )));
        }
        if comp_size != uncomp_size {
            return Err(UdpipeError::BinaryCodec(format!(
                "ZIP_STORED size mismatch for entry '{name}': compressed {comp_size} != uncompressed {uncomp_size}"
            )));
        }

        let entry_index = parse_npz_entry_index(name)?;
        if indexed.contains_key(&entry_index) {
            return Err(UdpipeError::Format {
                format: "npz".to_string(),
                line: None,
                message: format!("duplicate npz entry index {entry_index} ('{name}')"),
            });
        }

        if local_offset + 30 > cd_start {
            return Err(UdpipeError::BinaryCodec(format!(
                "invalid ZIP local file header offset for entry '{name}'"
            )));
        }
        if read_u32_le(bytes, local_offset)? != ZIP_LFH_SIG {
            return Err(UdpipeError::BinaryCodec(format!(
                "invalid ZIP local file header signature for entry '{name}'"
            )));
        }
        let lfh_name_len = usize::from(read_u16_le(bytes, local_offset + 26)?);
        let lfh_extra_len = usize::from(read_u16_le(bytes, local_offset + 28)?);
        let payload_start = local_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(lfh_name_len))
            .and_then(|v| v.checked_add(lfh_extra_len))
            .ok_or_else(|| UdpipeError::BinaryCodec("ZIP payload offset overflow".to_string()))?;
        let payload_end = payload_start
            .checked_add(uncomp_size)
            .ok_or_else(|| UdpipeError::BinaryCodec("ZIP payload length overflow".to_string()))?;
        if payload_end > cd_start {
            return Err(UdpipeError::BinaryCodec(format!(
                "ZIP payload for entry '{name}' extends past central directory"
            )));
        }

        let payload = &bytes[payload_start..payload_end];
        let (tensor, consumed) = parse_npy_2d_with_consumed(payload)?;
        if consumed != payload.len() {
            return Err(UdpipeError::BinaryCodec(format!(
                "npy entry '{name}' has {} trailing bytes",
                payload.len() - consumed
            )));
        }
        indexed.insert(entry_index, tensor);
    }

    let expected_count = usize::from(total_entries);
    let mut sentences = Vec::with_capacity(expected_count);
    for expected_idx in 0..expected_count {
        let Some(tensor) = indexed.remove(&expected_idx) else {
            return Err(UdpipeError::Format {
                format: "npz".to_string(),
                line: None,
                message: format!(
                    "non-contiguous npz indices: missing 'arr_{expected_idx}' among {expected_count} entries"
                ),
            });
        };
        sentences.push(tensor);
    }
    Ok(sentences)
}

#[cfg(test)]
pub(crate) fn encode_npy_f32(tensor: &Tensor) -> Vec<u8> {
    let (rows, cols) = tensor.expect_2d().unwrap();
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    let preamble_len = 10usize;
    let total_hdr = preamble_len + dict.len() + 1;
    let pad = (64 - (total_hdr % 64)) % 64;
    let hdr_len = dict.len() + pad + 1;

    let mut out = Vec::new();
    out.extend_from_slice(NPY_MAGIC);
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(hdr_len as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.extend(std::iter::repeat_n(b' ', pad));
    out.push(b'\n');
    for &v in tensor.as_slice() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
pub(crate) fn encode_npz_stored(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut archive = Vec::new();
    let mut central = Vec::new();

    for (name, payload) in entries {
        let local_offset = archive.len() as u32;
        let name_bytes = name.as_bytes();
        let size = payload.len() as u32;

        // Local File Header
        archive.extend_from_slice(&ZIP_LFH_SIG.to_le_bytes());
        archive.extend_from_slice(&20u16.to_le_bytes()); // version needed
        archive.extend_from_slice(&0u16.to_le_bytes()); // flags
        archive.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes()); // mtime
        archive.extend_from_slice(&0u16.to_le_bytes()); // mdate
        archive.extend_from_slice(&0u32.to_le_bytes()); // crc32 (unused for stored decode)
        archive.extend_from_slice(&size.to_le_bytes());
        archive.extend_from_slice(&size.to_le_bytes());
        archive.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes()); // extra len
        archive.extend_from_slice(name_bytes);
        archive.extend_from_slice(payload);

        // Central Directory Header
        central.extend_from_slice(&ZIP_CDH_SIG.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // mtime
        central.extend_from_slice(&0u16.to_le_bytes()); // mdate
        central.extend_from_slice(&0u32.to_le_bytes()); // crc32
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = archive.len() as u32;
    let cd_size = central.len() as u32;
    archive.extend_from_slice(&central);

    // EOCD
    let count = entries.len() as u16;
    archive.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
    archive.extend_from_slice(&0u16.to_le_bytes());
    archive.extend_from_slice(&0u16.to_le_bytes());
    archive.extend_from_slice(&count.to_le_bytes());
    archive.extend_from_slice(&count.to_le_bytes());
    archive.extend_from_slice(&cd_size.to_le_bytes());
    archive.extend_from_slice(&cd_offset.to_le_bytes());
    archive.extend_from_slice(&0u16.to_le_bytes());
    archive
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn none_provider_returns_zero_dim_embeddings() {
        let provider = NoneProvider::new();
        assert_eq!(provider.embedding_dim(), Some(0));
        let batch = provider
            .compute_embeddings_str(&[&["Hello", "world"], &["!"]])
            .unwrap();
        assert_eq!(batch.dim, 0);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch.sentences[0].shape(), &[2, 0]);
        assert_eq!(batch.sentences[1].shape(), &[1, 0]);
        batch.validate_against(&[2, 1]).unwrap();
    }

    #[test]
    fn f16_decoding_handles_normals_subnormals_signed_zero_and_rejects_non_finite() {
        // +0.0, -0.0, 1.0 (0x3c00), -2.5 (0xc100), smallest subnormal (0x0001 = 2^-24), max normal (0x7bff = 65504.0)
        assert_eq!(f16_bits_to_f32(0x0000).unwrap(), 0.0);
        assert!(f16_bits_to_f32(0x8000).unwrap().is_sign_negative());
        assert_eq!(f16_bits_to_f32(0x3c00).unwrap(), 1.0);
        assert_eq!(f16_bits_to_f32(0xc100).unwrap(), -2.5);
        assert!((f16_bits_to_f32(0x0001).unwrap() - 2.0f32.powi(-24)).abs() < 1e-12);
        assert_eq!(f16_bits_to_f32(0x7bff).unwrap(), 65504.0);

        // +Inf (0x7c00), -Inf (0xfc00), NaN (0x7e00) -> Tensor error
        assert!(matches!(
            f16_bits_to_f32(0x7c00),
            Err(UdpipeError::Tensor(_))
        ));
        assert!(matches!(
            f16_bits_to_f32(0xfc00),
            Err(UdpipeError::Tensor(_))
        ));
        assert!(matches!(
            f16_bits_to_f32(0x7e00),
            Err(UdpipeError::Tensor(_))
        ));
    }

    #[test]
    fn precomputed_provider_parses_npz_concatenates_files_and_rejects_invalid_archives() {
        let s0 = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let s1 = Tensor::from_vec(vec![1, 3], vec![-1.5, 0.25, 2.0]).unwrap();

        // Support both `arr_0` (compute_wembeddings.py) and `arr_1.npy` (np.savez)
        let npz = encode_npz_stored(&[
            ("arr_1.npy", encode_npy_f32(&s1)),
            ("arr_0", encode_npy_f32(&s0)),
        ]);
        let provider = PrecomputedProvider::from_npz_bytes(&npz).unwrap();
        assert_eq!(provider.dim(), 3);
        assert_eq!(provider.len(), 2);

        let batch = provider
            .compute_embeddings_str(&[&["a", "b"], &["c"]])
            .unwrap();
        assert_eq!(batch.sentences[0], s0);
        assert_eq!(batch.sentences[1], s1);

        // Token count mismatch must fail.
        assert!(matches!(
            provider.compute_embeddings_str(&[&["a"], &["c"]]),
            Err(UdpipeError::Format { .. })
        ));

        // Non-contiguous keys must fail with Format.
        let gap_npz = encode_npz_stored(&[
            ("arr_0", encode_npy_f32(&s0)),
            ("arr_2", encode_npy_f32(&s1)),
        ]);
        assert!(matches!(
            PrecomputedProvider::from_npz_bytes(&gap_npz),
            Err(UdpipeError::Format { .. })
        ));

        // Non-stored compression method (DEFLATED = 8) must fail with BinaryCodec.
        let mut deflated = encode_npz_stored(&[("arr_0", encode_npy_f32(&s0))]);
        // Patch Central Directory compression method (search PK\x01\x02)
        let cd_pos = deflated
            .windows(4)
            .position(|w| w == ZIP_CDH_SIG.to_le_bytes())
            .unwrap();
        deflated[cd_pos + 10] = 8;
        deflated[cd_pos + 11] = 0;
        assert!(matches!(
            PrecomputedProvider::from_npz_bytes(&deflated),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }

    #[test]
    fn decodes_golden_numpy_2_4_4_float16_stored_npz_bytes() {
        // Real ZIP_STORED npz emitted by Python 3.13 + numpy 2.4.4:
        // arr_0 = np.array([[1.0, -2.5], [0.125, 2**-24]], dtype=np.float16)
        const GOLDEN_NPZ: &[u8] = &[
            80, 75, 3, 4, 20, 0, 0, 0, 0, 0, 0, 0, 33, 0, 120, 90, 30, 251, 136, 0, 0, 0, 136, 0,
            0, 0, 5, 0, 0, 0, 97, 114, 114, 95, 48, 147, 78, 85, 77, 80, 89, 1, 0, 118, 0, 123, 39,
            100, 101, 115, 99, 114, 39, 58, 32, 39, 60, 102, 50, 39, 44, 32, 39, 102, 111, 114,
            116, 114, 97, 110, 95, 111, 114, 100, 101, 114, 39, 58, 32, 70, 97, 108, 115, 101, 44,
            32, 39, 115, 104, 97, 112, 101, 39, 58, 32, 40, 50, 44, 32, 50, 41, 44, 32, 125, 32,
            32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
            32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
            32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 10, 0, 60, 0, 193, 0, 48, 1, 0, 80,
            75, 1, 2, 20, 3, 20, 0, 0, 0, 0, 0, 0, 0, 33, 0, 120, 90, 30, 251, 136, 0, 0, 0, 136,
            0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 1, 0, 0, 0, 0, 97, 114, 114, 95, 48,
            80, 75, 5, 6, 0, 0, 0, 0, 1, 0, 1, 0, 51, 0, 0, 0, 171, 0, 0, 0, 0, 0,
        ];
        let provider = PrecomputedProvider::from_npz_bytes(GOLDEN_NPZ).unwrap();
        assert_eq!(provider.len(), 1);
        assert_eq!(provider.dim(), 2);
        let values = provider.sentence(0).unwrap().as_slice();
        assert_eq!(values, &[1.0f32, -2.5, 0.125, 2.0f32.powi(-24)]);

        // Missing file must propagate UdpipeError::Io with path.
        let missing_err =
            PrecomputedProvider::from_npz_file("/nonexistent/udpipe_missing_embeddings.npz")
                .unwrap_err();
        assert!(matches!(missing_err, UdpipeError::Io { path: Some(_), .. }));
    }

    // DD:DQ-86 — Stabilize loopback mock HTTP server request framing, write-half shutdown, and test timeouts deterministically.
    // DD:DQ-89 — Keep production HttpWEmbeddingProvider unchanged while unifying all 5 mock requests behind 15s full-frame reading and write-half shutdown.
    fn read_mock_http_request(stream: &mut TcpStream) -> String {
        let timeout = Duration::from_secs(15);
        stream.set_read_timeout(Some(timeout)).unwrap();
        stream.set_write_timeout(Some(timeout)).unwrap();

        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        let header_end = loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            let n = stream.read(&mut chunk).unwrap();
            assert!(n > 0, "unexpected EOF while reading mock HTTP headers");
            buf.extend_from_slice(&chunk[..n]);
        };

        let header_str = std::str::from_utf8(&buf[..header_end - 4]).unwrap();
        let mut content_length = 0usize;
        for line in header_str.split("\r\n").skip(1) {
            if let Some((name, val)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case("content-length")
            {
                content_length = val.trim().parse::<usize>().unwrap();
            }
        }

        let total_expected = header_end + content_length;
        while buf.len() < total_expected {
            let n = stream.read(&mut chunk).unwrap();
            assert!(
                n > 0,
                "unexpected EOF while reading mock HTTP body (got {}/{total_expected} bytes)",
                buf.len()
            );
            buf.extend_from_slice(&chunk[..n]);
        }

        String::from_utf8_lossy(&buf[..total_expected]).into_owned()
    }

    fn finish_mock_http_stream(mut stream: TcpStream) {
        stream.flush().unwrap();
        let _ = stream.shutdown(std::net::Shutdown::Write);
        drop(stream);
    }

    #[test]
    fn http_provider_talks_to_mock_server_with_eof_chunked_status_and_error_handling() {
        // Reject unsupported scheme and empty model early.
        assert!(matches!(
            HttpWEmbeddingProvider::new(HttpWEmbeddingConfig::new("https://localhost:8000", "m")),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            HttpWEmbeddingProvider::new(HttpWEmbeddingConfig::new("http://localhost:8000", "")),
            Err(UdpipeError::InvalidOption(_))
        ));

        let s0 = Tensor::from_vec(vec![2, 2], vec![0.5, -1.0, 2.0, 0.25]).unwrap();
        let s1 = Tensor::from_vec(vec![1, 2], vec![3.0, -0.5]).unwrap();
        let mut concat_npy = encode_npy_f32(&s0);
        concat_npy.extend_from_slice(&encode_npy_f32(&s1));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let payload_eof = concat_npy.clone();
        let payload_chunked = concat_npy.clone();

        let server = thread::spawn(move || {
            // Request 1: GET /status
            let (mut stream, _) = listener.accept().unwrap();
            let req_text = read_mock_http_request(&mut stream);
            assert!(req_text.starts_with("GET /status HTTP/1.1\r\n"));
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"status\": \"UP\"}",
                )
                .unwrap();
            finish_mock_http_stream(stream);

            // Request 2: POST /wembeddings with wembeddings_server.py EOF-terminated stream
            let (mut stream, _) = listener.accept().unwrap();
            let req_text = read_mock_http_request(&mut stream);
            assert!(req_text.starts_with("POST /wembeddings HTTP/1.1\r\n"));
            assert!(req_text.contains("\"model\":\"test-model\""));
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet_stream\r\n\r\n",
                )
                .unwrap();
            stream.write_all(&payload_eof).unwrap();
            finish_mock_http_stream(stream);

            // Request 3: POST /wembeddings with Transfer-Encoding: chunked
            let (mut stream, _) = listener.accept().unwrap();
            let req_text = read_mock_http_request(&mut stream);
            assert!(req_text.starts_with("POST /wembeddings HTTP/1.1\r\n"));
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                )
                .unwrap();
            let mid = payload_chunked.len() / 2;
            write!(stream, "{:x}\r\n", mid).unwrap();
            stream.write_all(&payload_chunked[..mid]).unwrap();
            stream.write_all(b"\r\n").unwrap();
            write!(stream, "{:x}\r\n", payload_chunked.len() - mid).unwrap();
            stream.write_all(&payload_chunked[mid..]).unwrap();
            stream.write_all(b"\r\n0\r\n\r\n").unwrap();
            finish_mock_http_stream(stream);

            // Request 4: HTTP 500 error
            let (mut stream, _) = listener.accept().unwrap();
            let req_text = read_mock_http_request(&mut stream);
            assert!(req_text.starts_with("POST /wembeddings HTTP/1.1\r\n"));
            stream
                .write_all(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nboom",
                )
                .unwrap();
            finish_mock_http_stream(stream);

            // Request 5: Unsupported Content-Encoding: gzip
            let (mut stream, _) = listener.accept().unwrap();
            let req_text = read_mock_http_request(&mut stream);
            assert!(req_text.starts_with("POST /wembeddings HTTP/1.1\r\n"));
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi",
                )
                .unwrap();
            finish_mock_http_stream(stream);
        });

        let provider = HttpWEmbeddingProvider::new(
            HttpWEmbeddingConfig::new(format!("http://{addr}"), "test-model")
                .with_timeout(Duration::from_secs(15)),
        )
        .unwrap();

        // Empty batch must not touch network.
        let empty_batch = provider.compute_embeddings(&[]).unwrap();
        assert!(empty_batch.is_empty());

        // 1. /status
        assert!(provider.check_status().unwrap());

        // 2. EOF-terminated concatenated .npy response
        let b1 = provider
            .compute_embeddings_str(&[&["A", "B"], &["C"]])
            .unwrap();
        assert_eq!(b1.dim, 2);
        assert_eq!(b1.sentences[0], s0);
        assert_eq!(b1.sentences[1], s1);

        // 3. Chunked response
        let b2 = provider
            .compute_embeddings_str(&[&["A", "B"], &["C"]])
            .unwrap();
        assert_eq!(b2, b1);

        // 4. HTTP 500 -> UdpipeError::Model
        assert!(matches!(
            provider.compute_embeddings_str(&[&["A"]]),
            Err(UdpipeError::Model(_))
        ));

        // 5. Unsupported Content-Encoding -> UdpipeError::Format
        assert!(matches!(
            provider.compute_embeddings_str(&[&["A"]]),
            Err(UdpipeError::Format { .. })
        ));

        server.join().unwrap();
    }
}
