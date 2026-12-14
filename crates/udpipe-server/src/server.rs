//! Cross-platform multithreaded HTTP/1.1 REST server (`UdpipeServer`) and UDPipe
//! `/models` + `/process` handlers.
//!
//! Uses `std::net::TcpListener`, a fixed-size worker thread pool, and a bounded
//! connection queue sharing an immutable `Arc<ModelRegistry>` without any
//! OS-specific socket options or async runtime dependencies.

// DD:DQ-5 — Annotate all sentences in a single batch pass through Model::annotate_batch.
// DD:DQ-14 — Mark public server configuration, limits, and handle types #[non_exhaustive].
// DD:DQ-74 — Implement OS-independent TcpListener + bounded worker pool UdpipeServer with graceful shutdown.
// DD:DQ-75 — Implement /models and /process REST endpoints, CORS, HEAD/OPTIONS, NFC billing header, and error mapping.
// DD:DQ-78 — Enforce capability-only /models, no # generator header, default ack URL, tokenizer/generic_tokenizer routing, NFC/max_sentence_words, and /weblicht 404.
// DD:F-1 — Reject invalid configs, malformed inputs, unsupported capabilities, and queue saturation explicitly.
// DD:F-2 — Isolate serde/serde_json serialization strictly behind private internal DTO structs.
// DD:rej:async-http-stack — Use std::net + std::thread bounded pool rather than async HTTP frameworks.

use std::collections::{BTreeMap, VecDeque};
use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::Serialize;
use udpipe_resf::{
    AnnotationTasks, ModelBackend, Pipeline, UdpipeError, UdpipeResult, new_input_format,
    new_output_format,
};

use crate::http::{
    DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_HEADER_BYTES, HttpError, HttpLimits, HttpMethod,
    HttpRequest, HttpResponse, HttpStatus, ReadRequestResult, extract_request_params,
    read_http_request,
};
use crate::registry::ModelRegistry;

/// Default UDPipe 2 acknowledgements URL always prepended to `/process` JSON responses.
pub const DEFAULT_ACKNOWLEDGEMENTS_URL: &str =
    "http://ufal.mff.cuni.cz/udpipe/2#udpipe2_acknowledgements";

/// Default number of worker threads spawned by [`ServerConfig`].
pub const DEFAULT_WORKER_THREADS: usize = 4;

/// Default maximum number of accepted TCP connections waiting in the bounded worker queue.
pub const DEFAULT_MAX_QUEUED_CONNECTIONS: usize = 128;

/// Default maximum number of words permitted in a single sentence (`1000`).
pub const DEFAULT_MAX_SENTENCE_WORDS: usize = 1000;

/// Default socket read/write timeout in milliseconds (`30_000 ms`).
pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;

const ALLOW_MODELS_METHODS: &str = "GET, HEAD, OPTIONS";
const ALLOW_PROCESS_METHODS: &str = "GET, POST, HEAD, OPTIONS";

/// Operational defense limits enforced by [`UdpipeServer`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerLimits {
    /// Maximum HTTP request line + header size in bytes (exceeding returns `413`).
    pub max_header_bytes: usize,
    /// Maximum HTTP request body size in bytes (exceeding returns `413`).
    pub max_body_bytes: usize,
    /// Maximum number of accepted sockets queued for workers (exceeding returns `503`).
    pub max_queued_connections: usize,
    /// Maximum syntactic words allowed per sentence (`Some(1000)` by default; `None` = unlimited).
    pub max_sentence_words: Option<usize>,
    /// Optional socket read timeout per connection.
    pub read_timeout: Option<Duration>,
    /// Optional socket write timeout per connection.
    pub write_timeout: Option<Duration>,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_queued_connections: DEFAULT_MAX_QUEUED_CONNECTIONS,
            max_sentence_words: Some(DEFAULT_MAX_SENTENCE_WORDS),
            read_timeout: Some(Duration::from_millis(DEFAULT_TIMEOUT_MS)),
            write_timeout: Some(Duration::from_millis(DEFAULT_TIMEOUT_MS)),
        }
    }
}

impl ServerLimits {
    /// Creates default [`ServerLimits`].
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

    /// Overrides `max_queued_connections`.
    #[must_use]
    pub const fn with_max_queued_connections(mut self, max_queued_connections: usize) -> Self {
        self.max_queued_connections = max_queued_connections;
        self
    }

    /// Overrides `max_sentence_words` (`None` disables the per-sentence word limit).
    #[must_use]
    pub const fn with_max_sentence_words(mut self, max_sentence_words: Option<usize>) -> Self {
        self.max_sentence_words = max_sentence_words;
        self
    }

    /// Overrides `read_timeout`.
    #[must_use]
    pub const fn with_read_timeout(mut self, read_timeout: Option<Duration>) -> Self {
        self.read_timeout = read_timeout;
        self
    }

    /// Overrides `write_timeout`.
    #[must_use]
    pub const fn with_write_timeout(mut self, write_timeout: Option<Duration>) -> Self {
        self.write_timeout = write_timeout;
        self
    }

    /// Converts header and body limits into [`HttpLimits`].
    #[must_use]
    pub const fn http_limits(&self) -> HttpLimits {
        HttpLimits {
            max_header_bytes: self.max_header_bytes,
            max_body_bytes: self.max_body_bytes,
        }
    }
}

/// Configuration for [`UdpipeServer::bind`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    /// Socket bind address (e.g. `"127.0.0.1:8080"` or `"127.0.0.1:0"` for an ephemeral port).
    pub bind_addr: String,
    /// Fixed number of worker threads (`>= 1`; `0` is rejected with [`UdpipeError::Config`]).
    pub worker_threads: usize,
    /// Operational limits for HTTP parsing, queueing, sentences, and socket timeouts.
    pub limits: ServerLimits,
}

impl ServerConfig {
    /// Creates a [`ServerConfig`] binding `bind_addr` with default worker count and limits.
    #[must_use]
    pub fn new(bind_addr: impl Into<String>) -> Self {
        Self {
            bind_addr: bind_addr.into(),
            worker_threads: DEFAULT_WORKER_THREADS,
            limits: ServerLimits::default(),
        }
    }

    /// Sets the number of fixed worker threads.
    #[must_use]
    pub const fn with_worker_threads(mut self, worker_threads: usize) -> Self {
        self.worker_threads = worker_threads;
        self
    }

    /// Replaces the [`ServerLimits`].
    #[must_use]
    pub const fn with_limits(mut self, limits: ServerLimits) -> Self {
        self.limits = limits;
        self
    }
}

#[derive(Debug)]
struct QueueState {
    queue: VecDeque<TcpStream>,
    shutdown: bool,
}

/// Bound, ready-to-run UDPipe HTTP/1.1 REST server.
#[non_exhaustive]
#[derive(Debug)]
pub struct UdpipeServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    config: ServerConfig,
    registry: Arc<ModelRegistry>,
}

impl UdpipeServer {
    /// Validates `config`, binds the TCP listener, and prepares a [`UdpipeServer`].
    pub fn bind(config: ServerConfig, registry: Arc<ModelRegistry>) -> UdpipeResult<Self> {
        if config.worker_threads == 0 {
            return Err(UdpipeError::Config(
                "ServerConfig::worker_threads must be at least 1".to_string(),
            ));
        }
        if config.limits.max_queued_connections == 0 {
            return Err(UdpipeError::Config(
                "ServerLimits::max_queued_connections must be at least 1".to_string(),
            ));
        }
        if config.limits.max_header_bytes == 0 {
            return Err(UdpipeError::Config(
                "ServerLimits::max_header_bytes must be at least 1".to_string(),
            ));
        }

        let listener = TcpListener::bind(&config.bind_addr)?;
        let local_addr = listener.local_addr()?;

        Ok(Self {
            listener,
            local_addr,
            config,
            registry,
        })
    }

    /// Returns the actual bound socket address (useful when binding port `0`).
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Spawns the accept loop and fixed worker thread pool in the background,
    /// returning a [`ServerHandle`] for graceful shutdown.
    pub fn spawn(self) -> UdpipeResult<ServerHandle> {
        let queue_pair = Arc::new((
            Mutex::new(QueueState {
                queue: VecDeque::with_capacity(self.config.limits.max_queued_connections.min(1024)),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let limits = self.config.limits;
        let local_addr = self.local_addr;

        let mut workers = Vec::with_capacity(self.config.worker_threads);
        for idx in 0..self.config.worker_threads {
            let worker_queue = Arc::clone(&queue_pair);
            let worker_registry = Arc::clone(&self.registry);
            let handle = thread::Builder::new()
                .name(format!("udpipe-worker-{idx}"))
                .spawn(move || {
                    worker_loop(&worker_queue, &worker_registry, limits);
                })?;
            workers.push(handle);
        }

        let accept_queue = Arc::clone(&queue_pair);
        let accept_shutdown = Arc::clone(&shutdown_flag);
        let listener = self.listener;
        let accept_thread = thread::Builder::new()
            .name("udpipe-accept".to_string())
            .spawn(move || {
                accept_loop(
                    listener,
                    &accept_queue,
                    &accept_shutdown,
                    limits.max_queued_connections,
                );
            })?;

        Ok(ServerHandle {
            local_addr,
            shutdown_flag,
            queue_pair,
            accept_thread: Some(accept_thread),
            workers,
        })
    }

    /// Runs the server until `stop` becomes `true`, then deterministically drains
    /// and joins all worker threads.
    pub fn serve_until(self, stop: Arc<AtomicBool>) -> UdpipeResult<()> {
        let handle = self.spawn()?;
        while !stop.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(50));
        }
        handle.shutdown()
    }
}

/// Handle to a running background [`UdpipeServer`] supporting deterministic graceful shutdown.
#[non_exhaustive]
#[derive(Debug)]
pub struct ServerHandle {
    local_addr: SocketAddr,
    shutdown_flag: Arc<AtomicBool>,
    queue_pair: Arc<(Mutex<QueueState>, Condvar)>,
    accept_thread: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
}

impl ServerHandle {
    /// Returns the actual bound socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the `http://` base URL targeting this server's bound socket address.
    #[must_use]
    pub fn base_url(&self) -> String {
        match self.local_addr {
            SocketAddr::V4(v4) => format!("http://{}:{}", v4.ip(), v4.port()),
            SocketAddr::V6(v6) => format!("http://[{}]:{}", v6.ip(), v6.port()),
        }
    }

    /// Signals the server to stop accepting new connections, closes the listener,
    /// wakes all workers, and deterministically joins every thread.
    pub fn shutdown(mut self) -> UdpipeResult<()> {
        self.shutdown_inner()
    }

    fn shutdown_inner(&mut self) -> UdpipeResult<()> {
        self.shutdown_flag.store(true, Ordering::SeqCst);

        // Wake the blocking TcpListener::accept() call cleanly across all platforms.
        let wake_addr = wake_target_addr(self.local_addr);
        let _ = TcpStream::connect_timeout(&wake_addr, Duration::from_millis(250));

        let mut join_err: Option<String> = None;
        if let Some(accept) = self.accept_thread.take()
            && accept.join().is_err()
        {
            join_err = Some("accept thread panicked during shutdown".to_string());
        }

        {
            let (lock, cvar) = &*self.queue_pair;
            let mut state = lock_queue(lock);
            state.shutdown = true;
            cvar.notify_all();
        }

        for worker in self.workers.drain(..) {
            if worker.join().is_err() && join_err.is_none() {
                join_err = Some("worker thread panicked during shutdown".to_string());
            }
        }

        if let Some(msg) = join_err {
            return Err(UdpipeError::Internal(msg));
        }
        Ok(())
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        if self.accept_thread.is_some() || !self.workers.is_empty() {
            let _ = self.shutdown_inner();
        }
    }
}

fn wake_target_addr(addr: SocketAddr) -> SocketAddr {
    match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), addr.port())
        }
        IpAddr::V6(ip) if ip.is_unspecified() => {
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), addr.port())
        }
        _ => addr,
    }
}

fn lock_queue(lock: &Mutex<QueueState>) -> std::sync::MutexGuard<'_, QueueState> {
    match lock.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn accept_loop(
    listener: TcpListener,
    queue_pair: &Arc<(Mutex<QueueState>, Condvar)>,
    shutdown_flag: &Arc<AtomicBool>,
    max_queued: usize,
) {
    loop {
        if shutdown_flag.load(Ordering::SeqCst) {
            break;
        }
        match listener.accept() {
            Ok((mut stream, _peer)) => {
                if shutdown_flag.load(Ordering::SeqCst) {
                    let _ = stream.shutdown(Shutdown::Both);
                    break;
                }

                let saturated = {
                    let (lock, cvar) = &**queue_pair;
                    let mut state = lock_queue(lock);
                    if state.shutdown || state.queue.len() >= max_queued {
                        true
                    } else {
                        state.queue.push_back(stream);
                        cvar.notify_one();
                        continue;
                    }
                };

                if saturated {
                    send_service_unavailable(&mut stream);
                }
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => {
                if shutdown_flag.load(Ordering::SeqCst) {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
        }
    }

    let (lock, cvar) = &**queue_pair;
    let mut state = lock_queue(lock);
    state.shutdown = true;
    cvar.notify_all();
}

fn send_service_unavailable(stream: &mut TcpStream) {
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let resp = HttpResponse::plain_error(
        HttpStatus::ServiceUnavailable,
        "Service unavailable: server request queue is full",
    );
    let _ = resp.write_to(stream, false);
    let _ = stream.shutdown(Shutdown::Both);
}

fn worker_loop(
    queue_pair: &Arc<(Mutex<QueueState>, Condvar)>,
    registry: &Arc<ModelRegistry>,
    limits: ServerLimits,
) {
    loop {
        let stream_opt = {
            let (lock, cvar) = &**queue_pair;
            let mut state = lock_queue(lock);
            while state.queue.is_empty() && !state.shutdown {
                state = match cvar.wait(state) {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
            state.queue.pop_front()
        };

        let Some(mut stream) = stream_opt else {
            break;
        };
        handle_connection(&mut stream, registry, limits);
    }
}

fn handle_connection(stream: &mut TcpStream, registry: &ModelRegistry, limits: ServerLimits) {
    let _ = stream.set_read_timeout(limits.read_timeout);
    let _ = stream.set_write_timeout(limits.write_timeout);

    let (response, omit_body) = match read_http_request(stream, limits.http_limits()) {
        ReadRequestResult::Request(req) => {
            let is_head = req.method == HttpMethod::Head;
            let resp = dispatch_request(&req, registry, limits);
            (resp, is_head)
        }
        ReadRequestResult::Eof => {
            let _ = stream.shutdown(Shutdown::Both);
            return;
        }
        ReadRequestResult::HttpError(err) => {
            (HttpResponse::plain_error(err.status, err.message), false)
        }
        ReadRequestResult::IoError(_) => {
            let _ = stream.shutdown(Shutdown::Both);
            return;
        }
    };

    let _ = response.write_to(stream, omit_body);
    let _ = stream.shutdown(Shutdown::Write);
}

/// Pure in-memory REST dispatcher used by workers and unit tests.
pub(crate) fn dispatch_request(
    req: &HttpRequest,
    registry: &ModelRegistry,
    limits: ServerLimits,
) -> HttpResponse {
    match req.path.as_str() {
        "/models" => handle_models(req, registry),
        "/process" => handle_process(req, registry, limits),
        _ => HttpResponse::plain_error(
            HttpStatus::NotFound,
            format!("Endpoint '{}' not found", req.path),
        ),
    }
}

#[derive(Serialize)]
struct ModelsJsonDto<'a> {
    models: BTreeMap<&'a str, Vec<String>>,
    default_model: &'a str,
}

fn handle_models(req: &HttpRequest, registry: &ModelRegistry) -> HttpResponse {
    match req.method {
        HttpMethod::Options => HttpResponse::cors_preflight(ALLOW_MODELS_METHODS),
        HttpMethod::Get | HttpMethod::Head => {
            let mut models_map = BTreeMap::new();
            for (id, entry) in registry.models() {
                models_map.insert(id.as_str(), entry.info().capability_names());
            }
            let payload = ModelsJsonDto {
                models: models_map,
                default_model: registry.default_model_id(),
            };
            match serde_json::to_vec(&payload) {
                Ok(bytes) => HttpResponse::json(HttpStatus::Ok, bytes),
                Err(err) => HttpResponse::plain_error(
                    HttpStatus::InternalServerError,
                    format!("Failed to serialize /models response: {err}"),
                ),
            }
        }
        _ => HttpResponse::plain_error(
            HttpStatus::MethodNotAllowed,
            format!(
                "Method '{}' is not allowed for /models",
                req.method.as_str()
            ),
        )
        .with_header("Allow", ALLOW_MODELS_METHODS),
    }
}

#[derive(Serialize)]
struct ProcessJsonDto<'a> {
    model: &'a str,
    acknowledgements: Vec<&'a str>,
    result: String,
}

fn handle_process(
    req: &HttpRequest,
    registry: &ModelRegistry,
    limits: ServerLimits,
) -> HttpResponse {
    match req.method {
        HttpMethod::Options => HttpResponse::cors_preflight(ALLOW_PROCESS_METHODS),
        HttpMethod::Get | HttpMethod::Post | HttpMethod::Head => {
            match execute_process(req, registry, limits) {
                Ok(resp) => resp,
                Err(err) => HttpResponse::plain_error(err.status, err.message),
            }
        }
        _ => HttpResponse::plain_error(
            HttpStatus::MethodNotAllowed,
            format!(
                "Method '{}' is not allowed for /process",
                req.method.as_str()
            ),
        )
        .with_header("Allow", ALLOW_PROCESS_METHODS),
    }
}

fn execute_process(
    req: &HttpRequest,
    registry: &ModelRegistry,
    limits: ServerLimits,
) -> Result<HttpResponse, HttpError> {
    let params = extract_request_params(req)?;

    let raw_data = params.get("data").ok_or_else(|| {
        HttpError::new(
            HttpStatus::BadRequest,
            "Required parameter 'data' is missing",
        )
    })?;

    let entry = registry
        .resolve(params.get("model").map(String::as_str))
        .map_err(|err| HttpError::new(HttpStatus::BadRequest, err.to_string()))?;
    let model = entry.model();

    // Input stage selection:
    // If `tokenizer` is present and != "none" (including ""), prefer model.new_tokenizer(opts)
    // even if `input` is also specified. Otherwise use `input` (default "conllu"), supporting
    // `generic_tokenizer` (with options) via top-level `udpipe_resf::new_input_format`.
    let mut reader = match params.get("tokenizer").map(String::as_str) {
        Some(tok_opts) if tok_opts != Pipeline::NONE => {
            if !model.supports_tokenizer() {
                return Err(HttpError::new(
                    HttpStatus::BadRequest,
                    format!("Model '{}' does not support tokenization", entry.id()),
                ));
            }
            model
                .new_tokenizer(tok_opts)
                .map_err(map_client_or_server_error)?
        }
        _ => {
            let input_spec = match params.get("input").map(String::as_str) {
                None | Some("") => "conllu",
                Some(spec) => spec,
            };
            new_input_format(input_spec).map_err(map_client_or_server_error)?
        }
    };

    // Tagger / parser stage selection:
    // Absent or "none" => disabled; "" => active; any other non-empty value => validated by Model (400 on rejection).
    let tagger_str = params.get("tagger").map_or(Pipeline::NONE, String::as_str);
    let parser_str = params.get("parser").map_or(Pipeline::NONE, String::as_str);
    let (tasks, annotator_opts) = AnnotationTasks::from_pipeline_options(tagger_str, parser_str)
        .map_err(|err| HttpError::new(HttpStatus::BadRequest, err.to_string()))?;

    if !tasks.is_empty() && !model.supports_tasks(tasks) {
        return Err(HttpError::new(
            HttpStatus::BadRequest,
            format!(
                "Model '{}' does not support the requested tagger/parser tasks",
                entry.id()
            ),
        ));
    }

    // Output format selection (default "conllu", no auto # generator header).
    let output_spec = match params.get("output").map(String::as_str) {
        None | Some("") => "conllu",
        Some(spec) => spec,
    };
    let mut output_format = new_output_format(output_spec).map_err(map_client_or_server_error)?;

    // NFC normalize input data before tokenization/parsing.
    let normalized_data = udpipe_resf::infra::unicode::normalize_nfc(raw_data);

    reader.reset_document(None);
    let mut sentences = reader
        .read_sentences(&normalized_data)
        .map_err(map_client_or_server_error)?;

    // Enforce max_sentence_words and compute X-Billing-Input-NFC-Len over actual words (skipping root at index 0).
    let mut billing_nfc_len = 0usize;
    for (sent_idx, sentence) in sentences.iter().enumerate() {
        let actual_words = if sentence.words.len() > 1 {
            &sentence.words[1..]
        } else {
            &[]
        };
        if let Some(max_words) = limits.max_sentence_words
            && actual_words.len() > max_words
        {
            return Err(HttpError::new(
                HttpStatus::BadRequest,
                format!(
                    "Sentence {} has {} words, exceeding maximum allowed sentence length of {}",
                    sent_idx + 1,
                    actual_words.len(),
                    max_words
                ),
            ));
        }
        for word in actual_words {
            billing_nfc_len = billing_nfc_len.saturating_add(word.form.chars().count());
        }
    }

    // Single batch call (DQ-5), also validating tagger/parser options via udpipe_resf::Model even on empty sentence batches.
    model
        .annotate_batch(&mut sentences, tasks, &annotator_opts)
        .map_err(map_annotation_error)?;

    let mut out_bytes = Vec::new();
    for sentence in &sentences {
        output_format
            .write_sentence(sentence, &mut out_bytes)
            .map_err(|err| {
                HttpError::new(
                    HttpStatus::InternalServerError,
                    format!("Failed to serialize sentence output: {err}"),
                )
            })?;
    }
    output_format
        .finish_document(&mut out_bytes)
        .map_err(|err| {
            HttpError::new(
                HttpStatus::InternalServerError,
                format!("Failed to finalize document output: {err}"),
            )
        })?;

    let result = String::from_utf8(out_bytes).map_err(|err| {
        HttpError::new(
            HttpStatus::InternalServerError,
            format!("Output formatter produced invalid UTF-8: {err}"),
        )
    })?;

    let mut acknowledgements = Vec::with_capacity(1 + entry.acknowledgements().len());
    acknowledgements.push(DEFAULT_ACKNOWLEDGEMENTS_URL);
    for ack in entry.acknowledgements() {
        if !ack.is_empty() {
            acknowledgements.push(ack.as_str());
        }
    }

    let payload = ProcessJsonDto {
        model: entry.id(),
        acknowledgements,
        result,
    };
    let json_bytes = serde_json::to_vec(&payload).map_err(|err| {
        HttpError::new(
            HttpStatus::InternalServerError,
            format!("Failed to serialize /process JSON response: {err}"),
        )
    })?;

    Ok(HttpResponse::json(HttpStatus::Ok, json_bytes)
        .with_header("X-Billing-Input-NFC-Len", billing_nfc_len.to_string()))
}

fn map_client_or_server_error(err: UdpipeError) -> HttpError {
    match err {
        UdpipeError::InvalidOption(_)
        | UdpipeError::Format { .. }
        | UdpipeError::Unicode(_)
        | UdpipeError::Model(_) => HttpError::new(HttpStatus::BadRequest, err.to_string()),
        other => HttpError::new(HttpStatus::InternalServerError, other.to_string()),
    }
}

fn map_annotation_error(err: UdpipeError) -> HttpError {
    match err {
        UdpipeError::InvalidOption(_) | UdpipeError::Model(_) => {
            HttpError::new(HttpStatus::BadRequest, err.to_string())
        }
        other => HttpError::new(HttpStatus::InternalServerError, other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::{HttpHeaders, HttpMethod};
    use crate::registry::ModelSpec;
    use udpipe_resf::infra::container::{
        MultiwordSplitterSection, TokenizerSection, UdpipeContainer,
    };
    use udpipe_resf::{Model, MultiwordSplitter};

    fn assert_send_sync<T: Send + Sync>() {}

    fn tokenizer_only_registry() -> Arc<ModelRegistry> {
        let section = TokenizerSection::Generic { version: 1 };
        let splitter = MultiwordSplitter::new(2, BTreeMap::new(), BTreeMap::new()).unwrap();
        let mwt = MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap();
        let container = UdpipeContainer::new_tokenizer_only(3, Some(section), Some(mwt)).unwrap();
        let bytes = container.to_tokenizer_only_bytes().unwrap();
        let model = Model::from_bytes(&bytes).unwrap();
        Arc::new(
            ModelRegistry::builder()
                .add_model(
                    ModelSpec::from_model("demo-tok-1.0", model)
                        .with_alias("demo")
                        .with_acknowledgement("https://example.org/demo-ack"),
                )
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn public_server_config_and_limits_are_send_and_sync() {
        assert_send_sync::<ServerLimits>();
        assert_send_sync::<ServerConfig>();
    }

    #[test]
    fn rejects_zero_worker_threads_and_zero_queue_limit() {
        let reg = tokenizer_only_registry();
        assert!(matches!(
            UdpipeServer::bind(
                ServerConfig::new("127.0.0.1:0").with_worker_threads(0),
                Arc::clone(&reg),
            ),
            Err(UdpipeError::Config(_))
        ));
        assert!(matches!(
            UdpipeServer::bind(
                ServerConfig::new("127.0.0.1:0")
                    .with_limits(ServerLimits::new().with_max_queued_connections(0)),
                reg,
            ),
            Err(UdpipeError::Config(_))
        ));
    }

    #[test]
    fn dispatches_routes_methods_nfc_billing_and_sentence_word_cap() {
        let reg = tokenizer_only_registry();

        // /weblicht/* -> 404
        let req_404 = HttpRequest {
            method: HttpMethod::Get,
            target: "/weblicht/service".to_string(),
            path: "/weblicht/service".to_string(),
            query: None,
            version: "HTTP/1.1".to_string(),
            headers: HttpHeaders::new(),
            body: Vec::new(),
        };
        assert_eq!(
            dispatch_request(&req_404, &reg, ServerLimits::default()).status,
            HttpStatus::NotFound
        );

        // POST /models -> 405 with Allow: GET, HEAD, OPTIONS
        let req_405 = HttpRequest {
            method: HttpMethod::Post,
            target: "/models".to_string(),
            path: "/models".to_string(),
            query: None,
            version: "HTTP/1.1".to_string(),
            headers: HttpHeaders::new(),
            body: Vec::new(),
        };
        let resp_405 = dispatch_request(&req_405, &reg, ServerLimits::default());
        assert_eq!(resp_405.status, HttpStatus::MethodNotAllowed);
        assert!(
            resp_405
                .headers
                .iter()
                .any(|(k, v)| k == "Allow" && v == "GET, HEAD, OPTIONS")
        );

        // NFD input "e\u{0301}" normalizes to NFC "é" (1 scalar char)
        let req_nfc = HttpRequest {
            method: HttpMethod::Get,
            target: "/process?tokenizer&data=e%CC%81+abc".to_string(),
            path: "/process".to_string(),
            query: Some("tokenizer&data=e%CC%81+abc".to_string()),
            version: "HTTP/1.1".to_string(),
            headers: HttpHeaders::new(),
            body: Vec::new(),
        };
        let resp_nfc = dispatch_request(&req_nfc, &reg, ServerLimits::default());
        assert_eq!(resp_nfc.status, HttpStatus::Ok);
        // "é" (1) + "abc" (3) = 4
        assert!(
            resp_nfc
                .headers
                .iter()
                .any(|(k, v)| k == "X-Billing-Input-NFC-Len" && v == "4")
        );
        let json: serde_json::Value = serde_json::from_slice(&resp_nfc.body).unwrap();
        assert_eq!(json["model"], "demo-tok-1.0");
        assert_eq!(
            json["acknowledgements"],
            serde_json::json!([DEFAULT_ACKNOWLEDGEMENTS_URL, "https://example.org/demo-ack"])
        );
        let conllu = json["result"].as_str().unwrap();
        assert!(!conllu.contains("# generator"));
        assert!(conllu.contains("\té\t"));

        // Sentence exceeding max_sentence_words -> 400
        let resp_too_long = dispatch_request(
            &req_nfc,
            &reg,
            ServerLimits::new().with_max_sentence_words(Some(1)),
        );
        assert_eq!(resp_too_long.status, HttpStatus::BadRequest);
    }
}
