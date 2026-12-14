//! Pure safe Rust cross-platform multithreaded HTTP/1.1 REST server and client for UDPipe.
//!
//! Built directly on `std::net` and the default inference-only `udpipe-resf` crate
//! without introducing any new external dependencies.

// DD:DQ-73 — Incorporate crates/udpipe-server with unidirectional udpipe dependency and zero new external crates.
// DD:DQ-74 — Export deterministic ModelRegistry, UdpipeServer, ServerConfig, ServerLimits, and ServerHandle.
// DD:DQ-75 — Export pure safe Rust HTTP/1.1 transport types and limits.
// DD:DQ-76 — Export pure safe Rust UdpipeClient, RequestEncoding, and REST request/response types.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod client;
pub mod http;
pub mod registry;
pub mod server;

pub use client::{
    ClientConfig, DEFAULT_CLIENT_TIMEOUT_MS, DEFAULT_MAX_RESPONSE_BYTES, ModelDescription,
    ModelsResponse, ProcessRequest, ProcessResponse, RequestEncoding, UdpipeClient,
};
pub use http::{
    DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_HEADER_BYTES, HttpHeaders, HttpLimits, HttpMethod,
    HttpRequest, HttpResponse, HttpStatus, parse_http_request_bytes,
};
pub use registry::{
    ModelCapabilities, ModelEntry, ModelInfo, ModelRegistry, ModelRegistryBuilder, ModelSource,
    ModelSpec,
};
pub use server::{
    DEFAULT_ACKNOWLEDGEMENTS_URL, DEFAULT_MAX_QUEUED_CONNECTIONS, DEFAULT_MAX_SENTENCE_WORDS,
    DEFAULT_TIMEOUT_MS, DEFAULT_WORKER_THREADS, ServerConfig, ServerHandle, ServerLimits,
    UdpipeServer,
};
