//! Foundational infrastructure crate for UDPipe.
//!
//! Provides unified error handling, Unicode utilities, option parsing,
//! deterministic hashing, and JSON manifest helpers without exposing external
//! crate types in public signatures.

// DD:DQ-1 — Enforce deny(unsafe_code) across udpipe-infra.
// DD:DQ-9 — Expose unified UdpipeError and UdpipeResult<T> from crate root.
// DD:DQ-10 — Expose unilib-equivalent Unicode module.
// DD:DQ-11 — Expose named_values options and deterministic hash modules.
// DD:DQ-12 — Expose deterministic JSON/JSONL and UDPipe 2 manifest module.
// DD:F-2 — Keep external crate types isolated from public API signatures.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod error;
pub mod hash;
pub mod json;
pub mod options;
pub mod unicode;

pub use error::{UdpipeError, UdpipeResult};
pub use options::NamedValues;
