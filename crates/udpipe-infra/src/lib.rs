//! Foundational infrastructure crate for UDPipe.
//!
//! Provides unified error handling, Unicode utilities, option parsing,
//! deterministic hashing, JSON manifest helpers, little-endian binary codec,
//! pure safe Rust raw LZMA1 compression, and `.udpipe` container reading
//! without exposing external crate types in public signatures.

// DD:DQ-1 — Enforce deny(unsafe_code) across udpipe-infra.
// DD:DQ-9 — Expose unified UdpipeError and UdpipeResult<T> from crate root.
// DD:DQ-10 — Expose unilib-equivalent Unicode module.
// DD:DQ-11 — Expose named_values options and deterministic hash modules.
// DD:DQ-12 — Expose deterministic JSON/JSONL and UDPipe 2 manifest module.
// DD:DQ-15 — Expose pure safe Rust raw LZMA1 module.
// DD:DQ-16 — Expose little-endian binary codec module.
// DD:DQ-17 — Expose .udpipe binary container reader module.
// DD:DQ-18 — Re-export core binary, LZMA, and container types from udpipe-infra root.
// DD:F-2 — Keep external crate types isolated from public API signatures.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod binary;
pub mod container;
pub mod error;
pub mod hash;
pub mod json;
pub mod lzma;
pub mod options;
pub mod unicode;

pub use binary::{BinaryDecoder, BinaryEncoder, BinaryLimits};
pub use container::UdpipeContainer;
pub use error::{UdpipeError, UdpipeResult};
pub use lzma::LzmaLimits;
pub use options::NamedValues;
