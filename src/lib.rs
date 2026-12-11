//! Pure Rust UDPipe library facade.
//!
//! This crate provides the public entry point aligned with the UDPipe pipeline
//! architecture and re-exports foundational infrastructure types.

// DD:DQ-1 — Expose root udpipe facade crate with deny(unsafe_code).
// DD:DQ-3 — Enforce edition 2024 and time-neutral workspace conventions.
// DD:DQ-6 — Re-export stable top-level facade types for ergonomic Rust usage.
// DD:DQ-9 — Re-export unified UdpipeError and UdpipeResult<T> at crate root.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub use udpipe_infra::{NamedValues, UdpipeError, UdpipeResult};

/// Foundational infrastructure utilities re-exported from `udpipe-infra`.
pub mod infra {
    pub use udpipe_infra::*;
}
