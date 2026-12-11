//! Little-endian binary codec compatible with UDPipe 1's `binary_decoder` and `binary_encoder`.
//!
//! All length-prefixed strings and typed collection reads enforce configurable
//! byte limits and remaining-input checks prior to allocation so malformed
//! length prefixes cannot trigger OOM or panics.

// DD:DQ-16 — Implement little-endian BinaryDecoder and BinaryEncoder with OOM guards.
// DD:F-1 — Propagate truncated or over-limit binary reads as UdpipeError::BinaryCodec without panics.

use crate::error::{UdpipeError, UdpipeResult};
use crate::unicode::validate_utf8;

/// Default maximum byte length permitted for a single length-prefixed string (`64 MiB`).
pub const DEFAULT_MAX_STRING_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum byte length permitted for a single raw slice or typed vector read (`256 MiB`).
pub const DEFAULT_MAX_COLLECTION_BYTES: usize = 256 * 1024 * 1024;

/// Sentinel length byte indicating that a 32-bit little-endian string length follows.
pub const LONG_STRING_SENTINEL: u8 = 0xFF;

// DD:DQ-14 — Mark BinaryLimits as #[non_exhaustive] for forward configuration evolution.
/// Allocation and safety bounds enforced by [`BinaryDecoder`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryLimits {
    /// Maximum allowed length in bytes for a length-prefixed string.
    pub max_string_bytes: usize,
    /// Maximum allowed length in bytes for a raw byte slice or typed vector read.
    pub max_collection_bytes: usize,
}

impl Default for BinaryLimits {
    fn default() -> Self {
        Self {
            max_string_bytes: DEFAULT_MAX_STRING_BYTES,
            max_collection_bytes: DEFAULT_MAX_COLLECTION_BYTES,
        }
    }
}

impl BinaryLimits {
    /// Returns a copy of these limits with an updated string byte cap.
    #[must_use]
    pub const fn with_max_string_bytes(mut self, max_string_bytes: usize) -> Self {
        self.max_string_bytes = max_string_bytes;
        self
    }

    /// Returns a copy of these limits with an updated collection byte cap.
    #[must_use]
    pub const fn with_max_collection_bytes(mut self, max_collection_bytes: usize) -> Self {
        self.max_collection_bytes = max_collection_bytes;
        self
    }
}

/// Safe little-endian binary reader over an in-memory byte slice.
#[derive(Debug, Clone)]
pub struct BinaryDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    limits: BinaryLimits,
}

impl<'a> BinaryDecoder<'a> {
    /// Creates a decoder over `data` using [`BinaryLimits::default()`].
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self::with_limits(data, BinaryLimits::default())
    }

    /// Creates a decoder over `data` with explicit OOM safety `limits`.
    #[must_use]
    pub const fn with_limits(data: &'a [u8], limits: BinaryLimits) -> Self {
        Self {
            data,
            pos: 0,
            limits,
        }
    }

    /// Returns the active [`BinaryLimits`] enforced by this decoder.
    #[must_use]
    pub const fn limits(&self) -> BinaryLimits {
        self.limits
    }

    /// Returns `true` if the cursor has reached the end of the underlying slice.
    #[must_use]
    pub const fn is_end(&self) -> bool {
        self.pos >= self.data.len()
    }

    /// Returns the current 0-based byte offset from the start of the buffer.
    #[must_use]
    pub const fn tell(&self) -> usize {
        self.pos
    }

    /// Returns the number of unread bytes remaining in the buffer.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Returns the unread tail slice starting at the current cursor position.
    #[must_use]
    pub fn remaining_slice(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    /// Moves the cursor to `offset`, failing if `offset` lies past the buffer end.
    pub fn seek(&mut self, offset: usize) -> UdpipeResult<()> {
        if offset > self.data.len() {
            return Err(UdpipeError::BinaryCodec(format!(
                "cannot seek to offset {offset} past buffer length {}",
                self.data.len()
            )));
        }
        self.pos = offset;
        Ok(())
    }

    /// Advances the cursor by `len` bytes without reading them.
    pub fn skip(&mut self, len: usize) -> UdpipeResult<()> {
        if len > self.remaining() {
            return Err(UdpipeError::BinaryCodec(format!(
                "cannot skip {len} bytes with only {} bytes remaining at offset {}",
                self.remaining(),
                self.pos
            )));
        }
        self.pos += len;
        Ok(())
    }

    fn read_fixed<const N: usize>(&mut self) -> UdpipeResult<[u8; N]> {
        if N > self.remaining() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unexpected end of binary stream at offset {}: needed {N} bytes, {} remaining",
                self.pos,
                self.remaining()
            )));
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.data[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    /// Reads a single unsigned byte (`next_1B`).
    pub fn next_u8(&mut self) -> UdpipeResult<u8> {
        let [byte] = self.read_fixed::<1>()?;
        Ok(byte)
    }

    /// Reads a little-endian 16-bit unsigned integer (`next_2B`).
    pub fn next_u16(&mut self) -> UdpipeResult<u16> {
        Ok(u16::from_le_bytes(self.read_fixed::<2>()?))
    }

    /// Reads a little-endian 32-bit unsigned integer (`next_4B`).
    pub fn next_u32(&mut self) -> UdpipeResult<u32> {
        Ok(u32::from_le_bytes(self.read_fixed::<4>()?))
    }

    /// Reads a little-endian 32-bit signed integer.
    pub fn next_i32(&mut self) -> UdpipeResult<i32> {
        Ok(i32::from_le_bytes(self.read_fixed::<4>()?))
    }

    /// Reads a little-endian IEEE 754 32-bit floating-point value.
    pub fn next_f32(&mut self) -> UdpipeResult<f32> {
        Ok(f32::from_le_bytes(self.read_fixed::<4>()?))
    }

    /// Reads a little-endian IEEE 754 64-bit floating-point value.
    pub fn next_f64(&mut self) -> UdpipeResult<f64> {
        Ok(f64::from_le_bytes(self.read_fixed::<8>()?))
    }

    /// Reads a raw byte slice of length `len`, checking `max_collection_bytes` and remaining input.
    pub fn next_bytes(&mut self, len: usize) -> UdpipeResult<&'a [u8]> {
        if len > self.limits.max_collection_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "byte slice length {len} exceeds configured collection limit {}",
                self.limits.max_collection_bytes
            )));
        }
        if len > self.remaining() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unexpected end of binary stream at offset {}: needed {len} bytes, {} remaining",
                self.pos,
                self.remaining()
            )));
        }
        let start = self.pos;
        self.pos += len;
        Ok(&self.data[start..self.pos])
    }

    /// Reads a UDPipe length-prefixed byte string without UTF-8 validation.
    ///
    /// Wire layout matches `binary_decoder::next_str`: if the leading byte is
    /// `< 255`, it is the byte length directly; if it equals `255` (`0xFF`),
    /// a 32-bit little-endian byte length follows immediately.
    pub fn next_str_bytes(&mut self) -> UdpipeResult<&'a [u8]> {
        let prefix = self.next_u8()?;
        let len = if prefix < LONG_STRING_SENTINEL {
            usize::from(prefix)
        } else {
            let raw_len = self.next_u32()?;
            usize::try_from(raw_len).map_err(|_| {
                UdpipeError::BinaryCodec(format!(
                    "length-prefixed string size {raw_len} does not fit into usize"
                ))
            })?
        };

        if len > self.limits.max_string_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "string length {len} exceeds configured string limit {}",
                self.limits.max_string_bytes
            )));
        }
        if len > self.remaining() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unexpected end of binary stream while reading {len}-byte string at offset {} ({} remaining)",
                self.pos,
                self.remaining()
            )));
        }

        let start = self.pos;
        self.pos += len;
        Ok(&self.data[start..self.pos])
    }

    /// Reads a UDPipe length-prefixed UTF-8 string and validates it strictly.
    pub fn next_str(&mut self) -> UdpipeResult<&'a str> {
        let bytes = self.next_str_bytes()?;
        validate_utf8(bytes)
    }

    /// Reads `count` little-endian `u32` values after verifying overflow, limits, and remaining input.
    pub fn next_u32_vec(&mut self, count: usize) -> UdpipeResult<Vec<u32>> {
        let byte_len = count.checked_mul(size_of::<u32>()).ok_or_else(|| {
            UdpipeError::BinaryCodec(format!(
                "u32 vector element count {count} overflows byte length calculation"
            ))
        })?;
        let raw = self.next_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(size_of::<u32>()) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Reads `count` little-endian `f32` values after verifying overflow, limits, and remaining input.
    pub fn next_f32_vec(&mut self, count: usize) -> UdpipeResult<Vec<f32>> {
        let byte_len = count.checked_mul(size_of::<f32>()).ok_or_else(|| {
            UdpipeError::BinaryCodec(format!(
                "f32 vector element count {count} overflows byte length calculation"
            ))
        })?;
        let raw = self.next_bytes(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(size_of::<f32>()) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

/// Safe little-endian binary writer producing UDPipe-compatible byte streams.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BinaryEncoder {
    buf: Vec<u8>,
}

impl BinaryEncoder {
    /// Creates an empty [`BinaryEncoder`].
    #[must_use]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates an empty [`BinaryEncoder`] with preallocated capacity `cap` in bytes.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    /// Consumes the encoder and returns the accumulated byte buffer.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Borrows the accumulated bytes written so far.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Returns the number of bytes written so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if no bytes have been written yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Appends a single unsigned byte (`add_1B`).
    pub fn add_u8(&mut self, value: u8) {
        self.buf.push(value);
    }

    /// Appends a little-endian 16-bit unsigned integer (`add_2B`).
    pub fn add_u16(&mut self, value: u16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian 32-bit unsigned integer (`add_4B`).
    pub fn add_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian 32-bit signed integer.
    pub fn add_i32(&mut self, value: i32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian IEEE 754 32-bit floating-point value.
    pub fn add_f32(&mut self, value: f32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian IEEE 754 64-bit floating-point value.
    pub fn add_f64(&mut self, value: f64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends raw bytes verbatim (`add_data`).
    pub fn add_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Appends a UDPipe length-prefixed byte string (`add_str`).
    ///
    /// Lengths `< 255` use a 1-byte prefix; lengths `>= 255` use `0xFF`
    /// followed by a 32-bit little-endian length. Returns
    /// [`UdpipeError::BinaryCodec`] if `bytes.len()` exceeds `u32::MAX`.
    pub fn add_str_bytes(&mut self, bytes: &[u8]) -> UdpipeResult<()> {
        let len_u32 = u32::try_from(bytes.len()).map_err(|_| {
            UdpipeError::BinaryCodec(format!(
                "string length {} exceeds u32::MAX limit",
                bytes.len()
            ))
        })?;
        if bytes.len() < usize::from(LONG_STRING_SENTINEL) {
            self.add_u8(bytes.len() as u8);
        } else {
            self.add_u8(LONG_STRING_SENTINEL);
            self.add_u32(len_u32);
        }
        self.add_bytes(bytes);
        Ok(())
    }

    /// Appends a UDPipe length-prefixed UTF-8 string.
    pub fn add_str(&mut self, s: &str) -> UdpipeResult<()> {
        self.add_str_bytes(s.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_all_primitives_and_typed_vectors() {
        let mut enc = BinaryEncoder::with_capacity(64);
        assert!(enc.is_empty());

        enc.add_u8(0xAB);
        enc.add_u16(0x1234);
        enc.add_u32(0xDEAD_BEEF);
        enc.add_i32(-42_000);
        enc.add_f32(3.25_f32);
        enc.add_f64(-123.456_789_f64);
        for &v in &[10u32, 20, 30] {
            enc.add_u32(v);
        }
        for &v in &[1.5_f32, -2.25_f32] {
            enc.add_f32(v);
        }
        enc.add_bytes(&[9, 8, 7]);
        assert_eq!(enc.len(), enc.as_bytes().len());

        let bytes = enc.into_bytes();
        let mut dec = BinaryDecoder::new(&bytes);
        assert!(!dec.is_end());
        assert_eq!(dec.tell(), 0);
        assert_eq!(dec.next_u8().unwrap(), 0xAB);
        assert_eq!(dec.next_u16().unwrap(), 0x1234);
        assert_eq!(dec.next_u32().unwrap(), 0xDEAD_BEEF);
        assert_eq!(dec.next_i32().unwrap(), -42_000);
        assert_eq!(dec.next_f32().unwrap(), 3.25_f32);
        assert_eq!(dec.next_f64().unwrap(), -123.456_789_f64);
        assert_eq!(dec.next_u32_vec(3).unwrap(), vec![10, 20, 30]);
        assert_eq!(dec.next_f32_vec(2).unwrap(), vec![1.5_f32, -2.25_f32]);
        assert_eq!(dec.next_bytes(3).unwrap(), &[9, 8, 7]);
        assert!(dec.is_end());
        assert_eq!(dec.remaining(), 0);
        assert!(dec.remaining_slice().is_empty());
    }

    #[test]
    fn round_trips_string_length_boundaries_and_validates_utf8() {
        let s0 = String::new();
        let s254 = "a".repeat(254);
        let s255 = "b".repeat(255);
        let s256 = "ě".repeat(128); // 256 UTF-8 bytes

        let mut enc = BinaryEncoder::new();
        enc.add_str(&s0).unwrap();
        enc.add_str(&s254).unwrap();
        enc.add_str(&s255).unwrap();
        enc.add_str(&s256).unwrap();

        let bytes = enc.into_bytes();
        // Verify exact wire prefixes: 0, 254, [0xFF, 255, 0, 0, 0], [0xFF, 0, 1, 0, 0]
        assert_eq!(bytes[0], 0);
        assert_eq!(bytes[1], 254);
        let pos_255 = 1 + 1 + 254;
        assert_eq!(&bytes[pos_255..pos_255 + 5], &[0xFF, 255, 0, 0, 0]);
        let pos_256 = pos_255 + 5 + 255;
        assert_eq!(&bytes[pos_256..pos_256 + 5], &[0xFF, 0, 1, 0, 0]);

        let mut dec = BinaryDecoder::new(&bytes);
        assert_eq!(dec.next_str().unwrap(), s0);
        assert_eq!(dec.next_str().unwrap(), s254);
        assert_eq!(dec.next_str().unwrap(), s255);
        assert_eq!(dec.next_str().unwrap(), s256);
        assert!(dec.is_end());

        // Invalid UTF-8 bytes succeed with next_str_bytes but fail with next_str
        let mut bad_enc = BinaryEncoder::new();
        bad_enc.add_str_bytes(&[0xC3, 0x28]).unwrap();
        let bad_bytes = bad_enc.into_bytes();
        let mut raw_dec = BinaryDecoder::new(&bad_bytes);
        assert_eq!(raw_dec.next_str_bytes().unwrap(), &[0xC3, 0x28]);

        raw_dec.seek(0).unwrap();
        assert!(matches!(raw_dec.next_str(), Err(UdpipeError::Unicode(_))));
    }

    #[test]
    fn cursor_navigation_truncation_and_oom_limits_fail_safely() {
        let data = [1u8, 2, 3, 4, 5, 6];
        let mut dec = BinaryDecoder::new(&data);
        dec.skip(2).unwrap();
        assert_eq!(dec.tell(), 2);
        assert_eq!(dec.remaining(), 4);
        assert_eq!(dec.remaining_slice(), &[3, 4, 5, 6]);
        dec.seek(6).unwrap();
        assert!(dec.is_end());
        assert!(matches!(dec.seek(7), Err(UdpipeError::BinaryCodec(_))));
        assert!(matches!(dec.skip(1), Err(UdpipeError::BinaryCodec(_))));
        assert!(matches!(dec.next_u8(), Err(UdpipeError::BinaryCodec(_))));

        // Truncated u32
        let mut short_dec = BinaryDecoder::new(&[1, 2, 3]);
        assert!(matches!(
            short_dec.next_u32(),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // OOM guard on malicious length prefix (0xFF followed by 0xFFFFFFFF)
        let malicious_str = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        let limits = BinaryLimits::default()
            .with_max_string_bytes(16)
            .with_max_collection_bytes(16);
        let mut guarded = BinaryDecoder::with_limits(&malicious_str, limits);
        assert_eq!(guarded.limits(), limits);
        assert!(matches!(
            guarded.next_str_bytes(),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Overflowing count and over-limit collection
        let mut vec_dec = BinaryDecoder::with_limits(&[0u8; 32], limits);
        assert!(matches!(
            vec_dec.next_u32_vec(usize::MAX),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            vec_dec.next_u32_vec(5), // 20 bytes > 16-byte limit
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            vec_dec.next_f32_vec(5),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            vec_dec.next_bytes(17),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }
}
