//! Pure safe Rust raw LZMA1 decoder, compatible encoder, and UDPipe chunk framing.
//!
//! Matches the wire format of UDPipe 1's `compressor_load.cpp` and
//! `compressor_save.cpp` (`writeEndMark = 0`) at the bit level with zero
//! external compression dependencies and `#![deny(unsafe_code)]`.

// DD:DQ-15 — Implement pure safe Rust raw LZMA1 decoder/encoder and UDPipe chunk framing.
// DD:rej:external-lzma-crates — Avoid external LZMA crates and C FFI dependencies.
// DD:F-1 — Reject corrupt CRCs, invalid props, out-of-range backreferences, and over-limit outputs.

use crate::binary::{BinaryDecoder, BinaryEncoder, BinaryLimits, DEFAULT_MAX_COLLECTION_BYTES};
use crate::error::{UdpipeError, UdpipeResult};

/// Size in bytes of the encoded LZMA1 properties header (`lc`/`lp`/`pb` + LE `u32` `dict_size`).
pub const LZMA_PROPS_SIZE: usize = 5;

/// Minimum dictionary size enforced by Igor Pavlov's `LzmaProps_Decode` (`4 KiB`).
pub const LZMA_DIC_MIN: u32 = 1 << 12;

/// Number of leading range-coder initialization bytes in every raw LZMA1 stream.
pub const RC_INIT_SIZE: usize = 5;

/// Multiplier applied to `uncompressed_len` in UDPipe's chunk header checksum (`poor_crc`).
pub const POOR_CRC_UNCOMPRESSED_MUL: u32 = 19_991;

/// Multiplier applied to `compressed_len` in UDPipe's chunk header checksum (`poor_crc`).
pub const POOR_CRC_COMPRESSED_MUL: u32 = 199_999_991;

/// Constant addend in UDPipe's chunk header checksum (`poor_crc`).
pub const POOR_CRC_ADDEND: u32 = 1_234_567_890;

/// Default maximum decompressed chunk size permitted (`256 MiB`).
pub const DEFAULT_MAX_UNCOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// Default maximum dictionary size accepted from `props_encoded` (`64 MiB`).
pub const DEFAULT_MAX_DICT_BYTES: usize = 64 * 1024 * 1024;

/// Default literal context bits (`lc = 3`) matching `compressor_save.cpp` level 5.
pub const DEFAULT_LC: u8 = 3;

/// Default literal position bits (`lp = 0`) matching `compressor_save.cpp` level 5.
pub const DEFAULT_LP: u8 = 0;

/// Default position bits (`pb = 2`) matching `compressor_save.cpp` level 5.
pub const DEFAULT_PB: u8 = 2;

/// Default dictionary size (`16 MiB`) matching `compressor_save.cpp` level 5.
pub const DEFAULT_DICT_SIZE: u32 = 1 << 24;

const MAX_LC: u8 = 8;
const MAX_LP: u8 = 4;
const MAX_PB: u8 = 4;
const MAX_PROPS_BYTE: u8 = 9 * 5 * 5;

const K_TOP_VALUE: u32 = 1 << 24;
const K_NUM_BIT_MODEL_TOTAL_BITS: u32 = 11;
const K_BIT_MODEL_TOTAL: u16 = 1 << K_NUM_BIT_MODEL_TOTAL_BITS;
const K_PROB_INIT: u16 = K_BIT_MODEL_TOTAL >> 1;
const K_NUM_MOVE_BITS: u32 = 5;

const K_NUM_STATES: usize = 12;
const K_NUM_LIT_STATES: usize = 7;
const K_NUM_POS_BITS_MAX: usize = 4;
const K_NUM_POS_STATES_MAX: usize = 1 << K_NUM_POS_BITS_MAX;

const K_LEN_NUM_LOW_BITS: usize = 3;
const K_LEN_NUM_LOW_SYMBOLS: usize = 1 << K_LEN_NUM_LOW_BITS;
const K_LEN_NUM_MID_BITS: usize = 3;
const K_LEN_NUM_MID_SYMBOLS: usize = 1 << K_LEN_NUM_MID_BITS;
const K_LEN_NUM_HIGH_BITS: usize = 8;
const K_LEN_NUM_HIGH_SYMBOLS: usize = 1 << K_LEN_NUM_HIGH_BITS;

const K_NUM_POS_SLOT_BITS: usize = 6;
const K_NUM_POS_SLOTS: usize = 1 << K_NUM_POS_SLOT_BITS;
const K_NUM_LEN_TO_POS_STATES: usize = 4;

const K_START_POS_MODEL_INDEX: usize = 4;
const K_END_POS_MODEL_INDEX: usize = 14;
const K_NUM_FULL_DISTANCES: usize = 1 << (K_END_POS_MODEL_INDEX >> 1);
const K_NUM_SPEC_POS_PROBS: usize = K_NUM_FULL_DISTANCES - K_END_POS_MODEL_INDEX;

const K_NUM_ALIGN_BITS: usize = 4;
const K_ALIGN_TABLE_SIZE: usize = 1 << K_NUM_ALIGN_BITS;
const K_ALIGN_MASK: u32 = (K_ALIGN_TABLE_SIZE as u32) - 1;

const K_MATCH_MIN_LEN: usize = 2;
const K_MATCH_MAX_LEN: usize =
    K_MATCH_MIN_LEN + K_LEN_NUM_LOW_SYMBOLS + K_LEN_NUM_MID_SYMBOLS + K_LEN_NUM_HIGH_SYMBOLS - 1;

const K_LITERAL_NEXT_STATES: [usize; K_NUM_STATES] = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 4, 5];
const K_MATCH_NEXT_STATES: [usize; K_NUM_STATES] = [7, 7, 7, 7, 7, 7, 7, 10, 10, 10, 10, 10];
const K_REP_NEXT_STATES: [usize; K_NUM_STATES] = [8, 8, 8, 8, 8, 8, 8, 11, 11, 11, 11, 11];
const K_SHORT_REP_NEXT_STATES: [usize; K_NUM_STATES] = [9, 9, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11];

const LZMA_LIT_SIZE: usize = 0x300;
const ENCODER_HASH_BITS: usize = 14;
const ENCODER_HASH_SIZE: usize = 1 << ENCODER_HASH_BITS;
const ENCODER_HASH_MASK: usize = ENCODER_HASH_SIZE - 1;
const ENCODER_MAX_CHAIN: usize = 16;

// DD:DQ-14 — Mark LzmaLimits as #[non_exhaustive] for forward configuration evolution.
/// Memory and decompression safety bounds enforced during raw LZMA1 decoding.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LzmaLimits {
    /// Maximum allowed decompressed output length in bytes.
    pub max_uncompressed_bytes: usize,
    /// Maximum allowed dictionary size declared in `props_encoded`.
    pub max_dict_bytes: usize,
}

impl Default for LzmaLimits {
    fn default() -> Self {
        Self {
            max_uncompressed_bytes: DEFAULT_MAX_UNCOMPRESSED_BYTES,
            max_dict_bytes: DEFAULT_MAX_DICT_BYTES,
        }
    }
}

impl LzmaLimits {
    /// Returns a copy of these limits with an updated decompressed byte cap.
    #[must_use]
    pub const fn with_max_uncompressed_bytes(mut self, max_uncompressed_bytes: usize) -> Self {
        self.max_uncompressed_bytes = max_uncompressed_bytes;
        self
    }

    /// Returns a copy of these limits with an updated dictionary byte cap.
    #[must_use]
    pub const fn with_max_dict_bytes(mut self, max_dict_bytes: usize) -> Self {
        self.max_dict_bytes = max_dict_bytes;
        self
    }
}

/// Decoded 5-byte LZMA1 properties (`lc`, `lp`, `pb`, `dict_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LzmaProps {
    /// Number of literal context bits (`0..=8`).
    pub lc: u8,
    /// Number of literal position bits (`0..=4`).
    pub lp: u8,
    /// Number of position bits (`0..=4`).
    pub pb: u8,
    /// Dictionary size in bytes (clamped to at least [`LZMA_DIC_MIN`] on decode).
    pub dict_size: u32,
}

impl Default for LzmaProps {
    fn default() -> Self {
        Self {
            lc: DEFAULT_LC,
            lp: DEFAULT_LP,
            pb: DEFAULT_PB,
            dict_size: DEFAULT_DICT_SIZE,
        }
    }
}

impl LzmaProps {
    // DD:DQ-19 — Clamp dict_size < 4096 in decode_props and enforce 5-byte header plus full input consumption.
    /// Decodes a 5-byte `props_encoded` header following `LzmaProps_Decode`.
    ///
    /// Rejects `bytes[0] >= 225` (`9 * 5 * 5`) and clamps `dict_size < 4096`
    /// up to [`LZMA_DIC_MIN`] (`4096`), matching `compressor_load.cpp`.
    pub fn decode_props(bytes: [u8; LZMA_PROPS_SIZE]) -> UdpipeResult<Self> {
        let mut d = bytes[0];
        if d >= MAX_PROPS_BYTE {
            return Err(UdpipeError::BinaryCodec(format!(
                "invalid LZMA1 properties byte {d} (must be < {MAX_PROPS_BYTE})"
            )));
        }
        let lc = d % 9;
        d /= 9;
        let lp = d % 5;
        let pb = d / 5;
        let raw_dict = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
        let dict_size = raw_dict.max(LZMA_DIC_MIN);
        Ok(Self {
            lc,
            lp,
            pb,
            dict_size,
        })
    }

    /// Encodes these properties into the 5-byte LZMA1 header format.
    ///
    /// Clamps `lc`, `lp`, `pb` to valid ranges and `dict_size` to at least
    /// [`LZMA_DIC_MIN`] so encoding never overflows; callers that require strict
    /// rejection of out-of-range fields should validate via [`Self::validate`].
    #[must_use]
    pub fn encode_props(&self) -> [u8; LZMA_PROPS_SIZE] {
        let lc = self.lc.min(MAX_LC);
        let lp = self.lp.min(MAX_LP);
        let pb = self.pb.min(MAX_PB);
        let first = (pb * 5 + lp) * 9 + lc;
        let dict_bytes = self.dict_size.max(LZMA_DIC_MIN).to_le_bytes();
        [
            first,
            dict_bytes[0],
            dict_bytes[1],
            dict_bytes[2],
            dict_bytes[3],
        ]
    }

    /// Validates that `lc <= 8`, `lp <= 4`, and `pb <= 4`.
    pub fn validate(&self) -> UdpipeResult<()> {
        if self.lc > MAX_LC || self.lp > MAX_LP || self.pb > MAX_PB {
            return Err(UdpipeError::BinaryCodec(format!(
                "invalid LZMA1 properties (lc={}, lp={}, pb={}; max is 8, 4, 4)",
                self.lc, self.lp, self.pb
            )));
        }
        Ok(())
    }
}

/// Computes UDPipe's 32-bit wrapping header checksum (`poor_crc`) for a compressed chunk.
#[must_use]
pub const fn compute_poor_crc(uncompressed_len: u32, compressed_len: u32) -> u32 {
    uncompressed_len
        .wrapping_mul(POOR_CRC_UNCOMPRESSED_MUL)
        .wrapping_add(compressed_len.wrapping_mul(POOR_CRC_COMPRESSED_MUL))
        .wrapping_add(POOR_CRC_ADDEND)
}

#[derive(Clone)]
struct LenModel {
    choice: u16,
    choice2: u16,
    low: [[u16; K_LEN_NUM_LOW_SYMBOLS]; K_NUM_POS_STATES_MAX],
    mid: [[u16; K_LEN_NUM_MID_SYMBOLS]; K_NUM_POS_STATES_MAX],
    high: [u16; K_LEN_NUM_HIGH_SYMBOLS],
}

impl LenModel {
    fn new() -> Self {
        Self {
            choice: K_PROB_INIT,
            choice2: K_PROB_INIT,
            low: [[K_PROB_INIT; K_LEN_NUM_LOW_SYMBOLS]; K_NUM_POS_STATES_MAX],
            mid: [[K_PROB_INIT; K_LEN_NUM_MID_SYMBOLS]; K_NUM_POS_STATES_MAX],
            high: [K_PROB_INIT; K_LEN_NUM_HIGH_SYMBOLS],
        }
    }

    fn decode(&mut self, rc: &mut RangeDecoder<'_>, pos_state: usize) -> UdpipeResult<usize> {
        if rc.decode_bit(&mut self.choice)? == 0 {
            rc.decode_tree(&mut self.low[pos_state], K_LEN_NUM_LOW_BITS)
        } else if rc.decode_bit(&mut self.choice2)? == 0 {
            Ok(K_LEN_NUM_LOW_SYMBOLS
                + rc.decode_tree(&mut self.mid[pos_state], K_LEN_NUM_MID_BITS)?)
        } else {
            Ok(K_LEN_NUM_LOW_SYMBOLS
                + K_LEN_NUM_MID_SYMBOLS
                + rc.decode_tree(&mut self.high, K_LEN_NUM_HIGH_BITS)?)
        }
    }

    fn encode(&mut self, rc: &mut RangeEncoder, pos_state: usize, symbol: usize) {
        if symbol < K_LEN_NUM_LOW_SYMBOLS {
            rc.encode_bit(&mut self.choice, 0);
            rc.encode_tree(&mut self.low[pos_state], K_LEN_NUM_LOW_BITS, symbol);
        } else {
            rc.encode_bit(&mut self.choice, 1);
            let rem = symbol - K_LEN_NUM_LOW_SYMBOLS;
            if rem < K_LEN_NUM_MID_SYMBOLS {
                rc.encode_bit(&mut self.choice2, 0);
                rc.encode_tree(&mut self.mid[pos_state], K_LEN_NUM_MID_BITS, rem);
            } else {
                rc.encode_bit(&mut self.choice2, 1);
                rc.encode_tree(
                    &mut self.high,
                    K_LEN_NUM_HIGH_BITS,
                    rem - K_LEN_NUM_MID_SYMBOLS,
                );
            }
        }
    }
}

struct LzmaProbModel {
    is_match: [[u16; K_NUM_POS_STATES_MAX]; K_NUM_STATES],
    is_rep: [u16; K_NUM_STATES],
    is_rep_g0: [u16; K_NUM_STATES],
    is_rep_g1: [u16; K_NUM_STATES],
    is_rep_g2: [u16; K_NUM_STATES],
    is_rep0_long: [[u16; K_NUM_POS_STATES_MAX]; K_NUM_STATES],
    pos_slot: [[u16; K_NUM_POS_SLOTS]; K_NUM_LEN_TO_POS_STATES],
    spec_pos: [u16; K_NUM_SPEC_POS_PROBS],
    align: [u16; K_ALIGN_TABLE_SIZE],
    len_coder: LenModel,
    rep_len_coder: LenModel,
    lit_probs: Vec<u16>,
}

impl LzmaProbModel {
    fn new(lc: u8, lp: u8) -> Self {
        let lit_count = LZMA_LIT_SIZE << (usize::from(lc) + usize::from(lp));
        Self {
            is_match: [[K_PROB_INIT; K_NUM_POS_STATES_MAX]; K_NUM_STATES],
            is_rep: [K_PROB_INIT; K_NUM_STATES],
            is_rep_g0: [K_PROB_INIT; K_NUM_STATES],
            is_rep_g1: [K_PROB_INIT; K_NUM_STATES],
            is_rep_g2: [K_PROB_INIT; K_NUM_STATES],
            is_rep0_long: [[K_PROB_INIT; K_NUM_POS_STATES_MAX]; K_NUM_STATES],
            pos_slot: [[K_PROB_INIT; K_NUM_POS_SLOTS]; K_NUM_LEN_TO_POS_STATES],
            spec_pos: [K_PROB_INIT; K_NUM_SPEC_POS_PROBS],
            align: [K_PROB_INIT; K_ALIGN_TABLE_SIZE],
            len_coder: LenModel::new(),
            rep_len_coder: LenModel::new(),
            lit_probs: vec![K_PROB_INIT; lit_count],
        }
    }

    fn lit_table_mut(
        &mut self,
        processed_pos: usize,
        prev_byte: u8,
        lc: u8,
        lp_mask: usize,
    ) -> &mut [u16] {
        let idx = if processed_pos == 0 {
            0
        } else {
            (((processed_pos & lp_mask) << usize::from(lc))
                + (usize::from(prev_byte) >> (8 - usize::from(lc))))
                * LZMA_LIT_SIZE
        };
        &mut self.lit_probs[idx..idx + LZMA_LIT_SIZE]
    }
}

struct RangeDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    fn new(buf: &'a [u8]) -> UdpipeResult<Self> {
        if buf.len() < RC_INIT_SIZE {
            return Err(UdpipeError::BinaryCodec(format!(
                "LZMA1 compressed stream too short: {} bytes (minimum is {RC_INIT_SIZE})",
                buf.len()
            )));
        }
        if buf[0] != 0 {
            return Err(UdpipeError::BinaryCodec(format!(
                "invalid LZMA1 range-coder header byte: expected 0x00, found 0x{:02X}",
                buf[0]
            )));
        }
        let code = u32::from_be_bytes([buf[1], buf[2], buf[3], buf[4]]);
        Ok(Self {
            buf,
            pos: RC_INIT_SIZE,
            range: 0xFFFF_FFFF,
            code,
        })
    }

    fn normalize(&mut self) -> UdpipeResult<()> {
        if self.range < K_TOP_VALUE {
            let byte = *self.buf.get(self.pos).ok_or_else(|| {
                UdpipeError::BinaryCodec(format!(
                    "unexpected end of LZMA1 compressed stream at byte {}",
                    self.pos
                ))
            })?;
            self.pos += 1;
            self.range <<= 8;
            self.code = (self.code << 8) | u32::from(byte);
        }
        Ok(())
    }

    fn decode_bit(&mut self, prob: &mut u16) -> UdpipeResult<usize> {
        self.normalize()?;
        let ttt = u32::from(*prob);
        let bound = (self.range >> K_NUM_BIT_MODEL_TOTAL_BITS) * ttt;
        if self.code < bound {
            self.range = bound;
            *prob = (ttt + ((u32::from(K_BIT_MODEL_TOTAL) - ttt) >> K_NUM_MOVE_BITS)) as u16;
            Ok(0)
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob = (ttt - (ttt >> K_NUM_MOVE_BITS)) as u16;
            Ok(1)
        }
    }

    fn decode_tree(&mut self, probs: &mut [u16], num_bits: usize) -> UdpipeResult<usize> {
        let limit = 1usize << num_bits;
        let mut symbol = 1usize;
        while symbol < limit {
            let bit = self.decode_bit(&mut probs[symbol])?;
            symbol = (symbol << 1) | bit;
        }
        Ok(symbol - limit)
    }

    fn decode_direct_bits(&mut self, num_bits: usize) -> UdpipeResult<u32> {
        let mut result = 0u32;
        for _ in 0..num_bits {
            self.normalize()?;
            self.range >>= 1;
            result <<= 1;
            if self.code >= self.range {
                self.code -= self.range;
                result |= 1;
            }
        }
        Ok(result)
    }

    fn decode_reverse_tree(
        &mut self,
        probs: &mut [u16],
        base_offset: usize,
        num_bits: usize,
    ) -> UdpipeResult<u32> {
        let mut m = 1usize;
        let mut result = 0u32;
        for bit_idx in 0..num_bits {
            let bit = self.decode_bit(&mut probs[base_offset + m - 1])?;
            m = (m << 1) | bit;
            if bit != 0 {
                result |= 1u32 << bit_idx;
            }
        }
        Ok(result)
    }
}

struct RangeEncoder {
    out: Vec<u8>,
    low: u64,
    range: u32,
    cache_size: u64,
    cache: u8,
}

impl RangeEncoder {
    fn new(capacity: usize) -> Self {
        Self {
            out: Vec::with_capacity(capacity),
            low: 0,
            range: 0xFFFF_FFFF,
            cache_size: 1,
            cache: 0,
        }
    }

    fn shift_low(&mut self) {
        let low_lo = self.low as u32;
        let carry = (self.low >> 32) as u8;
        if low_lo < 0xFF00_0000 || carry != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (low_lo >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = u64::from(low_lo << 8);
    }

    fn encode_bit(&mut self, prob: &mut u16, bit: u32) {
        let ttt = u32::from(*prob);
        let new_bound = (self.range >> K_NUM_BIT_MODEL_TOTAL_BITS) * ttt;
        if bit == 0 {
            self.range = new_bound;
            *prob = (ttt + ((u32::from(K_BIT_MODEL_TOTAL) - ttt) >> K_NUM_MOVE_BITS)) as u16;
        } else {
            self.low += u64::from(new_bound);
            self.range -= new_bound;
            *prob = (ttt - (ttt >> K_NUM_MOVE_BITS)) as u16;
        }
        if self.range < K_TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    fn encode_tree(&mut self, probs: &mut [u16], num_bits: usize, symbol: usize) {
        let mut m = 1usize;
        for shift in (0..num_bits).rev() {
            let bit = (symbol >> shift) & 1;
            self.encode_bit(&mut probs[m], bit as u32);
            m = (m << 1) | bit;
        }
    }

    fn encode_reverse_tree(
        &mut self,
        probs: &mut [u16],
        base_offset: usize,
        num_bits: usize,
        mut symbol: u32,
    ) {
        let mut m = 1usize;
        for _ in 0..num_bits {
            let bit = symbol & 1;
            self.encode_bit(&mut probs[base_offset + m - 1], bit);
            m = (m << 1) | (bit as usize);
            symbol >>= 1;
        }
    }

    fn encode_direct_bits(&mut self, value: u32, num_bits: usize) {
        for shift in (0..num_bits).rev() {
            self.range >>= 1;
            if ((value >> shift) & 1) != 0 {
                self.low += u64::from(self.range);
            }
            if self.range < K_TOP_VALUE {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..RC_INIT_SIZE {
            self.shift_low();
        }
        self.out
    }
}

/// Decodes a raw LZMA1 stream (`writeEndMark = 0`) into an exact-length byte buffer.
///
/// Enforces `limits.max_uncompressed_bytes`, `limits.max_dict_bytes`, the
/// 5-byte range-coder header (`compressed[0] == 0x00`), backreference bounds,
/// and exact consumption of the entire `compressed` slice.
pub fn decode_raw_lzma1(
    props: LzmaProps,
    compressed: &[u8],
    uncompressed_len: usize,
    limits: LzmaLimits,
) -> UdpipeResult<Vec<u8>> {
    props.validate()?;
    let effective_dict = props.dict_size.max(LZMA_DIC_MIN) as usize;
    if effective_dict > limits.max_dict_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "LZMA1 dictionary size {effective_dict} exceeds configured limit {}",
            limits.max_dict_bytes
        )));
    }
    if uncompressed_len > limits.max_uncompressed_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "LZMA1 uncompressed length {uncompressed_len} exceeds configured limit {}",
            limits.max_uncompressed_bytes
        )));
    }

    let mut rc = RangeDecoder::new(compressed)?;
    if uncompressed_len == 0 {
        if rc.pos != compressed.len() {
            return Err(UdpipeError::BinaryCodec(format!(
                "trailing bytes in empty LZMA1 stream: consumed {} of {} bytes",
                rc.pos,
                compressed.len()
            )));
        }
        return Ok(Vec::new());
    }

    let mut model = LzmaProbModel::new(props.lc, props.lp);
    let mut out = Vec::with_capacity(uncompressed_len);
    let pb_mask = (1usize << usize::from(props.pb)) - 1;
    let lp_mask = (1usize << usize::from(props.lp)) - 1;

    let mut state: usize = 0;
    let mut rep0: u32 = 1;
    let mut rep1: u32 = 1;
    let mut rep2: u32 = 1;
    let mut rep3: u32 = 1;

    while out.len() < uncompressed_len {
        let processed_pos = out.len();
        let pos_state = processed_pos & pb_mask;

        if rc.decode_bit(&mut model.is_match[state][pos_state])? == 0 {
            let prev_byte = if processed_pos == 0 {
                0
            } else {
                out[processed_pos - 1]
            };
            let lit_probs = model.lit_table_mut(processed_pos, prev_byte, props.lc, lp_mask);

            let byte = if state < K_NUM_LIT_STATES {
                state = K_LITERAL_NEXT_STATES[state];
                let mut symbol = 1usize;
                while symbol < 0x100 {
                    let bit = rc.decode_bit(&mut lit_probs[symbol])?;
                    symbol = (symbol << 1) | bit;
                }
                symbol as u8
            } else {
                let match_idx = processed_pos
                    .checked_sub(rep0 as usize)
                    .filter(|_| (rep0 as usize) <= effective_dict)
                    .ok_or_else(|| {
                        UdpipeError::BinaryCodec(format!(
                            "invalid LZMA1 matched-literal distance {rep0} at position {processed_pos}"
                        ))
                    })?;
                let mut match_byte = usize::from(out[match_idx]);
                let mut offs = 0x100usize;
                state = K_LITERAL_NEXT_STATES[state];
                let mut symbol = 1usize;
                while symbol < 0x100 {
                    match_byte <<= 1;
                    let bit = match_byte & offs;
                    let decoded = rc.decode_bit(&mut lit_probs[offs + bit + symbol])?;
                    symbol = (symbol << 1) | decoded;
                    if decoded == 0 {
                        offs &= !bit;
                    } else {
                        offs &= bit;
                    }
                }
                symbol as u8
            };
            out.push(byte);
            continue;
        }

        let match_len = if rc.decode_bit(&mut model.is_rep[state])? == 0 {
            // New distance match
            let len_sym = model.len_coder.decode(&mut rc, pos_state)?;
            let len_to_pos = len_sym.min(K_NUM_LEN_TO_POS_STATES - 1);
            let pos_slot = rc.decode_tree(&mut model.pos_slot[len_to_pos], K_NUM_POS_SLOT_BITS)?;

            let distance: u32 = if pos_slot < K_START_POS_MODEL_INDEX {
                pos_slot as u32
            } else {
                let num_direct_bits = (pos_slot >> 1) - 1;
                let base = (2u32 | (pos_slot as u32 & 1)) << num_direct_bits;
                if pos_slot < K_END_POS_MODEL_INDEX {
                    let base_plus_one = (base as usize) - pos_slot;
                    let low = rc.decode_reverse_tree(
                        &mut model.spec_pos,
                        base_plus_one,
                        num_direct_bits,
                    )?;
                    base + low
                } else {
                    let direct_high = rc.decode_direct_bits(num_direct_bits - K_NUM_ALIGN_BITS)?;
                    let align_low =
                        rc.decode_reverse_tree(&mut model.align, 1, K_NUM_ALIGN_BITS)?;
                    let dist = base + (direct_high << K_NUM_ALIGN_BITS) + align_low;
                    if dist == u32::MAX {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "unexpected LZMA1 end-of-payload marker at output byte {} of {uncompressed_len}",
                            out.len()
                        )));
                    }
                    dist
                }
            };

            let max_valid_dist = processed_pos.min(effective_dict);
            if (distance as usize) >= max_valid_dist {
                return Err(UdpipeError::BinaryCodec(format!(
                    "LZMA1 match distance {distance} exceeds available history {max_valid_dist} at position {processed_pos}"
                )));
            }

            rep3 = rep2;
            rep2 = rep1;
            rep1 = rep0;
            rep0 = distance + 1;
            state = K_MATCH_NEXT_STATES[state];
            len_sym + K_MATCH_MIN_LEN
        } else {
            // Repeat distance match
            if processed_pos == 0 {
                return Err(UdpipeError::BinaryCodec(
                    "LZMA1 repeat match encountered at position 0 with empty history".to_string(),
                ));
            }
            if rc.decode_bit(&mut model.is_rep_g0[state])? == 0 {
                if rc.decode_bit(&mut model.is_rep0_long[state][pos_state])? == 0 {
                    let src_idx = processed_pos
                        .checked_sub(rep0 as usize)
                        .filter(|_| (rep0 as usize) <= effective_dict)
                        .ok_or_else(|| {
                            UdpipeError::BinaryCodec(format!(
                                "invalid LZMA1 short-rep distance {rep0} at position {processed_pos}"
                            ))
                        })?;
                    out.push(out[src_idx]);
                    state = K_SHORT_REP_NEXT_STATES[state];
                    continue;
                }
            } else {
                let distance = if rc.decode_bit(&mut model.is_rep_g1[state])? == 0 {
                    rep1
                } else {
                    let d = if rc.decode_bit(&mut model.is_rep_g2[state])? == 0 {
                        rep2
                    } else {
                        let d3 = rep3;
                        rep3 = rep2;
                        d3
                    };
                    rep2 = rep1;
                    d
                };
                rep1 = rep0;
                rep0 = distance;
            }
            state = K_REP_NEXT_STATES[state];
            model.rep_len_coder.decode(&mut rc, pos_state)? + K_MATCH_MIN_LEN
        };

        if rep0 == 0 || (rep0 as usize) > processed_pos || (rep0 as usize) > effective_dict {
            return Err(UdpipeError::BinaryCodec(format!(
                "invalid LZMA1 copy distance {rep0} at position {processed_pos}"
            )));
        }
        if out.len() + match_len > uncompressed_len {
            return Err(UdpipeError::BinaryCodec(format!(
                "LZMA1 match of length {match_len} at position {} overflows expected output size {uncompressed_len}",
                out.len()
            )));
        }
        for _ in 0..match_len {
            let src_idx = out.len() - (rep0 as usize);
            out.push(out[src_idx]);
        }
    }

    rc.normalize()?;
    if rc.pos != compressed.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "LZMA1 compressed stream did not consume all bytes: consumed {} of {}",
            rc.pos,
            compressed.len()
        )));
    }
    if rc.code != 0 {
        return Err(UdpipeError::BinaryCodec(format!(
            "corrupted LZMA1 stream tail: range decoder ended with non-zero code 0x{:08X}",
            rc.code
        )));
    }
    Ok(out)
}

fn pos_slot_for_distance(distance: u32) -> usize {
    if distance < 4 {
        distance as usize
    } else {
        let msb = 31 - distance.leading_zeros();
        ((msb << 1) + ((distance >> (msb - 1)) & 1)) as usize
    }
}

fn hash3(input: &[u8], pos: usize) -> usize {
    let b0 = usize::from(input[pos]);
    let b1 = usize::from(input[pos + 1]);
    let b2 = usize::from(input[pos + 2]);
    let mixed = (b0 | (b1 << 8) | (b2 << 16)).wrapping_mul(0x1E35_A7BD);
    (mixed >> (32 - ENCODER_HASH_BITS)) & ENCODER_HASH_MASK
}

fn match_length_at(input: &[u8], pos: usize, cand: usize, max_len: usize) -> usize {
    let mut len = 0usize;
    while len < max_len && input[pos + len] == input[cand + len] {
        len += 1;
    }
    len
}

fn encode_literal(
    rc: &mut RangeEncoder,
    model: &mut LzmaProbModel,
    props: LzmaProps,
    input: &[u8],
    pos: usize,
    state: usize,
    rep0: u32,
) {
    let prev_byte = if pos == 0 { 0 } else { input[pos - 1] };
    let lp_mask = (1usize << usize::from(props.lp)) - 1;
    let lit_probs = model.lit_table_mut(pos, prev_byte, props.lc, lp_mask);
    let mut symbol = usize::from(input[pos]) | 0x100;

    if state < K_NUM_LIT_STATES {
        while symbol < 0x1_0000 {
            rc.encode_bit(&mut lit_probs[symbol >> 8], ((symbol >> 7) & 1) as u32);
            symbol <<= 1;
        }
    } else {
        let mut match_byte = usize::from(input[pos - (rep0 as usize)]);
        let mut offs = 0x100usize;
        while symbol < 0x1_0000 {
            match_byte <<= 1;
            let bit = (symbol >> 7) & 1;
            let idx = offs + (match_byte & offs) + (symbol >> 8);
            rc.encode_bit(&mut lit_probs[idx], bit as u32);
            symbol <<= 1;
            offs &= !(match_byte ^ symbol);
        }
    }
}

/// Encodes `input` into a deterministic raw LZMA1 stream (`writeEndMark = 0`).
///
/// The emitted byte stream conforms strictly to Igor Pavlov's LZMA1 format and
/// can be decoded identically by [`decode_raw_lzma1`] and UDPipe 1's
/// `compressor_load.cpp`.
pub fn encode_raw_lzma1(props: LzmaProps, input: &[u8]) -> UdpipeResult<Vec<u8>> {
    props.validate()?;
    let dict_size = props.dict_size.max(LZMA_DIC_MIN) as usize;

    let mut rc = RangeEncoder::new(input.len() / 2 + 32);
    if input.is_empty() {
        return Ok(rc.finish());
    }

    let mut model = LzmaProbModel::new(props.lc, props.lp);
    let pb_mask = (1usize << usize::from(props.pb)) - 1;
    let mut state: usize = 0;
    let mut reps: [u32; 4] = [1, 1, 1, 1];

    let mut hash_head = vec![u32::MAX; ENCODER_HASH_SIZE];
    let mut hash_prev = vec![u32::MAX; input.len()];

    let insert_hash = |pos: usize, head: &mut [u32], prev: &mut [u32]| {
        if pos + 3 <= input.len() {
            let h = hash3(input, pos);
            prev[pos] = head[h];
            head[h] = pos as u32;
        }
    };

    let mut pos = 0usize;
    while pos < input.len() {
        let pos_state = pos & pb_mask;
        let max_len = (input.len() - pos).min(K_MATCH_MAX_LEN);

        // Check repeat distances first when history is available.
        let mut best_rep_idx: Option<usize> = None;
        let mut best_rep_len = 0usize;
        if pos > 0 && max_len >= K_MATCH_MIN_LEN {
            for (idx, &rep_dist) in reps.iter().enumerate() {
                let d = rep_dist as usize;
                if d <= pos && d <= dict_size {
                    let cand = pos - d;
                    if input[cand] == input[pos] && input[cand + 1] == input[pos + 1] {
                        let len = match_length_at(input, pos, cand, max_len);
                        if len > best_rep_len {
                            best_rep_len = len;
                            best_rep_idx = Some(idx);
                        }
                    }
                }
            }
        }

        // Search 3-byte hash chain for sliding-window matches.
        let mut best_match_len = 0usize;
        let mut best_match_dist = 0u32;
        if pos + 3 <= input.len() {
            let h = hash3(input, pos);
            let mut cur = hash_head[h];
            let mut steps = 0usize;
            while cur != u32::MAX && steps < ENCODER_MAX_CHAIN {
                let cand = cur as usize;
                let dist = pos - cand;
                if dist > dict_size {
                    break;
                }
                if input[cand] == input[pos]
                    && input[cand + 1] == input[pos + 1]
                    && input[cand + 2] == input[pos + 2]
                {
                    let len = match_length_at(input, pos, cand, max_len);
                    if len > best_match_len {
                        best_match_len = len;
                        best_match_dist = (dist - 1) as u32;
                        if len == max_len {
                            break;
                        }
                    }
                }
                cur = hash_prev[cand];
                steps += 1;
            }
            hash_prev[pos] = hash_head[h];
            hash_head[h] = pos as u32;
        }

        // Prefer rep match when it is at least as good as a new match, or a short rep0 match.
        if let Some(rep_idx) = best_rep_idx.filter(|_| best_rep_len >= best_match_len) {
            rc.encode_bit(&mut model.is_match[state][pos_state], 1);
            rc.encode_bit(&mut model.is_rep[state], 1);
            match rep_idx {
                0 => {
                    rc.encode_bit(&mut model.is_rep_g0[state], 0);
                    rc.encode_bit(&mut model.is_rep0_long[state][pos_state], 1);
                }
                1 => {
                    rc.encode_bit(&mut model.is_rep_g0[state], 1);
                    rc.encode_bit(&mut model.is_rep_g1[state], 0);
                    reps.swap(1, 0);
                }
                2 => {
                    rc.encode_bit(&mut model.is_rep_g0[state], 1);
                    rc.encode_bit(&mut model.is_rep_g1[state], 1);
                    rc.encode_bit(&mut model.is_rep_g2[state], 0);
                    let dist = reps[2];
                    reps[2] = reps[1];
                    reps[1] = reps[0];
                    reps[0] = dist;
                }
                _ => {
                    rc.encode_bit(&mut model.is_rep_g0[state], 1);
                    rc.encode_bit(&mut model.is_rep_g1[state], 1);
                    rc.encode_bit(&mut model.is_rep_g2[state], 1);
                    let dist = reps[3];
                    reps[3] = reps[2];
                    reps[2] = reps[1];
                    reps[1] = reps[0];
                    reps[0] = dist;
                }
            }
            model
                .rep_len_coder
                .encode(&mut rc, pos_state, best_rep_len - K_MATCH_MIN_LEN);
            state = K_REP_NEXT_STATES[state];

            for step in 1..best_rep_len {
                insert_hash(pos + step, &mut hash_head, &mut hash_prev);
            }
            pos += best_rep_len;
        } else if best_match_len >= 3 {
            rc.encode_bit(&mut model.is_match[state][pos_state], 1);
            rc.encode_bit(&mut model.is_rep[state], 0);

            let len_sym = best_match_len - K_MATCH_MIN_LEN;
            model.len_coder.encode(&mut rc, pos_state, len_sym);

            let len_to_pos = len_sym.min(K_NUM_LEN_TO_POS_STATES - 1);
            let pos_slot = pos_slot_for_distance(best_match_dist);
            rc.encode_tree(
                &mut model.pos_slot[len_to_pos],
                K_NUM_POS_SLOT_BITS,
                pos_slot,
            );

            if pos_slot >= K_START_POS_MODEL_INDEX {
                let footer_bits = (pos_slot >> 1) - 1;
                let base = (2u32 | (pos_slot as u32 & 1)) << footer_bits;
                let pos_reduced = best_match_dist - base;
                if pos_slot < K_END_POS_MODEL_INDEX {
                    let base_plus_one = (base as usize) - pos_slot;
                    rc.encode_reverse_tree(
                        &mut model.spec_pos,
                        base_plus_one,
                        footer_bits,
                        pos_reduced,
                    );
                } else {
                    rc.encode_direct_bits(
                        pos_reduced >> K_NUM_ALIGN_BITS,
                        footer_bits - K_NUM_ALIGN_BITS,
                    );
                    rc.encode_reverse_tree(
                        &mut model.align,
                        1,
                        K_NUM_ALIGN_BITS,
                        pos_reduced & K_ALIGN_MASK,
                    );
                }
            }

            reps[3] = reps[2];
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = best_match_dist + 1;
            state = K_MATCH_NEXT_STATES[state];

            for step in 1..best_match_len {
                insert_hash(pos + step, &mut hash_head, &mut hash_prev);
            }
            pos += best_match_len;
        } else if pos > 0
            && (reps[0] as usize) <= pos
            && (reps[0] as usize) <= dict_size
            && input[pos - (reps[0] as usize)] == input[pos]
        {
            // Short rep0 (single repeated byte)
            rc.encode_bit(&mut model.is_match[state][pos_state], 1);
            rc.encode_bit(&mut model.is_rep[state], 1);
            rc.encode_bit(&mut model.is_rep_g0[state], 0);
            rc.encode_bit(&mut model.is_rep0_long[state][pos_state], 0);
            state = K_SHORT_REP_NEXT_STATES[state];
            pos += 1;
        } else {
            // Literal byte
            rc.encode_bit(&mut model.is_match[state][pos_state], 0);
            encode_literal(&mut rc, &mut model, props, input, pos, state, reps[0]);
            state = K_LITERAL_NEXT_STATES[state];
            pos += 1;
        }
    }

    Ok(rc.finish())
}

/// Reads and decompresses a single UDPipe LZMA1 chunk from `decoder`.
pub fn decompress_chunk(
    decoder: &mut BinaryDecoder<'_>,
    limits: LzmaLimits,
) -> UdpipeResult<Vec<u8>> {
    let uncompressed_len = decoder.next_u32()?;
    let compressed_len = decoder.next_u32()?;
    let poor_crc = decoder.next_u32()?;

    let expected_crc = compute_poor_crc(uncompressed_len, compressed_len);
    if poor_crc != expected_crc {
        return Err(UdpipeError::BinaryCodec(format!(
            "UDPipe LZMA chunk poor_crc mismatch: expected 0x{expected_crc:08X}, found 0x{poor_crc:08X}"
        )));
    }

    let props_slice = decoder.next_bytes(LZMA_PROPS_SIZE)?;
    let props_arr = [
        props_slice[0],
        props_slice[1],
        props_slice[2],
        props_slice[3],
        props_slice[4],
    ];
    let props = LzmaProps::decode_props(props_arr)?;

    let uncompressed_usize = usize::try_from(uncompressed_len).map_err(|_| {
        UdpipeError::BinaryCodec(format!(
            "LZMA chunk uncompressed length {uncompressed_len} does not fit into usize"
        ))
    })?;
    if uncompressed_usize > limits.max_uncompressed_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "LZMA chunk uncompressed length {uncompressed_usize} exceeds configured limit {}",
            limits.max_uncompressed_bytes
        )));
    }

    let compressed_usize = usize::try_from(compressed_len).map_err(|_| {
        UdpipeError::BinaryCodec(format!(
            "LZMA chunk compressed length {compressed_len} does not fit into usize"
        ))
    })?;
    let compressed = decoder.next_bytes(compressed_usize)?;
    decode_raw_lzma1(props, compressed, uncompressed_usize, limits)
}

/// Reads and decompresses a single UDPipe LZMA1 chunk from `bytes`, returning
/// `(decompressed_bytes, bytes_consumed)`.
pub fn decompress_chunk_slice(bytes: &[u8], limits: LzmaLimits) -> UdpipeResult<(Vec<u8>, usize)> {
    let bin_limits = BinaryLimits::default().with_max_collection_bytes(
        limits
            .max_uncompressed_bytes
            .max(DEFAULT_MAX_COLLECTION_BYTES),
    );
    let mut decoder = BinaryDecoder::with_limits(bytes, bin_limits);
    let output = decompress_chunk(&mut decoder, limits)?;
    Ok((output, decoder.tell()))
}

/// Compresses `input` into UDPipe's framed LZMA1 chunk layout and writes it into `encoder`.
pub fn compress_chunk_into(encoder: &mut BinaryEncoder, input: &[u8]) -> UdpipeResult<()> {
    let uncompressed_len = u32::try_from(input.len()).map_err(|_| {
        UdpipeError::BinaryCodec(format!(
            "input length {} exceeds UDPipe chunk u32::MAX limit",
            input.len()
        ))
    })?;
    let props = LzmaProps::default();
    let compressed = encode_raw_lzma1(props, input)?;
    let compressed_len = u32::try_from(compressed.len()).map_err(|_| {
        UdpipeError::BinaryCodec(format!(
            "compressed length {} exceeds UDPipe chunk u32::MAX limit",
            compressed.len()
        ))
    })?;
    let poor_crc = compute_poor_crc(uncompressed_len, compressed_len);

    encoder.add_u32(uncompressed_len);
    encoder.add_u32(compressed_len);
    encoder.add_u32(poor_crc);
    encoder.add_bytes(&props.encode_props());
    encoder.add_bytes(&compressed);
    Ok(())
}

/// Compresses `input` into a standalone UDPipe LZMA1 chunk byte vector.
pub fn compress_chunk(input: &[u8]) -> UdpipeResult<Vec<u8>> {
    let mut encoder = BinaryEncoder::with_capacity(input.len() / 2 + 32);
    compress_chunk_into(&mut encoder, input)?;
    Ok(encoder.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn props_decode_clamps_small_dict_and_rejects_invalid_first_byte() {
        let props = LzmaProps::decode_props([0x5D, 0x00, 0x00, 0x00, 0x01]).unwrap();
        assert_eq!(props.lc, 3);
        assert_eq!(props.lp, 0);
        assert_eq!(props.pb, 2);
        assert_eq!(props.dict_size, 1 << 24);
        assert_eq!(props.encode_props(), [0x5D, 0x00, 0x00, 0x00, 0x01]);

        // dict_size < 4096 must clamp to LZMA_DIC_MIN (4096)
        let clamped = LzmaProps::decode_props([0x5D, 0x10, 0x00, 0x00, 0x00]).unwrap();
        assert_eq!(clamped.dict_size, LZMA_DIC_MIN);

        // First byte >= 225 must fail
        assert!(matches!(
            LzmaProps::decode_props([225, 0, 0x10, 0, 0]),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }

    #[test]
    fn round_trips_empty_ascii_czech_and_long_distance_binary_patterns() {
        let empty: &[u8] = b"";
        let short = b"Hello, UDPipe 2 in pure safe Rust!";
        let czech = "Příliš žluťoučký kůň úpěl ďábelské ódy. ".repeat(64);

        // Structured binary pattern > 8 KiB exercising rep0..rep3, short-rep, and long matches
        let mut binary = Vec::with_capacity(12_288);
        for i in 0u32..1024 {
            binary.extend_from_slice(&i.to_le_bytes());
        }
        // Repeat earlier slice at distance > 4096 (pos_slot >= 14 direct bits + align bits)
        let prefix_copy = binary[0..2048].to_vec();
        binary.extend_from_slice(&[0xAA; 300]); // RLE / rep0
        binary.extend_from_slice(&prefix_copy);
        binary.extend_from_slice(b"ABCD_EFGH_IJKL_ABCD_EFGH_IJKL_ABCD");

        for payload in [empty, short.as_slice(), czech.as_bytes(), binary.as_slice()] {
            let chunk = compress_chunk(payload).unwrap();
            let (decoded, consumed) =
                decompress_chunk_slice(&chunk, LzmaLimits::default()).unwrap();
            assert_eq!(consumed, chunk.len());
            assert_eq!(decoded, payload);
        }
    }

    #[test]
    fn rejects_corrupt_crc_limits_truncation_and_invalid_backreferences() {
        let sample = b"UDPipe binary chunk integrity check payload repeated repeated repeated.";
        let chunk = compress_chunk(sample).unwrap();

        // Corrupt poor_crc
        let mut bad_crc = chunk.clone();
        bad_crc[8] ^= 0x01;
        assert!(matches!(
            decompress_chunk_slice(&bad_crc, LzmaLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Exceed max_uncompressed_bytes
        let tiny_limit = LzmaLimits::default().with_max_uncompressed_bytes(8);
        assert!(matches!(
            decompress_chunk_slice(&chunk, tiny_limit),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Exceed max_dict_bytes
        let tiny_dict = LzmaLimits::default().with_max_dict_bytes(4096);
        assert!(matches!(
            decompress_chunk_slice(&chunk, tiny_dict),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Corrupt props byte (>= 225)
        let mut bad_props = chunk.clone();
        bad_props[12] = 250;
        assert!(matches!(
            decompress_chunk_slice(&bad_props, LzmaLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Truncated compressed payload
        let truncated = &chunk[..chunk.len() - 2];
        assert!(matches!(
            decompress_chunk_slice(truncated, LzmaLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Bad range-coder leading byte (must be 0x00)
        assert!(matches!(
            decode_raw_lzma1(
                LzmaProps::default(),
                &[0x01, 0, 0, 0, 0],
                0,
                LzmaLimits::default()
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Stream shorter than RC_INIT_SIZE (5 bytes) even for empty output
        assert!(matches!(
            decode_raw_lzma1(
                LzmaProps::default(),
                &[0x00, 0, 0, 0],
                0,
                LzmaLimits::default()
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Trailing unconsumed byte on empty output
        assert!(matches!(
            decode_raw_lzma1(
                LzmaProps::default(),
                &[0x00, 0, 0, 0, 0, 0xFF],
                0,
                LzmaLimits::default()
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // First symbol with code = 0xFFFF_FFFF forces IsMatch=1, IsRep=1 at position 0 -> invalid backreference
        assert!(matches!(
            decode_raw_lzma1(
                LzmaProps::default(),
                &[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
                1,
                LzmaLimits::default()
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }

    #[test]
    fn decodes_golden_chunks_produced_by_original_cpp_compressor_save() {
        // Golden chunks generated by original UDPipe 1 `compressor_save.cpp` (g++ 15.2.1).
        const GOLDEN_CPP_EMPTY: &[u8] = &[
            0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0xA5, 0xCC, 0x30, 0x85, 0x5D, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        const GOLDEN_CPP_SHORT_ASCII: &[u8] = &[
            0x27, 0x00, 0x00, 0x00, 0x2C, 0x00, 0x00, 0x00, 0xC7, 0x3E, 0x27, 0x56, 0x5D, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x2A, 0x91, 0x06, 0x48, 0x7C, 0x57, 0x84, 0xDF, 0x21, 0x44,
            0x04, 0x9B, 0xBC, 0x31, 0xF9, 0x9D, 0xF0, 0xD6, 0x6F, 0x54, 0x51, 0x52, 0x58, 0x54,
            0xA7, 0xFE, 0xD4, 0xF0, 0x09, 0xC1, 0xDB, 0x22, 0x48, 0x8D, 0x83, 0xE5, 0x8F, 0x79,
            0xBA, 0x80, 0x27, 0x4A, 0xE0,
        ];
        const GOLDEN_CPP_CZECH_UTF8: &[u8] = &[
            0xE0, 0x06, 0x00, 0x00, 0x4B, 0x00, 0x00, 0x00, 0x4F, 0xB4, 0xC0, 0xC9, 0x5D, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x28, 0x31, 0x4F, 0x2C, 0x35, 0x90, 0xDC, 0xF4, 0xA7, 0xF8,
            0x56, 0xD3, 0xB2, 0x83, 0x66, 0x85, 0x6D, 0x41, 0xD2, 0xF7, 0xF4, 0x03, 0xDD, 0x2D,
            0xE5, 0x48, 0x74, 0x68, 0x9C, 0xE3, 0x12, 0xC7, 0x98, 0x90, 0xCE, 0x63, 0x5E, 0x89,
            0xB7, 0x24, 0xD6, 0x89, 0xAE, 0x6E, 0x24, 0xCE, 0x53, 0xA6, 0x9C, 0x63, 0x8E, 0x8F,
            0x33, 0x16, 0x60, 0xA8, 0x9E, 0xEA, 0x9D, 0x44, 0x72, 0x98, 0x03, 0x3F, 0x8B, 0xE9,
            0xB5, 0x1F, 0x4C, 0x41, 0xFA, 0x7E, 0x56, 0x00,
        ];
        const GOLDEN_CPP_LONG_DISTANCE_BINARY: &[u8] = &[
            0xA0, 0x14, 0x00, 0x00, 0xA5, 0x00, 0x00, 0x00, 0x65, 0xA1, 0xD4, 0xFE, 0x5D, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x20, 0x93, 0x06, 0x45, 0xEB, 0xF0, 0x33, 0x2A, 0xDF, 0x12,
            0xFD, 0x86, 0x0C, 0xA3, 0x70, 0x2E, 0x8F, 0x32, 0x3F, 0xC0, 0xF1, 0x26, 0x25, 0x19,
            0xC5, 0x7B, 0x76, 0x73, 0x47, 0x43, 0x40, 0x1F, 0xD5, 0x4E, 0x09, 0x21, 0xF7, 0x81,
            0xE7, 0xD9, 0xE3, 0x68, 0x8B, 0xA2, 0x52, 0x7C, 0xF9, 0x5E, 0x53, 0x26, 0x32, 0xE1,
            0x57, 0xA4, 0xFD, 0x6B, 0x0A, 0x00, 0x7C, 0x3C, 0xEA, 0x0D, 0xF8, 0xAE, 0x1C, 0xF8,
            0x11, 0xC4, 0x6C, 0xBA, 0xD8, 0x19, 0x5A, 0xBB, 0x7B, 0x72, 0x78, 0xAC, 0xD9, 0x8D,
            0x0B, 0xB2, 0xF0, 0xEC, 0x88, 0x84, 0x91, 0x4A, 0xC2, 0x04, 0xEF, 0x8B, 0x3D, 0x11,
            0x11, 0x6A, 0x3F, 0x16, 0xF4, 0x31, 0x3D, 0x2C, 0x36, 0x23, 0x90, 0xA6, 0x51, 0x03,
            0x0E, 0xAB, 0x30, 0xE7, 0x41, 0x1D, 0x23, 0x67, 0xE6, 0x9C, 0x04, 0xE1, 0xA5, 0x53,
            0xA9, 0x12, 0x35, 0xD4, 0xC5, 0xBB, 0x7D, 0x17, 0xC6, 0xE1, 0xC6, 0xB1, 0x4F, 0x76,
            0x37, 0xD6, 0x21, 0x0D, 0x49, 0xAB, 0x13, 0xB3, 0xE6, 0x92, 0x2C, 0x4C, 0xAA, 0xDE,
            0x47, 0xF8, 0xDC, 0x28, 0xDD, 0xEF, 0x7F, 0x8D, 0x79, 0x8D, 0x1F, 0x5B, 0x0E, 0xC0,
        ];

        let (empty, n0) = decompress_chunk_slice(GOLDEN_CPP_EMPTY, LzmaLimits::default()).unwrap();
        assert_eq!(n0, GOLDEN_CPP_EMPTY.len());
        assert!(empty.is_empty());

        let (ascii, n1) =
            decompress_chunk_slice(GOLDEN_CPP_SHORT_ASCII, LzmaLimits::default()).unwrap();
        assert_eq!(n1, GOLDEN_CPP_SHORT_ASCII.len());
        assert_eq!(ascii, b"UDPipe 1.2 morphodita_parsito tokenizer");

        let expected_czech = "Příliš žluťoučký kůň úpěl ďábelské ódy.\n".repeat(32);
        let (czech, n2) =
            decompress_chunk_slice(GOLDEN_CPP_CZECH_UTF8, LzmaLimits::default()).unwrap();
        assert_eq!(n2, GOLDEN_CPP_CZECH_UTF8.len());
        assert_eq!(czech, expected_czech.as_bytes());

        let mut expected_bin = Vec::with_capacity(5280);
        let (p0, p1, p2, p3) = (b"ALPHA_01", b"BETA__23", b"GAMMA_45", b"DELTA_67");
        for _ in 0..8 {
            expected_bin.extend_from_slice(p0);
            expected_bin.extend_from_slice(p1);
            expected_bin.extend_from_slice(p2);
            expected_bin.extend_from_slice(p3);
            expected_bin.extend_from_slice(p0);
            expected_bin.extend_from_slice(p2);
            expected_bin.extend_from_slice(p1);
            expected_bin.extend_from_slice(p3);
        }
        let marker: Vec<u8> = (0..64u16).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        expected_bin.extend_from_slice(&marker);
        expected_bin.extend_from_slice(&[0x5A; 128]);
        for _ in 0..280 {
            expected_bin.extend_from_slice(b"0123456789ABCDEF");
        }
        expected_bin.extend_from_slice(&marker);
        expected_bin.extend_from_slice(p0);
        expected_bin.extend_from_slice(p1);
        expected_bin.extend_from_slice(p2);
        expected_bin.extend_from_slice(p3);

        let (bin, n3) =
            decompress_chunk_slice(GOLDEN_CPP_LONG_DISTANCE_BINARY, LzmaLimits::default()).unwrap();
        assert_eq!(n3, GOLDEN_CPP_LONG_DISTANCE_BINARY.len());
        assert_eq!(bin, expected_bin);
    }
}
