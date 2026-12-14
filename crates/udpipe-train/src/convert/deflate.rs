//! Pure safe Rust RFC 1951 DEFLATE, RFC 1952 gzip, and ZIP (`STORED`/`DEFLATED`) readers.
//!
//! Provides zero-dependency decompression for UDPipe 2 `consistent_feats.table`
//! gzip archives and TensorFlow-variable `.npz` archives under strict OOM bounds.

// DD:DQ-68 — Implement pure safe Rust RFC 1952 gzip, RFC 1951 DEFLATE, and ZIP decoders with zero new external crates.
// DD:DQ-71 — Maintain zero new external crates and strict deny(unsafe_code) across training-3.
// DD:DQ-72 — Require strict RFC 1952 gzip framing and reuse pure-Rust DEFLATE for ZIP_STORED and ZIP_DEFLATED .npz entries.
// DD:F-1 — Reject corrupt headers, invalid Huffman codes, CRC32 mismatches, and OOM limit violations explicitly.

use std::collections::BTreeMap;

use udpipe_resf_infra::unicode::validate_utf8;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

const GZIP_ID1: u8 = 0x1F;
const GZIP_ID2: u8 = 0x8B;
const GZIP_CM_DEFLATE: u8 = 0x08;
const GZIP_FLG_FHCRC: u8 = 0x02;
const GZIP_FLG_FEXTRA: u8 = 0x04;
const GZIP_FLG_FNAME: u8 = 0x08;
const GZIP_FLG_FCOMMENT: u8 = 0x10;
const GZIP_FLG_RESERVED: u8 = 0xE0;

const MAX_HUFFMAN_BITS: usize = 15;
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_CDH_SIG: u32 = 0x0201_4b50;
const ZIP_LFH_SIG: u32 = 0x0403_4b50;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATED: u16 = 8;

/// Computes the standard IEEE 802.3 CRC-32 checksum (used by gzip and ZIP).
#[must_use]
pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure_bits(&mut self, count: u32) -> UdpipeResult<()> {
        while self.bit_cnt < count {
            if self.pos >= self.data.len() {
                return Err(UdpipeError::BinaryCodec(
                    "unexpected EOF in DEFLATE bitstream".to_string(),
                ));
            }
            self.bit_buf |= u64::from(self.data[self.pos]) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, count: u32) -> UdpipeResult<u32> {
        if count == 0 {
            return Ok(0);
        }
        self.ensure_bits(count)?;
        let mask = (1u64 << count) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= count;
        self.bit_cnt -= count;
        Ok(val)
    }

    fn read_bit(&mut self) -> UdpipeResult<u32> {
        self.read_bits(1)
    }

    /// Discards the remaining 0..7 bits of the current byte and returns to an exact byte boundary.
    fn align_to_byte(&mut self) {
        let discard = self.bit_cnt % 8;
        if discard > 0 {
            self.bit_buf >>= discard;
            self.bit_cnt -= discard;
        }
        // Push back any whole prefetched bytes so byte-level reads and consumed offset stay exact.
        let prefetched_bytes = (self.bit_cnt / 8) as usize;
        self.pos -= prefetched_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
    }

    fn read_aligned_u16_le(&mut self) -> UdpipeResult<u16> {
        let end = self.pos.checked_add(2).ok_or_else(|| {
            UdpipeError::BinaryCodec("DEFLATE stream offset overflow".to_string())
        })?;
        if end > self.data.len() {
            return Err(UdpipeError::BinaryCodec(
                "unexpected EOF reading stored DEFLATE block length".to_string(),
            ));
        }
        let val = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos = end;
        Ok(val)
    }

    fn read_aligned_slice(&mut self, len: usize) -> UdpipeResult<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or_else(|| {
            UdpipeError::BinaryCodec("DEFLATE stream offset overflow".to_string())
        })?;
        if end > self.data.len() {
            return Err(UdpipeError::BinaryCodec(
                "unexpected EOF reading stored DEFLATE block payload".to_string(),
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn consumed_bytes(&mut self) -> usize {
        self.align_to_byte();
        self.pos
    }
}

struct HuffmanTree {
    counts: [u16; MAX_HUFFMAN_BITS + 1],
    symbols: Vec<u16>,
    max_bits: usize,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8], allow_empty_or_single: bool) -> UdpipeResult<Self> {
        let mut counts = [0u16; MAX_HUFFMAN_BITS + 1];
        let mut max_bits = 0usize;
        let mut nonzero = 0usize;

        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_HUFFMAN_BITS {
                return Err(UdpipeError::BinaryCodec(format!(
                    "DEFLATE Huffman code length {l} exceeds maximum {MAX_HUFFMAN_BITS}"
                )));
            }
            if l > 0 {
                counts[l] = counts[l].checked_add(1).ok_or_else(|| {
                    UdpipeError::BinaryCodec("DEFLATE Huffman count overflow".to_string())
                })?;
                max_bits = max_bits.max(l);
                nonzero += 1;
            }
        }

        if nonzero == 0 {
            if allow_empty_or_single {
                return Ok(Self {
                    counts,
                    symbols: Vec::new(),
                    max_bits: 0,
                });
            }
            return Err(UdpipeError::BinaryCodec(
                "empty DEFLATE Huffman table".to_string(),
            ));
        }

        // Check for oversubscribed (or incomplete) Kraft sum.
        let mut left: i32 = 1;
        for &c in &counts[1..=max_bits] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(UdpipeError::BinaryCodec(
                    "oversubscribed DEFLATE Huffman code lengths".to_string(),
                ));
            }
        }
        if left > 0 && !(allow_empty_or_single && nonzero == 1 && max_bits == 1) {
            return Err(UdpipeError::BinaryCodec(
                "incomplete DEFLATE Huffman code table".to_string(),
            ));
        }

        let mut offsets = [0usize; MAX_HUFFMAN_BITS + 1];
        let mut sum = 0usize;
        for bits in 1..=max_bits {
            offsets[bits] = sum;
            sum += usize::from(counts[bits]);
        }

        let mut symbols = vec![0u16; sum];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l > 0 {
                let sym_u16 = u16::try_from(sym).map_err(|_| {
                    UdpipeError::BinaryCodec("DEFLATE Huffman symbol index overflow".to_string())
                })?;
                symbols[offsets[l]] = sym_u16;
                offsets[l] += 1;
            }
        }

        Ok(Self {
            counts,
            symbols,
            max_bits,
        })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> UdpipeResult<u16> {
        if self.max_bits == 0 {
            return Err(UdpipeError::BinaryCodec(
                "attempted to decode from empty DEFLATE Huffman table".to_string(),
            ));
        }
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for bits in 1..=self.max_bits {
            code |= reader.read_bit()? as i32;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                let offset = (code - first) as usize;
                return self.symbols.get(index + offset).copied().ok_or_else(|| {
                    UdpipeError::BinaryCodec(
                        "DEFLATE Huffman symbol index out of range".to_string(),
                    )
                });
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(UdpipeError::BinaryCodec(
            "invalid DEFLATE Huffman code in stream".to_string(),
        ))
    }
}

fn build_fixed_trees() -> UdpipeResult<(HuffmanTree, HuffmanTree)> {
    let mut lit_lengths = [0u8; 288];
    for len in &mut lit_lengths[0..=143] {
        *len = 8;
    }
    for len in &mut lit_lengths[144..=255] {
        *len = 9;
    }
    for len in &mut lit_lengths[256..=279] {
        *len = 7;
    }
    for len in &mut lit_lengths[280..=287] {
        *len = 8;
    }
    let dist_lengths = [5u8; 32];
    Ok((
        HuffmanTree::from_lengths(&lit_lengths, false)?,
        HuffmanTree::from_lengths(&dist_lengths, false)?,
    ))
}

fn read_dynamic_trees(reader: &mut BitReader<'_>) -> UdpipeResult<(HuffmanTree, HuffmanTree)> {
    let hlit = (reader.read_bits(5)? as usize) + 257;
    let hdist = (reader.read_bits(5)? as usize) + 1;
    let hclen = (reader.read_bits(4)? as usize) + 4;
    if hlit > 286 || hdist > 30 {
        return Err(UdpipeError::BinaryCodec(format!(
            "invalid DEFLATE dynamic Huffman counts: hlit={hlit}, hdist={hdist}"
        )));
    }

    let mut code_lengths = [0u8; 19];
    for &idx in CODE_LENGTH_ORDER.iter().take(hclen) {
        code_lengths[idx] = reader.read_bits(3)? as u8;
    }
    let code_tree = HuffmanTree::from_lengths(&code_lengths, true)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = code_tree.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths.last().ok_or_else(|| {
                    UdpipeError::BinaryCodec(
                        "DEFLATE repeat code 16 with no preceding length".to_string(),
                    )
                })?;
                let repeat = (reader.read_bits(2)? as usize) + 3;
                if lengths.len() + repeat > total {
                    return Err(UdpipeError::BinaryCodec(
                        "DEFLATE code length repeat 16 overflows table size".to_string(),
                    ));
                }
                lengths.resize(lengths.len() + repeat, prev);
            }
            17 => {
                let repeat = (reader.read_bits(3)? as usize) + 3;
                if lengths.len() + repeat > total {
                    return Err(UdpipeError::BinaryCodec(
                        "DEFLATE zero repeat 17 overflows table size".to_string(),
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = (reader.read_bits(7)? as usize) + 11;
                if lengths.len() + repeat > total {
                    return Err(UdpipeError::BinaryCodec(
                        "DEFLATE zero repeat 18 overflows table size".to_string(),
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            other => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "invalid DEFLATE code-length symbol {other}"
                )));
            }
        }
    }

    let lit_slice = &lengths[..hlit];
    let dist_slice = &lengths[hlit..];
    if lit_slice.get(256).copied().unwrap_or(0) == 0 {
        return Err(UdpipeError::BinaryCodec(
            "DEFLATE dynamic literal/length table missing end-of-block symbol 256".to_string(),
        ));
    }

    let lit_tree = HuffmanTree::from_lengths(lit_slice, false)?;
    let dist_tree = HuffmanTree::from_lengths(dist_slice, true)?;
    Ok((lit_tree, dist_tree))
}

fn decode_huffman_block(
    reader: &mut BitReader<'_>,
    lit_tree: &HuffmanTree,
    dist_tree: &HuffmanTree,
    out: &mut Vec<u8>,
    max_output_bytes: usize,
) -> UdpipeResult<()> {
    loop {
        let sym = lit_tree.decode(reader)?;
        match sym {
            0..=255 => {
                if out.len() >= max_output_bytes {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "DEFLATE decompressed output exceeds limit {max_output_bytes} bytes"
                    )));
                }
                out.push(sym as u8);
            }
            256 => break,
            257..=285 => {
                let len_idx = usize::from(sym - 257);
                let extra_len = reader.read_bits(u32::from(LENGTH_EXTRA[len_idx]))? as usize;
                let copy_len = LENGTH_BASE[len_idx] + extra_len;

                let dist_sym = dist_tree.decode(reader)?;
                if dist_sym >= 30 {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "invalid DEFLATE distance symbol {dist_sym}"
                    )));
                }
                let dist_idx = usize::from(dist_sym);
                let extra_dist = reader.read_bits(u32::from(DIST_EXTRA[dist_idx]))? as usize;
                let distance = DIST_BASE[dist_idx] + extra_dist;

                if distance == 0 || distance > out.len() {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "DEFLATE back-reference distance {distance} exceeds output length {}",
                        out.len()
                    )));
                }
                let new_len = out.len().checked_add(copy_len).ok_or_else(|| {
                    UdpipeError::BinaryCodec("DEFLATE output length overflow".to_string())
                })?;
                if new_len > max_output_bytes {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "DEFLATE decompressed output {new_len} exceeds limit {max_output_bytes} bytes"
                    )));
                }
                for _ in 0..copy_len {
                    let b = out[out.len() - distance];
                    out.push(b);
                }
            }
            other => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "invalid DEFLATE literal/length symbol {other}"
                )));
            }
        }
    }
    Ok(())
}

/// Decompresses an RFC 1951 raw DEFLATE stream, returning `(output, consumed_input_bytes)`.
pub(crate) fn inflate_raw(input: &[u8], max_output_bytes: usize) -> UdpipeResult<(Vec<u8>, usize)> {
    let mut reader = BitReader::new(input);
    let mut out = Vec::new();

    loop {
        let bfinal = reader.read_bit()?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                reader.align_to_byte();
                let len = reader.read_aligned_u16_le()?;
                let nlen = reader.read_aligned_u16_le()?;
                if len != !nlen {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "corrupt DEFLATE stored block length complement: len=0x{len:04x}, nlen=0x{nlen:04x}"
                    )));
                }
                let len_usize = usize::from(len);
                let new_len = out.len().checked_add(len_usize).ok_or_else(|| {
                    UdpipeError::BinaryCodec("DEFLATE stored output length overflow".to_string())
                })?;
                if new_len > max_output_bytes {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "DEFLATE decompressed output {new_len} exceeds limit {max_output_bytes} bytes"
                    )));
                }
                let payload = reader.read_aligned_slice(len_usize)?;
                out.extend_from_slice(payload);
            }
            1 => {
                let (lit_tree, dist_tree) = build_fixed_trees()?;
                decode_huffman_block(
                    &mut reader,
                    &lit_tree,
                    &dist_tree,
                    &mut out,
                    max_output_bytes,
                )?;
            }
            2 => {
                let (lit_tree, dist_tree) = read_dynamic_trees(&mut reader)?;
                decode_huffman_block(
                    &mut reader,
                    &lit_tree,
                    &dist_tree,
                    &mut out,
                    max_output_bytes,
                )?;
            }
            _ => {
                return Err(UdpipeError::BinaryCodec(
                    "invalid DEFLATE block type 3".to_string(),
                ));
            }
        }
        if bfinal == 1 {
            break;
        }
    }

    let consumed = reader.consumed_bytes();
    Ok((out, consumed))
}

/// Decompresses a single-member RFC 1952 gzip frame, validating headers, CRC32, and ISIZE.
pub(crate) fn decompress_gzip(bytes: &[u8], max_output_bytes: usize) -> UdpipeResult<Vec<u8>> {
    if bytes.len() < 18 {
        return Err(UdpipeError::BinaryCodec(format!(
            "gzip stream truncated: expected at least 18 bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0] != GZIP_ID1 || bytes[1] != GZIP_ID2 {
        return Err(UdpipeError::BinaryCodec(format!(
            "invalid gzip magic bytes: expected [0x1f, 0x8b], got [0x{:02x}, 0x{:02x}]",
            bytes[0], bytes[1]
        )));
    }
    if bytes[2] != GZIP_CM_DEFLATE {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported gzip compression method {} (expected 8 = DEFLATE)",
            bytes[2]
        )));
    }
    let flg = bytes[3];
    if (flg & GZIP_FLG_RESERVED) != 0 {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported reserved gzip header flags 0x{flg:02x}"
        )));
    }

    let mut pos = 10usize;
    if (flg & GZIP_FLG_FEXTRA) != 0 {
        if pos + 2 > bytes.len() {
            return Err(UdpipeError::BinaryCodec(
                "truncated gzip FEXTRA length".to_string(),
            ));
        }
        let xlen = usize::from(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]));
        pos += 2;
        if pos + xlen > bytes.len() {
            return Err(UdpipeError::BinaryCodec(
                "truncated gzip FEXTRA payload".to_string(),
            ));
        }
        pos += xlen;
    }
    if (flg & GZIP_FLG_FNAME) != 0 {
        pos = skip_zero_terminated(bytes, pos, "FNAME")?;
    }
    if (flg & GZIP_FLG_FCOMMENT) != 0 {
        pos = skip_zero_terminated(bytes, pos, "FCOMMENT")?;
    }
    if (flg & GZIP_FLG_FHCRC) != 0 {
        if pos + 2 > bytes.len() {
            return Err(UdpipeError::BinaryCodec(
                "truncated gzip FHCRC field".to_string(),
            ));
        }
        let expected_hcrc = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        let actual_hcrc = (crc32_ieee(&bytes[..pos]) & 0xFFFF) as u16;
        if actual_hcrc != expected_hcrc {
            return Err(UdpipeError::BinaryCodec(format!(
                "gzip header CRC16 mismatch: expected 0x{expected_hcrc:04x}, got 0x{actual_hcrc:04x}"
            )));
        }
        pos += 2;
    }

    if pos + 8 > bytes.len() {
        return Err(UdpipeError::BinaryCodec(
            "truncated gzip stream before DEFLATE payload and trailer".to_string(),
        ));
    }

    let (decompressed, consumed) = inflate_raw(&bytes[pos..], max_output_bytes)?;
    let trailer_pos = pos + consumed;
    if trailer_pos + 8 != bytes.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "gzip trailer mismatch: expected {} bytes after DEFLATE payload, found {}",
            8,
            bytes.len().saturating_sub(trailer_pos)
        )));
    }

    let expected_crc = u32::from_le_bytes([
        bytes[trailer_pos],
        bytes[trailer_pos + 1],
        bytes[trailer_pos + 2],
        bytes[trailer_pos + 3],
    ]);
    let expected_isize = u32::from_le_bytes([
        bytes[trailer_pos + 4],
        bytes[trailer_pos + 5],
        bytes[trailer_pos + 6],
        bytes[trailer_pos + 7],
    ]);

    let actual_crc = crc32_ieee(&decompressed);
    if actual_crc != expected_crc {
        return Err(UdpipeError::BinaryCodec(format!(
            "gzip CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
        )));
    }
    let actual_isize = (decompressed.len() & 0xFFFF_FFFF) as u32;
    if actual_isize != expected_isize {
        return Err(UdpipeError::BinaryCodec(format!(
            "gzip ISIZE mismatch: expected {expected_isize}, got {actual_isize}"
        )));
    }

    Ok(decompressed)
}

fn skip_zero_terminated(bytes: &[u8], start: usize, field: &str) -> UdpipeResult<usize> {
    let Some(rel) = bytes[start..].iter().position(|&b| b == 0) else {
        return Err(UdpipeError::BinaryCodec(format!(
            "unterminated gzip {field} field"
        )));
    };
    Ok(start + rel + 1)
}

/// Reads all entries from a ZIP archive supporting `ZIP_STORED` (0) and `ZIP_DEFLATED` (8).
pub(crate) fn read_zip_entries(
    bytes: &[u8],
    max_entries: usize,
    max_uncompressed_bytes: usize,
) -> UdpipeResult<BTreeMap<String, Vec<u8>>> {
    if bytes.len() < 22 {
        return Err(UdpipeError::BinaryCodec(
            "ZIP archive shorter than 22-byte EOCD minimum".to_string(),
        ));
    }

    let search_start = bytes.len().saturating_sub(65_535 + 22);
    let mut eocd_pos: Option<usize> = None;
    for pos in (search_start..=bytes.len() - 22).rev() {
        if read_u32_le(bytes, pos) == ZIP_EOCD_SIG {
            let comment_len = usize::from(read_u16_le(bytes, pos + 20));
            if pos + 22 + comment_len == bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        UdpipeError::BinaryCodec("missing ZIP End of Central Directory record".to_string())
    })?;

    let disk_num = read_u16_le(bytes, eocd + 4);
    let cd_disk = read_u16_le(bytes, eocd + 6);
    let entries_on_disk = read_u16_le(bytes, eocd + 8);
    let total_entries = read_u16_le(bytes, eocd + 10);
    let cd_size = read_u32_le(bytes, eocd + 12);
    let cd_offset = read_u32_le(bytes, eocd + 16);

    if disk_num != 0 || cd_disk != 0 || entries_on_disk != total_entries {
        return Err(UdpipeError::BinaryCodec(
            "multi-disk ZIP archives are not supported".to_string(),
        ));
    }
    if total_entries == u16::MAX || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(UdpipeError::BinaryCodec(
            "ZIP64 archives are not supported".to_string(),
        ));
    }
    let entry_count = usize::from(total_entries);
    if entry_count > max_entries {
        return Err(UdpipeError::BinaryCodec(format!(
            "ZIP archive entry count {entry_count} exceeds configured limit {max_entries}"
        )));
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

    let mut out = BTreeMap::new();
    let mut cursor = cd_start;
    let mut total_uncompressed = 0usize;

    for idx in 0..entry_count {
        if cursor + 46 > cd_end || read_u32_le(bytes, cursor) != ZIP_CDH_SIG {
            return Err(UdpipeError::BinaryCodec(format!(
                "corrupt ZIP central directory header at entry {idx}"
            )));
        }
        let flags = read_u16_le(bytes, cursor + 8);
        let method = read_u16_le(bytes, cursor + 10);
        let expected_crc = read_u32_le(bytes, cursor + 16);
        let comp_size = read_u32_le(bytes, cursor + 20) as usize;
        let uncomp_size = read_u32_le(bytes, cursor + 24) as usize;
        let name_len = usize::from(read_u16_le(bytes, cursor + 28));
        let extra_len = usize::from(read_u16_le(bytes, cursor + 30));
        let comment_len = usize::from(read_u16_le(bytes, cursor + 32));
        let lfh_offset = read_u32_le(bytes, cursor + 42) as usize;

        if (flags & 0x0001) != 0 {
            return Err(UdpipeError::BinaryCodec(
                "encrypted ZIP entries are not supported".to_string(),
            ));
        }

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        let next_cursor = name_end + extra_len + comment_len;
        if next_cursor > cd_end {
            return Err(UdpipeError::BinaryCodec(format!(
                "truncated ZIP central directory variable fields at entry {idx}"
            )));
        }
        let name = validate_utf8(&bytes[name_start..name_end])?.to_string();
        cursor = next_cursor;

        if uncomp_size > max_uncompressed_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "ZIP entry '{name}' uncompressed size {uncomp_size} exceeds limit {max_uncompressed_bytes}"
            )));
        }
        total_uncompressed = total_uncompressed.checked_add(uncomp_size).ok_or_else(|| {
            UdpipeError::BinaryCodec("ZIP total uncompressed size overflow".to_string())
        })?;
        if total_uncompressed > max_uncompressed_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "ZIP total uncompressed size {total_uncompressed} exceeds limit {max_uncompressed_bytes}"
            )));
        }

        if lfh_offset + 30 > cd_start || read_u32_le(bytes, lfh_offset) != ZIP_LFH_SIG {
            return Err(UdpipeError::BinaryCodec(format!(
                "corrupt ZIP local file header for entry '{name}'"
            )));
        }
        let lfh_name_len = usize::from(read_u16_le(bytes, lfh_offset + 26));
        let lfh_extra_len = usize::from(read_u16_le(bytes, lfh_offset + 28));
        let data_start = lfh_offset + 30 + lfh_name_len + lfh_extra_len;
        let data_end = data_start.checked_add(comp_size).ok_or_else(|| {
            UdpipeError::BinaryCodec("ZIP entry data offset overflow".to_string())
        })?;
        if data_end > cd_start {
            return Err(UdpipeError::BinaryCodec(format!(
                "ZIP entry '{name}' payload extends past central directory"
            )));
        }

        let raw_payload = &bytes[data_start..data_end];
        let payload = match method {
            ZIP_METHOD_STORED => {
                if comp_size != uncomp_size {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "ZIP STORED entry '{name}' has comp_size {comp_size} != uncomp_size {uncomp_size}"
                    )));
                }
                raw_payload.to_vec()
            }
            ZIP_METHOD_DEFLATED => {
                let (inflated, consumed) = inflate_raw(raw_payload, uncomp_size)?;
                if consumed != comp_size {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "ZIP DEFLATED entry '{name}' consumed {consumed} bytes, expected {comp_size}"
                    )));
                }
                if inflated.len() != uncomp_size {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "ZIP DEFLATED entry '{name}' inflated to {} bytes, expected {uncomp_size}",
                        inflated.len()
                    )));
                }
                inflated
            }
            other => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "unsupported ZIP compression method {other} for entry '{name}' (expected 0=STORED or 8=DEFLATED)"
                )));
            }
        };

        let actual_crc = crc32_ieee(&payload);
        if actual_crc != expected_crc {
            return Err(UdpipeError::BinaryCodec(format!(
                "ZIP CRC32 mismatch for entry '{name}': expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )));
        }

        if out.insert(name.clone(), payload).is_some() {
            return Err(UdpipeError::BinaryCodec(format!(
                "duplicate ZIP entry '{name}'"
            )));
        }
    }

    Ok(out)
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Helper used by tests to wrap arbitrary bytes in a valid RFC 1952 gzip frame using stored DEFLATE blocks.
#[cfg(test)]
pub(crate) fn encode_gzip_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 32);
    // RFC 1952 header: ID1, ID2, CM=8, FLG=0, MTIME=0, XFL=0, OS=255
    out.extend_from_slice(&[GZIP_ID1, GZIP_ID2, GZIP_CM_DEFLATE, 0, 0, 0, 0, 0, 0, 255]);
    let mut offset = 0usize;
    loop {
        let remaining = data.len() - offset;
        let chunk_len = remaining.min(65_535);
        let is_final = offset + chunk_len == data.len();
        out.push(u8::from(is_final)); // bfinal | (btype=0 << 1)
        let len_u16 = chunk_len as u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&(!len_u16).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + chunk_len]);
        offset += chunk_len;
        if is_final {
            break;
        }
    }
    let crc = crc32_ieee(data);
    let isize_val = (data.len() & 0xFFFF_FFFF) as u32;
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&isize_val.to_le_bytes());
    out
}
