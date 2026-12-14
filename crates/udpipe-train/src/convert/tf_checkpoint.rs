//! Pure safe Rust TensorFlow BundleV2 checkpoint reader (LevelDB SSTable `.index`,
//! Snappy block decompression, masked CRC32C, minimal protobuf `BundleHeaderProto` /
//! `BundleEntryProto`, and multi-shard / multi-slice `f32` reassembly).

// DD:DQ-68 — Read TensorFlow BundleV2 checkpoints (.index/.data-*) in pure safe Rust with zero external crates.
// DD:DQ-71 — Maintain zero new external crates and strict deny(unsafe_code) across training-3.
// DD:DQ-72 — Enforce SSTable and BundleEntryProto masked CRC32C checks, N-D TensorSliceProto reassembly, and checkpoint prefix discovery order.
// DD:F-1 — Verify SSTable magic, masked CRC32C, protobuf wire framing, slice coverage, bounds, and finite f32 values.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use udpipe_resf_infra::unicode::validate_utf8;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};
use udpipe_resf_neural::Tensor;

use super::ConvertLimits;

const SSTABLE_FOOTER_LEN: usize = 48;
const SSTABLE_MAGIC: u64 = 0xdb47_7524_8b80_fb57;
const SSTABLE_BLOCK_TRAILER_LEN: usize = 5;
const SSTABLE_COMP_NONE: u8 = 0x00;
const SSTABLE_COMP_SNAPPY: u8 = 0x01;

const TF_CRC_MASK_DELTA: u32 = 0xa282_ead8;
const TF_DTYPE_FLOAT: i32 = 1;
const TF_ENDIAN_LITTLE: i32 = 0;

/// Computes CRC32C (Castagnoli polynomial `0x82F63B78`).
#[must_use]
pub(crate) fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Applies TensorFlow / LevelDB CRC32C masking.
#[must_use]
pub(crate) const fn mask_crc32c(crc: u32) -> u32 {
    crc.rotate_right(15).wrapping_add(TF_CRC_MASK_DELTA)
}

/// Pure safe Rust Snappy decompressor enforcing `max_output_bytes`.
pub(crate) fn decompress_snappy(input: &[u8], max_output_bytes: usize) -> UdpipeResult<Vec<u8>> {
    let (uncomp_len_u64, mut pos) = decode_varint64(input, 0)?;
    let uncomp_len = usize::try_from(uncomp_len_u64).map_err(|_| {
        UdpipeError::BinaryCodec("Snappy uncompressed length overflows usize".to_string())
    })?;
    if uncomp_len > max_output_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "Snappy uncompressed length {uncomp_len} exceeds limit {max_output_bytes}"
        )));
    }

    let mut out = Vec::with_capacity(uncomp_len);

    while pos < input.len() {
        let tag = input[pos];
        pos += 1;
        match tag & 0x03 {
            0 => {
                let len_code = usize::from(tag >> 2);
                let lit_len = if len_code < 60 {
                    len_code + 1
                } else {
                    let extra_bytes = len_code - 59;
                    if pos + extra_bytes > input.len() {
                        return Err(UdpipeError::BinaryCodec(
                            "truncated Snappy literal length field".to_string(),
                        ));
                    }
                    let mut n = 0usize;
                    for i in 0..extra_bytes {
                        n |= usize::from(input[pos + i]) << (8 * i);
                    }
                    pos += extra_bytes;
                    n.checked_add(1).ok_or_else(|| {
                        UdpipeError::BinaryCodec("Snappy literal length overflow".to_string())
                    })?
                };

                let end = pos.checked_add(lit_len).ok_or_else(|| {
                    UdpipeError::BinaryCodec("Snappy literal offset overflow".to_string())
                })?;
                if end > input.len() {
                    return Err(UdpipeError::BinaryCodec(
                        "truncated Snappy literal payload".to_string(),
                    ));
                }
                let new_len = out.len().checked_add(lit_len).ok_or_else(|| {
                    UdpipeError::BinaryCodec("Snappy output length overflow".to_string())
                })?;
                if new_len > uncomp_len {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "Snappy literal exceeds declared uncompressed length {uncomp_len}"
                    )));
                }
                out.extend_from_slice(&input[pos..end]);
                pos = end;
            }
            1 => {
                if pos >= input.len() {
                    return Err(UdpipeError::BinaryCodec(
                        "truncated Snappy 1-byte copy offset".to_string(),
                    ));
                }
                let copy_len = usize::from((tag >> 2) & 0x07) + 4;
                let offset = (usize::from(tag & 0xE0) << 3) | usize::from(input[pos]);
                pos += 1;
                snappy_copy(&mut out, offset, copy_len, uncomp_len)?;
            }
            2 => {
                if pos + 2 > input.len() {
                    return Err(UdpipeError::BinaryCodec(
                        "truncated Snappy 2-byte copy offset".to_string(),
                    ));
                }
                let copy_len = usize::from(tag >> 2) + 1;
                let offset = usize::from(u16::from_le_bytes([input[pos], input[pos + 1]]));
                pos += 2;
                snappy_copy(&mut out, offset, copy_len, uncomp_len)?;
            }
            3 => {
                if pos + 4 > input.len() {
                    return Err(UdpipeError::BinaryCodec(
                        "truncated Snappy 4-byte copy offset".to_string(),
                    ));
                }
                let copy_len = usize::from(tag >> 2) + 1;
                let offset = u32::from_le_bytes([
                    input[pos],
                    input[pos + 1],
                    input[pos + 2],
                    input[pos + 3],
                ]) as usize;
                pos += 4;
                snappy_copy(&mut out, offset, copy_len, uncomp_len)?;
            }
            _ => {
                return Err(UdpipeError::BinaryCodec(
                    "invalid Snappy tag kind".to_string(),
                ));
            }
        }
    }

    if out.len() != uncomp_len {
        return Err(UdpipeError::BinaryCodec(format!(
            "Snappy decompressed size {} does not match declared length {uncomp_len}",
            out.len()
        )));
    }
    Ok(out)
}

fn snappy_copy(
    out: &mut Vec<u8>,
    offset: usize,
    copy_len: usize,
    uncomp_len: usize,
) -> UdpipeResult<()> {
    if offset == 0 || offset > out.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "invalid Snappy copy offset {offset} for output length {}",
            out.len()
        )));
    }
    let new_len = out
        .len()
        .checked_add(copy_len)
        .ok_or_else(|| UdpipeError::BinaryCodec("Snappy output length overflow".to_string()))?;
    if new_len > uncomp_len {
        return Err(UdpipeError::BinaryCodec(format!(
            "Snappy copy exceeds declared uncompressed length {uncomp_len}"
        )));
    }
    for _ in 0..copy_len {
        let b = out[out.len() - offset];
        out.push(b);
    }
    Ok(())
}

fn decode_varint64(bytes: &[u8], start: usize) -> UdpipeResult<(u64, usize)> {
    let mut pos = start;
    let mut result = 0u64;
    let mut shift = 0u32;
    while pos < bytes.len() {
        let byte = bytes[pos];
        pos += 1;
        if shift >= 64 || (shift == 63 && (byte & 0x7F) > 1) {
            return Err(UdpipeError::BinaryCodec(
                "varint64 overflow in TensorFlow checkpoint".to_string(),
            ));
        }
        result |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok((result, pos));
        }
        shift += 7;
    }
    Err(UdpipeError::BinaryCodec(
        "truncated varint64 in TensorFlow checkpoint".to_string(),
    ))
}

#[derive(Debug, Clone, Copy)]
struct BlockHandle {
    offset: usize,
    size: usize,
}

fn decode_block_handle(bytes: &[u8], start: usize) -> UdpipeResult<(BlockHandle, usize)> {
    let (offset_u64, pos1) = decode_varint64(bytes, start)?;
    let (size_u64, pos2) = decode_varint64(bytes, pos1)?;
    let offset = usize::try_from(offset_u64).map_err(|_| {
        UdpipeError::BinaryCodec("SSTable block offset overflows usize".to_string())
    })?;
    let size = usize::try_from(size_u64)
        .map_err(|_| UdpipeError::BinaryCodec("SSTable block size overflows usize".to_string()))?;
    Ok((BlockHandle { offset, size }, pos2))
}

fn read_sstable_block(
    table: &[u8],
    handle: BlockHandle,
    max_uncompressed_bytes: usize,
) -> UdpipeResult<Vec<u8>> {
    let data_end = handle
        .offset
        .checked_add(handle.size)
        .ok_or_else(|| UdpipeError::BinaryCodec("SSTable block end overflow".to_string()))?;
    let trailer_end = data_end
        .checked_add(SSTABLE_BLOCK_TRAILER_LEN)
        .ok_or_else(|| UdpipeError::BinaryCodec("SSTable block trailer overflow".to_string()))?;
    if trailer_end > table.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "SSTable block [{}, {}) + trailer exceeds file length {}",
            handle.offset,
            data_end,
            table.len()
        )));
    }

    let raw_block = &table[handle.offset..data_end];
    let comp_type = table[data_end];
    let expected_crc = u32::from_le_bytes([
        table[data_end + 1],
        table[data_end + 2],
        table[data_end + 3],
        table[data_end + 4],
    ]);
    // CRC32C covers block payload plus the 1-byte compression type trailer.
    let actual_crc = mask_crc32c(crc32c(&table[handle.offset..=data_end]));
    if actual_crc != expected_crc {
        return Err(UdpipeError::BinaryCodec(format!(
            "SSTable block masked CRC32C mismatch at offset {}: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}",
            handle.offset
        )));
    }

    match comp_type {
        SSTABLE_COMP_NONE => {
            if raw_block.len() > max_uncompressed_bytes {
                return Err(UdpipeError::BinaryCodec(format!(
                    "SSTable uncompressed block size {} exceeds limit {max_uncompressed_bytes}",
                    raw_block.len()
                )));
            }
            Ok(raw_block.to_vec())
        }
        SSTABLE_COMP_SNAPPY => decompress_snappy(raw_block, max_uncompressed_bytes),
        other => Err(UdpipeError::BinaryCodec(format!(
            "unsupported SSTable block compression type 0x{other:02x} (expected 0x00 or 0x01)"
        ))),
    }
}

fn parse_sstable_block_entries(block: &[u8]) -> UdpipeResult<Vec<(Vec<u8>, Vec<u8>)>> {
    if block.len() < 4 {
        return Err(UdpipeError::BinaryCodec(
            "SSTable block shorter than 4-byte restart count".to_string(),
        ));
    }
    let num_restarts = u32::from_le_bytes([
        block[block.len() - 4],
        block[block.len() - 3],
        block[block.len() - 2],
        block[block.len() - 1],
    ]) as usize;
    let restarts_bytes = num_restarts
        .checked_mul(4)
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| {
            UdpipeError::BinaryCodec("SSTable restart array size overflow".to_string())
        })?;
    if restarts_bytes > block.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "SSTable restart array ({restarts_bytes} bytes) exceeds block length {}",
            block.len()
        )));
    }
    let entries_end = block.len() - restarts_bytes;

    let mut entries = Vec::new();
    let mut prev_key: Vec<u8> = Vec::new();
    let mut pos = 0usize;

    while pos < entries_end {
        let (shared_u64, p1) = decode_varint64(block, pos)?;
        let (non_shared_u64, p2) = decode_varint64(block, p1)?;
        let (val_len_u64, p3) = decode_varint64(block, p2)?;
        let shared = usize::try_from(shared_u64)
            .map_err(|_| UdpipeError::BinaryCodec("SSTable shared key len overflow".to_string()))?;
        let non_shared = usize::try_from(non_shared_u64).map_err(|_| {
            UdpipeError::BinaryCodec("SSTable non_shared key len overflow".to_string())
        })?;
        let val_len = usize::try_from(val_len_u64)
            .map_err(|_| UdpipeError::BinaryCodec("SSTable value len overflow".to_string()))?;

        if shared > prev_key.len() {
            return Err(UdpipeError::BinaryCodec(format!(
                "SSTable shared prefix length {shared} exceeds previous key length {}",
                prev_key.len()
            )));
        }
        let key_end = p3
            .checked_add(non_shared)
            .ok_or_else(|| UdpipeError::BinaryCodec("SSTable key offset overflow".to_string()))?;
        let val_end = key_end
            .checked_add(val_len)
            .ok_or_else(|| UdpipeError::BinaryCodec("SSTable value offset overflow".to_string()))?;
        if val_end > entries_end {
            return Err(UdpipeError::BinaryCodec(
                "SSTable entry extends past restart array boundary".to_string(),
            ));
        }

        let mut key = Vec::with_capacity(shared + non_shared);
        key.extend_from_slice(&prev_key[..shared]);
        key.extend_from_slice(&block[p3..key_end]);
        let value = block[key_end..val_end].to_vec();

        prev_key = key.clone();
        entries.push((key, value));
        pos = val_end;
    }

    Ok(entries)
}

/// Parses an entire LevelDB SSTable `.index` byte buffer into sorted `(key, value)` pairs.
fn parse_sstable_index(
    table: &[u8],
    limits: &ConvertLimits,
) -> UdpipeResult<BTreeMap<String, Vec<u8>>> {
    if table.len() < SSTABLE_FOOTER_LEN {
        return Err(UdpipeError::BinaryCodec(format!(
            "TensorFlow .index file shorter than {SSTABLE_FOOTER_LEN}-byte LevelDB footer"
        )));
    }
    if table.len() > limits.max_file_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "TensorFlow .index file size {} exceeds max_file_bytes {}",
            table.len(),
            limits.max_file_bytes
        )));
    }

    let footer = &table[table.len() - SSTABLE_FOOTER_LEN..];
    let magic = u64::from_le_bytes([
        footer[40], footer[41], footer[42], footer[43], footer[44], footer[45], footer[46],
        footer[47],
    ]);
    if magic != SSTABLE_MAGIC {
        return Err(UdpipeError::BinaryCodec(format!(
            "invalid LevelDB SSTable magic 0x{magic:016x} (expected 0x{SSTABLE_MAGIC:016x})"
        )));
    }

    let (_metaindex_handle, next_pos) = decode_block_handle(&footer[..40], 0)?;
    let (index_handle, _) = decode_block_handle(&footer[..40], next_pos)?;

    let index_block = read_sstable_block(table, index_handle, limits.max_uncompressed_bytes)?;
    let index_entries = parse_sstable_block_entries(&index_block)?;

    let mut out = BTreeMap::new();
    for (_sep_key, handle_bytes) in index_entries {
        let (data_handle, _) = decode_block_handle(&handle_bytes, 0)?;
        let data_block = read_sstable_block(table, data_handle, limits.max_uncompressed_bytes)?;
        let kv_list = parse_sstable_block_entries(&data_block)?;
        for (raw_key, raw_val) in kv_list {
            let key = validate_utf8(&raw_key)?.to_string();
            if out.insert(key.clone(), raw_val).is_some() {
                return Err(UdpipeError::BinaryCodec(format!(
                    "duplicate key '{key}' in TensorFlow .index SSTable"
                )));
            }
        }
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct BundleHeaderProto {
    num_shards: usize,
    endianness: i32,
}

#[derive(Debug, Clone)]
struct TensorSliceExtent {
    start: usize,
    length: Option<usize>,
}

#[derive(Debug, Clone)]
struct TensorSliceProto {
    extents: Vec<TensorSliceExtent>,
}

impl TensorSliceProto {
    fn format_spec(&self) -> String {
        let parts: Vec<String> = self
            .extents
            .iter()
            .map(|e| match e.length {
                Some(len) => format!("{},{len}", e.start),
                None => "-".to_string(),
            })
            .collect();
        parts.join(":")
    }
}

#[derive(Debug, Clone)]
struct BundleEntryProto {
    dtype: i32,
    shape: Vec<usize>,
    shard_id: usize,
    offset: usize,
    size: usize,
    crc32c: u32,
    slices: Vec<TensorSliceProto>,
}

fn skip_proto_field(bytes: &[u8], pos: usize, wire_type: u64) -> UdpipeResult<usize> {
    match wire_type {
        0 => {
            let (_, next) = decode_varint64(bytes, pos)?;
            Ok(next)
        }
        1 => {
            let next = pos
                .checked_add(8)
                .ok_or_else(|| UdpipeError::BinaryCodec("protobuf offset overflow".to_string()))?;
            if next > bytes.len() {
                return Err(UdpipeError::BinaryCodec(
                    "truncated protobuf 64-bit field".to_string(),
                ));
            }
            Ok(next)
        }
        2 => {
            let (len_u64, p1) = decode_varint64(bytes, pos)?;
            let len = usize::try_from(len_u64)
                .map_err(|_| UdpipeError::BinaryCodec("protobuf length overflow".to_string()))?;
            let next = p1
                .checked_add(len)
                .ok_or_else(|| UdpipeError::BinaryCodec("protobuf offset overflow".to_string()))?;
            if next > bytes.len() {
                return Err(UdpipeError::BinaryCodec(
                    "truncated protobuf length-delimited field".to_string(),
                ));
            }
            Ok(next)
        }
        5 => {
            let next = pos
                .checked_add(4)
                .ok_or_else(|| UdpipeError::BinaryCodec("protobuf offset overflow".to_string()))?;
            if next > bytes.len() {
                return Err(UdpipeError::BinaryCodec(
                    "truncated protobuf 32-bit field".to_string(),
                ));
            }
            Ok(next)
        }
        other => Err(UdpipeError::BinaryCodec(format!(
            "unsupported protobuf wire type {other}"
        ))),
    }
}

fn read_proto_bytes(bytes: &[u8], pos: usize) -> UdpipeResult<(&[u8], usize)> {
    let (len_u64, p1) = decode_varint64(bytes, pos)?;
    let len = usize::try_from(len_u64)
        .map_err(|_| UdpipeError::BinaryCodec("protobuf length overflows usize".to_string()))?;
    let end = p1
        .checked_add(len)
        .ok_or_else(|| UdpipeError::BinaryCodec("protobuf offset overflow".to_string()))?;
    if end > bytes.len() {
        return Err(UdpipeError::BinaryCodec(
            "truncated protobuf length-delimited message".to_string(),
        ));
    }
    Ok((&bytes[p1..end], end))
}

fn parse_bundle_header_proto(bytes: &[u8]) -> UdpipeResult<BundleHeaderProto> {
    let mut num_shards: i32 = 0;
    let mut endianness: i32 = TF_ENDIAN_LITTLE;
    let mut pos = 0usize;

    while pos < bytes.len() {
        let (tag, p1) = decode_varint64(bytes, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        match (field_num, wire_type) {
            (1, 0) => {
                let (v, next) = decode_varint64(bytes, p1)?;
                num_shards = v as i32;
                pos = next;
            }
            (2, 0) => {
                let (v, next) = decode_varint64(bytes, p1)?;
                endianness = v as i32;
                pos = next;
            }
            _ => {
                pos = skip_proto_field(bytes, p1, wire_type)?;
            }
        }
    }

    if num_shards <= 0 {
        return Err(UdpipeError::BinaryCodec(format!(
            "invalid TensorFlow BundleHeaderProto num_shards={num_shards} (expected >= 1)"
        )));
    }
    if endianness != TF_ENDIAN_LITTLE {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported TensorFlow BundleHeaderProto endianness={endianness} (only LITTLE=0 is supported)"
        )));
    }

    Ok(BundleHeaderProto {
        num_shards: num_shards as usize,
        endianness,
    })
}

fn parse_tensor_shape_proto(bytes: &[u8]) -> UdpipeResult<Vec<usize>> {
    let mut dims = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (tag, p1) = decode_varint64(bytes, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        match (field_num, wire_type) {
            (2, 2) => {
                let (dim_bytes, next) = read_proto_bytes(bytes, p1)?;
                let mut dim_size: i64 = 0;
                let mut dpos = 0usize;
                while dpos < dim_bytes.len() {
                    let (dtag, dp1) = decode_varint64(dim_bytes, dpos)?;
                    match (dtag >> 3, dtag & 0x07) {
                        (1, 0) => {
                            let (v, dnext) = decode_varint64(dim_bytes, dp1)?;
                            dim_size = v as i64;
                            dpos = dnext;
                        }
                        (_, wt) => {
                            dpos = skip_proto_field(dim_bytes, dp1, wt)?;
                        }
                    }
                }
                if dim_size < 0 {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "negative dimension {dim_size} in TensorShapeProto"
                    )));
                }
                let dim_usize = usize::try_from(dim_size).map_err(|_| {
                    UdpipeError::BinaryCodec("TensorShapeProto dim overflows usize".to_string())
                })?;
                dims.push(dim_usize);
                pos = next;
            }
            (3, 0) => {
                let (v, next) = decode_varint64(bytes, p1)?;
                if v != 0 {
                    return Err(UdpipeError::BinaryCodec(
                        "TensorShapeProto with unknown_rank=true is not supported".to_string(),
                    ));
                }
                pos = next;
            }
            _ => {
                pos = skip_proto_field(bytes, p1, wire_type)?;
            }
        }
    }
    Ok(dims)
}

fn parse_tensor_slice_proto(bytes: &[u8]) -> UdpipeResult<TensorSliceProto> {
    let mut extents = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (tag, p1) = decode_varint64(bytes, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        match (field_num, wire_type) {
            (1, 2) => {
                let (ext_bytes, next) = read_proto_bytes(bytes, p1)?;
                let mut start: i64 = 0;
                let mut length: Option<i64> = None;
                let mut epos = 0usize;
                while epos < ext_bytes.len() {
                    let (etag, ep1) = decode_varint64(ext_bytes, epos)?;
                    match (etag >> 3, etag & 0x07) {
                        (1, 0) => {
                            let (v, enext) = decode_varint64(ext_bytes, ep1)?;
                            start = v as i64;
                            epos = enext;
                        }
                        (2, 0) => {
                            let (v, enext) = decode_varint64(ext_bytes, ep1)?;
                            length = Some(v as i64);
                            epos = enext;
                        }
                        (_, wt) => {
                            epos = skip_proto_field(ext_bytes, ep1, wt)?;
                        }
                    }
                }
                if start < 0 {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "negative TensorSliceProto extent start {start}"
                    )));
                }
                let start_usize = usize::try_from(start).map_err(|_| {
                    UdpipeError::BinaryCodec("TensorSliceProto start overflows usize".to_string())
                })?;
                let len_usize = match length {
                    Some(l) if l < 0 => {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "negative TensorSliceProto extent length {l}"
                        )));
                    }
                    Some(l) => Some(usize::try_from(l).map_err(|_| {
                        UdpipeError::BinaryCodec(
                            "TensorSliceProto length overflows usize".to_string(),
                        )
                    })?),
                    None => None,
                };
                extents.push(TensorSliceExtent {
                    start: start_usize,
                    length: len_usize,
                });
                pos = next;
            }
            _ => {
                pos = skip_proto_field(bytes, p1, wire_type)?;
            }
        }
    }
    Ok(TensorSliceProto { extents })
}

fn parse_bundle_entry_proto(bytes: &[u8]) -> UdpipeResult<BundleEntryProto> {
    let mut dtype: i32 = 0;
    let mut shape: Vec<usize> = Vec::new();
    let mut shard_id: i32 = 0;
    let mut offset: i64 = 0;
    let mut size: i64 = 0;
    let mut entry_crc32c: u32 = 0;
    let mut slices: Vec<TensorSliceProto> = Vec::new();

    let mut pos = 0usize;
    while pos < bytes.len() {
        let (tag, p1) = decode_varint64(bytes, pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        match (field_num, wire_type) {
            (1, 0) => {
                let (v, next) = decode_varint64(bytes, p1)?;
                dtype = v as i32;
                pos = next;
            }
            (2, 2) => {
                let (shape_bytes, next) = read_proto_bytes(bytes, p1)?;
                shape = parse_tensor_shape_proto(shape_bytes)?;
                pos = next;
            }
            (3, 0) => {
                let (v, next) = decode_varint64(bytes, p1)?;
                shard_id = v as i32;
                pos = next;
            }
            (4, 0) => {
                let (v, next) = decode_varint64(bytes, p1)?;
                offset = v as i64;
                pos = next;
            }
            (5, 0) => {
                let (v, next) = decode_varint64(bytes, p1)?;
                size = v as i64;
                pos = next;
            }
            (6, 5) => {
                if p1 + 4 > bytes.len() {
                    return Err(UdpipeError::BinaryCodec(
                        "truncated BundleEntryProto crc32c fixed32 field".to_string(),
                    ));
                }
                entry_crc32c =
                    u32::from_le_bytes([bytes[p1], bytes[p1 + 1], bytes[p1 + 2], bytes[p1 + 3]]);
                pos = p1 + 4;
            }
            (7, 2) => {
                let (slice_bytes, next) = read_proto_bytes(bytes, p1)?;
                slices.push(parse_tensor_slice_proto(slice_bytes)?);
                pos = next;
            }
            _ => {
                pos = skip_proto_field(bytes, p1, wire_type)?;
            }
        }
    }

    if shard_id < 0 || offset < 0 || size < 0 {
        return Err(UdpipeError::BinaryCodec(format!(
            "negative BundleEntryProto location fields: shard_id={shard_id}, offset={offset}, size={size}"
        )));
    }

    Ok(BundleEntryProto {
        dtype,
        shape,
        shard_id: shard_id as usize,
        offset: usize::try_from(offset).map_err(|_| {
            UdpipeError::BinaryCodec("BundleEntryProto offset overflows usize".to_string())
        })?,
        size: usize::try_from(size).map_err(|_| {
            UdpipeError::BinaryCodec("BundleEntryProto size overflows usize".to_string())
        })?,
        crc32c: entry_crc32c,
        slices,
    })
}

fn checked_numel(shape: &[usize]) -> UdpipeResult<usize> {
    let mut numel = 1usize;
    for &d in shape {
        numel = numel.checked_mul(d).ok_or_else(|| {
            UdpipeError::BinaryCodec("checkpoint tensor shape element count overflow".to_string())
        })?;
    }
    Ok(numel)
}

fn shard_path(prefix: &Path, shard_id: usize, num_shards: usize) -> PathBuf {
    let mut os = prefix.as_os_str().to_os_string();
    os.push(format!(".data-{shard_id:05}-of-{num_shards:05}"));
    PathBuf::from(os)
}

fn index_path(prefix: &Path) -> PathBuf {
    let mut os = prefix.as_os_str().to_os_string();
    os.push(".index");
    PathBuf::from(os)
}

fn decode_f32_slice_from_shard(
    name: &str,
    entry: &BundleEntryProto,
    shards: &[Vec<u8>],
    max_elements: usize,
) -> UdpipeResult<Vec<f32>> {
    if entry.dtype != TF_DTYPE_FLOAT {
        return Err(UdpipeError::BinaryCodec(format!(
            "TensorFlow variable '{name}' has unsupported dtype {} (expected DT_FLOAT=1)",
            entry.dtype
        )));
    }
    let numel = checked_numel(&entry.shape)?;
    if numel > max_elements {
        return Err(UdpipeError::BinaryCodec(format!(
            "TensorFlow variable '{name}' element count {numel} exceeds limit {max_elements}"
        )));
    }
    let expected_bytes = numel.checked_mul(4).ok_or_else(|| {
        UdpipeError::BinaryCodec(format!("TensorFlow variable '{name}' byte size overflow"))
    })?;
    if entry.size != expected_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "TensorFlow variable '{name}' byte size {} does not match shape {:?} ({expected_bytes} bytes)",
            entry.size, entry.shape
        )));
    }

    let shard = shards.get(entry.shard_id).ok_or_else(|| {
        UdpipeError::BinaryCodec(format!(
            "TensorFlow variable '{name}' references out-of-range shard_id {} (num_shards={})",
            entry.shard_id,
            shards.len()
        ))
    })?;
    let end = entry.offset.checked_add(entry.size).ok_or_else(|| {
        UdpipeError::BinaryCodec(format!(
            "TensorFlow variable '{name}' shard offset overflow"
        ))
    })?;
    if end > shard.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "TensorFlow variable '{name}' slice [{}, {}) exceeds shard {} length {}",
            entry.offset,
            end,
            entry.shard_id,
            shard.len()
        )));
    }

    let raw = &shard[entry.offset..end];
    if entry.crc32c != 0 {
        let actual_crc = mask_crc32c(crc32c(raw));
        if actual_crc != entry.crc32c {
            return Err(UdpipeError::BinaryCodec(format!(
                "TensorFlow variable '{name}' masked CRC32C mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
                entry.crc32c
            )));
        }
    }

    let mut values = Vec::with_capacity(numel);
    for chunk in raw.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(UdpipeError::Tensor(format!(
                "non-finite float32 value ({v}) in TensorFlow variable '{name}'"
            )));
        }
        values.push(v);
    }
    Ok(values)
}

fn compute_row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len()).rev() {
        if i + 1 < shape.len() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
    strides
}

fn reassemble_sliced_tensor(
    name: &str,
    parent: &BundleEntryProto,
    all_entries: &BTreeMap<String, BundleEntryProto>,
    shards: &[Vec<u8>],
    max_elements: usize,
) -> UdpipeResult<Tensor> {
    if parent.dtype != TF_DTYPE_FLOAT {
        return Err(UdpipeError::BinaryCodec(format!(
            "sliced TensorFlow variable '{name}' has unsupported dtype {} (expected DT_FLOAT=1)",
            parent.dtype
        )));
    }
    let full_shape = &parent.shape;
    let total_numel = checked_numel(full_shape)?;
    if total_numel > max_elements {
        return Err(UdpipeError::BinaryCodec(format!(
            "sliced TensorFlow variable '{name}' element count {total_numel} exceeds limit {max_elements}"
        )));
    }

    let mut buffer = vec![0.0f32; total_numel];
    let mut seen = vec![false; total_numel];
    let full_strides = compute_row_major_strides(full_shape);

    for slice_spec in &parent.slices {
        if slice_spec.extents.len() != full_shape.len() {
            return Err(UdpipeError::BinaryCodec(format!(
                "sliced TensorFlow variable '{name}' slice rank {} does not match tensor rank {}",
                slice_spec.extents.len(),
                full_shape.len()
            )));
        }

        let mut starts = Vec::with_capacity(full_shape.len());
        let mut slice_shape = Vec::with_capacity(full_shape.len());
        for (axis, (ext, &dim_len)) in slice_spec.extents.iter().zip(full_shape.iter()).enumerate()
        {
            let (s, l) = match ext.length {
                Some(len) => (ext.start, len),
                None => (0usize, dim_len),
            };
            let end = s.checked_add(l).ok_or_else(|| {
                UdpipeError::BinaryCodec(format!(
                    "slice extent overflow on axis {axis} for variable '{name}'"
                ))
            })?;
            if end > dim_len {
                return Err(UdpipeError::BinaryCodec(format!(
                    "slice extent [{s}, {end}) exceeds dimension {dim_len} on axis {axis} for variable '{name}'"
                )));
            }
            starts.push(s);
            slice_shape.push(l);
        }

        // Resolve the slice payload either from a dedicated `<name>/-<spec>` entry or inline
        // when a single slice carries its payload directly on the parent entry.
        let slice_key = format!("{name}/-{}", slice_spec.format_spec());
        let slice_entry = if let Some(sub) = all_entries.get(&slice_key) {
            sub
        } else if parent.slices.len() == 1 && parent.size > 0 {
            parent
        } else {
            return Err(UdpipeError::BinaryCodec(format!(
                "missing TensorFlow slice entry '{slice_key}' for variable '{name}'"
            )));
        };

        if slice_entry.shape != slice_shape {
            return Err(UdpipeError::BinaryCodec(format!(
                "TensorFlow slice '{slice_key}' shape {:?} does not match expected extent shape {:?}",
                slice_entry.shape, slice_shape
            )));
        }

        let slice_values =
            decode_f32_slice_from_shard(&slice_key, slice_entry, shards, max_elements)?;
        let slice_numel = slice_values.len();

        let mut coords = vec![0usize; full_shape.len()];
        for &val in &slice_values {
            let mut dst_idx = 0usize;
            for axis in 0..full_shape.len() {
                dst_idx += (starts[axis] + coords[axis]) * full_strides[axis];
            }
            if seen[dst_idx] {
                return Err(UdpipeError::BinaryCodec(format!(
                    "overlapping slice element at flat index {dst_idx} for variable '{name}'"
                )));
            }
            seen[dst_idx] = true;
            buffer[dst_idx] = val;

            // Increment multi-dimensional coordinates in row-major order.
            for axis in (0..full_shape.len()).rev() {
                coords[axis] += 1;
                if coords[axis] < slice_shape[axis] {
                    break;
                }
                coords[axis] = 0;
            }
        }
        let _ = slice_numel;
    }

    if let Some(missing_idx) = seen.iter().position(|&filled| !filled) {
        return Err(UdpipeError::BinaryCodec(format!(
            "sliced TensorFlow variable '{name}' is missing element at flat index {missing_idx}"
        )));
    }

    Tensor::from_vec(full_shape.clone(), buffer)
}

/// Parsed TensorFlow BundleV2 checkpoint index and cached shard byte buffers.
pub(crate) struct LoadedTfCheckpoint {
    header: BundleHeaderProto,
    entries: BTreeMap<String, BundleEntryProto>,
    slice_subkeys: BTreeSet<String>,
    shards: Vec<Vec<u8>>,
}

impl LoadedTfCheckpoint {
    pub(crate) fn open(prefix: &Path, limits: &ConvertLimits) -> UdpipeResult<Self> {
        let idx_path = index_path(prefix);
        let idx_bytes = fs::read(&idx_path)
            .map_err(|err| UdpipeError::io_with_path(idx_path.display().to_string(), &err))?;
        let raw_entries = parse_sstable_index(&idx_bytes, limits)?;

        let header_bytes = raw_entries.get("").ok_or_else(|| {
            UdpipeError::BinaryCodec(
                "TensorFlow .index missing BundleHeaderProto at empty key \"\"".to_string(),
            )
        })?;
        let header = parse_bundle_header_proto(header_bytes)?;
        let _ = header.endianness;

        let mut entries = BTreeMap::new();
        let mut slice_subkeys = BTreeSet::new();
        for (key, val) in raw_entries {
            if key.is_empty() {
                continue;
            }
            let entry = parse_bundle_entry_proto(&val)?;
            for sl in &entry.slices {
                slice_subkeys.insert(format!("{key}/-{}", sl.format_spec()));
            }
            entries.insert(key, entry);
        }

        let logical_var_count = entries
            .keys()
            .filter(|k| !slice_subkeys.contains(*k))
            .count();
        if logical_var_count > limits.max_tensors {
            return Err(UdpipeError::BinaryCodec(format!(
                "TensorFlow checkpoint variable count {logical_var_count} exceeds limit {}",
                limits.max_tensors
            )));
        }

        let mut shards = Vec::with_capacity(header.num_shards);
        let mut total_shard_bytes = 0usize;
        for shard_id in 0..header.num_shards {
            let sp = shard_path(prefix, shard_id, header.num_shards);
            let bytes = fs::read(&sp)
                .map_err(|err| UdpipeError::io_with_path(sp.display().to_string(), &err))?;
            total_shard_bytes = total_shard_bytes
                .checked_add(bytes.len())
                .ok_or_else(|| UdpipeError::BinaryCodec("shard size sum overflow".to_string()))?;
            if total_shard_bytes > limits.max_file_bytes {
                return Err(UdpipeError::BinaryCodec(format!(
                    "TensorFlow checkpoint total shard size {total_shard_bytes} exceeds max_file_bytes {}",
                    limits.max_file_bytes
                )));
            }
            shards.push(bytes);
        }

        Ok(Self {
            header,
            entries,
            slice_subkeys,
            shards,
        })
    }

    pub(crate) fn logical_variable_names(&self) -> Vec<&str> {
        self.entries
            .keys()
            .filter(|k| !self.slice_subkeys.contains(*k))
            .map(String::as_str)
            .collect()
    }

    pub(crate) fn load_tensor(&self, name: &str, limits: &ConvertLimits) -> UdpipeResult<Tensor> {
        let entry = self.entries.get(name).ok_or_else(|| {
            UdpipeError::BinaryCodec(format!(
                "TensorFlow checkpoint missing required variable '{name}'"
            ))
        })?;
        let _ = self.header.num_shards;

        if !entry.slices.is_empty() {
            reassemble_sliced_tensor(
                name,
                entry,
                &self.entries,
                &self.shards,
                limits.max_tensor_elements,
            )
        } else {
            let values =
                decode_f32_slice_from_shard(name, entry, &self.shards, limits.max_tensor_elements)?;
            Tensor::from_vec(entry.shape.clone(), values)
        }
    }

    pub(crate) fn load_all_float_tensors(
        &self,
        limits: &ConvertLimits,
    ) -> UdpipeResult<BTreeMap<String, Tensor>> {
        let mut out = BTreeMap::new();
        for name in self.logical_variable_names() {
            let tensor = self.load_tensor(name, limits)?;
            out.insert(name.to_string(), tensor);
        }
        Ok(out)
    }
}

/// Loads all `DT_FLOAT` tensors from a TensorFlow BundleV2 checkpoint prefix.
pub(crate) fn load_tf_v2_checkpoint_map(
    checkpoint_prefix: &Path,
    limits: &ConvertLimits,
) -> UdpipeResult<BTreeMap<String, Tensor>> {
    let ckpt = LoadedTfCheckpoint::open(checkpoint_prefix, limits)?;
    ckpt.load_all_float_tensors(limits)
}
