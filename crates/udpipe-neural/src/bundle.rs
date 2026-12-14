//! Dependency-free `UDPipe Native Bundle` v1 archive reader and writer (`Udpipe2Bundle`).
//!
//! Replaces Python `mappings.pickle` and TensorFlow checkpoints with a single
//! self-describing, deterministic binary file carrying:
//! - 24-byte fixed header (`b"UDPIPE2\0"` magic, `u32` version `1`, reserved `u32`
//!   flags `0`, and `u64` FNV-1a payload checksum),
//! - UTF-8 `Udpipe2Manifest` JSON and `DatasetMappings` JSON,
//! - optional uncompressed `[num_upos, num_feats]` `consistent_feats` boolean matrix,
//! - optional embedded `.udpipe` tokenizer bytes, and
//! - a lexicographically sorted canonical `f32` tensor directory.

// DD:DQ-8 — Replace pickle and TensorFlow checkpoints with a self-describing native Rust bundle.
// DD:DQ-14 — Include magic bytes, explicit format version, #[non_exhaustive] limits, and OOM guards.
// DD:DQ-40 — Store inference weights exclusively in canonical little-endian IEEE 754 f32.
// DD:DQ-48 — Implement UDPipe Native Bundle v1 header, FNV-1a checksum, 5 payload sections, and canonical tensor schema.
// DD:DQ-50 — Fix 24-byte v1 header, lowercase tag slugs, BundleLimits defaults, and unchanged prior crate usage.
// DD:term:udpipe-bundle — Own the canonical UDPipe Native Bundle v1 format shared by inference and training.
// DD:F-1 — Reject corrupt headers, bad checksums, unsorted/unknown/missing tensors, non-finite weights, and trailing bytes.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use udpipe_resf_core::{DatasetMappings, FactorKind};
use udpipe_resf_infra::binary::{BinaryDecoder, BinaryEncoder, BinaryLimits};
use udpipe_resf_infra::hash::fnv1a_64;
use udpipe_resf_infra::json::{Udpipe2Manifest, from_json_str, to_json_string};
use udpipe_resf_infra::unicode::validate_utf8;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::network::{
    ConsistentFeatsTable, DenseWeights, PARSER_TAG_EMBED_DIM, ParserTagEmbeddings, ParserWeights,
    RnnLayerWeights, TagHeadWeights, Udpipe2Network, Udpipe2Weights, compute_network_dimensions,
};
use crate::ops::{BiaffineArcWeights, BiaffineLabelWeights};
use crate::rnn::{GruWeights, LstmWeights};
use crate::tensor::{Tensor, checked_numel};

/// 8-byte magic prefix identifying a `UDPipe Native Bundle` file.
pub const BUNDLE_MAGIC: [u8; 8] = *b"UDPIPE2\0";

/// Current `UDPipe Native Bundle` binary format version (`1`).
pub const BUNDLE_FORMAT_VERSION: u32 = 1;

/// Fixed byte length of the v1 bundle header (`8 + 4 + 4 + 8 = 24` bytes).
pub const BUNDLE_HEADER_BYTES: usize = 24;

/// Default maximum payload size (`2 GiB`) permitted by [`BundleLimits`].
pub const DEFAULT_MAX_BUNDLE_PAYLOAD_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Default maximum JSON metadata section size (`64 MiB`) permitted by [`BundleLimits`].
pub const DEFAULT_MAX_BUNDLE_JSON_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum embedded `.udpipe` tokenizer blob size (`256 MiB`) permitted by [`BundleLimits`].
pub const DEFAULT_MAX_BUNDLE_TOKENIZER_BYTES: usize = 256 * 1024 * 1024;

/// Default maximum number of tensors (`4,096`) permitted in a single bundle.
pub const DEFAULT_MAX_BUNDLE_TENSORS: usize = 4_096;

/// Default maximum element count (`268,435,456` = `1 GiB` of `f32`) for a single tensor.
pub const DEFAULT_MAX_BUNDLE_TENSOR_ELEMENTS: usize = 268_435_456;

const MAX_TENSOR_RANK: u32 = 8;

/// Safety and OOM limits enforced when decoding a [`Udpipe2Bundle`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleLimits {
    /// Maximum allowed total payload byte size (excluding the 24-byte header).
    pub max_payload_bytes: usize,
    /// Maximum allowed byte length for `manifest_json` or `mappings_json`.
    pub max_json_bytes: usize,
    /// Maximum allowed byte length for embedded `.udpipe` tokenizer bytes.
    pub max_tokenizer_bytes: usize,
    /// Maximum allowed number of entries in the tensor directory.
    pub max_tensors: usize,
    /// Maximum allowed number of `f32` elements in a single tensor.
    pub max_tensor_elements: usize,
}

impl Default for BundleLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl BundleLimits {
    /// Creates default [`BundleLimits`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_payload_bytes: DEFAULT_MAX_BUNDLE_PAYLOAD_BYTES,
            max_json_bytes: DEFAULT_MAX_BUNDLE_JSON_BYTES,
            max_tokenizer_bytes: DEFAULT_MAX_BUNDLE_TOKENIZER_BYTES,
            max_tensors: DEFAULT_MAX_BUNDLE_TENSORS,
            max_tensor_elements: DEFAULT_MAX_BUNDLE_TENSOR_ELEMENTS,
        }
    }

    /// Sets `max_payload_bytes`.
    #[must_use]
    pub const fn with_max_payload_bytes(mut self, max_payload_bytes: usize) -> Self {
        self.max_payload_bytes = max_payload_bytes;
        self
    }

    /// Sets `max_json_bytes`.
    #[must_use]
    pub const fn with_max_json_bytes(mut self, max_json_bytes: usize) -> Self {
        self.max_json_bytes = max_json_bytes;
        self
    }

    /// Sets `max_tokenizer_bytes`.
    #[must_use]
    pub const fn with_max_tokenizer_bytes(mut self, max_tokenizer_bytes: usize) -> Self {
        self.max_tokenizer_bytes = max_tokenizer_bytes;
        self
    }

    /// Sets `max_tensors`.
    #[must_use]
    pub const fn with_max_tensors(mut self, max_tensors: usize) -> Self {
        self.max_tensors = max_tensors;
        self
    }

    /// Sets `max_tensor_elements`.
    #[must_use]
    pub const fn with_max_tensor_elements(mut self, max_tensor_elements: usize) -> Self {
        self.max_tensor_elements = max_tensor_elements;
        self
    }
}

/// Validated, deterministic `UDPipe Native Bundle` v1 archive containing a complete
/// UDPipe 2 model and optional embedded `.udpipe` tokenizer bytes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Udpipe2Bundle {
    manifest: Udpipe2Manifest,
    mappings: DatasetMappings,
    weights: Udpipe2Weights,
    tokenizer_bytes: Option<Vec<u8>>,
}

impl Udpipe2Bundle {
    /// Constructs and validates a [`Udpipe2Bundle`] from its model components and optional
    /// embedded `.udpipe` tokenizer bytes.
    pub fn new(
        manifest: Udpipe2Manifest,
        mappings: DatasetMappings,
        weights: Udpipe2Weights,
        tokenizer_bytes: Option<Vec<u8>>,
    ) -> UdpipeResult<Self> {
        let network = Udpipe2Network::new(manifest, mappings, weights)?;
        Ok(Self::from_network(network, tokenizer_bytes))
    }

    /// Wraps an already-validated [`Udpipe2Network`] and optional embedded tokenizer bytes.
    #[must_use]
    pub fn from_network(network: Udpipe2Network, tokenizer_bytes: Option<Vec<u8>>) -> Self {
        let (manifest, mappings, weights) = network.into_parts();
        Self {
            manifest,
            mappings,
            weights,
            tokenizer_bytes,
        }
    }

    /// Returns the UDPipe 2 manifest (`options.json` schema).
    #[must_use]
    pub fn manifest(&self) -> &Udpipe2Manifest {
        &self.manifest
    }

    /// Returns the dataset vocabulary and factor mappings.
    #[must_use]
    pub fn mappings(&self) -> &DatasetMappings {
        &self.mappings
    }

    /// Returns the canonical `f32` weight container.
    #[must_use]
    pub fn weights(&self) -> &Udpipe2Weights {
        &self.weights
    }

    /// Returns the optional embedded `.udpipe` tokenizer bytes.
    #[must_use]
    pub fn tokenizer_bytes(&self) -> Option<&[u8]> {
        self.tokenizer_bytes.as_deref()
    }

    /// Clones this bundle's model components into an executable [`Udpipe2Network`].
    pub fn to_network(&self) -> UdpipeResult<Udpipe2Network> {
        Udpipe2Network::new(
            self.manifest.clone(),
            self.mappings.clone(),
            self.weights.clone(),
        )
    }

    /// Consumes this bundle and returns an executable [`Udpipe2Network`].
    pub fn into_network(self) -> UdpipeResult<Udpipe2Network> {
        Udpipe2Network::new(self.manifest, self.mappings, self.weights)
    }

    /// Returns the lexicographically sorted canonical tensor names stored in this bundle.
    pub fn canonical_tensor_names(&self) -> UdpipeResult<Vec<String>> {
        let tensors = flatten_canonical_tensors(&self.manifest, &self.mappings, &self.weights)?;
        Ok(tensors.into_keys().collect())
    }

    /// Serializes this bundle into a deterministic `UDPipe Native Bundle` v1 byte vector.
    pub fn to_bytes(&self) -> UdpipeResult<Vec<u8>> {
        let manifest_json = to_json_string(&self.manifest)?;
        let mappings_json = self.mappings.to_json_string()?;
        let tensors = flatten_canonical_tensors(&self.manifest, &self.mappings, &self.weights)?;

        let mut payload = BinaryEncoder::new();

        // Section 1: manifest_json (u32 LE length + UTF-8 bytes)
        write_u32_bytes(&mut payload, manifest_json.as_bytes(), "manifest_json")?;

        // Section 2: mappings_json (u32 LE length + UTF-8 bytes)
        write_u32_bytes(&mut payload, mappings_json.as_bytes(), "mappings_json")?;

        // Section 3: optional consistent_feats ([num_upos, num_feats] bytes of 0/1)
        match &self.weights.consistent_feats {
            None => payload.add_u8(0),
            Some(cf) => {
                payload.add_u8(1);
                let num_upos = u32::try_from(cf.num_upos()).map_err(|_| {
                    UdpipeError::BinaryCodec("consistent_feats num_upos exceeds u32".to_string())
                })?;
                let num_feats = u32::try_from(cf.num_feats()).map_err(|_| {
                    UdpipeError::BinaryCodec("consistent_feats num_feats exceeds u32".to_string())
                })?;
                payload.add_u32(num_upos);
                payload.add_u32(num_feats);
                let raw_flags: Vec<u8> = cf.as_slice().iter().map(|&b| u8::from(b)).collect();
                payload.add_bytes(&raw_flags);
            }
        }

        // Section 4: optional embedded .udpipe tokenizer bytes
        match &self.tokenizer_bytes {
            None => payload.add_u8(0),
            Some(tok_bytes) => {
                payload.add_u8(1);
                write_u32_bytes(&mut payload, tok_bytes, "tokenizer_bytes")?;
            }
        }

        // Section 5: lexicographically sorted canonical f32 tensor directory
        let tensor_count = u32::try_from(tensors.len()).map_err(|_| {
            UdpipeError::BinaryCodec("bundle tensor count exceeds u32::MAX".to_string())
        })?;
        payload.add_u32(tensor_count);
        for (name, tensor) in &tensors {
            tensor.validate_finite()?;
            payload.add_str(name)?;
            let rank = u32::try_from(tensor.ndim()).map_err(|_| {
                UdpipeError::BinaryCodec(format!("tensor '{name}' rank exceeds u32::MAX"))
            })?;
            payload.add_u32(rank);
            for &dim in tensor.shape() {
                let dim_u32 = u32::try_from(dim).map_err(|_| {
                    UdpipeError::BinaryCodec(format!(
                        "tensor '{name}' dimension {dim} exceeds u32::MAX"
                    ))
                })?;
                payload.add_u32(dim_u32);
            }
            for &val in tensor.as_slice() {
                payload.add_f32(val);
            }
        }

        let payload_bytes = payload.into_bytes();
        let checksum = fnv1a_64(&payload_bytes);

        let mut frame = BinaryEncoder::with_capacity(BUNDLE_HEADER_BYTES + payload_bytes.len());
        frame.add_bytes(&BUNDLE_MAGIC);
        frame.add_u32(BUNDLE_FORMAT_VERSION);
        frame.add_u32(0u32); // v1 reserved flags = 0
        frame.add_bytes(&checksum.to_le_bytes());
        frame.add_bytes(&payload_bytes);
        Ok(frame.into_bytes())
    }

    /// Writes this bundle deterministically to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> UdpipeResult<()> {
        let path_ref = path.as_ref();
        let bytes = self.to_bytes()?;
        fs::write(path_ref, bytes)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))
    }

    /// Decodes and validates a [`Udpipe2Bundle`] from `bytes` using [`BundleLimits::default()`].
    pub fn from_bytes(bytes: &[u8]) -> UdpipeResult<Self> {
        Self::from_bytes_with_limits(bytes, BundleLimits::default())
    }

    /// Decodes and validates a [`Udpipe2Bundle`] from `bytes` enforcing explicit [`BundleLimits`].
    pub fn from_bytes_with_limits(bytes: &[u8], limits: BundleLimits) -> UdpipeResult<Self> {
        if bytes.len() < BUNDLE_HEADER_BYTES {
            return Err(UdpipeError::BinaryCodec(format!(
                "bundle truncated: expected at least {BUNDLE_HEADER_BYTES} header bytes, got {}",
                bytes.len()
            )));
        }

        let payload_len = bytes.len() - BUNDLE_HEADER_BYTES;
        if payload_len > limits.max_payload_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "bundle payload length {payload_len} exceeds configured limit {}",
                limits.max_payload_bytes
            )));
        }

        let max_tensor_bytes = limits.max_tensor_elements.saturating_mul(size_of::<f32>());
        let max_slice = limits
            .max_payload_bytes
            .max(limits.max_json_bytes)
            .max(limits.max_tokenizer_bytes)
            .max(max_tensor_bytes);
        let binary_limits = BinaryLimits::default()
            .with_max_string_bytes(limits.max_json_bytes.max(1024))
            .with_max_collection_bytes(max_slice);

        let mut dec = BinaryDecoder::with_limits(bytes, binary_limits);

        // 24-byte header
        let magic = dec.next_bytes(BUNDLE_MAGIC.len())?;
        if magic != BUNDLE_MAGIC {
            return Err(UdpipeError::BinaryCodec(format!(
                "invalid bundle magic bytes: expected {:?}, got {:?}",
                BUNDLE_MAGIC, magic
            )));
        }
        let version = dec.next_u32()?;
        if version != BUNDLE_FORMAT_VERSION {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported bundle format version {version}; expected {BUNDLE_FORMAT_VERSION}"
            )));
        }
        let flags = dec.next_u32()?;
        if flags != 0 {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported non-zero bundle header flags 0x{flags:08x} in v1"
            )));
        }
        let checksum_raw = dec.next_bytes(8)?;
        let expected_checksum = u64::from_le_bytes([
            checksum_raw[0],
            checksum_raw[1],
            checksum_raw[2],
            checksum_raw[3],
            checksum_raw[4],
            checksum_raw[5],
            checksum_raw[6],
            checksum_raw[7],
        ]);

        let actual_checksum = fnv1a_64(dec.remaining_slice());
        if actual_checksum != expected_checksum {
            return Err(UdpipeError::BinaryCodec(format!(
                "bundle FNV-1a payload checksum mismatch: expected 0x{expected_checksum:016x}, got 0x{actual_checksum:016x}"
            )));
        }

        // Section 1: manifest_json
        let manifest_bytes = read_u32_bytes(&mut dec, limits.max_json_bytes, "manifest_json")?;
        let manifest_str = validate_utf8(manifest_bytes)?;
        let manifest: Udpipe2Manifest = from_json_str(manifest_str)?;

        // Section 2: mappings_json
        let mappings_bytes = read_u32_bytes(&mut dec, limits.max_json_bytes, "mappings_json")?;
        let mappings_str = validate_utf8(mappings_bytes)?;
        let mappings = DatasetMappings::from_json_str(mappings_str)?;

        // Section 3: optional consistent_feats
        let has_cf = read_bool_flag(&mut dec, "consistent_feats")?;
        let consistent_feats = if has_cf {
            let num_upos = usize::try_from(dec.next_u32()?).map_err(|_| {
                UdpipeError::BinaryCodec("consistent_feats num_upos overflows usize".to_string())
            })?;
            let num_feats = usize::try_from(dec.next_u32()?).map_err(|_| {
                UdpipeError::BinaryCodec("consistent_feats num_feats overflows usize".to_string())
            })?;
            let total = checked_numel(&[num_upos, num_feats])?;
            if total > limits.max_tensor_elements {
                return Err(UdpipeError::BinaryCodec(format!(
                    "consistent_feats entry count {total} exceeds limit {}",
                    limits.max_tensor_elements
                )));
            }
            let raw = dec.next_bytes(total)?;
            let mut allowed = Vec::with_capacity(total);
            for (idx, &byte) in raw.iter().enumerate() {
                match byte {
                    0 => allowed.push(false),
                    1 => allowed.push(true),
                    other => {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "invalid consistent_feats boolean byte {other} at index {idx} (expected 0 or 1)"
                        )));
                    }
                }
            }
            Some(ConsistentFeatsTable::new(num_upos, num_feats, allowed)?)
        } else {
            None
        };

        // Section 4: optional embedded tokenizer bytes
        let has_tok = read_bool_flag(&mut dec, "tokenizer_bytes")?;
        let tokenizer_bytes = if has_tok {
            let raw = read_u32_bytes(&mut dec, limits.max_tokenizer_bytes, "tokenizer_bytes")?;
            Some(raw.to_vec())
        } else {
            None
        };

        // Section 5: canonical f32 tensor directory (strictly sorted by name)
        let tensor_count = usize::try_from(dec.next_u32()?).map_err(|_| {
            UdpipeError::BinaryCodec("bundle tensor_count overflows usize".to_string())
        })?;
        if tensor_count > limits.max_tensors {
            return Err(UdpipeError::BinaryCodec(format!(
                "bundle tensor count {tensor_count} exceeds configured limit {}",
                limits.max_tensors
            )));
        }

        let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
        let mut prev_name: Option<String> = None;
        for _ in 0..tensor_count {
            let name = dec.next_str()?.to_string();
            if let Some(prev) = &prev_name
                && name <= *prev
            {
                return Err(UdpipeError::BinaryCodec(format!(
                    "tensor directory is not strictly lexicographically sorted: '{name}' after '{prev}'"
                )));
            }
            let rank = dec.next_u32()?;
            if rank > MAX_TENSOR_RANK {
                return Err(UdpipeError::BinaryCodec(format!(
                    "tensor '{name}' rank {rank} exceeds maximum supported rank {MAX_TENSOR_RANK}"
                )));
            }
            let mut shape = Vec::with_capacity(rank as usize);
            for _ in 0..rank {
                let d = usize::try_from(dec.next_u32()?).map_err(|_| {
                    UdpipeError::BinaryCodec(format!("tensor '{name}' dimension overflows usize"))
                })?;
                shape.push(d);
            }
            let numel = checked_numel(&shape)?;
            if numel > limits.max_tensor_elements {
                return Err(UdpipeError::BinaryCodec(format!(
                    "tensor '{name}' element count {numel} exceeds configured limit {}",
                    limits.max_tensor_elements
                )));
            }
            let data = dec.next_f32_vec(numel)?;
            let tensor = Tensor::from_vec(shape, data)?;
            prev_name = Some(name.clone());
            tensors.insert(name, tensor);
        }

        if !dec.is_end() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unexpected {} trailing bytes at end of bundle",
                dec.remaining()
            )));
        }

        let weights =
            unflatten_canonical_tensors(&manifest, &mappings, consistent_feats, &mut tensors)?;
        if !tensors.is_empty() {
            let extra: Vec<&str> = tensors.keys().map(String::as_str).collect();
            return Err(UdpipeError::BinaryCodec(format!(
                "bundle contains unrecognized extra tensors: {extra:?}"
            )));
        }

        Self::new(manifest, mappings, weights, tokenizer_bytes)
    }

    /// Loads and validates a [`Udpipe2Bundle`] from `path` using [`BundleLimits::default()`].
    pub fn load(path: impl AsRef<Path>) -> UdpipeResult<Self> {
        Self::load_with_limits(path, BundleLimits::default())
    }

    /// Loads and validates a [`Udpipe2Bundle`] from `path` enforcing explicit [`BundleLimits`].
    pub fn load_with_limits(path: impl AsRef<Path>, limits: BundleLimits) -> UdpipeResult<Self> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))?;
        Self::from_bytes_with_limits(&bytes, limits)
    }
}

fn write_u32_bytes(enc: &mut BinaryEncoder, bytes: &[u8], label: &str) -> UdpipeResult<()> {
    let len = u32::try_from(bytes.len()).map_err(|_| {
        UdpipeError::BinaryCodec(format!(
            "{label} byte length {} exceeds u32::MAX",
            bytes.len()
        ))
    })?;
    enc.add_u32(len);
    enc.add_bytes(bytes);
    Ok(())
}

fn read_u32_bytes<'a>(
    dec: &mut BinaryDecoder<'a>,
    limit: usize,
    label: &str,
) -> UdpipeResult<&'a [u8]> {
    let len = usize::try_from(dec.next_u32()?)
        .map_err(|_| UdpipeError::BinaryCodec(format!("{label} byte length overflows usize")))?;
    if len > limit {
        return Err(UdpipeError::BinaryCodec(format!(
            "{label} byte length {len} exceeds configured limit {limit}"
        )));
    }
    dec.next_bytes(len)
}

fn read_bool_flag(dec: &mut BinaryDecoder<'_>, label: &str) -> UdpipeResult<bool> {
    match dec.next_u8()? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(UdpipeError::BinaryCodec(format!(
            "invalid presence flag {other} for section '{label}' (expected 0 or 1)"
        ))),
    }
}

fn tag_canonical_slug(kind: FactorKind) -> UdpipeResult<&'static str> {
    match kind {
        FactorKind::Upos => Ok("upos"),
        FactorKind::Xpos => Ok("xpos"),
        FactorKind::Feats => Ok("feats"),
        FactorKind::Lemmas => Ok("lemmas"),
        other => Err(UdpipeError::Model(format!(
            "unsupported tag factor '{}' in bundle tensor schema",
            other.as_str()
        ))),
    }
}

fn insert_gru(out: &mut BTreeMap<String, Tensor>, prefix: &str, gru: &GruWeights) {
    out.insert(format!("{prefix}.gates_kernel"), gru.gates_kernel().clone());
    out.insert(format!("{prefix}.gates_bias"), gru.gates_bias().clone());
    out.insert(
        format!("{prefix}.candidate_kernel"),
        gru.candidate_kernel().clone(),
    );
    out.insert(
        format!("{prefix}.candidate_bias"),
        gru.candidate_bias().clone(),
    );
}

fn insert_rnn_stack(out: &mut BTreeMap<String, Tensor>, prefix: &str, layers: &[RnnLayerWeights]) {
    for (i, layer) in layers.iter().enumerate() {
        match layer {
            RnnLayerWeights::Lstm { fwd, bwd } => {
                out.insert(format!("{prefix}.{i}.fwd.kernel"), fwd.kernel().clone());
                out.insert(format!("{prefix}.{i}.fwd.bias"), fwd.bias().clone());
                out.insert(format!("{prefix}.{i}.bwd.kernel"), bwd.kernel().clone());
                out.insert(format!("{prefix}.{i}.bwd.bias"), bwd.bias().clone());
            }
            RnnLayerWeights::Gru { fwd, bwd } => {
                insert_gru(out, &format!("{prefix}.{i}.fwd"), fwd);
                insert_gru(out, &format!("{prefix}.{i}.bwd"), bwd);
            }
        }
    }
}

fn insert_dense(out: &mut BTreeMap<String, Tensor>, prefix: &str, dense: &DenseWeights) {
    out.insert(format!("{prefix}.kernel"), dense.kernel().clone());
    out.insert(format!("{prefix}.bias"), dense.bias().clone());
}

fn flatten_canonical_tensors(
    manifest: &Udpipe2Manifest,
    mappings: &DatasetMappings,
    weights: &Udpipe2Weights,
) -> UdpipeResult<BTreeMap<String, Tensor>> {
    let dims = compute_network_dimensions(manifest, mappings)?;
    let mut out = BTreeMap::new();

    if let Some(we) = &weights.word_embeddings {
        out.insert("embeddings.word".to_string(), we.clone());
    }
    if let Some(ce) = &weights.char_embeddings {
        out.insert("embeddings.char".to_string(), ce.clone());
    }
    if let Some((fwd, bwd)) = &weights.cle_gru {
        insert_gru(&mut out, "cle.gru.fwd", fwd);
        insert_gru(&mut out, "cle.gru.bwd", bwd);
    }
    if let Some(ve) = &weights.variant_embeddings {
        out.insert("embeddings.variant".to_string(), ve.clone());
    }

    insert_rnn_stack(&mut out, "shared.rnn", &weights.shared_rnn);
    insert_rnn_stack(&mut out, "tagger.rnn", &weights.tagger_rnn);

    for &tag in &dims.active_tags {
        let slug = tag_canonical_slug(tag)?;
        let head = weights.tag_heads.get(&tag).ok_or_else(|| {
            UdpipeError::Model(format!(
                "missing tag head '{}' during bundle export",
                tag.as_str()
            ))
        })?;
        for (l, dense) in head.dense_layers.iter().enumerate() {
            insert_dense(&mut out, &format!("tagger.{slug}.dense.{l}"), dense);
        }
        insert_dense(&mut out, &format!("tagger.{slug}.output"), &head.output);
    }

    if let Some(parser) = &weights.parser {
        if let Some(te) = &parser.tag_embeddings {
            out.insert("parser.tag_embed.upos".to_string(), te.upos.clone());
            out.insert("parser.tag_embed.xpos".to_string(), te.xpos.clone());
            out.insert("parser.tag_embed.feats".to_string(), te.feats.clone());
        }
        insert_rnn_stack(&mut out, "parser.rnn", &parser.rnn_layers);
        for (l, dense) in parser.arc_dep_layers.iter().enumerate() {
            insert_dense(&mut out, &format!("parser.arc.dep_dense.{l}"), dense);
        }
        for (l, dense) in parser.arc_head_layers.iter().enumerate() {
            insert_dense(&mut out, &format!("parser.arc.head_dense.{l}"), dense);
        }
        out.insert(
            "parser.arc.biaffine.weight".to_string(),
            parser.arc_biaffine.biaffine().clone(),
        );
        out.insert(
            "parser.arc.biaffine.dep_bias".to_string(),
            parser.arc_biaffine.deps_bias().clone(),
        );
        out.insert(
            "parser.arc.biaffine.head_bias".to_string(),
            parser.arc_biaffine.roots_bias().clone(),
        );
        for (l, dense) in parser.deprel_dep_layers.iter().enumerate() {
            insert_dense(&mut out, &format!("parser.deprel.dep_dense.{l}"), dense);
        }
        for (l, dense) in parser.deprel_head_layers.iter().enumerate() {
            insert_dense(&mut out, &format!("parser.deprel.head_dense.{l}"), dense);
        }
        out.insert(
            "parser.deprel.biaffine.weight".to_string(),
            parser.deprel_biaffine.biaffine().clone(),
        );
        out.insert(
            "parser.deprel.biaffine.dep_bias".to_string(),
            parser.deprel_biaffine.deps_bias().clone(),
        );
        out.insert(
            "parser.deprel.biaffine.head_bias".to_string(),
            parser.deprel_biaffine.roots_bias().clone(),
        );
    }

    Ok(out)
}

fn take_tensor(tensors: &mut BTreeMap<String, Tensor>, name: &str) -> UdpipeResult<Tensor> {
    tensors.remove(name).ok_or_else(|| {
        UdpipeError::BinaryCodec(format!("bundle missing required canonical tensor '{name}'"))
    })
}

fn take_dense(tensors: &mut BTreeMap<String, Tensor>, prefix: &str) -> UdpipeResult<DenseWeights> {
    let kernel = take_tensor(tensors, &format!("{prefix}.kernel"))?;
    let bias = take_tensor(tensors, &format!("{prefix}.bias"))?;
    DenseWeights::new(kernel, bias)
}

fn take_gru(
    tensors: &mut BTreeMap<String, Tensor>,
    prefix: &str,
    input_dim: usize,
    hidden_dim: usize,
) -> UdpipeResult<GruWeights> {
    let gk = take_tensor(tensors, &format!("{prefix}.gates_kernel"))?;
    let gb = take_tensor(tensors, &format!("{prefix}.gates_bias"))?;
    let ck = take_tensor(tensors, &format!("{prefix}.candidate_kernel"))?;
    let cb = take_tensor(tensors, &format!("{prefix}.candidate_bias"))?;
    GruWeights::new(input_dim, hidden_dim, gk, gb, ck, cb)
}

fn take_rnn_stack(
    tensors: &mut BTreeMap<String, Tensor>,
    prefix: &str,
    count: usize,
    cell: &str,
    first_input_dim: usize,
    hidden_dim: usize,
) -> UdpipeResult<Vec<RnnLayerWeights>> {
    let mut stack = Vec::with_capacity(count);
    for i in 0..count {
        let in_dim = if i == 0 { first_input_dim } else { hidden_dim };
        let layer = if cell == "LSTM" {
            let fwd_k = take_tensor(tensors, &format!("{prefix}.{i}.fwd.kernel"))?;
            let fwd_b = take_tensor(tensors, &format!("{prefix}.{i}.fwd.bias"))?;
            let bwd_k = take_tensor(tensors, &format!("{prefix}.{i}.bwd.kernel"))?;
            let bwd_b = take_tensor(tensors, &format!("{prefix}.{i}.bwd.bias"))?;
            let fwd = LstmWeights::with_default_forget_bias(in_dim, hidden_dim, fwd_k, fwd_b)?;
            let bwd = LstmWeights::with_default_forget_bias(in_dim, hidden_dim, bwd_k, bwd_b)?;
            RnnLayerWeights::lstm(fwd, bwd)?
        } else {
            let fwd = take_gru(tensors, &format!("{prefix}.{i}.fwd"), in_dim, hidden_dim)?;
            let bwd = take_gru(tensors, &format!("{prefix}.{i}.bwd"), in_dim, hidden_dim)?;
            RnnLayerWeights::gru(fwd, bwd)?
        };
        stack.push(layer);
    }
    Ok(stack)
}

fn unflatten_canonical_tensors(
    manifest: &Udpipe2Manifest,
    mappings: &DatasetMappings,
    consistent_feats: Option<ConsistentFeatsTable>,
    tensors: &mut BTreeMap<String, Tensor>,
) -> UdpipeResult<Udpipe2Weights> {
    let dims = compute_network_dimensions(manifest, mappings)?;
    let mut weights = Udpipe2Weights::new();
    weights.consistent_feats = consistent_feats;

    if manifest.we_dim > 0 {
        weights.word_embeddings = Some(take_tensor(tensors, "embeddings.word")?);
    }
    if manifest.cle_dim > 0 {
        weights.char_embeddings = Some(take_tensor(tensors, "embeddings.char")?);
        let fwd = take_gru(tensors, "cle.gru.fwd", manifest.cle_dim, manifest.cle_dim)?;
        let bwd = take_gru(tensors, "cle.gru.bwd", manifest.cle_dim, manifest.cle_dim)?;
        weights.cle_gru = Some((fwd, bwd));
    }
    if dims.num_variants > 1 && manifest.variant_dim > 0 {
        weights.variant_embeddings = Some(take_tensor(tensors, "embeddings.variant")?);
    }

    weights.shared_rnn = take_rnn_stack(
        tensors,
        "shared.rnn",
        manifest.rnn_layers,
        &manifest.rnn_cell,
        dims.input_dim,
        manifest.rnn_cell_dim,
    )?;
    weights.tagger_rnn = take_rnn_stack(
        tensors,
        "tagger.rnn",
        manifest.rnn_layers_tagger,
        &manifest.rnn_cell,
        dims.shared_out_dim,
        manifest.rnn_cell_dim,
    )?;

    for &tag in &dims.active_tags {
        let slug = tag_canonical_slug(tag)?;
        let mut dense_layers = Vec::with_capacity(manifest.tag_layers);
        for l in 0..manifest.tag_layers {
            dense_layers.push(take_dense(tensors, &format!("tagger.{slug}.dense.{l}"))?);
        }
        let output = take_dense(tensors, &format!("tagger.{slug}.output"))?;
        weights
            .tag_heads
            .insert(tag, TagHeadWeights::new(dense_layers, output));
    }

    if manifest.parse {
        let tag_embeddings = if manifest.rnn_layers == 0 {
            let upos = take_tensor(tensors, "parser.tag_embed.upos")?;
            let xpos = take_tensor(tensors, "parser.tag_embed.xpos")?;
            let feats = take_tensor(tensors, "parser.tag_embed.feats")?;
            if upos.shape().get(1).copied() != Some(PARSER_TAG_EMBED_DIM)
                || xpos.shape().get(1).copied() != Some(PARSER_TAG_EMBED_DIM)
                || feats.shape().get(1).copied() != Some(PARSER_TAG_EMBED_DIM)
            {
                return Err(UdpipeError::Model(format!(
                    "parser.tag_embed.* must have embedding dimension {PARSER_TAG_EMBED_DIM}"
                )));
            }
            Some(ParserTagEmbeddings::new(upos, xpos, feats)?)
        } else {
            None
        };

        let rnn_layers = take_rnn_stack(
            tensors,
            "parser.rnn",
            manifest.rnn_layers_parser,
            &manifest.rnn_cell,
            dims.parser_in_dim,
            manifest.rnn_cell_dim,
        )?;

        let mut arc_dep_layers = Vec::with_capacity(manifest.parser_layers);
        let mut arc_head_layers = Vec::with_capacity(manifest.parser_layers);
        for l in 0..manifest.parser_layers {
            arc_dep_layers.push(take_dense(tensors, &format!("parser.arc.dep_dense.{l}"))?);
            arc_head_layers.push(take_dense(tensors, &format!("parser.arc.head_dense.{l}"))?);
        }
        let arc_weight = take_tensor(tensors, "parser.arc.biaffine.weight")?;
        let arc_dep_bias = take_tensor(tensors, "parser.arc.biaffine.dep_bias")?;
        let arc_head_bias = take_tensor(tensors, "parser.arc.biaffine.head_bias")?;
        let arc_biaffine = BiaffineArcWeights::new(arc_dep_bias, arc_head_bias, arc_weight)?;

        let deprel_layers = manifest.parser_layers.max(1);
        let mut deprel_dep_layers = Vec::with_capacity(deprel_layers);
        let mut deprel_head_layers = Vec::with_capacity(deprel_layers);
        for l in 0..deprel_layers {
            deprel_dep_layers.push(take_dense(
                tensors,
                &format!("parser.deprel.dep_dense.{l}"),
            )?);
            deprel_head_layers.push(take_dense(
                tensors,
                &format!("parser.deprel.head_dense.{l}"),
            )?);
        }
        let deprel_weight = take_tensor(tensors, "parser.deprel.biaffine.weight")?;
        let deprel_dep_bias = take_tensor(tensors, "parser.deprel.biaffine.dep_bias")?;
        let deprel_head_bias = take_tensor(tensors, "parser.deprel.biaffine.head_bias")?;
        let deprel_biaffine = BiaffineLabelWeights::new(
            dims.num_deprels,
            deprel_dep_bias,
            deprel_head_bias,
            deprel_weight,
        )?;

        weights.parser = Some(ParserWeights::new(
            tag_embeddings,
            rnn_layers,
            arc_dep_layers,
            arc_head_layers,
            arc_biaffine,
            deprel_dep_layers,
            deprel_head_layers,
            deprel_biaffine,
        ));
    }

    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_core::generate_lemma_rule;

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_mappings(variants: &[&str], embeddings_size: usize) -> DatasetMappings {
        let mut mappings = DatasetMappings::new(true);
        mappings.embeddings_size = embeddings_size;
        for v in variants {
            mappings.variants.get_or_insert(v);
        }
        for ch in ["p", "e", "s", "a"] {
            mappings.char_vocab.get_or_insert(ch);
        }
        mappings
            .factors
            .get_mut(&FactorKind::Forms)
            .unwrap()
            .vocab
            .get_or_insert("pes");
        mappings
            .factors
            .get_mut(&FactorKind::Upos)
            .unwrap()
            .vocab
            .get_or_insert("NOUN");
        mappings
            .factors
            .get_mut(&FactorKind::Xpos)
            .unwrap()
            .vocab
            .get_or_insert("NNMS1");
        mappings
            .factors
            .get_mut(&FactorKind::Feats)
            .unwrap()
            .vocab
            .get_or_insert("Case=Nom");
        let rule = generate_lemma_rule("pes", "pes", true);
        mappings
            .factors
            .get_mut(&FactorKind::Lemmas)
            .unwrap()
            .vocab
            .get_or_insert(&rule);
        mappings
            .factors
            .get_mut(&FactorKind::Deprel)
            .unwrap()
            .vocab
            .get_or_insert("root");
        mappings
    }

    fn synthetic_bundle(
        cell: &str,
        rnn_layers: usize,
        parser_layers: usize,
        with_cf: bool,
        tok: Option<Vec<u8>>,
    ) -> Udpipe2Bundle {
        let mut manifest = Udpipe2Manifest::new("bundle-test");
        manifest.we_dim = 4;
        manifest.cle_dim = if rnn_layers == 0 { 0 } else { 2 };
        manifest.variant_dim = 3;
        manifest.rnn_cell = cell.to_string();
        manifest.rnn_cell_dim = 4;
        manifest.rnn_layers = rnn_layers;
        manifest.rnn_layers_tagger = usize::from(cell == "GRU");
        manifest.rnn_layers_parser = 1;
        manifest.tag_layers = usize::from(rnn_layers > 0);
        manifest.parser_layers = parser_layers;
        manifest.parser_deprel_dim = 4;

        let mappings = sample_mappings(&["v1", "v2"], 2);
        let net = crate::network::tests::build_synthetic_network(manifest, mappings, with_cf, 777);
        Udpipe2Bundle::from_network(net, tok)
    }

    #[test]
    fn round_trips_lstm_gru_rnn0_bundles_deterministically_through_bytes_and_files() {
        assert_send_sync::<Udpipe2Bundle>();
        assert_send_sync::<BundleLimits>();

        let configs = [
            synthetic_bundle("LSTM", 2, 1, true, Some(b"mock-tokenizer-bytes".to_vec())),
            synthetic_bundle("GRU", 1, 1, false, None),
            synthetic_bundle("LSTM", 0, 0, true, Some(vec![1, 2, 3, 4])),
        ];

        let mut tmp_path = std::env::temp_dir();
        tmp_path.push(format!("udpipe_bundle_test_{}.udpipe2", std::process::id()));

        for bundle in &configs {
            let bytes1 = bundle.to_bytes().unwrap();
            let bytes2 = bundle.to_bytes().unwrap();
            assert_eq!(bytes1, bytes2, "bundle serialization must be deterministic");
            assert_eq!(&bytes1[0..8], &BUNDLE_MAGIC);

            let decoded = Udpipe2Bundle::from_bytes(&bytes1).unwrap();
            assert_eq!(&decoded, bundle);

            let names = decoded.canonical_tensor_names().unwrap();
            let mut sorted = names.clone();
            sorted.sort();
            assert_eq!(names, sorted);
            assert!(decoded.to_network().is_ok());

            bundle.save(&tmp_path).unwrap();
            let from_file = Udpipe2Bundle::load(&tmp_path).unwrap();
            assert_eq!(&from_file, bundle);
        }

        let _ = fs::remove_file(&tmp_path);
    }

    #[test]
    fn rejects_corrupt_magic_version_flags_checksum_limits_nan_and_trailing_bytes() {
        let bundle = synthetic_bundle("LSTM", 1, 1, true, Some(vec![0xAA, 0xBB]));
        let valid = bundle.to_bytes().unwrap();

        // 1. Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&bad_magic),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 2. Bad version
        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&bad_ver),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 3. Non-zero reserved flags
        let mut bad_flags = valid.clone();
        bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&bad_flags),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 4. Corrupted payload -> checksum mismatch
        let mut bad_crc = valid.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0x01;
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&bad_crc),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 5. Trailing bytes (even with recomputed checksum)
        let mut trailing = valid.clone();
        trailing.push(0x42);
        let new_crc = fnv1a_64(&trailing[BUNDLE_HEADER_BYTES..]);
        trailing[16..24].copy_from_slice(&new_crc.to_le_bytes());
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&trailing),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 6. Truncated header
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&valid[..10]),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 7. BundleLimits rejections
        assert!(matches!(
            Udpipe2Bundle::from_bytes_with_limits(
                &valid,
                BundleLimits::new().with_max_payload_bytes(16)
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            Udpipe2Bundle::from_bytes_with_limits(&valid, BundleLimits::new().with_max_tensors(2)),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            Udpipe2Bundle::from_bytes_with_limits(
                &valid,
                BundleLimits::new().with_max_tensor_elements(1)
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            Udpipe2Bundle::from_bytes_with_limits(
                &valid,
                BundleLimits::new().with_max_tokenizer_bytes(1)
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 8. NaN weight inside tensor payload (with recomputed checksum)
        let mut nan_frame = valid.clone();
        let payload_end = nan_frame.len();
        nan_frame[payload_end - 4..payload_end].copy_from_slice(&f32::NAN.to_le_bytes());
        let nan_crc = fnv1a_64(&nan_frame[BUNDLE_HEADER_BYTES..]);
        nan_frame[16..24].copy_from_slice(&nan_crc.to_le_bytes());
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&nan_frame),
            Err(UdpipeError::Tensor(_))
        ));
    }

    #[test]
    fn rejects_unsorted_duplicate_unknown_and_missing_tensor_directory_entries() {
        let bundle = synthetic_bundle("LSTM", 1, 1, false, None);
        let manifest_json = to_json_string(bundle.manifest()).unwrap();
        let mappings_json = bundle.mappings().to_json_string().unwrap();
        let canonical =
            flatten_canonical_tensors(bundle.manifest(), bundle.mappings(), bundle.weights())
                .unwrap();

        let encode_with_entries = |entries: Vec<(String, Tensor)>| -> Vec<u8> {
            let mut payload = BinaryEncoder::new();
            write_u32_bytes(&mut payload, manifest_json.as_bytes(), "manifest_json").unwrap();
            write_u32_bytes(&mut payload, mappings_json.as_bytes(), "mappings_json").unwrap();
            payload.add_u8(0); // consistent_feats absent
            payload.add_u8(0); // tokenizer absent
            payload.add_u32(entries.len() as u32);
            for (name, tensor) in entries {
                payload.add_str(&name).unwrap();
                payload.add_u32(tensor.ndim() as u32);
                for &d in tensor.shape() {
                    payload.add_u32(d as u32);
                }
                for &v in tensor.as_slice() {
                    payload.add_f32(v);
                }
            }
            let payload_bytes = payload.into_bytes();
            let crc = fnv1a_64(&payload_bytes);
            let mut frame = BinaryEncoder::new();
            frame.add_bytes(&BUNDLE_MAGIC);
            frame.add_u32(BUNDLE_FORMAT_VERSION);
            frame.add_u32(0);
            frame.add_bytes(&crc.to_le_bytes());
            frame.add_bytes(&payload_bytes);
            frame.into_bytes()
        };

        // Unsorted tensor order
        let mut unsorted: Vec<(String, Tensor)> = canonical.clone().into_iter().collect();
        unsorted.swap(0, 1);
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&encode_with_entries(unsorted)),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Duplicate tensor entry
        let mut duplicate: Vec<(String, Tensor)> = canonical.clone().into_iter().collect();
        let first = duplicate[0].clone();
        duplicate.insert(1, first);
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&encode_with_entries(duplicate)),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Missing required tensor
        let mut missing = canonical.clone();
        missing.remove("embeddings.word");
        let missing_vec: Vec<(String, Tensor)> = missing.into_iter().collect();
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&encode_with_entries(missing_vec)),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Extra unrecognized tensor
        let mut extra = canonical;
        extra.insert(
            "zzz.unknown.tensor".to_string(),
            Tensor::zeros(vec![2]).unwrap(),
        );
        let extra_vec: Vec<(String, Tensor)> = extra.into_iter().collect();
        assert!(matches!(
            Udpipe2Bundle::from_bytes(&encode_with_entries(extra_vec)),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }
}
