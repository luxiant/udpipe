//! Pure safe Rust offline one-time converter from legacy UDPipe 2 distributions
//! (TensorFlow BundleV2 `.index`/`.data-*` checkpoints or `.npz` archives, static
//! protocol 3/4 `mappings.pickle`, gzip `.npy` `consistent_feats.table`, `options.json`,
//! and optional `.udpipe`/`.tokenizer` files) into `UDPipe Native Bundle` v1 archives.
//!
//! Keeps `pickle` and TensorFlow checkpoint decoding strictly confined to this offline
//! conversion module in `udpipe-resf-train`, preserving the zero-pickle inference boundary
//! of `udpipe-resf-neural` and `Model::load`.

// DD:DQ-8 — Convert legacy UDPipe 2 artifacts offline into dependency-free UDPipe Native Bundle v1.
// DD:DQ-14 — Mark ConvertLimits, ConvertOptions, and ConvertReport #[non_exhaustive] with explicit OOM bounds.
// DD:DQ-53 — Follow the canonical TensorFlow variable name to UDPipe Native Bundle v1 tensor mapping.
// DD:DQ-55 — Apply the global tf.layers.dense auto-numbering order and cle_dim > 0 conditional mapping.
// DD:DQ-68 — Implement pure safe Rust offline convert module with static pickle, gzip .npy, TF v2 checkpoint, and .npz decoders.
// DD:DQ-72 — Enforce STOP-0 post-measurement rules for checkpoint/tokenizer auto-discovery, extra-var policy, and bundle verification.
// DD:O-2 — Consume O-2 by delivering the official offline one-time conversion utility.
// DD:rej:pickle-serialization — Confine inert static mappings.pickle parsing to offline conversion only.
// DD:F-1 — Reject arbitrary code execution, corrupt checksums, missing/extra variables, bad shapes, and non-finite weights.

mod deflate;
mod npy;
mod pickle;
mod tf_checkpoint;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use udpipe_resf_core::{DatasetMappings, FactorKind};
use udpipe_resf_infra::hash::fnv1a_64;
use udpipe_resf_infra::json::{Udpipe2Manifest, from_json_str};
use udpipe_resf_infra::unicode::validate_utf8;
use udpipe_resf_infra::{BinaryLimits, LzmaLimits, UdpipeError, UdpipeResult};
use udpipe_resf_neural::{
    BUNDLE_HEADER_BYTES, BiaffineArcWeights, BiaffineLabelWeights, BundleLimits,
    ConsistentFeatsTable, DenseWeights, GruWeights, LstmWeights, Model, ModelLimits,
    PARSER_TAG_EMBED_DIM, ParserTagEmbeddings, ParserWeights, RnnLayerWeights, TagHeadWeights,
    Tensor, Udpipe2Bundle, Udpipe2Weights,
};
use udpipe_resf_tokenizer::TokenizerModel;

use crate::udpipe2_graph::parse_manifest_tags;

use self::deflate::{decompress_gzip, read_zip_entries};
use self::npy::{parse_npy_2d_bool, parse_npy_float_tensor};
use self::pickle::parse_mappings_pickle;
use self::tf_checkpoint::{LoadedTfCheckpoint, load_tf_v2_checkpoint_map};

/// Default maximum input file size (`2 GiB`) permitted by [`ConvertLimits`].
pub const DEFAULT_CONVERT_MAX_FILE_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Default maximum uncompressed payload size (`256 MiB`) for gzip/DEFLATE/Snappy/pickle buffers.
pub const DEFAULT_CONVERT_MAX_UNCOMPRESSED_BYTES: usize = 256 * 1024 * 1024;
/// Default maximum opcode count (`16,000,000`) executed by the static `mappings.pickle` parser.
pub const DEFAULT_CONVERT_MAX_PICKLE_OPS: usize = 16_000_000;
/// Default maximum stack depth (`4,096`) allowed in the static `mappings.pickle` parser.
pub const DEFAULT_CONVERT_MAX_PICKLE_STACK: usize = 4_096;
/// Default maximum tensor/variable count (`4,096`) accepted from a checkpoint or `.npz`.
pub const DEFAULT_CONVERT_MAX_TENSORS: usize = 4_096;
/// Default maximum element count (`268,435,456` = `1 GiB` of `f32`) per tensor.
pub const DEFAULT_CONVERT_MAX_TENSOR_ELEMENTS: usize = 268_435_456;

/// Safety and OOM limits enforced during offline UDPipe 2 artifact conversion.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvertLimits {
    /// Maximum allowed byte size for any single input file or total checkpoint shard set.
    pub max_file_bytes: usize,
    /// Maximum allowed decompressed byte size for gzip, DEFLATE, Snappy, or pickle strings.
    pub max_uncompressed_bytes: usize,
    /// Maximum allowed opcode count in the non-executing static `mappings.pickle` VM.
    pub max_pickle_ops: usize,
    /// Maximum allowed stack depth in the non-executing static `mappings.pickle` VM.
    pub max_pickle_stack: usize,
    /// Maximum allowed number of variables/tensors in a checkpoint or `.npz` archive.
    pub max_tensors: usize,
    /// Maximum allowed element count in any single tensor or `consistent_feats` table.
    pub max_tensor_elements: usize,
    /// Bundle validation limits forwarded to [`Udpipe2Bundle::from_bytes_with_limits`].
    pub bundle_limits: BundleLimits,
    /// Binary codec limits forwarded to `.udpipe` tokenizer verification.
    pub binary_limits: BinaryLimits,
    /// Raw LZMA1 limits forwarded to `.udpipe` tokenizer verification.
    pub lzma_limits: LzmaLimits,
}

impl Default for ConvertLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl ConvertLimits {
    /// Creates default [`ConvertLimits`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_file_bytes: DEFAULT_CONVERT_MAX_FILE_BYTES,
            max_uncompressed_bytes: DEFAULT_CONVERT_MAX_UNCOMPRESSED_BYTES,
            max_pickle_ops: DEFAULT_CONVERT_MAX_PICKLE_OPS,
            max_pickle_stack: DEFAULT_CONVERT_MAX_PICKLE_STACK,
            max_tensors: DEFAULT_CONVERT_MAX_TENSORS,
            max_tensor_elements: DEFAULT_CONVERT_MAX_TENSOR_ELEMENTS,
            bundle_limits: BundleLimits::default(),
            binary_limits: BinaryLimits::default(),
            lzma_limits: LzmaLimits::default(),
        }
    }

    /// Sets `max_file_bytes`.
    #[must_use]
    pub const fn with_max_file_bytes(mut self, max_file_bytes: usize) -> Self {
        self.max_file_bytes = max_file_bytes;
        self
    }

    /// Sets `max_uncompressed_bytes`.
    #[must_use]
    pub const fn with_max_uncompressed_bytes(mut self, max_uncompressed_bytes: usize) -> Self {
        self.max_uncompressed_bytes = max_uncompressed_bytes;
        self
    }

    /// Sets `max_pickle_ops`.
    #[must_use]
    pub const fn with_max_pickle_ops(mut self, max_pickle_ops: usize) -> Self {
        self.max_pickle_ops = max_pickle_ops;
        self
    }

    /// Sets `max_pickle_stack`.
    #[must_use]
    pub const fn with_max_pickle_stack(mut self, max_pickle_stack: usize) -> Self {
        self.max_pickle_stack = max_pickle_stack;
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

    /// Sets `bundle_limits`.
    #[must_use]
    pub const fn with_bundle_limits(mut self, bundle_limits: BundleLimits) -> Self {
        self.bundle_limits = bundle_limits;
        self
    }

    /// Sets `binary_limits`.
    #[must_use]
    pub const fn with_binary_limits(mut self, binary_limits: BinaryLimits) -> Self {
        self.binary_limits = binary_limits;
        self
    }

    /// Sets `lzma_limits`.
    #[must_use]
    pub const fn with_lzma_limits(mut self, lzma_limits: LzmaLimits) -> Self {
        self.lzma_limits = lzma_limits;
        self
    }
}

/// Configuration controlling offline conversion from a UDPipe 2 model directory or `.npz`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertOptions {
    /// Explicit checkpoint prefix name inside `model_dir` (e.g., `"weights"`).
    /// When `None`, auto-discovers `weights.index`, `checkpoint`, or a unique `*.index`.
    pub checkpoint_prefix: Option<String>,
    /// Explicit `.udpipe` / `.tokenizer` file path to validate and embed in the bundle.
    pub tokenizer_path: Option<PathBuf>,
    /// When `tokenizer_path` is `None`, auto-embeds a single unique `*.tokenizer` / `*.udpipe`
    /// found in `model_dir` (default `true`; errors if 2 or more candidates exist).
    pub auto_detect_tokenizer: bool,
    /// Explicit gzip `.npy` `consistent_feats.table` path (defaults to `<dir>/consistent_feats.table` if present).
    pub consistent_feats_path: Option<PathBuf>,
    /// Optional manifest override replacing `<dir>/options.json`.
    pub override_manifest: Option<Udpipe2Manifest>,
    /// Safety and OOM limits applied to all decoders and bundle verification.
    pub limits: ConvertLimits,
    /// Whether to skip unmapped non-inference checkpoint variables such as `global_step` or
    /// `Adam`/`LazyAdam` optimizer slots (default `true`). When `false`, any extra variable fails.
    pub ignore_extra_checkpoint_vars: bool,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ConvertOptions {
    /// Creates default [`ConvertOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            checkpoint_prefix: None,
            tokenizer_path: None,
            auto_detect_tokenizer: true,
            consistent_feats_path: None,
            override_manifest: None,
            limits: ConvertLimits::default(),
            ignore_extra_checkpoint_vars: true,
        }
    }

    /// Sets `checkpoint_prefix`.
    #[must_use]
    pub fn with_checkpoint_prefix(mut self, prefix: Option<String>) -> Self {
        self.checkpoint_prefix = prefix;
        self
    }

    /// Sets `tokenizer_path`.
    #[must_use]
    pub fn with_tokenizer_path(mut self, path: Option<PathBuf>) -> Self {
        self.tokenizer_path = path;
        self
    }

    /// Sets `auto_detect_tokenizer`.
    #[must_use]
    pub const fn with_auto_detect_tokenizer(mut self, auto_detect: bool) -> Self {
        self.auto_detect_tokenizer = auto_detect;
        self
    }

    /// Sets `consistent_feats_path`.
    #[must_use]
    pub fn with_consistent_feats_path(mut self, path: Option<PathBuf>) -> Self {
        self.consistent_feats_path = path;
        self
    }

    /// Sets `override_manifest`.
    #[must_use]
    pub fn with_override_manifest(mut self, manifest: Option<Udpipe2Manifest>) -> Self {
        self.override_manifest = manifest;
        self
    }

    /// Sets `limits`.
    #[must_use]
    pub const fn with_limits(mut self, limits: ConvertLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Sets `ignore_extra_checkpoint_vars`.
    #[must_use]
    pub const fn with_ignore_extra_checkpoint_vars(mut self, ignore: bool) -> Self {
        self.ignore_extra_checkpoint_vars = ignore;
        self
    }
}

/// Diagnostic summary returned after converting a UDPipe 2 distribution to `UDPipe Native Bundle` v1.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertReport {
    /// Total byte length of the serialized `UDPipe Native Bundle` v1 archive.
    pub bundle_bytes_len: usize,
    /// 64-bit FNV-1a checksum over the bundle payload (matching the v1 header checksum).
    pub bundle_checksum: u64,
    /// Number of canonical `f32` tensors mapped from TensorFlow variables into the bundle.
    pub mapped_tensor_count: usize,
    /// Number of unmapped non-inference checkpoint variables skipped (`global_step`, `Adam` slots, etc.).
    pub skipped_checkpoint_var_count: usize,
    /// Whether a `consistent_feats` boolean matrix was included in the bundle.
    pub has_consistent_feats: bool,
    /// Whether an embedded `.udpipe` tokenizer was included in the bundle.
    pub has_embedded_tokenizer: bool,
}

/// Statically parses a UDPipe 2 `mappings.pickle` byte slice (protocol 3 or 4) into a
/// validated [`DatasetMappings`] without executing arbitrary Python code.
pub fn parse_mappings_pickle_bytes(
    bytes: &[u8],
    limits: &ConvertLimits,
) -> UdpipeResult<DatasetMappings> {
    parse_mappings_pickle(bytes, limits)
}

/// Decompresses an RFC 1952 gzip frame and parses its inner NumPy `.npy` v1~v3 2D C-order
/// `|b1` boolean matrix, returning `(num_upos, num_feats, allowed)`.
///
/// Raw uncompressed `.npy` inputs are rejected with [`UdpipeError::BinaryCodec`].
pub fn load_consistent_feats_gzip_npy(
    bytes: &[u8],
    limits: &ConvertLimits,
) -> UdpipeResult<(usize, usize, Vec<bool>)> {
    if bytes.len() > limits.max_file_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "consistent_feats gzip size {} exceeds max_file_bytes {}",
            bytes.len(),
            limits.max_file_bytes
        )));
    }
    let npy_bytes = decompress_gzip(bytes, limits.max_uncompressed_bytes)?;
    parse_npy_2d_bool(&npy_bytes, limits.max_tensor_elements)
}

/// Loads all `DT_FLOAT` tensors from a TensorFlow BundleV2 checkpoint prefix
/// (`<prefix>.index` + `<prefix>.data-XXXXX-of-YYYYY`) using pure safe Rust.
pub fn load_tf_v2_checkpoint(
    checkpoint_prefix: impl AsRef<Path>,
    limits: &ConvertLimits,
) -> UdpipeResult<BTreeMap<String, Tensor>> {
    load_tf_v2_checkpoint_map(checkpoint_prefix.as_ref(), limits)
}

/// Converts a TensorFlow-variable-keyed `.npz` archive (`ZIP_STORED` or `ZIP_DEFLATED`,
/// 1D/2D `<f4` or `<f2` `.npy` entries) together with `manifest`, `mappings`, and optional
/// `consistent_feats` / `.udpipe` tokenizer bytes into a validated [`Udpipe2Bundle`] v1.
pub fn convert_udpipe2_npz_to_bundle(
    manifest: Udpipe2Manifest,
    mappings: DatasetMappings,
    npz_bytes: &[u8],
    consistent_feats: Option<ConsistentFeatsTable>,
    tokenizer_bytes: Option<Vec<u8>>,
    options: &ConvertOptions,
) -> UdpipeResult<(Udpipe2Bundle, ConvertReport)> {
    if npz_bytes.len() > options.limits.max_file_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "npz archive size {} exceeds max_file_bytes {}",
            npz_bytes.len(),
            options.limits.max_file_bytes
        )));
    }
    let entries = read_zip_entries(
        npz_bytes,
        options.limits.max_tensors,
        options.limits.max_uncompressed_bytes,
    )?;

    let mut tf_vars = BTreeMap::new();
    for (raw_key, npy_bytes) in entries {
        let var_name = raw_key.strip_suffix(".npy").unwrap_or(&raw_key).to_string();
        let tensor = parse_npy_float_tensor(&npy_bytes, options.limits.max_tensor_elements)?;
        if tf_vars.insert(var_name.clone(), tensor).is_some() {
            return Err(UdpipeError::BinaryCodec(format!(
                "duplicate variable '{var_name}' in .npz archive"
            )));
        }
    }

    let required_names = expected_tf_variable_names(&manifest, &mappings)?;
    let mut skipped = 0usize;
    let mut extras = Vec::new();
    for key in tf_vars.keys() {
        if !required_names.contains(key) {
            if options.ignore_extra_checkpoint_vars {
                skipped += 1;
            } else {
                extras.push(key.clone());
            }
        }
    }
    if !extras.is_empty() {
        return Err(UdpipeError::BinaryCodec(format!(
            "unrecognized extra .npz variables with ignore_extra_checkpoint_vars=false: {extras:?}"
        )));
    }

    let (weights, mapped_count) =
        assemble_weights_from_tf_source(&manifest, &mappings, consistent_feats, |name| {
            tf_vars.remove(name).ok_or_else(|| {
                UdpipeError::BinaryCodec(format!(
                    ".npz archive missing required TensorFlow variable '{name}'"
                ))
            })
        })?;

    finalize_converted_bundle(
        manifest,
        mappings,
        weights,
        tokenizer_bytes,
        mapped_count,
        skipped,
        &options.limits,
    )
}

/// Converts a legacy UDPipe 2 model directory (`options.json`, `mappings.pickle`,
/// TensorFlow BundleV2 checkpoint, optional `consistent_feats.table`, and optional
/// `.udpipe`/`.tokenizer` file) into a validated [`Udpipe2Bundle`] v1.
pub fn convert_udpipe2_dir_to_bundle(
    model_dir: impl AsRef<Path>,
    options: &ConvertOptions,
) -> UdpipeResult<(Udpipe2Bundle, ConvertReport)> {
    let dir = model_dir.as_ref();
    if !dir.is_dir() {
        return Err(UdpipeError::Config(format!(
            "UDPipe 2 model directory does not exist or is not a directory: {}",
            dir.display()
        )));
    }

    // 1. Load options.json (or use explicit override_manifest).
    let manifest = match &options.override_manifest {
        Some(m) => m.clone(),
        None => {
            let opt_path = dir.join("options.json");
            let opt_bytes = read_limited_file(&opt_path, options.limits.max_file_bytes)?;
            let opt_str = validate_utf8(&opt_bytes)?;
            from_json_str::<Udpipe2Manifest>(opt_str)?
        }
    };

    // 2. Statically parse mappings.pickle (protocol 3 or 4).
    let mappings_path = dir.join("mappings.pickle");
    let mappings_bytes = read_limited_file(&mappings_path, options.limits.max_file_bytes)?;
    let mappings = parse_mappings_pickle_bytes(&mappings_bytes, &options.limits)?;

    // 3. Load optional consistent_feats.table (gzip .npy).
    let cf_path = match &options.consistent_feats_path {
        Some(p) => Some(p.clone()),
        None => {
            let default_cf = dir.join("consistent_feats.table");
            if default_cf.is_file() {
                Some(default_cf)
            } else {
                None
            }
        }
    };
    let consistent_feats = match cf_path {
        Some(p) => {
            let cf_bytes = read_limited_file(&p, options.limits.max_file_bytes)?;
            let (rows, cols, allowed) = load_consistent_feats_gzip_npy(&cf_bytes, &options.limits)?;
            Some(ConsistentFeatsTable::new(rows, cols, allowed)?)
        }
        None => None,
    };

    // 4. Resolve and read optional .udpipe / .tokenizer file.
    let tok_path = resolve_tokenizer_path(dir, options)?;
    let tokenizer_bytes = match tok_path {
        Some(p) => Some(read_limited_file(&p, options.limits.max_file_bytes)?),
        None => None,
    };

    // 5. Resolve and read TensorFlow BundleV2 checkpoint.
    let ckpt_prefix = resolve_checkpoint_prefix(dir, options)?;
    let ckpt = LoadedTfCheckpoint::open(&ckpt_prefix, &options.limits)?;

    let required_names = expected_tf_variable_names(&manifest, &mappings)?;
    let mut skipped = 0usize;
    let mut extras = Vec::new();
    for var_name in ckpt.logical_variable_names() {
        if !required_names.contains(var_name) {
            if options.ignore_extra_checkpoint_vars {
                skipped += 1;
            } else {
                extras.push(var_name.to_string());
            }
        }
    }
    if !extras.is_empty() {
        return Err(UdpipeError::BinaryCodec(format!(
            "unrecognized extra TensorFlow checkpoint variables with ignore_extra_checkpoint_vars=false: {extras:?}"
        )));
    }

    let (weights, mapped_count) =
        assemble_weights_from_tf_source(&manifest, &mappings, consistent_feats, |name| {
            ckpt.load_tensor(name, &options.limits)
        })?;

    finalize_converted_bundle(
        manifest,
        mappings,
        weights,
        tokenizer_bytes,
        mapped_count,
        skipped,
        &options.limits,
    )
}

/// Converts a legacy UDPipe 2 model directory and writes the verified `UDPipe Native Bundle` v1
/// archive deterministically to `output_bundle_path`.
pub fn convert_udpipe2_dir_to_file(
    model_dir: impl AsRef<Path>,
    output_bundle_path: impl AsRef<Path>,
    options: &ConvertOptions,
) -> UdpipeResult<ConvertReport> {
    let (bundle, report) = convert_udpipe2_dir_to_bundle(model_dir, options)?;
    let bytes = bundle.to_bytes()?;
    let out_path = output_bundle_path.as_ref();
    fs::write(out_path, &bytes)
        .map_err(|err| UdpipeError::io_with_path(out_path.display().to_string(), &err))?;
    Ok(report)
}

fn read_limited_file(path: &Path, max_bytes: usize) -> UdpipeResult<Vec<u8>> {
    let meta = fs::metadata(path)
        .map_err(|err| UdpipeError::io_with_path(path.display().to_string(), &err))?;
    let file_len = usize::try_from(meta.len()).map_err(|_| {
        UdpipeError::BinaryCodec(format!("file '{}' size overflows usize", path.display()))
    })?;
    if file_len > max_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "file '{}' size {file_len} exceeds max_file_bytes {max_bytes}",
            path.display()
        )));
    }
    fs::read(path).map_err(|err| UdpipeError::io_with_path(path.display().to_string(), &err))
}

fn resolve_checkpoint_prefix(dir: &Path, options: &ConvertOptions) -> UdpipeResult<PathBuf> {
    if let Some(prefix) = &options.checkpoint_prefix {
        if prefix.trim().is_empty() {
            return Err(UdpipeError::Config(
                "ConvertOptions::checkpoint_prefix must not be empty".to_string(),
            ));
        }
        let candidate = dir.join(prefix);
        let mut idx = candidate.as_os_str().to_os_string();
        idx.push(".index");
        let idx_path = PathBuf::from(idx);
        if !idx_path.is_file() {
            return Err(UdpipeError::Config(format!(
                "explicit checkpoint index not found: {}",
                idx_path.display()
            )));
        }
        return Ok(candidate);
    }

    // 1. Default `<dir>/weights.index`
    let weights_idx = dir.join("weights.index");
    if weights_idx.is_file() {
        return Ok(dir.join("weights"));
    }

    // 2. `<dir>/checkpoint` TensorFlow CheckpointState text file
    let ckpt_meta = dir.join("checkpoint");
    if ckpt_meta.is_file() {
        let raw = read_limited_file(&ckpt_meta, 1024 * 1024)?;
        let text = validate_utf8(&raw)?;
        if let Some(parsed) = parse_tf_checkpoint_state_path(text) {
            let direct = dir.join(&parsed);
            let mut direct_idx = direct.as_os_str().to_os_string();
            direct_idx.push(".index");
            if Path::new(&direct_idx).is_file() {
                return Ok(direct);
            }
            if let Some(fname) = Path::new(&parsed).file_name() {
                let by_name = dir.join(fname);
                let mut name_idx = by_name.as_os_str().to_os_string();
                name_idx.push(".index");
                if Path::new(&name_idx).is_file() {
                    return Ok(by_name);
                }
            }
        }
    }

    // 3. Unique `*.index` file in `dir` (sorted deterministically)
    let mut index_files = Vec::new();
    let entries = fs::read_dir(dir)
        .map_err(|err| UdpipeError::io_with_path(dir.display().to_string(), &err))?;
    for entry_res in entries {
        let entry =
            entry_res.map_err(|err| UdpipeError::io_with_path(dir.display().to_string(), &err))?;
        let path = entry.path();
        if path.is_file()
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
            && let Some(stem) = name.strip_suffix(".index")
        {
            index_files.push(dir.join(stem));
        }
    }
    index_files.sort();

    match index_files.len() {
        1 => Ok(index_files.remove(0)),
        0 => Err(UdpipeError::Config(format!(
            "no TensorFlow .index checkpoint found in {}",
            dir.display()
        ))),
        n => Err(UdpipeError::Config(format!(
            "found {n} TensorFlow .index checkpoints in {}; specify ConvertOptions::checkpoint_prefix explicitly",
            dir.display()
        ))),
    }
}

fn parse_tf_checkpoint_state_path(text: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("model_checkpoint_path:") {
            let val = rest.trim();
            if let Some(inner) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
                && !inner.is_empty()
            {
                return Some(inner.to_string());
            }
        }
    }
    None
}

fn resolve_tokenizer_path(dir: &Path, options: &ConvertOptions) -> UdpipeResult<Option<PathBuf>> {
    if let Some(path) = &options.tokenizer_path {
        return Ok(Some(path.clone()));
    }
    if !options.auto_detect_tokenizer {
        return Ok(None);
    }

    let mut candidates = Vec::new();
    let entries = fs::read_dir(dir)
        .map_err(|err| UdpipeError::io_with_path(dir.display().to_string(), &err))?;
    for entry_res in entries {
        let entry =
            entry_res.map_err(|err| UdpipeError::io_with_path(dir.display().to_string(), &err))?;
        let path = entry.path();
        if path.is_file()
            && let Some(name) = path.file_name().and_then(|n| n.to_str())
            && (name.ends_with(".tokenizer") || name.ends_with(".udpipe"))
        {
            candidates.push(path);
        }
    }
    candidates.sort();

    match candidates.len() {
        0 => Ok(None),
        1 => Ok(Some(candidates.remove(0))),
        n => Err(UdpipeError::Config(format!(
            "found {n} tokenizer files (*.tokenizer / *.udpipe) in {}; specify ConvertOptions::tokenizer_path explicitly or disable auto_detect_tokenizer",
            dir.display()
        ))),
    }
}

fn dense_scope(index: usize) -> String {
    if index == 0 {
        "dense".to_string()
    } else {
        format!("dense_{index}")
    }
}

fn push_gru_var_names(out: &mut BTreeSet<String>, prefix: &str) {
    out.insert(format!("{prefix}/gru_cell/gates/kernel"));
    out.insert(format!("{prefix}/gru_cell/gates/bias"));
    out.insert(format!("{prefix}/gru_cell/candidate/kernel"));
    out.insert(format!("{prefix}/gru_cell/candidate/bias"));
}

fn push_rnn_stack_var_names(
    out: &mut BTreeSet<String>,
    scope_prefix: &str,
    count: usize,
    cell: &str,
) {
    for i in 0..count {
        for dir in ["fw", "bw"] {
            let p = format!("{scope_prefix}-{i}/{dir}");
            if cell == "LSTM" {
                out.insert(format!("{p}/lstm_cell/kernel"));
                out.insert(format!("{p}/lstm_cell/bias"));
            } else {
                push_gru_var_names(out, &p);
            }
        }
    }
}

fn push_dense_var_names(out: &mut BTreeSet<String>, dense_counter: &mut usize) {
    let scope = dense_scope(*dense_counter);
    *dense_counter += 1;
    out.insert(format!("{scope}/kernel"));
    out.insert(format!("{scope}/bias"));
}

fn expected_tf_variable_names(
    manifest: &Udpipe2Manifest,
    mappings: &DatasetMappings,
) -> UdpipeResult<BTreeSet<String>> {
    if manifest.rnn_cell != "LSTM" && manifest.rnn_cell != "GRU" {
        return Err(UdpipeError::Config(format!(
            "unsupported manifest.rnn_cell '{}' (expected 'LSTM' or 'GRU')",
            manifest.rnn_cell
        )));
    }
    let active_tags = parse_manifest_tags(&manifest.tags)?;
    let mut out = BTreeSet::new();

    if manifest.we_dim > 0 {
        out.insert("word_embeddings".to_string());
    }
    if manifest.cle_dim > 0 {
        out.insert("character_embeddings".to_string());
        push_gru_var_names(&mut out, "bidirectional_rnn/fw");
        push_gru_var_names(&mut out, "bidirectional_rnn/bw");
    }
    if mappings.variants.len() > 1 && manifest.variant_dim > 0 {
        out.insert("variant_embeddings".to_string());
    }

    push_rnn_stack_var_names(
        &mut out,
        "word-level-rnn",
        manifest.rnn_layers,
        &manifest.rnn_cell,
    );
    push_rnn_stack_var_names(
        &mut out,
        "word-level-rnn-tag",
        manifest.rnn_layers_tagger,
        &manifest.rnn_cell,
    );

    let mut dense_counter = 0usize;
    for _tag in &active_tags {
        for _ in 0..manifest.tag_layers {
            push_dense_var_names(&mut out, &mut dense_counter);
        }
        push_dense_var_names(&mut out, &mut dense_counter);
    }

    if manifest.parse {
        if manifest.rnn_layers == 0 {
            out.insert("UPOS_embeddings".to_string());
            out.insert("XPOS_embeddings".to_string());
            out.insert("FEATS_embeddings".to_string());
        }
        push_rnn_stack_var_names(
            &mut out,
            "word-level-rnn-parser",
            manifest.rnn_layers_parser,
            &manifest.rnn_cell,
        );
        for _ in 0..manifest.parser_layers {
            push_dense_var_names(&mut out, &mut dense_counter);
        }
        for _ in 0..manifest.parser_layers {
            push_dense_var_names(&mut out, &mut dense_counter);
        }
        out.insert("head_deps_bias".to_string());
        out.insert("head_roots_bias".to_string());
        out.insert("head_biaffine".to_string());

        let deprel_layers = manifest.parser_layers.max(1);
        for _ in 0..deprel_layers {
            push_dense_var_names(&mut out, &mut dense_counter);
        }
        for _ in 0..deprel_layers {
            push_dense_var_names(&mut out, &mut dense_counter);
        }
        out.insert("deprel_deps_bias".to_string());
        out.insert("deprel_roots_bias".to_string());
        out.insert("deprel_biaffine".to_string());
    }

    Ok(out)
}

fn assemble_weights_from_tf_source<F>(
    manifest: &Udpipe2Manifest,
    mappings: &DatasetMappings,
    consistent_feats: Option<ConsistentFeatsTable>,
    mut get_var: F,
) -> UdpipeResult<(Udpipe2Weights, usize)>
where
    F: FnMut(&str) -> UdpipeResult<Tensor>,
{
    if manifest.rnn_cell != "LSTM" && manifest.rnn_cell != "GRU" {
        return Err(UdpipeError::Config(format!(
            "unsupported manifest.rnn_cell '{}' (expected 'LSTM' or 'GRU')",
            manifest.rnn_cell
        )));
    }
    let active_tags = parse_manifest_tags(&manifest.tags)?;
    let mut mapped = 0usize;
    let mut fetch = |name: &str| -> UdpipeResult<Tensor> {
        let t = get_var(name)?;
        mapped += 1;
        Ok(t)
    };

    let mut weights = Udpipe2Weights::new();
    weights.consistent_feats = consistent_feats;

    if manifest.we_dim > 0 {
        weights.word_embeddings = Some(fetch("word_embeddings")?);
    }
    if manifest.cle_dim > 0 {
        weights.char_embeddings = Some(fetch("character_embeddings")?);
        let fwd = load_gru_from_tf(
            &mut fetch,
            "bidirectional_rnn/fw",
            manifest.cle_dim,
            manifest.cle_dim,
        )?;
        let bwd = load_gru_from_tf(
            &mut fetch,
            "bidirectional_rnn/bw",
            manifest.cle_dim,
            manifest.cle_dim,
        )?;
        weights.cle_gru = Some((fwd, bwd));
    }
    let num_variants = mappings.variants.len();
    if num_variants > 1 && manifest.variant_dim > 0 {
        weights.variant_embeddings = Some(fetch("variant_embeddings")?);
    }

    let we = manifest.we_dim;
    let cle = manifest.cle_dim;
    let we_cle_dim = if we > 0 && cle > 0 {
        if 2 * cle == we { we } else { we + 2 * cle }
    } else if we > 0 {
        we
    } else {
        2 * cle
    };
    let var_dim = if num_variants > 1 && manifest.variant_dim > 0 {
        manifest.variant_dim
    } else {
        0
    };
    let input_dim = we_cle_dim + var_dim + mappings.embeddings_size;
    let shared_out_dim = if manifest.rnn_layers > 0 {
        manifest.rnn_cell_dim
    } else {
        input_dim
    };

    weights.shared_rnn = load_rnn_stack_from_tf(
        &mut fetch,
        "word-level-rnn",
        manifest.rnn_layers,
        &manifest.rnn_cell,
        input_dim,
        manifest.rnn_cell_dim,
    )?;
    weights.tagger_rnn = load_rnn_stack_from_tf(
        &mut fetch,
        "word-level-rnn-tag",
        manifest.rnn_layers_tagger,
        &manifest.rnn_cell,
        shared_out_dim,
        manifest.rnn_cell_dim,
    )?;

    let mut dense_counter = 0usize;
    for &tag in &active_tags {
        let mut dense_layers = Vec::with_capacity(manifest.tag_layers);
        for _ in 0..manifest.tag_layers {
            dense_layers.push(load_dense_from_tf(&mut fetch, &mut dense_counter)?);
        }
        let output = load_dense_from_tf(&mut fetch, &mut dense_counter)?;
        weights
            .tag_heads
            .insert(tag, TagHeadWeights::new(dense_layers, output));
    }

    if manifest.parse {
        let (tag_embeddings, parser_in_dim) = if manifest.rnn_layers == 0 {
            let upos = fetch("UPOS_embeddings")?;
            let xpos = fetch("XPOS_embeddings")?;
            let feats = fetch("FEATS_embeddings")?;
            let te = ParserTagEmbeddings::new(upos, xpos, feats)?;
            (Some(te), input_dim + 3 * PARSER_TAG_EMBED_DIM)
        } else {
            (None, shared_out_dim)
        };

        let rnn_layers = load_rnn_stack_from_tf(
            &mut fetch,
            "word-level-rnn-parser",
            manifest.rnn_layers_parser,
            &manifest.rnn_cell,
            parser_in_dim,
            manifest.rnn_cell_dim,
        )?;

        let mut arc_dep_layers = Vec::with_capacity(manifest.parser_layers);
        for _ in 0..manifest.parser_layers {
            arc_dep_layers.push(load_dense_from_tf(&mut fetch, &mut dense_counter)?);
        }
        let mut arc_head_layers = Vec::with_capacity(manifest.parser_layers);
        for _ in 0..manifest.parser_layers {
            arc_head_layers.push(load_dense_from_tf(&mut fetch, &mut dense_counter)?);
        }
        let arc_dep_bias = fetch("head_deps_bias")?;
        let arc_head_bias = fetch("head_roots_bias")?;
        let arc_weight = fetch("head_biaffine")?;
        let arc_biaffine = BiaffineArcWeights::new(arc_dep_bias, arc_head_bias, arc_weight)?;

        let deprel_layers = manifest.parser_layers.max(1);
        let mut deprel_dep_layers = Vec::with_capacity(deprel_layers);
        for _ in 0..deprel_layers {
            deprel_dep_layers.push(load_dense_from_tf(&mut fetch, &mut dense_counter)?);
        }
        let mut deprel_head_layers = Vec::with_capacity(deprel_layers);
        for _ in 0..deprel_layers {
            deprel_head_layers.push(load_dense_from_tf(&mut fetch, &mut dense_counter)?);
        }
        let deprel_dep_bias = fetch("deprel_deps_bias")?;
        let deprel_head_bias = fetch("deprel_roots_bias")?;
        let deprel_weight = fetch("deprel_biaffine")?;
        let num_deprels = mappings
            .factor_vocab(FactorKind::Deprel)
            .map(|v| v.len())
            .ok_or_else(|| {
                UdpipeError::Model("DatasetMappings missing DEPREL vocabulary".to_string())
            })?;
        let deprel_biaffine = BiaffineLabelWeights::new(
            num_deprels,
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

    Ok((weights, mapped))
}

fn load_gru_from_tf<F>(
    fetch: &mut F,
    prefix: &str,
    input_dim: usize,
    hidden_dim: usize,
) -> UdpipeResult<GruWeights>
where
    F: FnMut(&str) -> UdpipeResult<Tensor>,
{
    let gk = fetch(&format!("{prefix}/gru_cell/gates/kernel"))?;
    let gb = fetch(&format!("{prefix}/gru_cell/gates/bias"))?;
    let ck = fetch(&format!("{prefix}/gru_cell/candidate/kernel"))?;
    let cb = fetch(&format!("{prefix}/gru_cell/candidate/bias"))?;
    GruWeights::new(input_dim, hidden_dim, gk, gb, ck, cb)
}

fn load_rnn_stack_from_tf<F>(
    fetch: &mut F,
    scope_prefix: &str,
    count: usize,
    cell: &str,
    first_input_dim: usize,
    hidden_dim: usize,
) -> UdpipeResult<Vec<RnnLayerWeights>>
where
    F: FnMut(&str) -> UdpipeResult<Tensor>,
{
    let mut stack = Vec::with_capacity(count);
    for i in 0..count {
        let in_dim = if i == 0 { first_input_dim } else { hidden_dim };
        let layer = if cell == "LSTM" {
            let fwd_k = fetch(&format!("{scope_prefix}-{i}/fw/lstm_cell/kernel"))?;
            let fwd_b = fetch(&format!("{scope_prefix}-{i}/fw/lstm_cell/bias"))?;
            let bwd_k = fetch(&format!("{scope_prefix}-{i}/bw/lstm_cell/kernel"))?;
            let bwd_b = fetch(&format!("{scope_prefix}-{i}/bw/lstm_cell/bias"))?;
            let fwd = LstmWeights::with_default_forget_bias(in_dim, hidden_dim, fwd_k, fwd_b)?;
            let bwd = LstmWeights::with_default_forget_bias(in_dim, hidden_dim, bwd_k, bwd_b)?;
            RnnLayerWeights::lstm(fwd, bwd)?
        } else {
            let fwd =
                load_gru_from_tf(fetch, &format!("{scope_prefix}-{i}/fw"), in_dim, hidden_dim)?;
            let bwd =
                load_gru_from_tf(fetch, &format!("{scope_prefix}-{i}/bw"), in_dim, hidden_dim)?;
            RnnLayerWeights::gru(fwd, bwd)?
        };
        stack.push(layer);
    }
    Ok(stack)
}

fn load_dense_from_tf<F>(fetch: &mut F, dense_counter: &mut usize) -> UdpipeResult<DenseWeights>
where
    F: FnMut(&str) -> UdpipeResult<Tensor>,
{
    let scope = dense_scope(*dense_counter);
    *dense_counter += 1;
    let kernel = fetch(&format!("{scope}/kernel"))?;
    let bias = fetch(&format!("{scope}/bias"))?;
    DenseWeights::new(kernel, bias)
}

fn finalize_converted_bundle(
    manifest: Udpipe2Manifest,
    mappings: DatasetMappings,
    weights: Udpipe2Weights,
    tokenizer_bytes: Option<Vec<u8>>,
    mapped_tensor_count: usize,
    skipped_checkpoint_var_count: usize,
    limits: &ConvertLimits,
) -> UdpipeResult<(Udpipe2Bundle, ConvertReport)> {
    let has_consistent_feats = weights.consistent_feats.is_some();
    let has_embedded_tokenizer = tokenizer_bytes.is_some();

    if let Some(tok) = &tokenizer_bytes {
        let _ =
            TokenizerModel::from_bytes_with_limits(tok, limits.binary_limits, limits.lzma_limits)?;
    }

    let bundle = Udpipe2Bundle::new(manifest, mappings, weights, tokenizer_bytes)?;
    let _ = bundle.to_network()?;
    let bytes = bundle.to_bytes()?;

    let model_limits = ModelLimits::new()
        .with_bundle(limits.bundle_limits)
        .with_binary(limits.binary_limits)
        .with_lzma(limits.lzma_limits);
    let _ = Udpipe2Bundle::from_bytes_with_limits(&bytes, limits.bundle_limits)?;
    let _ = Model::from_bytes_with_limits(&bytes, model_limits)?;

    let bundle_checksum = fnv1a_64(&bytes[BUNDLE_HEADER_BYTES..]);
    let report = ConvertReport {
        bundle_bytes_len: bytes.len(),
        bundle_checksum,
        mapped_tensor_count,
        skipped_checkpoint_var_count,
        has_consistent_feats,
        has_embedded_tokenizer,
    };
    Ok((bundle, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    use udpipe_resf_core::generate_lemma_rule;
    use udpipe_resf_infra::json::to_json_string;

    use crate::udpipe_pack::{TokenizerPackInput, pack_tokenizer_udpipe_bytes};

    use super::deflate::{crc32_ieee, decompress_gzip, encode_gzip_stored, inflate_raw};
    use super::tf_checkpoint::{crc32c, decompress_snappy, mask_crc32c};

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    // --- Test builders for protocol 3/4 pickle, .npy, ZIP, Snappy, LevelDB SSTable, protobuf ---

    fn push_p3_str(out: &mut Vec<u8>, s: &str) {
        out.push(0x58); // BINUNICODE
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn push_p3_int(out: &mut Vec<u8>, v: usize) {
        if v < 256 {
            out.push(0x4B); // BININT1
            out.push(v as u8);
        } else if v < 65536 {
            out.push(0x4D); // BININT2
            out.extend_from_slice(&(v as u16).to_le_bytes());
        } else {
            out.push(0x4A); // BININT
            out.extend_from_slice(&(v as i32).to_le_bytes());
        }
    }

    fn push_p3_bool(out: &mut Vec<u8>, b: bool) {
        out.push(if b { 0x88 } else { 0x89 });
    }

    fn encode_mappings_pickle_v3(mappings: &DatasetMappings) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0x80, 3]); // PROTO 3
        out.push(0x63); // GLOBAL udpipe2_dataset UDPipe2Dataset
        out.extend_from_slice(b"udpipe2_dataset\nUDPipe2Dataset\n");
        out.extend_from_slice(&[0x29, 0x81]); // EMPTY_TUPLE, NEWOBJ
        out.extend_from_slice(&[0x7D, 0x28]); // EMPTY_DICT, MARK

        push_p3_str(&mut out, "_lr_allow_copy");
        push_p3_bool(&mut out, mappings.allow_copy_lemma_rule);

        push_p3_str(&mut out, "_embeddings_size");
        push_p3_int(&mut out, mappings.embeddings_size);

        push_p3_str(&mut out, "_variant_map");
        out.extend_from_slice(&[0x7D, 0x28]);
        for (i, v) in mappings.variants.tokens().iter().enumerate() {
            push_p3_str(&mut out, v);
            push_p3_int(&mut out, i);
        }
        out.push(0x75); // SETITEMS

        push_p3_str(&mut out, "_factors");
        out.extend_from_slice(&[0x5D, 0x28]); // EMPTY_LIST, MARK
        for (f_idx, kind) in FactorKind::ALL.iter().enumerate() {
            let fm = mappings.factor(*kind).unwrap();
            if f_idx == 0 {
                // Exact Python protocol 3 nested-class pattern: getattr(UDPipe2Dataset, "_Factor")
                out.push(0x63);
                out.extend_from_slice(b"builtins\ngetattr\n");
                out.push(0x63);
                out.extend_from_slice(b"udpipe2_dataset\nUDPipe2Dataset\n");
                push_p3_str(&mut out, "_Factor");
                out.push(0x86); // TUPLE2
                out.push(0x52); // REDUCE
                out.extend_from_slice(&[0x71, 42]); // BINPUT 42
            } else {
                out.extend_from_slice(&[0x68, 42]); // BINGET 42
            }
            out.extend_from_slice(&[0x29, 0x81]); // EMPTY_TUPLE, NEWOBJ
            out.extend_from_slice(&[0x7D, 0x28]); // EMPTY_DICT, MARK

            push_p3_str(&mut out, "with_root");
            push_p3_bool(&mut out, fm.with_root);
            push_p3_str(&mut out, "characters");
            push_p3_bool(&mut out, fm.characters);

            push_p3_str(&mut out, "words");
            out.extend_from_slice(&[0x5D, 0x28]);
            for w in fm.vocab.tokens() {
                push_p3_str(&mut out, w);
            }
            out.push(0x65); // APPENDS

            if fm.characters {
                push_p3_str(&mut out, "alphabet");
                out.extend_from_slice(&[0x5D, 0x28]);
                for ch in mappings.char_vocab.tokens() {
                    push_p3_str(&mut out, ch);
                }
                out.push(0x65); // APPENDS
            }

            out.extend_from_slice(&[0x75, 0x62]); // SETITEMS, BUILD
        }
        out.push(0x65); // APPENDS (_factors)
        out.extend_from_slice(&[0x75, 0x62, 0x2E]); // SETITEMS, BUILD, STOP
        out
    }

    fn encode_npy_bytes(descr: &str, shape: &[usize], raw_data: &[u8]) -> Vec<u8> {
        let shape_str = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        };
        let mut dict =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY");
        out.extend_from_slice(&[1, 0]);
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend_from_slice(raw_data);
        out
    }

    fn encode_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let byte = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    }

    fn encode_proto_varint(out: &mut Vec<u8>, field: u64, val: u64) {
        encode_varint(out, field << 3);
        encode_varint(out, val);
    }

    fn encode_proto_bytes(out: &mut Vec<u8>, field: u64, data: &[u8]) {
        encode_varint(out, (field << 3) | 2);
        encode_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    fn encode_proto_fixed32(out: &mut Vec<u8>, field: u64, val: u32) {
        encode_varint(out, (field << 3) | 5);
        out.extend_from_slice(&val.to_le_bytes());
    }

    fn encode_bundle_header(num_shards: u32) -> Vec<u8> {
        let mut out = Vec::new();
        encode_proto_varint(&mut out, 1, u64::from(num_shards));
        encode_proto_varint(&mut out, 2, 0); // LITTLE
        out
    }

    fn encode_shape_proto(shape: &[usize]) -> Vec<u8> {
        let mut out = Vec::new();
        for &d in shape {
            let mut dim = Vec::new();
            encode_proto_varint(&mut dim, 1, d as u64);
            encode_proto_bytes(&mut out, 2, &dim);
        }
        out
    }

    fn encode_slice_proto(extents: &[(usize, Option<usize>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(start, len) in extents {
            let mut ext = Vec::new();
            encode_proto_varint(&mut ext, 1, start as u64);
            if let Some(l) = len {
                encode_proto_varint(&mut ext, 2, l as u64);
            }
            encode_proto_bytes(&mut out, 1, &ext);
        }
        out
    }

    fn encode_bundle_entry(
        dtype: u64,
        shape: &[usize],
        shard_id: u64,
        offset: u64,
        size: u64,
        entry_crc: u32,
        slices: &[Vec<(usize, Option<usize>)>],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        encode_proto_varint(&mut out, 1, dtype);
        let sp = encode_shape_proto(shape);
        encode_proto_bytes(&mut out, 2, &sp);
        if shard_id > 0 {
            encode_proto_varint(&mut out, 3, shard_id);
        }
        if offset > 0 {
            encode_proto_varint(&mut out, 4, offset);
        }
        if size > 0 {
            encode_proto_varint(&mut out, 5, size);
        }
        if entry_crc != 0 {
            encode_proto_fixed32(&mut out, 6, entry_crc);
        }
        for sl in slices {
            let sl_bytes = encode_slice_proto(sl);
            encode_proto_bytes(&mut out, 7, &sl_bytes);
        }
        out
    }

    /// Minimal Snappy literal+copy encoder for unit tests (compresses repeated bytes with copy tags).
    fn encode_snappy_test(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        encode_varint(&mut out, data.len() as u64);
        let mut i = 0usize;
        while i < data.len() {
            // Check if the previous byte repeats >= 4 times for RLE copy coverage.
            if i > 0 && data[i] == data[i - 1] {
                let mut run = 0usize;
                while i + run < data.len() && data[i + run] == data[i - 1] && run < 64 {
                    run += 1;
                }
                if run >= 4 {
                    // Tag 2 (2-byte offset = 1)
                    out.push((((run - 1) as u8) << 2) | 0x02);
                    out.extend_from_slice(&1u16.to_le_bytes());
                    i += run;
                    continue;
                }
            }
            // Emit literal chunk up to 60 bytes
            let chunk_end = (i + 60).min(data.len());
            let lit_len = chunk_end - i;
            out.push(((lit_len - 1) as u8) << 2);
            out.extend_from_slice(&data[i..chunk_end]);
            i = chunk_end;
        }
        out
    }

    fn build_sstable_block(entries: &[(Vec<u8>, Vec<u8>)]) -> Vec<u8> {
        let mut block = Vec::new();
        let mut prev_key: Vec<u8> = Vec::new();
        let mut restarts = Vec::new();
        for (idx, (k, v)) in entries.iter().enumerate() {
            let shared = if idx % 4 == 0 {
                restarts.push(block.len() as u32);
                0
            } else {
                prev_key
                    .iter()
                    .zip(k.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            };
            encode_varint(&mut block, shared as u64);
            encode_varint(&mut block, (k.len() - shared) as u64);
            encode_varint(&mut block, v.len() as u64);
            block.extend_from_slice(&k[shared..]);
            block.extend_from_slice(v);
            prev_key = k.clone();
        }
        if restarts.is_empty() {
            restarts.push(0);
        }
        for r in &restarts {
            block.extend_from_slice(&r.to_le_bytes());
        }
        block.extend_from_slice(&(restarts.len() as u32).to_le_bytes());
        block
    }

    fn write_sstable_block_with_trailer(
        table: &mut Vec<u8>,
        raw_block: &[u8],
        use_snappy: bool,
    ) -> (u64, u64) {
        let offset = table.len() as u64;
        let (payload, comp_type) = if use_snappy {
            (encode_snappy_test(raw_block), 0x01u8)
        } else {
            (raw_block.to_vec(), 0x00u8)
        };
        let size = payload.len() as u64;
        table.extend_from_slice(&payload);
        table.push(comp_type);
        let crc = mask_crc32c(crc32c(&table[offset as usize..]));
        table.extend_from_slice(&crc.to_le_bytes());
        (offset, size)
    }

    fn build_sstable_index(entries: &BTreeMap<String, Vec<u8>>, split_blocks: bool) -> Vec<u8> {
        let sorted: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .map(|(k, v)| (k.as_bytes().to_vec(), v.clone()))
            .collect();

        let mut table = Vec::new();
        let mut index_entries: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();

        let chunks: Vec<&[(Vec<u8>, Vec<u8>)]> = if split_blocks && sorted.len() >= 2 {
            let mid = sorted.len() / 2;
            vec![&sorted[..mid], &sorted[mid..]]
        } else {
            vec![&sorted[..]]
        };

        for (b_idx, chunk) in chunks.iter().enumerate() {
            let raw = build_sstable_block(chunk);
            // Alternate uncompressed (block 0) and Snappy (block 1) when split.
            let (off, sz) = write_sstable_block_with_trailer(&mut table, &raw, b_idx % 2 == 1);
            let mut handle = Vec::new();
            encode_varint(&mut handle, off);
            encode_varint(&mut handle, sz);
            let sep_key = chunk.last().map(|(k, _)| k.clone()).unwrap_or_default();
            index_entries.push((sep_key, handle));
        }

        let meta_raw = build_sstable_block(&[]);
        let (meta_off, meta_sz) = write_sstable_block_with_trailer(&mut table, &meta_raw, false);

        let idx_raw = build_sstable_block(&index_entries);
        let (idx_off, idx_sz) = write_sstable_block_with_trailer(&mut table, &idx_raw, false);

        let mut footer = Vec::with_capacity(48);
        encode_varint(&mut footer, meta_off);
        encode_varint(&mut footer, meta_sz);
        encode_varint(&mut footer, idx_off);
        encode_varint(&mut footer, idx_sz);
        footer.resize(40, 0);
        footer.extend_from_slice(&0xdb47_7524_8b80_fb57u64.to_le_bytes());
        table.extend_from_slice(&footer);
        table
    }

    fn sample_mappings(variants: &[&str], emb_size: usize) -> DatasetMappings {
        let mut m = DatasetMappings::new(true);
        m.embeddings_size = emb_size;
        for v in variants {
            m.variants.get_or_insert(v);
        }
        for c in ["a", "b", "c", "č"] {
            m.char_vocab.get_or_insert(c);
        }
        for w in ["ab", "bc"] {
            m.factors
                .get_mut(&FactorKind::Forms)
                .unwrap()
                .vocab
                .get_or_insert(w);
        }
        for t in ["NOUN", "VERB"] {
            m.factors
                .get_mut(&FactorKind::Upos)
                .unwrap()
                .vocab
                .get_or_insert(t);
        }
        for t in ["NN", "VB"] {
            m.factors
                .get_mut(&FactorKind::Xpos)
                .unwrap()
                .vocab
                .get_or_insert(t);
        }
        for f in ["_", "Number=Sing"] {
            m.factors
                .get_mut(&FactorKind::Feats)
                .unwrap()
                .vocab
                .get_or_insert(f);
        }
        let rule = generate_lemma_rule("ab", "ab", true);
        m.factors
            .get_mut(&FactorKind::Lemmas)
            .unwrap()
            .vocab
            .get_or_insert(&rule);
        for d in ["root", "nsubj"] {
            m.factors
                .get_mut(&FactorKind::Deprel)
                .unwrap()
                .vocab
                .get_or_insert(d);
        }
        m
    }

    fn populate_synthetic_tf_vars(
        manifest: &Udpipe2Manifest,
        mappings: &DatasetMappings,
    ) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
        let mut vars = BTreeMap::new();
        let mut fill = |name: &str, shape: Vec<usize>, val: f32| {
            let n: usize = shape.iter().product();
            vars.insert(name.to_string(), (shape, vec![val; n]));
        };

        let num_words = mappings.factor_vocab(FactorKind::Forms).unwrap().len();
        let num_chars = mappings.char_vocab.len();
        let num_variants = mappings.variants.len();
        let num_deprels = mappings.factor_vocab(FactorKind::Deprel).unwrap().len();

        if manifest.we_dim > 0 {
            fill("word_embeddings", vec![num_words, manifest.we_dim], 0.05);
        }
        if manifest.cle_dim > 0 {
            let c = manifest.cle_dim;
            fill("character_embeddings", vec![num_chars, c], 0.04);
            for dir in ["fw", "bw"] {
                fill(
                    &format!("bidirectional_rnn/{dir}/gru_cell/gates/kernel"),
                    vec![2 * c, 2 * c],
                    0.02,
                );
                fill(
                    &format!("bidirectional_rnn/{dir}/gru_cell/gates/bias"),
                    vec![2 * c],
                    1.0,
                );
                fill(
                    &format!("bidirectional_rnn/{dir}/gru_cell/candidate/kernel"),
                    vec![2 * c, c],
                    0.02,
                );
                fill(
                    &format!("bidirectional_rnn/{dir}/gru_cell/candidate/bias"),
                    vec![c],
                    0.0,
                );
            }
        }
        if num_variants > 1 && manifest.variant_dim > 0 {
            fill(
                "variant_embeddings",
                vec![num_variants, manifest.variant_dim],
                0.03,
            );
        }

        let we = manifest.we_dim;
        let cle = manifest.cle_dim;
        let we_cle = if we > 0 && cle > 0 {
            if 2 * cle == we { we } else { we + 2 * cle }
        } else if we > 0 {
            we
        } else {
            2 * cle
        };
        let var_dim = if num_variants > 1 && manifest.variant_dim > 0 {
            manifest.variant_dim
        } else {
            0
        };
        let input_dim = we_cle + var_dim + mappings.embeddings_size;
        let h = manifest.rnn_cell_dim;
        let shared_out = if manifest.rnn_layers > 0 {
            h
        } else {
            input_dim
        };

        let fill_rnn = |vars: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
                        scope_prefix: &str,
                        count: usize,
                        first_in: usize| {
            for i in 0..count {
                let in_d = if i == 0 { first_in } else { h };
                for dir in ["fw", "bw"] {
                    if manifest.rnn_cell == "LSTM" {
                        let k_shape = vec![in_d + h, 4 * h];
                        let k_n: usize = k_shape.iter().product();
                        vars.insert(
                            format!("{scope_prefix}-{i}/{dir}/lstm_cell/kernel"),
                            (k_shape, vec![0.01; k_n]),
                        );
                        vars.insert(
                            format!("{scope_prefix}-{i}/{dir}/lstm_cell/bias"),
                            (vec![4 * h], vec![0.0; 4 * h]),
                        );
                    } else {
                        let gk_shape = vec![in_d + h, 2 * h];
                        let gk_n: usize = gk_shape.iter().product();
                        vars.insert(
                            format!("{scope_prefix}-{i}/{dir}/gru_cell/gates/kernel"),
                            (gk_shape, vec![0.01; gk_n]),
                        );
                        vars.insert(
                            format!("{scope_prefix}-{i}/{dir}/gru_cell/gates/bias"),
                            (vec![2 * h], vec![1.0; 2 * h]),
                        );
                        let ck_shape = vec![in_d + h, h];
                        let ck_n: usize = ck_shape.iter().product();
                        vars.insert(
                            format!("{scope_prefix}-{i}/{dir}/gru_cell/candidate/kernel"),
                            (ck_shape, vec![0.01; ck_n]),
                        );
                        vars.insert(
                            format!("{scope_prefix}-{i}/{dir}/gru_cell/candidate/bias"),
                            (vec![h], vec![0.0; h]),
                        );
                    }
                }
            }
        };

        fill_rnn(&mut vars, "word-level-rnn", manifest.rnn_layers, input_dim);
        fill_rnn(
            &mut vars,
            "word-level-rnn-tag",
            manifest.rnn_layers_tagger,
            shared_out,
        );

        let tag_in = if manifest.rnn_layers_tagger > 0 {
            h
        } else {
            shared_out
        };
        let mut dc = 0usize;
        for tag in parse_manifest_tags(&manifest.tags).unwrap() {
            let mut cur_in = tag_in;
            for _ in 0..manifest.tag_layers {
                let sc = dense_scope(dc);
                dc += 1;
                vars.insert(
                    format!("{sc}/kernel"),
                    (vec![cur_in, h], vec![0.01; cur_in * h]),
                );
                vars.insert(format!("{sc}/bias"), (vec![h], vec![0.0; h]));
                cur_in = h;
            }
            let sc = dense_scope(dc);
            dc += 1;
            let out_in = if tag == FactorKind::Lemmas {
                cur_in + 2 * cle
            } else {
                cur_in
            };
            let vocab_len = mappings.factor_vocab(tag).unwrap().len();
            vars.insert(
                format!("{sc}/kernel"),
                (vec![out_in, vocab_len], vec![0.01; out_in * vocab_len]),
            );
            vars.insert(
                format!("{sc}/bias"),
                (vec![vocab_len], vec![0.0; vocab_len]),
            );
        }

        if manifest.parse {
            let parser_in = if manifest.rnn_layers == 0 {
                let u_n = mappings.factor_vocab(FactorKind::Upos).unwrap().len();
                let x_n = mappings.factor_vocab(FactorKind::Xpos).unwrap().len();
                let f_n = mappings.factor_vocab(FactorKind::Feats).unwrap().len();
                vars.insert(
                    "UPOS_embeddings".to_string(),
                    (vec![u_n, 128], vec![0.01; u_n * 128]),
                );
                vars.insert(
                    "XPOS_embeddings".to_string(),
                    (vec![x_n, 128], vec![0.01; x_n * 128]),
                );
                vars.insert(
                    "FEATS_embeddings".to_string(),
                    (vec![f_n, 128], vec![0.01; f_n * 128]),
                );
                input_dim + 3 * 128
            } else {
                shared_out
            };
            fill_rnn(
                &mut vars,
                "word-level-rnn-parser",
                manifest.rnn_layers_parser,
                parser_in,
            );
            let p_hidden = if manifest.rnn_layers_parser > 0 {
                h
            } else {
                parser_in
            };
            for _ in 0..manifest.parser_layers {
                let sc = dense_scope(dc);
                dc += 1;
                vars.insert(
                    format!("{sc}/kernel"),
                    (vec![p_hidden, h], vec![0.01; p_hidden * h]),
                );
                vars.insert(format!("{sc}/bias"), (vec![h], vec![0.0; h]));
            }
            for _ in 0..manifest.parser_layers {
                let sc = dense_scope(dc);
                dc += 1;
                vars.insert(
                    format!("{sc}/kernel"),
                    (vec![p_hidden, h], vec![0.01; p_hidden * h]),
                );
                vars.insert(format!("{sc}/bias"), (vec![h], vec![0.0; h]));
            }
            let arc_dim = if manifest.parser_layers > 0 {
                h
            } else {
                p_hidden
            };
            vars.insert(
                "head_deps_bias".to_string(),
                (vec![arc_dim], vec![0.0; arc_dim]),
            );
            vars.insert(
                "head_roots_bias".to_string(),
                (vec![arc_dim], vec![0.0; arc_dim]),
            );
            vars.insert(
                "head_biaffine".to_string(),
                (vec![arc_dim, arc_dim], vec![0.0; arc_dim * arc_dim]),
            );

            let p = manifest.parser_deprel_dim;
            let deprel_layers = manifest.parser_layers.max(1);
            for l in 0..deprel_layers {
                let sc = dense_scope(dc);
                dc += 1;
                let in_d = if l == 0 { p_hidden } else { p };
                vars.insert(
                    format!("{sc}/kernel"),
                    (vec![in_d, p], vec![0.01; in_d * p]),
                );
                vars.insert(format!("{sc}/bias"), (vec![p], vec![0.0; p]));
            }
            for l in 0..deprel_layers {
                let sc = dense_scope(dc);
                dc += 1;
                let in_d = if l == 0 { p_hidden } else { p };
                vars.insert(
                    format!("{sc}/kernel"),
                    (vec![in_d, p], vec![0.01; in_d * p]),
                );
                vars.insert(format!("{sc}/bias"), (vec![p], vec![0.0; p]));
            }
            vars.insert("deprel_deps_bias".to_string(), (vec![p], vec![0.0; p]));
            vars.insert("deprel_roots_bias".to_string(), (vec![p], vec![0.0; p]));
            vars.insert(
                "deprel_biaffine".to_string(),
                (vec![p, num_deprels * p], vec![0.0; p * num_deprels * p]),
            );
        }

        vars
    }

    #[test]
    fn static_pickle_parser_round_trips_proto3_and_proto4_and_rejects_adversarial_opcodes() {
        let mappings = sample_mappings(&["v0", "v1"], 16);
        let p3 = encode_mappings_pickle_v3(&mappings);
        let parsed = parse_mappings_pickle_bytes(&p3, &ConvertLimits::default()).unwrap();
        assert_eq!(parsed, mappings);

        // Protocol 4 test with FRAME + SHORT_BINUNICODE + MEMOIZE + STACK_GLOBAL
        let mut p4_body = Vec::new();
        // STACK_GLOBAL ("udpipe2_dataset", "UDPipe2Dataset")
        p4_body.push(0x8C);
        p4_body.push(15);
        p4_body.extend_from_slice(b"udpipe2_dataset");
        p4_body.push(0x94); // MEMOIZE 0
        p4_body.push(0x8C);
        p4_body.push(14);
        p4_body.extend_from_slice(b"UDPipe2Dataset");
        p4_body.push(0x93); // STACK_GLOBAL
        p4_body.extend_from_slice(&[0x29, 0x81, 0x7D, 0x28]); // EMPTY_TUPLE, NEWOBJ, EMPTY_DICT, MARK
        push_p3_str(&mut p4_body, "_lr_allow_copy");
        push_p3_bool(&mut p4_body, true);
        push_p3_str(&mut p4_body, "_embeddings_size");
        push_p3_int(&mut p4_body, 16);
        push_p3_str(&mut p4_body, "_variant_map");
        p4_body.extend_from_slice(&[0x7D, 0x28]);
        for (i, v) in mappings.variants.tokens().iter().enumerate() {
            push_p3_str(&mut p4_body, v);
            push_p3_int(&mut p4_body, i);
        }
        p4_body.push(0x75);
        push_p3_str(&mut p4_body, "_factors");
        p4_body.extend_from_slice(&[0x5D, 0x28]);
        for kind in FactorKind::ALL {
            let fm = mappings.factor(kind).unwrap();
            p4_body.extend_from_slice(&[0x68, 0]); // BINGET 0 ("udpipe2_dataset")
            p4_body.push(0x8C);
            p4_body.push(22);
            p4_body.extend_from_slice(b"UDPipe2Dataset._Factor");
            p4_body.push(0x93); // STACK_GLOBAL
            p4_body.extend_from_slice(&[0x29, 0x81, 0x7D, 0x28]);
            push_p3_str(&mut p4_body, "with_root");
            push_p3_bool(&mut p4_body, fm.with_root);
            push_p3_str(&mut p4_body, "characters");
            push_p3_bool(&mut p4_body, fm.characters);
            push_p3_str(&mut p4_body, "words");
            p4_body.extend_from_slice(&[0x5D, 0x28]);
            for w in fm.vocab.tokens() {
                push_p3_str(&mut p4_body, w);
            }
            p4_body.push(0x65);
            if fm.characters {
                push_p3_str(&mut p4_body, "alphabet");
                p4_body.extend_from_slice(&[0x5D, 0x28]);
                for ch in mappings.char_vocab.tokens() {
                    push_p3_str(&mut p4_body, ch);
                }
                p4_body.push(0x65);
            }
            p4_body.extend_from_slice(&[0x75, 0x62]);
        }
        p4_body.extend_from_slice(&[0x65, 0x75, 0x62, 0x2E]);
        let mut p4 = vec![0x80, 4, 0x95];
        p4.extend_from_slice(&(p4_body.len() as u64).to_le_bytes());
        p4.extend_from_slice(&p4_body);
        let parsed4 = parse_mappings_pickle_bytes(&p4, &ConvertLimits::default()).unwrap();
        assert_eq!(parsed4, mappings);

        // Adversarial 1: GLOBAL os.system + REDUCE
        let os_sys = b"\x80\x03cos\nsystem\nX\x02\x00\x00\x00id\x85R.";
        assert!(matches!(
            parse_mappings_pickle_bytes(os_sys, &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Adversarial 2: builtins.getattr with disallowed attribute ("__subclasses__")
        let bad_getattr = b"\x80\x03cbuiltins\ngetattr\ncudpipe2_dataset\nUDPipe2Dataset\nX\x0e\x00\x00\x00__subclasses__\x86R.";
        assert!(matches!(
            parse_mappings_pickle_bytes(bad_getattr, &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Adversarial 3: STACK_GLOBAL in protocol 3 (disallowed)
        let bad_stack_global = b"\x80\x03X\x02\x00\x00\x00osX\x06\x00\x00\x00system\x93.";
        assert!(matches!(
            parse_mappings_pickle_bytes(bad_stack_global, &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Adversarial 4: INST (0x69) and EXT1 (0x82)
        assert!(matches!(
            parse_mappings_pickle_bytes(b"\x80\x03(ios\nsystem\n.", &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            parse_mappings_pickle_bytes(b"\x80\x03\x82\x01.", &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Adversarial 5: trailing bytes and stack/op limits
        let mut trailing = p3.clone();
        trailing.push(0x00);
        assert!(matches!(
            parse_mappings_pickle_bytes(&trailing, &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));
        let tiny_ops = ConvertLimits::default().with_max_pickle_ops(10);
        assert!(matches!(
            parse_mappings_pickle_bytes(&p3, &tiny_ops),
            Err(UdpipeError::BinaryCodec(_))
        ));
        let tiny_stack = ConvertLimits::default().with_max_pickle_stack(2);
        assert!(matches!(
            parse_mappings_pickle_bytes(&p3, &tiny_stack),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }

    #[test]
    fn gzip_deflate_three_block_types_and_consistent_feats_npy_work_and_reject_corrupt() {
        // 1. Stored block (type 0) via gzip
        let raw_bools = vec![1u8, 0, 1, 1, 0, 1];
        let npy_bytes = encode_npy_bytes("|b1", &[2, 3], &raw_bools);
        let gz_stored = encode_gzip_stored(&npy_bytes);
        let (rows, cols, parsed) =
            load_consistent_feats_gzip_npy(&gz_stored, &ConvertLimits::default()).unwrap();
        assert_eq!((rows, cols), (2, 3));
        assert_eq!(parsed, vec![true, false, true, true, false, true]);

        // Raw uncompressed .npy MUST be rejected by load_consistent_feats_gzip_npy
        assert!(matches!(
            load_consistent_feats_gzip_npy(&npy_bytes, &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 2. Fixed Huffman (btype=1) gzip frame generated by Python gzip.compress(b"ABABABABABAB", 1, mtime=0)
        let fixed_gz: &[u8] = &[
            31, 139, 8, 0, 0, 0, 0, 0, 4, 255, 115, 116, 114, 132, 67, 0, 12, 150, 185, 46, 12, 0,
            0, 0,
        ];
        assert_eq!((fixed_gz[10] >> 1) & 3, 1);
        assert_eq!(decompress_gzip(fixed_gz, 1024).unwrap(), b"ABABABABABAB");

        // 3. Dynamic Huffman (btype=2) gzip frame generated by Python gzip.compress(..., 9, mtime=0)
        let dynamic_gz: &[u8] = &[
            31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 205, 201, 37, 83, 3, 0, 0, 128, 209, 97, 1, 191,
            195, 3, 26, 134, 5, 24, 131, 128, 6, 96, 16, 134, 237, 14, 6, 35, 96, 187, 219, 96, 16,
            24, 22, 208, 128, 223, 225, 119, 120, 64, 3, 30, 208, 128, 6, 252, 14, 15, 104, 64, 3,
            30, 208, 202, 247, 51, 72, 47, 60, 129, 80, 154, 219, 190, 120, 109, 232, 21, 95, 220,
            183, 254, 104, 225, 159, 82, 57, 178, 247, 97, 31, 170, 110, 152, 62, 21, 8, 165, 218,
            14, 202, 59, 129, 122, 178, 164, 70, 247, 169, 204, 70, 202, 53, 138, 186, 49, 162,
            250, 55, 168, 212, 42, 202, 33, 140, 58, 211, 161, 58, 151, 40, 121, 9, 101, 21, 64,
            29, 124, 82, 77, 51, 84, 116, 30, 101, 44, 162, 54, 159, 169, 234, 49, 42, 60, 139,
            210, 117, 163, 150, 111, 169, 210, 1, 42, 48, 141, 250, 114, 164, 102, 207, 169, 252,
            46, 202, 39, 145, 122, 177, 166, 198, 15, 41, 77, 51, 229, 30, 67, 221, 153, 80, 131,
            91, 84, 122, 13, 229, 36, 161, 46, 244, 168, 238, 21, 42, 169, 140, 178, 9, 162, 142,
            190, 169, 150, 57, 42, 182, 128, 50, 21, 83, 219, 175, 84, 237, 4, 21, 145, 77, 233,
            123, 80, 171, 247, 84, 249, 16, 21, 156, 65, 253, 56, 83, 243, 151, 84, 97, 15, 229,
            171, 160, 222, 108, 169, 201, 99, 42, 167, 149, 242, 140, 163, 30, 204, 168, 225, 29,
            74, 89, 71, 185, 68, 82, 87, 6, 84, 239, 26, 149, 92, 65, 217, 133, 80, 39, 191, 84,
            219, 2, 37, 43, 162, 204, 253, 168, 221, 119, 170, 126, 138, 146, 75, 100, 26, 173, 74,
            252, 47, 248, 3, 161, 94, 167, 4, 28, 2, 0, 0,
        ];
        assert_eq!((dynamic_gz[10] >> 1) & 3, 2);
        let mut expected_dynamic: Vec<u8> = (0..400usize)
            .map(|i| ((i * 37 + (i / 5)) % 251) as u8)
            .collect();
        for _ in 0..20 {
            expected_dynamic.extend_from_slice(b"UDPipe2");
        }
        assert_eq!(decompress_gzip(dynamic_gz, 4096).unwrap(), expected_dynamic);

        // Corrupt CRC32 gzip rejection
        let mut bad_crc = gz_stored.clone();
        let len = bad_crc.len();
        bad_crc[len - 8] ^= 0xFF;
        assert!(matches!(
            load_consistent_feats_gzip_npy(&bad_crc, &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Invalid boolean value 2 inside .npy
        let bad_bool_npy = encode_npy_bytes("|b1", &[1, 2], &[0u8, 2u8]);
        let bad_bool_gz = encode_gzip_stored(&bad_bool_npy);
        assert!(matches!(
            load_consistent_feats_gzip_npy(&bad_bool_gz, &ConvertLimits::default()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Stored raw DEFLATE sanity
        let stored_deflate = [0x01u8, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c'];
        let (out, consumed) = inflate_raw(&stored_deflate, 16).unwrap();
        assert_eq!(out, b"abc");
        assert_eq!(consumed, stored_deflate.len());
    }

    #[test]
    fn snappy_sstable_multishard_sliced_checkpoint_and_three_architectures_convert_cleanly() {
        // 1. Snappy round-trip with overlapping RLE copy
        let sample = b"ABCDZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZEFGH";
        let snappy = encode_snappy_test(sample);
        assert_eq!(decompress_snappy(&snappy, 1024).unwrap(), sample);

        // 2. Test 3 architectures through full directory conversion:
        //    (a) LSTM + WE/CLE sum + variants + consistent_feats + embedded tokenizer + extra Adam var + 2 shards + sliced var
        //    (b) GRU + WE/CLE concat + rnn_layers_tagger=1 + tag_layers=2 + parser_layers=2
        //    (c) rnn_layers=0 + parser_layers=0 + cle_dim=0 + parse=true (UPOS/XPOS/FEATS 128-d tag embeddings)
        let mut m1 = Udpipe2Manifest::new("cfg1-lstm");
        m1.we_dim = 8;
        m1.cle_dim = 4;
        m1.variant_dim = 4;
        m1.rnn_cell = "LSTM".to_string();
        m1.rnn_cell_dim = 6;
        m1.rnn_layers = 1;
        m1.rnn_layers_tagger = 0;
        m1.rnn_layers_parser = 1;
        m1.tag_layers = 1;
        m1.parser_layers = 1;
        m1.parser_deprel_dim = 4;
        m1.parse = true;

        let mut m2 = Udpipe2Manifest::new("cfg2-gru");
        m2.we_dim = 6;
        m2.cle_dim = 4;
        m2.rnn_cell = "GRU".to_string();
        m2.rnn_cell_dim = 6;
        m2.rnn_layers = 1;
        m2.rnn_layers_tagger = 1;
        m2.rnn_layers_parser = 0;
        m2.tag_layers = 2;
        m2.parser_layers = 2;
        m2.parser_deprel_dim = 4;
        m2.parse = true;

        let mut m3 = Udpipe2Manifest::new("cfg3-rnn0");
        m3.we_dim = 6;
        m3.cle_dim = 0;
        m3.rnn_cell = "LSTM".to_string();
        m3.rnn_cell_dim = 6;
        m3.rnn_layers = 0;
        m3.rnn_layers_tagger = 0;
        m3.rnn_layers_parser = 1;
        m3.tag_layers = 0;
        m3.parser_layers = 0;
        m3.parser_deprel_dim = 4;
        m3.parse = true;

        for (idx, (manifest, variants, emb_size, use_sliced_two_shards)) in [
            (m1, vec!["v0", "v1"], 4usize, true),
            (m2, vec![""], 0usize, false),
            (m3, vec![""], 0usize, false),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = unique_temp_dir(&format!("udpipe_conv_arch{idx}"));
            let mappings = sample_mappings(&variants, emb_size);
            fs::write(dir.join("options.json"), to_json_string(&manifest).unwrap()).unwrap();
            fs::write(
                dir.join("mappings.pickle"),
                encode_mappings_pickle_v3(&mappings),
            )
            .unwrap();

            let vars = populate_synthetic_tf_vars(&manifest, &mappings);
            let expected_count = vars.len();

            let num_shards = if use_sliced_two_shards {
                2usize
            } else {
                1usize
            };
            let mut shards = vec![Vec::<u8>::new(); num_shards];
            let mut idx_map = BTreeMap::<String, Vec<u8>>::new();
            idx_map.insert(String::new(), encode_bundle_header(num_shards as u32));

            for (v_i, (name, (shape, data))) in vars.iter().enumerate() {
                if use_sliced_two_shards && name == "word_embeddings" {
                    // Split word_embeddings along axis 0 across shard 0 and shard 1.
                    let rows = shape[0];
                    let cols = shape[1];
                    let split = rows / 2;
                    let s0 = vec![(0, Some(split)), (0, None)];
                    let s1 = vec![(split, Some(rows - split)), (0, None)];
                    idx_map.insert(
                        name.clone(),
                        encode_bundle_entry(1, shape, 0, 0, 0, 0, &[s0.clone(), s1.clone()]),
                    );

                    for (part_idx, (r_start, r_len, spec)) in [
                        (0usize, split, format!("{name}/-0,{split}:-")),
                        (
                            split,
                            rows - split,
                            format!("{name}/-{split},{}:-", rows - split),
                        ),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let off = shards[part_idx].len() as u64;
                        let mut raw = Vec::new();
                        for &f in &data[r_start * cols..(r_start + r_len) * cols] {
                            raw.extend_from_slice(&f.to_le_bytes());
                        }
                        let c = mask_crc32c(crc32c(&raw));
                        shards[part_idx].extend_from_slice(&raw);
                        idx_map.insert(
                            spec,
                            encode_bundle_entry(
                                1,
                                &[r_len, cols],
                                part_idx as u64,
                                off,
                                raw.len() as u64,
                                c,
                                &[],
                            ),
                        );
                    }
                    continue;
                }

                let shard_id = v_i % num_shards;
                let off = shards[shard_id].len() as u64;
                let mut raw = Vec::with_capacity(data.len() * 4);
                for &f in data {
                    raw.extend_from_slice(&f.to_le_bytes());
                }
                let c = mask_crc32c(crc32c(&raw));
                shards[shard_id].extend_from_slice(&raw);
                idx_map.insert(
                    name.clone(),
                    encode_bundle_entry(1, shape, shard_id as u64, off, raw.len() as u64, c, &[]),
                );
            }

            // Add an extra optimizer slot variable and an INT64 global_step to test skipping.
            if use_sliced_two_shards {
                let off = shards[0].len() as u64;
                let raw = 42i64.to_le_bytes();
                let c = mask_crc32c(crc32c(&raw));
                shards[0].extend_from_slice(&raw);
                idx_map.insert(
                    "global_step".to_string(),
                    encode_bundle_entry(9, &[], 0, off, raw.len() as u64, c, &[]),
                );
                let adam_off = shards[1].len() as u64;
                let adam_raw = [0u8; 16];
                let ac = mask_crc32c(crc32c(&adam_raw));
                shards[1].extend_from_slice(&adam_raw);
                idx_map.insert(
                    "head_deps_bias/LazyAdam".to_string(),
                    encode_bundle_entry(1, &[4], 1, adam_off, 16, ac, &[]),
                );

                // Also embed consistent_feats.table and a .tokenizer file
                let num_upos = mappings.factor_vocab(FactorKind::Upos).unwrap().len();
                let num_feats = mappings.factor_vocab(FactorKind::Feats).unwrap().len();
                let cf_npy = encode_npy_bytes(
                    "|b1",
                    &[num_upos, num_feats],
                    &vec![1u8; num_upos * num_feats],
                );
                fs::write(
                    dir.join("consistent_feats.table"),
                    encode_gzip_stored(&cf_npy),
                )
                .unwrap();

                let tok_bytes =
                    pack_tokenizer_udpipe_bytes(&TokenizerPackInput::Generic { version: 2 }, None)
                        .unwrap();
                fs::write(dir.join("test_lang.tokenizer"), &tok_bytes).unwrap();
            }

            let index_bytes = build_sstable_index(&idx_map, true);
            fs::write(dir.join("weights.index"), &index_bytes).unwrap();
            for (s_id, s_bytes) in shards.iter().enumerate() {
                fs::write(
                    dir.join(format!("weights.data-{s_id:05}-of-{num_shards:05}")),
                    s_bytes,
                )
                .unwrap();
            }

            let (bundle, report) =
                convert_udpipe2_dir_to_bundle(&dir, &ConvertOptions::default()).unwrap();
            assert_eq!(report.mapped_tensor_count, expected_count);
            assert_eq!(
                report.skipped_checkpoint_var_count,
                if use_sliced_two_shards { 2 } else { 0 }
            );
            assert_eq!(report.has_consistent_feats, use_sliced_two_shards);
            assert_eq!(report.has_embedded_tokenizer, use_sliced_two_shards);
            assert!(bundle.to_network().is_ok());

            if use_sliced_two_shards {
                // Strict mode rejects extra variables
                let strict_opts =
                    ConvertOptions::default().with_ignore_extra_checkpoint_vars(false);
                assert!(matches!(
                    convert_udpipe2_dir_to_bundle(&dir, &strict_opts),
                    Err(UdpipeError::BinaryCodec(_))
                ));

                // Second tokenizer file triggers ambiguous auto-detect error
                let tok_bytes =
                    pack_tokenizer_udpipe_bytes(&TokenizerPackInput::Generic { version: 2 }, None)
                        .unwrap();
                fs::write(dir.join("second_lang.tokenizer"), &tok_bytes).unwrap();
                assert!(matches!(
                    convert_udpipe2_dir_to_bundle(&dir, &ConvertOptions::default()),
                    Err(UdpipeError::Config(_))
                ));
                // Disabling auto-detect succeeds without tokenizer
                let no_auto = ConvertOptions::default().with_auto_detect_tokenizer(false);
                let (_b2, r2) = convert_udpipe2_dir_to_bundle(&dir, &no_auto).unwrap();
                assert!(!r2.has_embedded_tokenizer);
            }

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn converts_npz_stored_and_rejects_non_finite_and_missing_vars() {
        let mut manifest = Udpipe2Manifest::new("npz-test");
        manifest.we_dim = 4;
        manifest.cle_dim = 2;
        manifest.rnn_cell = "LSTM".to_string();
        manifest.rnn_cell_dim = 4;
        manifest.rnn_layers = 1;
        manifest.rnn_layers_parser = 0;
        manifest.tag_layers = 0;
        manifest.parser_layers = 0;
        manifest.parser_deprel_dim = 3;
        manifest.parse = false;
        manifest.tags = "UPOS".to_string();

        let mappings = sample_mappings(&[""], 0);
        let vars = populate_synthetic_tf_vars(&manifest, &mappings);

        // Build a valid ZIP_STORED .npz in memory
        let build_zip = |items: &[(String, Vec<u8>)]| -> Vec<u8> {
            let mut buf = Vec::new();
            let mut cd = Vec::new();
            for (name, data) in items {
                let lfh_off = buf.len() as u32;
                let crc = crc32_ieee(data);
                let sz = data.len() as u32;
                let nb = name.as_bytes();
                buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
                buf.extend_from_slice(&20u16.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes()); // STORED
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&crc.to_le_bytes());
                buf.extend_from_slice(&sz.to_le_bytes());
                buf.extend_from_slice(&sz.to_le_bytes());
                buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(nb);
                buf.extend_from_slice(data);

                cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
                cd.extend_from_slice(&20u16.to_le_bytes());
                cd.extend_from_slice(&20u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&crc.to_le_bytes());
                cd.extend_from_slice(&sz.to_le_bytes());
                cd.extend_from_slice(&sz.to_le_bytes());
                cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u16.to_le_bytes());
                cd.extend_from_slice(&0u32.to_le_bytes());
                cd.extend_from_slice(&lfh_off.to_le_bytes());
                cd.extend_from_slice(nb);
            }
            let cd_off = buf.len() as u32;
            let cd_sz = cd.len() as u32;
            buf.extend_from_slice(&cd);
            buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&(items.len() as u16).to_le_bytes());
            buf.extend_from_slice(&(items.len() as u16).to_le_bytes());
            buf.extend_from_slice(&cd_sz.to_le_bytes());
            buf.extend_from_slice(&cd_off.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf
        };

        let items: Vec<(String, Vec<u8>)> = vars
            .iter()
            .map(|(k, (shape, vals))| {
                let mut raw = Vec::with_capacity(vals.len() * 4);
                for &v in vals {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                (format!("{k}.npy"), encode_npy_bytes("<f4", shape, &raw))
            })
            .collect();
        let npz = build_zip(&items);

        let (bundle, report) = convert_udpipe2_npz_to_bundle(
            manifest.clone(),
            mappings.clone(),
            &npz,
            None,
            None,
            &ConvertOptions::default(),
        )
        .unwrap();
        assert_eq!(report.mapped_tensor_count, vars.len());
        assert!(bundle.to_network().is_ok());

        // Missing variable is rejected
        let missing_npz = build_zip(&items[1..]);
        assert!(matches!(
            convert_udpipe2_npz_to_bundle(
                manifest.clone(),
                mappings.clone(),
                &missing_npz,
                None,
                None,
                &ConvertOptions::default(),
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Non-finite NaN weight is rejected with UdpipeError::Tensor
        let mut nan_items = items;
        let (first_shape, first_vals) = vars.values().next().unwrap();
        let mut nan_vals = first_vals.clone();
        nan_vals[0] = f32::NAN;
        let mut raw = Vec::new();
        for &v in &nan_vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        nan_items[0].1 = encode_npy_bytes("<f4", first_shape, &raw);
        let nan_npz = build_zip(&nan_items);
        assert!(matches!(
            convert_udpipe2_npz_to_bundle(
                manifest,
                mappings,
                &nan_npz,
                None,
                None,
                &ConvertOptions::default(),
            ),
            Err(UdpipeError::Tensor(_))
        ));
    }
}
