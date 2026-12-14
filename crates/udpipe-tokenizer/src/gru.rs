//! Pure-Rust neural GRU tokenizer (`GruTokenizer`) and binary payload codec.
//!
//! Implements UDPipe 1's `morphodita::gru_tokenizer` and `gru_tokenizer_network`
//! in self-contained safe `f32` Rust (`dim ∈ {16, 24, 64}`) with zero external ML
//! crates, preserving bit-compatible binary payload round-tripping, NFKD/ideographic
//! embedding fallbacks, shared URL/email detection, and sliding-window segmentation.

// DD:DQ-14 — Keep GruTokenizer pure safe Rust with #[non_exhaustive] configuration types.
// DD:DQ-30 — Implement RawTokenizer and udpipe_core::Tokenizer as a thread-safe Send + Sync model.
// DD:DQ-35 — Implement pure-Rust f32 BiGRU tokenizer, binary decoder/encoder, NFKD fallback, and sliding window.
// DD:DQ-39 — Enforce STOP-0 GRU validation/preservation bounds, public parameter constructors, and C++ sliding-window parity.
// DD:F-1 — Reject invalid headers, scalars, non-finite weights, invalid categories, and trailing bytes explicitly.

use std::collections::BTreeMap;
use std::sync::Arc;

use udpipe_resf_core::{InputFormat, Tokenizer};
use udpipe_resf_infra::container::{
    GRU_TOKENIZER_VERSION_MAX, GRU_TOKENIZER_VERSION_MIN, TokenizerSection,
};
use udpipe_resf_infra::unicode::{CategoryMask, normalize_nfkd};
use udpipe_resf_infra::{BinaryDecoder, BinaryEncoder, UdpipeError, UdpipeResult};

use crate::raw::{
    CharInfo, RawTokenizer, TokenSpan, build_char_table, emergency_sentence_split,
    is_tokenizer_space, make_span,
};
use crate::url_detector::tokenize_url_email;
use crate::wrapper::{TokenizerInputFormat, TokenizerOptions};

/// Expected neural network sub-format version byte inside a GRU tokenizer payload.
pub const GRU_NETWORK_VERSION: u8 = 1;

/// Supported hidden/embedding dimensions for UDPipe 1 GRU tokenizers.
pub const GRU_SUPPORTED_DIMS: [usize; 3] = [16, 24, 64];

const NUM_OUTCOMES: usize = 3;
const OUTCOME_NO_SPLIT: u8 = 0;
const OUTCOME_END_OF_TOKEN: u8 = 1;
const OUTCOME_END_OF_SENTENCE: u8 = 2;
const MIN_BACKOFF_SEGMENT: usize = 10;
const BACKOFF_MARGIN: usize = 5;

const ALL_VALID_CATEGORY_BITS: u32 = CategoryMask::L.bits()
    | CategoryMask::M.bits()
    | CategoryMask::N.bits()
    | CategoryMask::P.bits()
    | CategoryMask::S.bits()
    | CategoryMask::Z.bits()
    | CategoryMask::C.bits();

/// Dense row-major `f32` weight matrix and bias vector (`gru_tokenizer_network::matrix<R, C>`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GruMatrix {
    /// Number of output rows (`R`).
    pub rows: usize,
    /// Number of input columns (`C`).
    pub cols: usize,
    /// Row-major `f32` weights of length `rows * cols`.
    pub weights: Vec<f32>,
    /// Bias vector of length `rows`.
    pub bias: Vec<f32>,
}

impl GruMatrix {
    /// Constructs a validated [`GruMatrix`], rejecting shape mismatches and non-finite floats.
    pub fn new(rows: usize, cols: usize, weights: Vec<f32>, bias: Vec<f32>) -> UdpipeResult<Self> {
        let expected_weights = rows.checked_mul(cols).ok_or_else(|| {
            UdpipeError::BinaryCodec(format!("GRU matrix dimensions {rows}x{cols} overflow"))
        })?;
        if weights.len() != expected_weights {
            return Err(UdpipeError::BinaryCodec(format!(
                "GRU matrix weight count {} does not match {rows}x{cols} ({expected_weights})",
                weights.len()
            )));
        }
        if bias.len() != rows {
            return Err(UdpipeError::BinaryCodec(format!(
                "GRU matrix bias length {} does not match row count {rows}",
                bias.len()
            )));
        }
        validate_finite_slice(&weights, "GRU matrix weights")?;
        validate_finite_slice(&bias, "GRU matrix bias")?;
        Ok(Self {
            rows,
            cols,
            weights,
            bias,
        })
    }

    /// Creates a zero-initialized `rows x cols` [`GruMatrix`].
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            weights: vec![0.0_f32; rows * cols],
            bias: vec![0.0_f32; rows],
        }
    }

    fn validate_shape(
        &self,
        expected_rows: usize,
        expected_cols: usize,
        label: &str,
    ) -> UdpipeResult<()> {
        if self.rows != expected_rows || self.cols != expected_cols {
            return Err(UdpipeError::BinaryCodec(format!(
                "{label} shape {}x{} does not match expected {expected_rows}x{expected_cols}",
                self.rows, self.cols
            )));
        }
        let expected_weights = expected_rows * expected_cols;
        if self.weights.len() != expected_weights || self.bias.len() != expected_rows {
            return Err(UdpipeError::BinaryCodec(format!(
                "{label} buffer lengths ({}, {}) do not match declared shape {expected_rows}x{expected_cols}",
                self.weights.len(),
                self.bias.len()
            )));
        }
        validate_finite_slice(&self.weights, label)?;
        validate_finite_slice(&self.bias, label)?;
        Ok(())
    }

    fn decode(
        decoder: &mut BinaryDecoder<'_>,
        rows: usize,
        cols: usize,
        label: &str,
    ) -> UdpipeResult<Self> {
        let weights = decoder.next_f32_vec(rows * cols)?;
        let bias = decoder.next_f32_vec(rows)?;
        validate_finite_slice(&weights, label)?;
        validate_finite_slice(&bias, label)?;
        Ok(Self {
            rows,
            cols,
            weights,
            bias,
        })
    }

    fn encode(&self, encoder: &mut BinaryEncoder) {
        for &val in &self.weights {
            encoder.add_f32(val);
        }
        for &val in &self.bias {
            encoder.add_f32(val);
        }
    }
}

/// Six `D x D` parameter matrices of one unidirectional GRU layer (`gru_fwd` or `gru_bwd`).
///
/// Retains `h.bias`, `h_r.bias`, and `h_z.bias` for lossless `.udpipe` payload round-tripping
/// even though inference follows UDPipe 1 by adding only `x*.bias`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GruCellWeights {
    /// Candidate input projection (`X`).
    pub x: GruMatrix,
    /// Reset gate input projection (`X_r`).
    pub x_r: GruMatrix,
    /// Update gate input projection (`X_z`).
    pub x_z: GruMatrix,
    /// Candidate recurrent projection (`H`).
    pub h: GruMatrix,
    /// Reset gate recurrent projection (`H_r`).
    pub h_r: GruMatrix,
    /// Update gate recurrent projection (`H_z`).
    pub h_z: GruMatrix,
}

impl GruCellWeights {
    /// Constructs [`GruCellWeights`] from its six constituent matrices (`X, X_r, X_z, H, H_r, H_z`).
    #[must_use]
    pub const fn new(
        x: GruMatrix,
        x_r: GruMatrix,
        x_z: GruMatrix,
        h: GruMatrix,
        h_r: GruMatrix,
        h_z: GruMatrix,
    ) -> Self {
        Self {
            x,
            x_r,
            x_z,
            h,
            h_r,
            h_z,
        }
    }

    /// Creates zero-initialized `dim x dim` [`GruCellWeights`].
    #[must_use]
    pub fn zeros(dim: usize) -> Self {
        Self {
            x: GruMatrix::zeros(dim, dim),
            x_r: GruMatrix::zeros(dim, dim),
            x_z: GruMatrix::zeros(dim, dim),
            h: GruMatrix::zeros(dim, dim),
            h_r: GruMatrix::zeros(dim, dim),
            h_z: GruMatrix::zeros(dim, dim),
        }
    }

    fn validate(&self, dim: usize, prefix: &str) -> UdpipeResult<()> {
        self.x.validate_shape(dim, dim, &format!("{prefix}.x"))?;
        self.x_r
            .validate_shape(dim, dim, &format!("{prefix}.x_r"))?;
        self.x_z
            .validate_shape(dim, dim, &format!("{prefix}.x_z"))?;
        self.h.validate_shape(dim, dim, &format!("{prefix}.h"))?;
        self.h_r
            .validate_shape(dim, dim, &format!("{prefix}.h_r"))?;
        self.h_z
            .validate_shape(dim, dim, &format!("{prefix}.h_z"))?;
        Ok(())
    }

    fn decode(decoder: &mut BinaryDecoder<'_>, dim: usize, prefix: &str) -> UdpipeResult<Self> {
        let x = GruMatrix::decode(decoder, dim, dim, &format!("{prefix}.x"))?;
        let x_r = GruMatrix::decode(decoder, dim, dim, &format!("{prefix}.x_r"))?;
        let x_z = GruMatrix::decode(decoder, dim, dim, &format!("{prefix}.x_z"))?;
        let h = GruMatrix::decode(decoder, dim, dim, &format!("{prefix}.h"))?;
        let h_r = GruMatrix::decode(decoder, dim, dim, &format!("{prefix}.h_r"))?;
        let h_z = GruMatrix::decode(decoder, dim, dim, &format!("{prefix}.h_z"))?;
        Ok(Self {
            x,
            x_r,
            x_z,
            h,
            h_r,
            h_z,
        })
    }

    fn encode(&self, encoder: &mut BinaryEncoder) {
        self.x.encode(encoder);
        self.x_r.encode(encoder);
        self.x_z.encode(encoder);
        self.h.encode(encoder);
        self.h_r.encode(encoder);
        self.h_z.encode(encoder);
    }
}

/// Structured parameters used to construct or serialize a [`GruTokenizer`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GruTokenizerParams {
    /// Serialized GRU tokenizer format version (`1..=2`).
    pub version: u8,
    /// Shared URL/email detector version (`0` disabled, `1` v1, `>= 2` v2).
    pub url_email_version: u8,
    /// Sliding classification window size in collapsed characters (`>= 1`).
    pub segment: u16,
    /// Whether tokens may contain internal spaces (`false` required when `version == 1`).
    pub allow_spaces: bool,
    /// Embedding and GRU hidden state dimension (`16`, `24`, or `64`).
    pub dim: usize,
    /// Character embeddings mapping Unicode scalar to `dim` `f32` values.
    pub embeddings: BTreeMap<char, Vec<f32>>,
    /// Forward GRU weights.
    pub gru_fwd: GruCellWeights,
    /// Backward GRU weights.
    pub gru_bwd: GruCellWeights,
    /// Forward output projection (`3 x dim`; its bias initializes output logits).
    pub projection_fwd: GruMatrix,
    /// Backward output projection (`3 x dim`; bias retained for lossless serialization).
    pub projection_bwd: GruMatrix,
    /// Fallback map from `CategoryMask::bits()` (`u32`) to substitute Unicode scalar.
    pub unknown_chars: BTreeMap<u32, char>,
}

impl GruTokenizerParams {
    /// Creates zero-initialized [`GruTokenizerParams`] with validated header fields.
    pub fn new(
        version: u8,
        url_email_version: u8,
        segment: u16,
        allow_spaces: bool,
        dim: usize,
    ) -> UdpipeResult<Self> {
        validate_header(version, segment, allow_spaces, dim)?;
        Ok(Self {
            version,
            url_email_version,
            segment,
            allow_spaces,
            dim,
            embeddings: BTreeMap::new(),
            gru_fwd: GruCellWeights::zeros(dim),
            gru_bwd: GruCellWeights::zeros(dim),
            projection_fwd: GruMatrix::zeros(NUM_OUTCOMES, dim),
            projection_bwd: GruMatrix::zeros(NUM_OUTCOMES, dim),
            unknown_chars: BTreeMap::new(),
        })
    }
}

#[derive(Debug, Clone)]
struct CachedEmbedding {
    e: Vec<f32>,
    /// Pre-multiplied input projections `[fwd_x, fwd_xr, fwd_xz, bwd_x, bwd_xr, bwd_xz]`, length `6 * dim`.
    cache: Vec<f32>,
}

#[derive(Debug, Clone)]
struct GruNetworkData {
    version: u8,
    url_email_version: u8,
    segment: u16,
    allow_spaces: bool,
    dim: usize,
    embeddings: BTreeMap<char, CachedEmbedding>,
    empty_cache: Vec<f32>,
    gru_fwd: GruCellWeights,
    gru_bwd: GruCellWeights,
    projection_fwd: GruMatrix,
    projection_bwd: GruMatrix,
    unknown_chars: BTreeMap<u32, char>,
}

#[derive(Debug, Clone, Copy)]
struct NetworkChar {
    ch: char,
    cat: CategoryMask,
}

impl GruNetworkData {
    fn from_validated(params: GruTokenizerParams) -> UdpipeResult<Self> {
        validate_header(
            params.version,
            params.segment,
            params.allow_spaces,
            params.dim,
        )?;
        let dim = params.dim;

        params.gru_fwd.validate(dim, "gru_fwd")?;
        params.gru_bwd.validate(dim, "gru_bwd")?;
        params
            .projection_fwd
            .validate_shape(NUM_OUTCOMES, dim, "projection_fwd")?;
        params
            .projection_bwd
            .validate_shape(NUM_OUTCOMES, dim, "projection_bwd")?;

        if params.embeddings.len() > u32::MAX as usize {
            return Err(UdpipeError::BinaryCodec(format!(
                "GRU embedding count {} exceeds u32::MAX",
                params.embeddings.len()
            )));
        }
        if params.unknown_chars.len() > usize::from(u8::MAX) {
            return Err(UdpipeError::BinaryCodec(format!(
                "GRU unknown_chars count {} exceeds u8::MAX (255)",
                params.unknown_chars.len()
            )));
        }
        for &cat_bits in params.unknown_chars.keys() {
            validate_category_bits(cat_bits)?;
        }

        let mut embeddings = BTreeMap::new();
        for (ch, vec) in params.embeddings {
            if vec.len() != dim {
                return Err(UdpipeError::BinaryCodec(format!(
                    "GRU embedding for U+{:04X} has length {} (expected {dim})",
                    ch as u32,
                    vec.len()
                )));
            }
            validate_finite_slice(&vec, "GRU character embedding")?;
            let cache = compute_embedding_cache(&vec, &params.gru_fwd, &params.gru_bwd, dim);
            embeddings.insert(ch, CachedEmbedding { e: vec, cache });
        }

        Ok(Self {
            version: params.version,
            url_email_version: params.url_email_version,
            segment: params.segment,
            allow_spaces: params.allow_spaces,
            dim,
            embeddings,
            empty_cache: vec![0.0_f32; 6 * dim],
            gru_fwd: params.gru_fwd,
            gru_bwd: params.gru_bwd,
            projection_fwd: params.projection_fwd,
            projection_bwd: params.projection_bwd,
            unknown_chars: params.unknown_chars,
        })
    }

    fn resolve_embedding_cache(&self, info: NetworkChar) -> &[f32] {
        let mut found = self.embeddings.get(&info.ch);

        if found.is_none() {
            let mut utf8_buf = [0u8; 4];
            let decomposed = normalize_nfkd(info.ch.encode_utf8(&mut utf8_buf));
            if let Some(mut first) = decomposed.chars().next() {
                if first == '\u{3001}' {
                    first = ',';
                } else if first == '\u{3002}' {
                    first = '.';
                }
                if first != info.ch {
                    found = self.embeddings.get(&first);
                }
            }
        }

        if let Some(emb) = found {
            return &emb.cache;
        }

        if let Some(sub_ch) = self.unknown_chars.get(&info.cat.bits())
            && let Some(emb) = self.embeddings.get(sub_ch)
        {
            return &emb.cache;
        }

        &self.empty_cache
    }

    fn classify(&self, chars: &[NetworkChar], outcomes: &mut Vec<u8>) {
        let n = chars.len();
        outcomes.resize(n, OUTCOME_NO_SPLIT);
        if n == 0 {
            return;
        }

        let dim = self.dim;
        let mut resolved: Vec<&[f32]> = Vec::with_capacity(n);
        for &ch_info in chars {
            resolved.push(self.resolve_embedding_cache(ch_info));
        }

        let init_logits = [
            self.projection_fwd.bias[0],
            self.projection_fwd.bias[1],
            self.projection_fwd.bias[2],
        ];
        let mut logits = vec![init_logits; n];

        let mut state = vec![0.0_f32; dim];
        let mut update = vec![0.0_f32; dim];
        let mut reset = vec![0.0_f32; dim];
        let mut candidate = vec![0.0_f32; dim];

        for dir in 0..2usize {
            let (gru, proj, cache_offset) = if dir == 0 {
                (&self.gru_fwd, &self.projection_fwd, 0usize)
            } else {
                (&self.gru_bwd, &self.projection_bwd, 3 * dim)
            };

            state.fill(0.0_f32);

            for step in 0..n {
                let pos = if dir == 0 { step } else { n - 1 - step };
                let emb_cache = &resolved[pos][cache_offset..cache_offset + 3 * dim];

                for j in 0..dim {
                    let mut u = gru.x_z.bias[j] + emb_cache[2 * dim + j];
                    let mut r = gru.x_r.bias[j] + emb_cache[dim + j];
                    let row_start = j * dim;
                    let hz_row = &gru.h_z.weights[row_start..row_start + dim];
                    let hr_row = &gru.h_r.weights[row_start..row_start + dim];
                    for k in 0..dim {
                        u += state[k] * hz_row[k];
                        r += state[k] * hr_row[k];
                    }
                    update[j] = 1.0_f32 / (1.0_f32 + (-u).exp());
                    let r_sig = 1.0_f32 / (1.0_f32 + (-r).exp());
                    reset[j] = r_sig * state[j];
                }

                for j in 0..dim {
                    let mut c = gru.x.bias[j] + emb_cache[j];
                    let row_start = j * dim;
                    let h_row = &gru.h.weights[row_start..row_start + dim];
                    for k in 0..dim {
                        c += reset[k] * h_row[k];
                    }
                    candidate[j] = c.tanh();
                    state[j] = update[j] * state[j] + (1.0_f32 - update[j]) * candidate[j];
                }

                for (j, slot) in logits[pos].iter_mut().enumerate() {
                    let row_start = j * dim;
                    let p_row = &proj.weights[row_start..row_start + dim];
                    let mut acc = *slot;
                    for k in 0..dim {
                        acc += p_row[k] * state[k];
                    }
                    *slot = acc;
                }
            }
        }

        for (out, w) in outcomes.iter_mut().zip(logits.iter()) {
            let mut best = if w[1] > w[0] {
                OUTCOME_END_OF_TOKEN
            } else {
                OUTCOME_NO_SPLIT
            };
            if w[2] > w[usize::from(best)] {
                best = OUTCOME_END_OF_SENTENCE;
            }
            *out = best;
        }
    }
}

/// Pure-Rust bidirectional GRU neural tokenizer (`morphodita::gru_tokenizer`).
///
/// Thread-safe (`Send + Sync`), self-contained with zero external ML crates, and
/// implements [`udpipe_resf_core::Tokenizer`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct GruTokenizer {
    data: Arc<GruNetworkData>,
}

impl GruTokenizer {
    /// Decodes a [`GruTokenizer`] from a decompressed `.udpipe` GRU payload and format `version` (`1..=2`).
    pub fn from_payload(version: u8, payload: &[u8]) -> UdpipeResult<Self> {
        validate_gru_version(version)?;
        let mut decoder = BinaryDecoder::new(payload);

        let url_email_version = decoder.next_u8()?;
        let segment = decoder.next_u16()?;
        let allow_spaces = if version >= 2 {
            decoder.next_u8()? != 0
        } else {
            false
        };

        let net_version = decoder.next_u8()?;
        if net_version != GRU_NETWORK_VERSION {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported GRU network version {net_version} (expected {GRU_NETWORK_VERSION})"
            )));
        }
        let dim = usize::from(decoder.next_u8()?);
        validate_header(version, segment, allow_spaces, dim)?;

        let num_chars = usize::try_from(decoder.next_u32()?).map_err(|_| {
            UdpipeError::BinaryCodec("GRU embedding character count overflows usize".to_string())
        })?;
        let bytes_per_char = size_of::<u32>() + dim * size_of::<f32>();
        let min_emb_bytes = num_chars.checked_mul(bytes_per_char).ok_or_else(|| {
            UdpipeError::BinaryCodec(format!(
                "GRU embedding count {num_chars} overflows byte size calculation"
            ))
        })?;
        if min_emb_bytes > decoder.limits().max_collection_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "GRU embeddings size {min_emb_bytes} exceeds collection limit {}",
                decoder.limits().max_collection_bytes
            )));
        }
        if min_emb_bytes > decoder.remaining() {
            return Err(UdpipeError::BinaryCodec(format!(
                "truncated GRU embeddings: needed at least {min_emb_bytes} bytes, {} remaining",
                decoder.remaining()
            )));
        }

        let mut embeddings = BTreeMap::new();
        for _ in 0..num_chars {
            let raw_ch = decoder.next_u32()?;
            let ch = char::from_u32(raw_ch).ok_or_else(|| {
                UdpipeError::BinaryCodec(format!(
                    "invalid Unicode scalar 0x{raw_ch:X} in GRU embeddings table"
                ))
            })?;
            let emb = decoder.next_f32_vec(dim)?;
            validate_finite_slice(&emb, "GRU character embedding")?;
            embeddings.insert(ch, emb);
        }

        let gru_fwd = GruCellWeights::decode(&mut decoder, dim, "gru_fwd")?;
        let gru_bwd = GruCellWeights::decode(&mut decoder, dim, "gru_bwd")?;
        let projection_fwd = GruMatrix::decode(&mut decoder, NUM_OUTCOMES, dim, "projection_fwd")?;
        let projection_bwd = GruMatrix::decode(&mut decoder, NUM_OUTCOMES, dim, "projection_bwd")?;

        let unknown_chars_len = usize::from(decoder.next_u8()?);
        let mut unknown_chars = BTreeMap::new();
        for _ in 0..unknown_chars_len {
            let cat_bits = decoder.next_u32()?;
            validate_category_bits(cat_bits)?;
            let raw_sub = decoder.next_u32()?;
            let sub_ch = char::from_u32(raw_sub).ok_or_else(|| {
                UdpipeError::BinaryCodec(format!(
                    "invalid Unicode scalar 0x{raw_sub:X} in GRU unknown_chars table"
                ))
            })?;
            unknown_chars.insert(cat_bits, sub_ch);
        }

        if !decoder.is_end() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unexpected {} trailing byte(s) after GRU tokenizer payload",
                decoder.remaining()
            )));
        }

        let params = GruTokenizerParams {
            version,
            url_email_version,
            segment,
            allow_spaces,
            dim,
            embeddings,
            gru_fwd,
            gru_bwd,
            projection_fwd,
            projection_bwd,
            unknown_chars,
        };
        Self::from_params(params)
    }

    /// Constructs a [`GruTokenizer`] from a decoded `.udpipe` [`TokenizerSection`].
    ///
    /// Returns [`UdpipeError::Model`] when `section` is not [`TokenizerSection::Gru`].
    pub fn from_section(section: &TokenizerSection) -> UdpipeResult<Self> {
        match section {
            TokenizerSection::Gru { version, payload } => Self::from_payload(*version, payload),
            other => Err(UdpipeError::Model(format!(
                "expected TokenizerSection::Gru, found {other:?}"
            ))),
        }
    }

    /// Constructs a [`GruTokenizer`] from validated [`GruTokenizerParams`].
    pub fn from_params(params: GruTokenizerParams) -> UdpipeResult<Self> {
        let data = GruNetworkData::from_validated(params)?;
        Ok(Self {
            data: Arc::new(data),
        })
    }

    /// Serializes this [`GruTokenizer`] into an uncompressed `.udpipe` GRU payload byte buffer.
    pub fn to_payload_bytes(&self) -> UdpipeResult<Vec<u8>> {
        let data = &self.data;
        let num_chars = u32::try_from(data.embeddings.len()).map_err(|_| {
            UdpipeError::BinaryCodec(format!(
                "GRU embedding count {} exceeds u32::MAX",
                data.embeddings.len()
            ))
        })?;
        let unknown_len = u8::try_from(data.unknown_chars.len()).map_err(|_| {
            UdpipeError::BinaryCodec(format!(
                "GRU unknown_chars count {} exceeds u8::MAX",
                data.unknown_chars.len()
            ))
        })?;

        let mut enc = BinaryEncoder::with_capacity(256);
        enc.add_u8(data.url_email_version);
        enc.add_u16(data.segment);
        if data.version >= 2 {
            enc.add_u8(u8::from(data.allow_spaces));
        }
        enc.add_u8(GRU_NETWORK_VERSION);
        enc.add_u8(data.dim as u8);

        enc.add_u32(num_chars);
        for (&ch, emb) in &data.embeddings {
            enc.add_u32(ch as u32);
            for &val in &emb.e {
                enc.add_f32(val);
            }
        }
        data.gru_fwd.encode(&mut enc);
        data.gru_bwd.encode(&mut enc);
        data.projection_fwd.encode(&mut enc);
        data.projection_bwd.encode(&mut enc);

        enc.add_u8(unknown_len);
        for (&cat_bits, &sub_ch) in &data.unknown_chars {
            enc.add_u32(cat_bits);
            enc.add_u32(sub_ch as u32);
        }

        Ok(enc.into_bytes())
    }

    /// Returns the serialized GRU tokenizer format version (`1` or `2`).
    #[must_use]
    pub fn version(&self) -> u8 {
        self.data.version
    }

    /// Returns the URL/email detector version (`0`, `1`, or `>= 2`).
    #[must_use]
    pub fn url_email_version(&self) -> u8 {
        self.data.url_email_version
    }

    /// Returns the sliding window segment size in collapsed characters.
    #[must_use]
    pub fn segment(&self) -> u16 {
        self.data.segment
    }

    /// Returns whether internal spaces within tokens are permitted.
    #[must_use]
    pub fn allow_spaces(&self) -> bool {
        self.data.allow_spaces
    }

    /// Returns the embedding and hidden-state dimension (`16`, `24`, or `64`).
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.data.dim
    }

    /// Returns the number of character embeddings loaded in the model.
    #[must_use]
    pub fn embeddings_len(&self) -> usize {
        self.data.embeddings.len()
    }

    /// Returns the number of category fallback entries in `unknown_chars`.
    #[must_use]
    pub fn unknown_chars_len(&self) -> usize {
        self.data.unknown_chars.len()
    }

    /// Instantiates a fresh low-level [`RawTokenizer`] backed by this GRU network.
    #[must_use]
    pub fn new_raw_tokenizer(&self) -> Box<dyn RawTokenizer> {
        Box::new(GruRawTokenizer::new(Arc::clone(&self.data)))
    }
}

impl Tokenizer for GruTokenizer {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        let parsed = TokenizerOptions::parse(options)?;
        Ok(TokenizerInputFormat::build_input_format(
            self.new_raw_tokenizer(),
            None,
            parsed,
        ))
    }
}

struct GruRawTokenizer {
    data: Arc<GruNetworkData>,
    chars: Vec<CharInfo>,
    current: usize,
    network_index: usize,
    network_length: usize,
    network_chars: Vec<NetworkChar>,
    network_outcomes: Vec<u8>,
    network_offsets: Vec<usize>,
}

impl GruRawTokenizer {
    fn new(data: Arc<GruNetworkData>) -> Self {
        Self {
            data,
            chars: build_char_table(""),
            current: 0,
            network_index: 0,
            network_length: 0,
            network_chars: Vec::new(),
            network_outcomes: Vec::new(),
            network_offsets: Vec::new(),
        }
    }

    fn next_outcome(&mut self) -> u8 {
        let n = self.chars.len().saturating_sub(1);
        let segment = usize::from(self.data.segment);

        if self.network_index >= self.network_length {
            self.network_index = 0;
            self.network_length = 0;
            self.network_chars.clear();
            self.network_outcomes.clear();
            self.network_offsets.clear();

            let mut offset = self.current;
            loop {
                self.network_offsets.push(offset);
                if !(offset < n && self.network_length < segment) {
                    break;
                }
                if is_tokenizer_space(self.chars[offset].ch, self.chars[offset].cat) {
                    self.network_chars.push(NetworkChar {
                        ch: ' ',
                        cat: CategoryMask::ZS,
                    });
                    while offset + 1 < n
                        && is_tokenizer_space(self.chars[offset + 1].ch, self.chars[offset + 1].cat)
                    {
                        offset += 1;
                    }
                } else {
                    self.network_chars.push(NetworkChar {
                        ch: self.chars[offset].ch,
                        cat: self.chars[offset].cat,
                    });
                }
                self.network_length += 1;
                offset += 1;
            }

            // Append a trailing space at end-of-document when the window is not saturated.
            if self.network_length < segment
                && self.network_chars.last().is_some_and(|c| c.ch != ' ')
            {
                self.network_chars.push(NetworkChar {
                    ch: ' ',
                    cat: CategoryMask::ZS,
                });
            }

            self.data
                .classify(&self.network_chars, &mut self.network_outcomes);

            // Apply spacing token/sentence break overrides matching gru_tokenizer.cpp.
            for i in 0..self.network_length.saturating_sub(1) {
                let next_off = self.network_offsets[i + 1];
                if is_tokenizer_space(self.chars[next_off].ch, self.chars[next_off].cat) {
                    let mut eos = self.network_outcomes[i + 1] == OUTCOME_END_OF_SENTENCE;
                    if i + 2 == self.network_length {
                        eos = true;
                    }
                    let space_end = self.network_offsets[i + 2];
                    let mut j = next_off;
                    while j + 1 < space_end && !eos {
                        eos = (self.chars[j].ch == '\n' && self.chars[j + 1].ch == '\n')
                            || (j + 3 < space_end
                                && self.chars[j].ch == '\r'
                                && self.chars[j + 1].ch == '\n'
                                && self.chars[j + 2].ch == '\r'
                                && self.chars[j + 3].ch == '\n');
                        j += 1;
                    }
                    if eos {
                        self.network_outcomes[i] = OUTCOME_END_OF_SENTENCE;
                    }

                    if self.network_outcomes[i] == OUTCOME_NO_SPLIT
                        && (!self.data.allow_spaces
                            || self.network_outcomes[i + 1] == OUTCOME_END_OF_TOKEN)
                    {
                        self.network_outcomes[i] = OUTCOME_END_OF_TOKEN;
                    }
                }
            }

            // Adjust network_length to a suitable split point when saturated.
            if self.network_length == segment && self.network_length >= MIN_BACKOFF_SEGMENT {
                self.network_length -= BACKOFF_MARGIN;
                while self.network_length > segment / 2 {
                    self.network_length -= 1;
                    if self.network_outcomes[self.network_length] != OUTCOME_NO_SPLIT {
                        break;
                    }
                }
            }
        }

        self.current = self.network_offsets[self.network_index + 1];
        let outcome = self.network_outcomes[self.network_index];
        self.network_index += 1;
        outcome
    }
}

impl RawTokenizer for GruRawTokenizer {
    fn set_text(&mut self, text: &str) {
        self.chars = build_char_table(text);
        self.current = 0;
        self.network_index = 0;
        self.network_length = 0;
    }

    fn next_sentence(&mut self, spans: &mut Vec<TokenSpan>) -> bool {
        spans.clear();
        let n = self.chars.len().saturating_sub(1);
        if self.current == 0 {
            self.network_index = 0;
            self.network_length = 0;
        }

        let mut eos = false;
        while !eos && !emergency_sentence_split(&self.chars, spans) {
            while self.current < n
                && is_tokenizer_space(self.chars[self.current].ch, self.chars[self.current].cat)
            {
                if self.next_outcome() == OUTCOME_END_OF_SENTENCE && !spans.is_empty() {
                    break;
                }
            }

            if self.current >= n {
                break;
            }

            if tokenize_url_email(
                self.data.url_email_version,
                &self.chars,
                &mut self.current,
                spans,
            ) {
                while self.network_index < self.network_length
                    && self.network_offsets[self.network_index] < self.current
                {
                    let out = self.network_outcomes[self.network_index];
                    self.network_index += 1;
                    if out == OUTCOME_END_OF_SENTENCE && !spans.is_empty() {
                        eos = true;
                    }
                }
                continue;
            }

            let token_start = self.current;
            loop {
                let outcome = self.next_outcome();
                eos = outcome == OUTCOME_END_OF_SENTENCE;
                if outcome != OUTCOME_NO_SPLIT || self.current >= n {
                    break;
                }
            }
            spans.push(make_span(&self.chars, token_start, self.current));
        }

        !spans.is_empty()
    }
}

fn validate_gru_version(version: u8) -> UdpipeResult<()> {
    if !(GRU_TOKENIZER_VERSION_MIN..=GRU_TOKENIZER_VERSION_MAX).contains(&version) {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported GRU tokenizer version {version} (expected {GRU_TOKENIZER_VERSION_MIN}..={GRU_TOKENIZER_VERSION_MAX})"
        )));
    }
    Ok(())
}

fn validate_header(version: u8, segment: u16, allow_spaces: bool, dim: usize) -> UdpipeResult<()> {
    validate_gru_version(version)?;
    if version == 1 && allow_spaces {
        return Err(UdpipeError::BinaryCodec(
            "GRU tokenizer version 1 does not support allow_spaces = true".to_string(),
        ));
    }
    if segment == 0 {
        return Err(UdpipeError::BinaryCodec(
            "GRU tokenizer segment size must be at least 1".to_string(),
        ));
    }
    if !GRU_SUPPORTED_DIMS.contains(&dim) {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported GRU tokenizer dimension {dim} (expected one of {GRU_SUPPORTED_DIMS:?})"
        )));
    }
    Ok(())
}

fn validate_finite_slice(values: &[f32], label: &str) -> UdpipeResult<()> {
    if let Some((idx, val)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(UdpipeError::BinaryCodec(format!(
            "non-finite float ({val}) at index {idx} in {label}"
        )));
    }
    Ok(())
}

fn validate_category_bits(cat_bits: u32) -> UdpipeResult<()> {
    if cat_bits == 0 || (cat_bits & !ALL_VALID_CATEGORY_BITS) != 0 {
        return Err(UdpipeError::BinaryCodec(format!(
            "invalid Unicode category bitmask 0x{cat_bits:08X} in GRU unknown_chars table"
        )));
    }
    Ok(())
}

fn compute_embedding_cache(
    e: &[f32],
    gru_fwd: &GruCellWeights,
    gru_bwd: &GruCellWeights,
    dim: usize,
) -> Vec<f32> {
    let mut cache = vec![0.0_f32; 6 * dim];
    let matrices = [
        &gru_fwd.x,
        &gru_fwd.x_r,
        &gru_fwd.x_z,
        &gru_bwd.x,
        &gru_bwd.x_r,
        &gru_bwd.x_z,
    ];
    for (slot_idx, mat) in matrices.iter().enumerate() {
        let dst = &mut cache[slot_idx * dim..(slot_idx + 1) * dim];
        for (i, slot) in dst.iter_mut().enumerate() {
            let row = &mat.weights[i * dim..(i + 1) * dim];
            let mut sum = 0.0_f32;
            for j in 0..dim {
                sum += e[j] * row[j];
            }
            *slot = sum;
        }
    }
    cache
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a deterministic synthetic GRU tokenizer whose forward projection responds
    /// directly to character embeddings:
    /// - embedding[0] > 0 -> END_OF_TOKEN (class 1)
    /// - embedding[1] > 0 -> END_OF_SENTENCE (class 2)
    /// - embedding[2] > 0 -> NO_SPLIT (class 0)
    /// - default bias favors NO_SPLIT (class 0)
    fn build_synthetic_gru(
        version: u8,
        url_email_version: u8,
        segment: u16,
        allow_spaces: bool,
        dim: usize,
    ) -> GruTokenizer {
        let mut params =
            GruTokenizerParams::new(version, url_email_version, segment, allow_spaces, dim)
                .unwrap();

        // Update gate bias strongly negative -> update ≈ 0, so state ≈ candidate = tanh(X*e)
        for j in 0..dim {
            params.gru_fwd.x_z.bias[j] = -10.0;
            params.gru_fwd.x.weights[j * dim + j] = 2.0;
            // Store distinct finite values in unused biases to verify lossless payload round-trip
            params.gru_fwd.h.bias[j] = 0.125;
            params.gru_bwd.h_z.bias[j] = -0.25;
        }
        params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
        params.projection_bwd.bias = vec![0.5, -0.5, 0.25];
        // Map state[0] -> class 1 (EOT), state[1] -> class 2 (EOS), state[2] -> class 0 (NO_SPLIT)
        params.projection_fwd.weights[dim] = 5.0; // row 1, col 0
        params.projection_fwd.weights[2 * dim + 1] = 5.0; // row 2, col 1
        params.projection_fwd.weights[2] = 5.0; // row 0, col 2

        let mut e_eot = vec![0.0_f32; dim];
        e_eot[0] = 1.0;
        let mut e_eos = vec![0.0_f32; dim];
        e_eos[1] = 1.0;
        let mut e_no_split = vec![0.0_f32; dim];
        e_no_split[2] = 1.0;

        params.embeddings.insert(',', e_eot.clone());
        params.embeddings.insert('.', e_eos.clone());
        params.embeddings.insert('!', e_eos);
        params.embeddings.insert('a', e_no_split);
        // Punctuation fallback -> ',' (EOT)
        params.unknown_chars.insert(CategoryMask::PO.bits(), ',');

        GruTokenizer::from_params(params).unwrap()
    }

    #[test]
    fn round_trips_payloads_across_versions_and_all_supported_dimensions() {
        for &dim in &GRU_SUPPORTED_DIMS {
            for &(ver, allow_spaces) in &[(1u8, false), (2u8, false), (2u8, true)] {
                let tok = build_synthetic_gru(ver, 2, 50, allow_spaces, dim);
                let payload = tok.to_payload_bytes().unwrap();
                let decoded = GruTokenizer::from_payload(ver, &payload).unwrap();
                assert_eq!(decoded.version(), ver);
                assert_eq!(decoded.dimension(), dim);
                assert_eq!(decoded.allow_spaces(), allow_spaces);
                assert_eq!(decoded.segment(), 50);
                assert_eq!(decoded.embeddings_len(), tok.embeddings_len());
                assert_eq!(decoded.unknown_chars_len(), tok.unknown_chars_len());
                // Byte-for-byte identical re-serialization including unused H*.b and proj_bwd.b
                assert_eq!(decoded.to_payload_bytes().unwrap(), payload);
            }
        }

        let tok = build_synthetic_gru(2, 2, 50, false, 16);
        let payload = tok.to_payload_bytes().unwrap();
        let from_sec = GruTokenizer::from_section(&TokenizerSection::Gru {
            version: 2,
            payload,
        })
        .unwrap();
        assert_eq!(from_sec.dimension(), 16);

        let wrong_sec =
            GruTokenizer::from_section(&TokenizerSection::Generic { version: 2 }).unwrap_err();
        assert!(matches!(wrong_sec, UdpipeError::Model(_)));
    }

    #[test]
    fn rejects_invalid_headers_scalars_non_finite_weights_categories_and_trailing_bytes() {
        // Version out of range, version 1 + allow_spaces, segment == 0, unsupported dim
        assert!(matches!(
            GruTokenizerParams::new(0, 2, 50, false, 16),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            GruTokenizerParams::new(3, 2, 50, false, 16),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            GruTokenizerParams::new(1, 2, 50, true, 16),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            GruTokenizerParams::new(2, 2, 0, false, 16),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            GruTokenizerParams::new(2, 2, 50, false, 32),
            Err(UdpipeError::BinaryCodec(_))
        ));

        let valid = build_synthetic_gru(2, 2, 50, false, 16);
        let valid_bytes = valid.to_payload_bytes().unwrap();

        // Trailing byte
        let mut trailing = valid_bytes.clone();
        trailing.push(0x00);
        assert!(matches!(
            GruTokenizer::from_payload(2, &trailing),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Bad net_version (byte index 4 for v2: url(1)+seg(2)+allow(1)=4)
        let mut bad_net_ver = valid_bytes.clone();
        bad_net_ver[4] = 2;
        assert!(matches!(
            GruTokenizer::from_payload(2, &bad_net_ver),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Non-finite float in embedding
        let mut bad_nan = valid_bytes.clone();
        // Header for v2: 1 + 2 + 1 + 1 + 1 + 4(num_chars) + 4(first char) = 14
        bad_nan[14..18].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            GruTokenizer::from_payload(2, &bad_nan),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Invalid Unicode surrogate in embedding key (offset 10..14)
        let mut bad_scalar = valid_bytes.clone();
        bad_scalar[10..14].copy_from_slice(&0xD800_u32.to_le_bytes());
        assert!(matches!(
            GruTokenizer::from_payload(2, &bad_scalar),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Invalid category mask in unknown_chars (0 and bit 0/31 outside 1..=30)
        let mut params = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
        params.unknown_chars.insert(0, 'a');
        assert!(matches!(
            GruTokenizer::from_params(params),
            Err(UdpipeError::BinaryCodec(_))
        ));

        let mut params2 = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
        params2.unknown_chars.insert(1 << 31, 'a');
        assert!(matches!(
            GruTokenizer::from_params(params2),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }

    #[test]
    fn resolves_nfkd_ideographic_punctuation_unknown_chars_urls_and_sliding_windows() {
        let tok = build_synthetic_gru(2, 2, 12, false, 16);
        let mut reader = tok.new_tokenizer("ranges").unwrap();

        // U+3001 ('、') -> ',' (EOT); U+3002 ('。') -> '.' (EOS); ';' -> unknown_chars[Po] -> ',' (EOT)
        // URL https://example.org/a_(b) is tokenized as one span before '!'
        // Long sentence triggers segment=12 backoff sliding window.
        let text = "ab、cd;ef。https://example.org/a_(b)! abcdefghijklmnop qrstuv.";
        let sents = reader.read_sentences(text).unwrap();
        assert_eq!(sents.len(), 3);
        assert_eq!(
            sents[0]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec!["ab、", "cd;", "ef。"]
        );
        assert_eq!(
            sents[1]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec!["https://example.org/a_(b)", "!"]
        );
        assert_eq!(
            sents[2]
                .real_words()
                .iter()
                .map(|w| w.form.as_str())
                .collect::<Vec<_>>(),
            vec!["abcdefghijklmnop", "qrstuv."]
        );
    }

    #[test]
    fn preserves_internal_spaces_when_allow_spaces_is_enabled() {
        let tok = build_synthetic_gru(2, 0, 50, true, 16);
        let mut reader = tok.new_tokenizer("").unwrap();
        // With allow_spaces = true and default NO_SPLIT on ' ', "a b." becomes a single token
        // containing an internal space (normalized to single space by TokenizerInputFormat).
        let sents = reader.read_sentences("a  b.").unwrap();
        assert_eq!(sents.len(), 1);
        assert_eq!(sents[0].words.len(), 2);
        assert_eq!(sents[0].words[1].form, "a b.");
        assert_eq!(
            sents[0].words[1].misc,
            "SpacesInToken=a\\s\\sb.|SpaceAfter=No"
        );
    }
}
