//! `.udpipe` binary model container reader and tokenizer-only writer.
//!
//! Validates the top-level `morphodita_parsito` header (versions `1..=3`,
//! v2+ `0x7F 0x7F` sentinel), extracts Section 1 (tokenizer factory and
//! multiword splitter), and safely stops at the Section 1/2 boundary without
//! interpreting legacy MorphoDiTa tagger or Parsito parser weights.

// DD:DQ-17 — Implement UdpipeContainer header validator, Section 1 extractor, and safe legacy skip.
// DD:DQ-4 — Retain UDPipe 1 tokenizer and multiword splitter while excluding legacy tagger/parser.
// DD:DQ-8 — Load .udpipe tokenizer sections directly in pure Rust without external conversion.
// DD:term:udpipe-container — Define UdpipeContainer separating Section 1 from legacy sections.
// DD:F-1 — Reject invalid headers, unsupported versions, and unknown tokenizer IDs explicitly.

use std::fs;
use std::path::Path;

use crate::binary::{BinaryDecoder, BinaryEncoder, BinaryLimits};
use crate::error::{UdpipeError, UdpipeResult};
use crate::lzma::{LzmaLimits, compress_chunk_into, decompress_chunk};

/// Top-level model identifier magic string in `.udpipe` containers.
pub const UDPIPE_MODEL_MAGIC: &str = "morphodita_parsito";

/// Minimum supported `.udpipe` container format version.
pub const UDPIPE_VERSION_MIN: u8 = 1;

/// Maximum supported `.udpipe` container format version (`VERSION_LATEST = 3`).
pub const UDPIPE_VERSION_MAX: u8 = 3;

/// Mandatory two-byte sentinel present immediately after `version` for versions `>= 2`.
pub const UDPIPE_V2_SENTINEL: [u8; 2] = [0x7F, 0x7F];

/// Serialized `tokenizer_id` for the rule-based Czech/Slovak tokenizer.
pub const TOKENIZER_ID_CZECH: u8 = 0;

/// Serialized `tokenizer_id` reserved for English (rejected by `tokenizer_factory::load`).
pub const TOKENIZER_ID_ENGLISH: u8 = 1;

/// Serialized `tokenizer_id` for the rule-based generic tokenizer.
pub const TOKENIZER_ID_GENERIC: u8 = 2;

/// Serialized `tokenizer_id` for the neural GRU tokenizer.
pub const TOKENIZER_ID_GRU: u8 = 3;

/// Minimum supported GRU tokenizer payload version.
pub const GRU_TOKENIZER_VERSION_MIN: u8 = 1;

/// Maximum supported GRU tokenizer payload version.
pub const GRU_TOKENIZER_VERSION_MAX: u8 = 2;

/// Minimum supported multiword splitter payload version.
pub const MULTIWORD_SPLITTER_VERSION_MIN: u8 = 1;

/// Maximum supported multiword splitter payload version.
pub const MULTIWORD_SPLITTER_VERSION_MAX: u8 = 2;

/// Language selector stored inside a serialized Czech tokenizer factory (`tokenizer_id = 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CzechTokenizerLanguage {
    /// Czech abbreviation and tokenization rules (`0`).
    Czech = 0,
    /// Slovak abbreviation and tokenization rules (`1`).
    Slovak = 1,
}

impl CzechTokenizerLanguage {
    /// Decodes a `czech_tokenizer::tokenizer_language` byte (`0` or `1`).
    pub fn from_byte(byte: u8) -> UdpipeResult<Self> {
        match byte {
            0 => Ok(Self::Czech),
            1 => Ok(Self::Slovak),
            other => Err(UdpipeError::BinaryCodec(format!(
                "invalid Czech tokenizer language byte {other} (expected 0 for Czech or 1 for Slovak)"
            ))),
        }
    }

    /// Converts this language selector to its serialized byte representation.
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        self as u8
    }
}

// DD:DQ-14 — Mark TokenizerSection as #[non_exhaustive] for forward format evolution.
// DD:DQ-19 — Define 3 empirical TokenizerSection variants and reject English, unknown IDs, and out-of-range versions.
/// Extracted tokenizer factory section from a `.udpipe` container.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerSection {
    /// Rule-based Czech/Slovak tokenizer (`tokenizer_id = 0`).
    Czech {
        /// Language selector (`Czech` or `Slovak`).
        language: CzechTokenizerLanguage,
        /// Tokenizer rule version byte.
        version: u8,
    },
    /// Rule-based generic tokenizer (`tokenizer_id = 2`).
    Generic {
        /// Tokenizer rule version byte.
        version: u8,
    },
    /// Neural GRU tokenizer (`tokenizer_id = 3`) with decompressed payload bytes.
    Gru {
        /// GRU tokenizer payload version (`1..=2`).
        version: u8,
        /// Decompressed `binary_decoder` payload for `udpipe-resf-tokenizer`.
        payload: Vec<u8>,
    },
}

// DD:DQ-14 — Mark MultiwordSplitterSection as #[non_exhaustive] for forward format evolution.
/// Extracted multiword token splitter section from a `.udpipe` container.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiwordSplitterSection {
    /// Multiword splitter serialization version (`1..=2`).
    pub version: u8,
    /// Decompressed `binary_decoder` payload containing full and suffix rules.
    pub payload: Vec<u8>,
}

impl MultiwordSplitterSection {
    /// Creates a validated [`MultiwordSplitterSection`] (`version` in `1..=2`).
    pub fn new(version: u8, payload: Vec<u8>) -> UdpipeResult<Self> {
        validate_mwt_version(version)?;
        Ok(Self { version, payload })
    }
}

// DD:DQ-14 — Mark LegacySectionSummary as #[non_exhaustive] for forward diagnostics evolution.
// DD:DQ-19 — Count remaining_bytes as total bytes after Section 1 including peeked num_taggers.
/// Diagnostic summary of unparsed legacy tagger/parser bytes following Section 1.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LegacySectionSummary {
    /// First byte immediately following Section 1 (`num_taggers`), if at least 1 byte remains.
    pub num_taggers: Option<u8>,
    /// Total unconsumed bytes remaining immediately after Section 1 (including `num_taggers`).
    pub remaining_bytes: usize,
}

// DD:DQ-14 — Mark UdpipeContainer as #[non_exhaustive] for forward container evolution.
/// Parsed `.udpipe` container header, Section 1 payloads, and legacy tail metadata.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UdpipeContainer {
    /// Top-level model magic string (`"morphodita_parsito"`).
    pub model_name: String,
    /// Container format version (`1..=3`).
    pub version: u8,
    /// Extracted tokenizer section, or `None` when `has_tokenizer == 0`.
    pub tokenizer: Option<TokenizerSection>,
    /// Extracted multiword splitter section, present whenever [`Self::tokenizer`] is `Some`.
    pub multiword_splitter: Option<MultiwordSplitterSection>,
    /// Unparsed legacy tagger/parser tail diagnostics immediately after Section 1.
    pub legacy: LegacySectionSummary,
}

impl UdpipeContainer {
    /// Constructs a validated tokenizer-only [`UdpipeContainer`] ready for encoding.
    ///
    /// Sets `model_name` to [`UDPIPE_MODEL_MAGIC`] and `legacy` to
    /// `LegacySectionSummary { num_taggers: Some(0), remaining_bytes: 2 }`.
    pub fn new_tokenizer_only(
        version: u8,
        tokenizer: Option<TokenizerSection>,
        multiword_splitter: Option<MultiwordSplitterSection>,
    ) -> UdpipeResult<Self> {
        validate_container_version(version)?;
        validate_section_pair(tokenizer.as_ref(), multiword_splitter.as_ref())?;
        Ok(Self {
            model_name: UDPIPE_MODEL_MAGIC.to_string(),
            version,
            tokenizer,
            multiword_splitter,
            legacy: LegacySectionSummary {
                num_taggers: Some(0),
                remaining_bytes: 2,
            },
        })
    }

    /// Parses a `.udpipe` container from `bytes` using default binary and LZMA limits.
    pub fn from_bytes(bytes: &[u8]) -> UdpipeResult<Self> {
        Self::from_bytes_with_limits(bytes, BinaryLimits::default(), LzmaLimits::default())
    }

    /// Parses a `.udpipe` container from `bytes` with explicit `binary_limits` and `lzma_limits`.
    pub fn from_bytes_with_limits(
        bytes: &[u8],
        binary_limits: BinaryLimits,
        lzma_limits: LzmaLimits,
    ) -> UdpipeResult<Self> {
        let mut decoder = BinaryDecoder::with_limits(bytes, binary_limits);

        // Model name: single length byte + raw ASCII magic ("morphodita_parsito")
        let name_len = usize::from(decoder.next_u8()?);
        let name_bytes = decoder.next_bytes(name_len)?;
        if name_bytes != UDPIPE_MODEL_MAGIC.as_bytes() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported .udpipe model magic (length {name_len}; expected '{UDPIPE_MODEL_MAGIC}')"
            )));
        }

        // Model version (1..=3) and v2+ sentinel (0x7F, 0x7F)
        let version = decoder.next_u8()?;
        validate_container_version(version)?;
        if version >= 2 {
            let s0 = decoder.next_u8()?;
            let s1 = decoder.next_u8()?;
            if [s0, s1] != UDPIPE_V2_SENTINEL {
                return Err(UdpipeError::BinaryCodec(format!(
                    "invalid .udpipe v{version} sentinel: expected {:02X?}, found [{s0:02X}, {s1:02X}]",
                    UDPIPE_V2_SENTINEL
                )));
            }
        }

        // Section 1: tokenizer_factory + multiword_splitter
        let has_tokenizer = decoder.next_u8()?;
        let (tokenizer, multiword_splitter) = if has_tokenizer == 0 {
            (None, None)
        } else {
            let tok = decode_tokenizer_section(&mut decoder, lzma_limits)?;
            let mwt = decode_multiword_splitter(&mut decoder, lzma_limits)?;
            (Some(tok), Some(mwt))
        };

        // Section 1/2 boundary: record remaining legacy bytes without decoding taggers/parser
        let remaining_bytes = decoder.remaining();
        let num_taggers = decoder.remaining_slice().first().copied();
        let legacy = LegacySectionSummary {
            num_taggers,
            remaining_bytes,
        };

        Ok(Self {
            model_name: UDPIPE_MODEL_MAGIC.to_string(),
            version,
            tokenizer,
            multiword_splitter,
            legacy,
        })
    }

    /// Reads and parses a `.udpipe` container file from `path`.
    pub fn from_file(path: impl AsRef<Path>) -> UdpipeResult<Self> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))?;
        Self::from_bytes(&bytes)
    }

    /// Serializes this container as a tokenizer-only `.udpipe` binary (`num_taggers = 0`, `has_parser = 0`).
    pub fn to_tokenizer_only_bytes(&self) -> UdpipeResult<Vec<u8>> {
        if self.model_name != UDPIPE_MODEL_MAGIC {
            return Err(UdpipeError::BinaryCodec(format!(
                "cannot encode unsupported model_name '{}': expected '{UDPIPE_MODEL_MAGIC}'",
                self.model_name
            )));
        }
        validate_container_version(self.version)?;
        validate_section_pair(self.tokenizer.as_ref(), self.multiword_splitter.as_ref())?;

        let mut enc = BinaryEncoder::with_capacity(256);
        enc.add_u8(UDPIPE_MODEL_MAGIC.len() as u8);
        enc.add_bytes(UDPIPE_MODEL_MAGIC.as_bytes());
        enc.add_u8(self.version);
        if self.version >= 2 {
            enc.add_bytes(&UDPIPE_V2_SENTINEL);
        }

        match (&self.tokenizer, &self.multiword_splitter) {
            (None, None) => {
                enc.add_u8(0);
            }
            (Some(tok), Some(mwt)) => {
                enc.add_u8(1);
                encode_tokenizer_section(&mut enc, tok)?;
                enc.add_u8(mwt.version);
                compress_chunk_into(&mut enc, &mwt.payload)?;
            }
            _ => {
                return Err(UdpipeError::BinaryCodec(
                    "tokenizer and multiword_splitter must either both be Some or both be None"
                        .to_string(),
                ));
            }
        }

        // Legacy Section 2 (num_taggers = 0) and Section 3 (has_parser = 0)
        enc.add_u8(0);
        enc.add_u8(0);
        Ok(enc.into_bytes())
    }
}

fn validate_container_version(version: u8) -> UdpipeResult<()> {
    if !(UDPIPE_VERSION_MIN..=UDPIPE_VERSION_MAX).contains(&version) {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported .udpipe version {version} (supported range: {UDPIPE_VERSION_MIN}..={UDPIPE_VERSION_MAX})"
        )));
    }
    Ok(())
}

fn validate_gru_version(version: u8) -> UdpipeResult<()> {
    if !(GRU_TOKENIZER_VERSION_MIN..=GRU_TOKENIZER_VERSION_MAX).contains(&version) {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported GRU tokenizer version {version} (supported range: {GRU_TOKENIZER_VERSION_MIN}..={GRU_TOKENIZER_VERSION_MAX})"
        )));
    }
    Ok(())
}

fn validate_mwt_version(version: u8) -> UdpipeResult<()> {
    if !(MULTIWORD_SPLITTER_VERSION_MIN..=MULTIWORD_SPLITTER_VERSION_MAX).contains(&version) {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported multiword splitter version {version} (supported range: {MULTIWORD_SPLITTER_VERSION_MIN}..={MULTIWORD_SPLITTER_VERSION_MAX})"
        )));
    }
    Ok(())
}

fn validate_section_pair(
    tokenizer: Option<&TokenizerSection>,
    multiword_splitter: Option<&MultiwordSplitterSection>,
) -> UdpipeResult<()> {
    match (tokenizer, multiword_splitter) {
        (None, None) => Ok(()),
        (Some(tok), Some(mwt)) => {
            if let TokenizerSection::Gru { version, .. } = tok {
                validate_gru_version(*version)?;
            }
            validate_mwt_version(mwt.version)?;
            Ok(())
        }
        _ => Err(UdpipeError::BinaryCodec(
            "tokenizer and multiword_splitter must either both be present or both be absent"
                .to_string(),
        )),
    }
}

fn decode_tokenizer_section(
    decoder: &mut BinaryDecoder<'_>,
    lzma_limits: LzmaLimits,
) -> UdpipeResult<TokenizerSection> {
    let tokenizer_id = decoder.next_u8()?;
    match tokenizer_id {
        TOKENIZER_ID_CZECH => {
            let language = CzechTokenizerLanguage::from_byte(decoder.next_u8()?)?;
            let version = decoder.next_u8()?;
            Ok(TokenizerSection::Czech { language, version })
        }
        TOKENIZER_ID_ENGLISH => Err(UdpipeError::BinaryCodec(
            "serialized English tokenizer (tokenizer_id = 1) is unsupported in .udpipe containers"
                .to_string(),
        )),
        TOKENIZER_ID_GENERIC => {
            let version = decoder.next_u8()?;
            Ok(TokenizerSection::Generic { version })
        }
        TOKENIZER_ID_GRU => {
            let version = decoder.next_u8()?;
            validate_gru_version(version)?;
            let payload = decompress_chunk(decoder, lzma_limits)?;
            Ok(TokenizerSection::Gru { version, payload })
        }
        other => Err(UdpipeError::BinaryCodec(format!(
            "unknown .udpipe tokenizer_id {other}"
        ))),
    }
}

fn encode_tokenizer_section(
    enc: &mut BinaryEncoder,
    tokenizer: &TokenizerSection,
) -> UdpipeResult<()> {
    match tokenizer {
        TokenizerSection::Czech { language, version } => {
            enc.add_u8(TOKENIZER_ID_CZECH);
            enc.add_u8(language.to_byte());
            enc.add_u8(*version);
        }
        TokenizerSection::Generic { version } => {
            enc.add_u8(TOKENIZER_ID_GENERIC);
            enc.add_u8(*version);
        }
        TokenizerSection::Gru { version, payload } => {
            validate_gru_version(*version)?;
            enc.add_u8(TOKENIZER_ID_GRU);
            enc.add_u8(*version);
            compress_chunk_into(enc, payload)?;
        }
    }
    Ok(())
}

fn decode_multiword_splitter(
    decoder: &mut BinaryDecoder<'_>,
    lzma_limits: LzmaLimits,
) -> UdpipeResult<MultiwordSplitterSection> {
    let version = decoder.next_u8()?;
    validate_mwt_version(version)?;
    let payload = decompress_chunk(decoder, lzma_limits)?;
    Ok(MultiwordSplitterSection { version, payload })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn round_trips_versions_1_to_3_without_tokenizer_and_with_rule_and_gru_tokenizers() {
        // Version 1, no tokenizer (no v2 sentinel)
        let v1_empty = UdpipeContainer::new_tokenizer_only(1, None, None).unwrap();
        let v1_bytes = v1_empty.to_tokenizer_only_bytes().unwrap();
        // 1 (len) + 18 (magic) + 1 (ver=1) + 1 (has_tok=0) + 2 (legacy 0,0) = 23 bytes
        assert_eq!(v1_bytes.len(), 23);
        let parsed_v1 = UdpipeContainer::from_bytes(&v1_bytes).unwrap();
        assert_eq!(parsed_v1, v1_empty);
        assert_eq!(parsed_v1.legacy.num_taggers, Some(0));
        assert_eq!(parsed_v1.legacy.remaining_bytes, 2);

        // Version 2, Czech/Slovak tokenizer + MWT
        let mwt =
            MultiwordSplitterSection::new(2, b"\x00\x00\x00\x00\x00\x00\x00\x00".to_vec()).unwrap();
        let v2_czech = UdpipeContainer::new_tokenizer_only(
            2,
            Some(TokenizerSection::Czech {
                language: CzechTokenizerLanguage::Slovak,
                version: 2,
            }),
            Some(mwt.clone()),
        )
        .unwrap();
        let v2_bytes = v2_czech.to_tokenizer_only_bytes().unwrap();
        assert_eq!(&v2_bytes[20..22], &UDPIPE_V2_SENTINEL);
        assert_eq!(UdpipeContainer::from_bytes(&v2_bytes).unwrap(), v2_czech);

        // Version 3, Generic tokenizer + MWT
        let v3_generic = UdpipeContainer::new_tokenizer_only(
            3,
            Some(TokenizerSection::Generic { version: 2 }),
            Some(mwt.clone()),
        )
        .unwrap();
        let v3_gen_bytes = v3_generic.to_tokenizer_only_bytes().unwrap();
        assert_eq!(
            UdpipeContainer::from_bytes(&v3_gen_bytes).unwrap(),
            v3_generic
        );

        // Version 3, GRU tokenizer + MWT compressed chunks
        let gru_payload = b"\x02\x32\x00\x01GRU_WEIGHTS_DEMO_PAYLOAD_REPEATED_REPEATED".to_vec();
        let v3_gru = UdpipeContainer::new_tokenizer_only(
            3,
            Some(TokenizerSection::Gru {
                version: 2,
                payload: gru_payload,
            }),
            Some(mwt),
        )
        .unwrap();
        let v3_gru_bytes = v3_gru.to_tokenizer_only_bytes().unwrap();
        let parsed_gru = UdpipeContainer::from_bytes(&v3_gru_bytes).unwrap();
        assert_eq!(parsed_gru, v3_gru);
        assert_eq!(parsed_gru.legacy.num_taggers, Some(0));
        assert_eq!(parsed_gru.legacy.remaining_bytes, 2);
    }

    #[test]
    fn skips_legacy_tagger_and_parser_bytes_and_reports_exact_diagnostics() {
        let mwt = MultiwordSplitterSection::new(2, vec![0; 8]).unwrap();
        let base = UdpipeContainer::new_tokenizer_only(
            3,
            Some(TokenizerSection::Gru {
                version: 2,
                payload: b"tokenizer-payload".to_vec(),
            }),
            Some(mwt),
        )
        .unwrap();
        let mut bytes = base.to_tokenizer_only_bytes().unwrap();
        // Strip the default [0x00, 0x00] legacy tail and append arbitrary legacy tagger/parser bytes
        bytes.truncate(bytes.len() - 2);
        let legacy_tail = [2u8, 0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33];
        bytes.extend_from_slice(&legacy_tail);

        let parsed = UdpipeContainer::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.tokenizer, base.tokenizer);
        assert_eq!(parsed.multiword_splitter, base.multiword_splitter);
        assert_eq!(parsed.legacy.num_taggers, Some(2));
        assert_eq!(parsed.legacy.remaining_bytes, legacy_tail.len());

        // Zero trailing bytes after Section 1 -> num_taggers = None, remaining_bytes = 0
        bytes.truncate(bytes.len() - legacy_tail.len());
        let no_tail = UdpipeContainer::from_bytes(&bytes).unwrap();
        assert_eq!(no_tail.legacy.num_taggers, None);
        assert_eq!(no_tail.legacy.remaining_bytes, 0);
    }

    #[test]
    fn rejects_invalid_magic_versions_sentinels_and_tokenizer_ids() {
        let base = UdpipeContainer::new_tokenizer_only(3, None, None)
            .unwrap()
            .to_tokenizer_only_bytes()
            .unwrap();

        // Wrong magic string
        let mut bad_magic = base.clone();
        bad_magic[1] = b'X';
        assert!(matches!(
            UdpipeContainer::from_bytes(&bad_magic),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Unsupported versions 0 and 4
        for bad_ver in [0u8, 4u8] {
            let mut bad = base.clone();
            bad[19] = bad_ver;
            assert!(matches!(
                UdpipeContainer::from_bytes(&bad),
                Err(UdpipeError::BinaryCodec(_))
            ));
        }

        // Bad v2+ sentinel
        let mut bad_sentinel = base.clone();
        bad_sentinel[20] = 0x7E;
        assert!(matches!(
            UdpipeContainer::from_bytes(&bad_sentinel),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Unsupported tokenizer_id = 1 (ENGLISH) and unknown tokenizer_id = 4
        for bad_tok_id in [TOKENIZER_ID_ENGLISH, 4u8] {
            let mut enc = BinaryEncoder::new();
            enc.add_u8(UDPIPE_MODEL_MAGIC.len() as u8);
            enc.add_bytes(UDPIPE_MODEL_MAGIC.as_bytes());
            enc.add_u8(3);
            enc.add_bytes(&UDPIPE_V2_SENTINEL);
            enc.add_u8(1); // has_tokenizer
            enc.add_u8(bad_tok_id);
            assert!(matches!(
                UdpipeContainer::from_bytes(enc.as_bytes()),
                Err(UdpipeError::BinaryCodec(_))
            ));
        }

        // Invalid Czech language byte (2)
        let mut bad_czech = BinaryEncoder::new();
        bad_czech.add_u8(UDPIPE_MODEL_MAGIC.len() as u8);
        bad_czech.add_bytes(UDPIPE_MODEL_MAGIC.as_bytes());
        bad_czech.add_u8(3);
        bad_czech.add_bytes(&UDPIPE_V2_SENTINEL);
        bad_czech.add_u8(1);
        bad_czech.add_u8(TOKENIZER_ID_CZECH);
        bad_czech.add_u8(2); // invalid language
        bad_czech.add_u8(2); // version
        assert!(matches!(
            UdpipeContainer::from_bytes(bad_czech.as_bytes()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Invalid GRU version (3) and invalid MWT version (0, 3)
        assert!(matches!(
            UdpipeContainer::new_tokenizer_only(
                3,
                Some(TokenizerSection::Gru {
                    version: 3,
                    payload: Vec::new()
                }),
                Some(MultiwordSplitterSection::new(2, Vec::new()).unwrap())
            ),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            MultiwordSplitterSection::new(0, Vec::new()),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            MultiwordSplitterSection::new(3, Vec::new()),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }

    #[test]
    fn from_file_round_trips_and_propagates_io_path_on_missing_file() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "udpipe_container_{}_{}.udpipe",
            std::process::id(),
            nanos
        ));

        let container = UdpipeContainer::new_tokenizer_only(
            3,
            Some(TokenizerSection::Generic { version: 2 }),
            Some(MultiwordSplitterSection::new(2, vec![0; 8]).unwrap()),
        )
        .unwrap();
        let raw = container.to_tokenizer_only_bytes().unwrap();
        fs::write(&path, &raw).unwrap();
        let loaded = UdpipeContainer::from_file(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(loaded, container);

        let missing_err = UdpipeContainer::from_file(&path).unwrap_err();
        assert!(matches!(missing_err, UdpipeError::Io { path: Some(_), .. }));
    }
}
