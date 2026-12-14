//! Pure-Rust multiword token splitter (`MultiwordSplitter`) and binary payload codec.
//!
//! Implements UDPipe 1's `multiword_splitter` (versions `1..=2`): byte-reversed
//! `full_rules` and `suffix_rules` lookup tables, UTF-8 scalar-aligned prefix
//! recovery, `UPPER_ALL`/`UPPER_FIRST`/`UPPER_OTHER` casing restoration, and
//! [`MultiwordExpander`] integration with [`crate::TokenizerInputFormat`].

// DD:DQ-14 — Mark MultiwordSplitter #[non_exhaustive] and keep it pure safe Rust.
// DD:DQ-30 — Implement MultiwordExpander to plug directly into TokenizerInputFormat.
// DD:DQ-36 — Implement deterministic BTreeMap MultiwordSplitter decoder, encoder, and casing restoration.
// DD:DQ-39 — Enforce byte-reversed BTreeMap keys, UTF-8-aligned prefix slicing, BinaryCodec UTF-8 mapping, and word_count >= 1 parity.
// DD:F-1 — Reject out-of-range versions, zero word counts, invalid UTF-8, and trailing bytes as BinaryCodec.

use std::collections::BTreeMap;

use udpipe_resf_core::{MultiwordToken, Sentence};
use udpipe_resf_infra::container::{
    MULTIWORD_SPLITTER_VERSION_MAX, MULTIWORD_SPLITTER_VERSION_MIN, MultiwordSplitterSection,
};
use udpipe_resf_infra::unicode::{
    CategoryMask, category_mask, to_lowercase, to_lowercase_char, to_uppercase, to_uppercase_char,
    validate_utf8,
};
use udpipe_resf_infra::{BinaryDecoder, BinaryEncoder, UdpipeError, UdpipeResult};

use crate::raw::MultiwordExpander;

const NON_LUT_LETTER_BITS: u32 = CategoryMask::L.bits() & !CategoryMask::LUT.bits();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenCasing {
    FirstUpper,
    AllUpper,
    Other,
}

/// Pure-Rust deterministic multiword token splitter (`udpipe_resf::multiword_splitter`).
///
/// Decodes `.udpipe` `MultiwordSplitterSection` payloads (versions `1..=2`) and
/// implements [`MultiwordExpander`] (`Send + Sync`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiwordSplitter {
    version: u8,
    /// Full-form rules keyed by UTF-8 byte-reversed lowercased surface token.
    full_rules: BTreeMap<Vec<u8>, Vec<String>>,
    /// Suffix rules (version >= 2) keyed by UTF-8 byte-reversed suffix, plus empty
    /// marker vectors for every non-empty proper prefix of each reversed suffix.
    suffix_rules: BTreeMap<Vec<u8>, Vec<String>>,
}

impl MultiwordSplitter {
    /// Constructs a validated [`MultiwordSplitter`] from forward UTF-8 rule maps.
    ///
    /// - `version` must be in `1..=2`.
    /// - `suffix_rules` must be empty when `version == 1`.
    /// - Every rule must contain `1..=255` expanded words.
    pub fn new(
        version: u8,
        full_rules: BTreeMap<String, Vec<String>>,
        suffix_rules: BTreeMap<String, Vec<String>>,
    ) -> UdpipeResult<Self> {
        validate_mwt_version(version)?;
        if version == 1 && !suffix_rules.is_empty() {
            return Err(UdpipeError::BinaryCodec(
                "multiword splitter version 1 does not support suffix_rules".to_string(),
            ));
        }

        let mut rev_full = BTreeMap::new();
        for (key, words) in full_rules {
            validate_word_list(&words, "full_rule")?;
            let mut rev_key = key.into_bytes();
            rev_key.reverse();
            rev_full.insert(rev_key, words);
        }

        let mut rev_suffix: BTreeMap<Vec<u8>, Vec<String>> = BTreeMap::new();
        for (key, words) in suffix_rules {
            validate_word_list(&words, "suffix_rule")?;
            let mut rev_key = key.into_bytes();
            rev_key.reverse();
            insert_suffix_rule(&mut rev_suffix, rev_key, words);
        }

        Ok(Self {
            version,
            full_rules: rev_full,
            suffix_rules: rev_suffix,
        })
    }

    /// Decodes a [`MultiwordSplitter`] from a decompressed `.udpipe` payload and format `version` (`1..=2`).
    pub fn from_payload(version: u8, payload: &[u8]) -> UdpipeResult<Self> {
        validate_mwt_version(version)?;
        let mut decoder = BinaryDecoder::new(payload);

        let full_count = read_rule_count(&mut decoder, "full_rules")?;
        let mut full_rules = BTreeMap::new();
        for _ in 0..full_count {
            let mut rev_key = read_utf8_string(&mut decoder)?.into_bytes();
            rev_key.reverse();
            let words = read_rule_words(&mut decoder, "full_rule")?;
            full_rules.insert(rev_key, words);
        }

        let mut suffix_rules = BTreeMap::new();
        if version >= 2 {
            let suffix_count = read_rule_count(&mut decoder, "suffix_rules")?;
            for _ in 0..suffix_count {
                let mut rev_key = read_utf8_string(&mut decoder)?.into_bytes();
                rev_key.reverse();
                let words = read_rule_words(&mut decoder, "suffix_rule")?;
                insert_suffix_rule(&mut suffix_rules, rev_key, words);
            }
        }

        if !decoder.is_end() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unexpected {} trailing byte(s) after multiword splitter payload",
                decoder.remaining()
            )));
        }

        Ok(Self {
            version,
            full_rules,
            suffix_rules,
        })
    }

    /// Constructs a [`MultiwordSplitter`] from a decoded `.udpipe` [`MultiwordSplitterSection`].
    pub fn from_section(section: &MultiwordSplitterSection) -> UdpipeResult<Self> {
        Self::from_payload(section.version, &section.payload)
    }

    /// Serializes this [`MultiwordSplitter`] into an uncompressed `.udpipe` payload byte buffer.
    pub fn to_payload_bytes(&self) -> UdpipeResult<Vec<u8>> {
        validate_mwt_version(self.version)?;
        let mut enc = BinaryEncoder::with_capacity(64);

        let mut forward_full: Vec<(Vec<u8>, &[String])> = self
            .full_rules
            .iter()
            .map(|(rev_k, words)| {
                let mut fwd = rev_k.clone();
                fwd.reverse();
                (fwd, words.as_slice())
            })
            .collect();
        forward_full.sort_by(|a, b| a.0.cmp(&b.0));

        let full_count = u32::try_from(forward_full.len()).map_err(|_| {
            UdpipeError::BinaryCodec(format!(
                "multiword splitter full_rules count {} exceeds u32::MAX",
                forward_full.len()
            ))
        })?;
        enc.add_u32(full_count);
        for (fwd_key, words) in forward_full {
            validate_word_list(words, "full_rule")?;
            enc.add_str_bytes(&fwd_key)?;
            enc.add_u8(words.len() as u8);
            for word in words {
                enc.add_str(word)?;
            }
        }

        if self.version >= 2 {
            let mut forward_suffix: Vec<(Vec<u8>, &[String])> = self
                .suffix_rules
                .iter()
                .filter(|(_, words)| !words.is_empty())
                .map(|(rev_k, words)| {
                    let mut fwd = rev_k.clone();
                    fwd.reverse();
                    (fwd, words.as_slice())
                })
                .collect();
            forward_suffix.sort_by(|a, b| a.0.cmp(&b.0));

            let suffix_count = u32::try_from(forward_suffix.len()).map_err(|_| {
                UdpipeError::BinaryCodec(format!(
                    "multiword splitter suffix_rules count {} exceeds u32::MAX",
                    forward_suffix.len()
                ))
            })?;
            enc.add_u32(suffix_count);
            for (fwd_key, words) in forward_suffix {
                validate_word_list(words, "suffix_rule")?;
                enc.add_str_bytes(&fwd_key)?;
                enc.add_u8(words.len() as u8);
                for word in words {
                    enc.add_str(word)?;
                }
            }
        }

        Ok(enc.into_bytes())
    }

    /// Returns the serialized multiword splitter format version (`1` or `2`).
    #[must_use]
    pub const fn version(&self) -> u8 {
        self.version
    }

    /// Returns the number of full-form expansion rules.
    #[must_use]
    pub fn full_rules_len(&self) -> usize {
        self.full_rules.len()
    }

    /// Returns the number of active suffix expansion rules (excluding prefix markers).
    #[must_use]
    pub fn suffix_rules_len(&self) -> usize {
        self.suffix_rules
            .values()
            .filter(|words| !words.is_empty())
            .count()
    }

    /// Returns `true` if neither `full_rules` nor `suffix_rules` contains any expansion rules.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.full_rules.is_empty() && self.suffix_rules_len() == 0
    }
}

impl MultiwordExpander for MultiwordSplitter {
    fn append_token(&self, form: &str, misc: &str, sentence: &mut Sentence) -> UdpipeResult<()> {
        let mut buffer = to_lowercase(form).into_bytes();
        buffer.reverse();

        let mut matched: Option<&[String]> = self.full_rules.get(&buffer).map(Vec::as_slice);
        let mut prefix_len = 0usize;

        if matched.is_none() {
            if self.version >= 2 {
                let mut suffix = Vec::with_capacity(buffer.len());
                while suffix.len() + 1 < buffer.len() {
                    suffix.push(buffer[suffix.len()]);
                    let Some(words) = self.suffix_rules.get(&suffix) else {
                        break;
                    };
                    if !words.is_empty() {
                        matched = Some(words.as_slice());
                        prefix_len = buffer.len() - suffix.len();
                    }
                }
            }

            if prefix_len == 0 {
                sentence.add_word(form).misc = misc.to_string();
                return Ok(());
            }
        }

        let Some(words) = matched else {
            sentence.add_word(form).misc = misc.to_string();
            return Ok(());
        };
        if words.is_empty() {
            sentence.add_word(form).misc = misc.to_string();
            return Ok(());
        }

        let casing = detect_casing(form);

        let id_first = sentence.words.len();
        let id_last = id_first + words.len() - 1;
        sentence
            .multiword_tokens
            .push(MultiwordToken::new(id_first, id_last, form, misc));

        let mut word0 = String::new();
        if prefix_len > 0 {
            // prefix_len is measured in UTF-8 bytes of lowercased scalars; walk original
            // scalars so the slice always lands on a valid UTF-8 boundary of `form`.
            let mut lc_bytes = 0usize;
            let mut orig_prefix_end = 0usize;
            for (byte_idx, ch) in form.char_indices() {
                if lc_bytes >= prefix_len {
                    break;
                }
                lc_bytes += to_lowercase_char(ch).len_utf8();
                orig_prefix_end = byte_idx + ch.len_utf8();
            }
            word0.push_str(&form[..orig_prefix_end]);
        }

        for ch in words[0].chars() {
            let mapped = if casing == TokenCasing::AllUpper
                || (casing == TokenCasing::FirstUpper && word0.is_empty())
            {
                to_uppercase_char(ch)
            } else {
                ch
            };
            word0.push(mapped);
        }
        sentence.add_word(word0);

        for word in &words[1..] {
            if casing == TokenCasing::AllUpper {
                sentence.add_word(to_uppercase(word));
            } else {
                sentence.add_word(word.as_str());
            }
        }

        Ok(())
    }
}

fn detect_casing(form: &str) -> TokenCasing {
    let mut casing = TokenCasing::Other;
    if let Some(first_ch) = form.chars().next()
        && category_mask(first_ch).intersects(CategoryMask::LUT)
    {
        casing = TokenCasing::AllUpper;
        for ch in form.chars() {
            if (category_mask(ch).bits() & NON_LUT_LETTER_BITS) != 0 {
                casing = TokenCasing::FirstUpper;
                break;
            }
        }
    }
    casing
}

fn insert_suffix_rule(
    suffix_rules: &mut BTreeMap<Vec<u8>, Vec<String>>,
    rev_key: Vec<u8>,
    words: Vec<String>,
) {
    let mut prefix = rev_key.clone();
    suffix_rules.insert(rev_key, words);
    while prefix.len() > 1 {
        prefix.pop();
        suffix_rules.entry(prefix.clone()).or_default();
    }
}

fn validate_mwt_version(version: u8) -> UdpipeResult<()> {
    if !(MULTIWORD_SPLITTER_VERSION_MIN..=MULTIWORD_SPLITTER_VERSION_MAX).contains(&version) {
        return Err(UdpipeError::BinaryCodec(format!(
            "unsupported multiword splitter version {version} (expected {MULTIWORD_SPLITTER_VERSION_MIN}..={MULTIWORD_SPLITTER_VERSION_MAX})"
        )));
    }
    Ok(())
}

fn validate_word_list(words: &[String], label: &str) -> UdpipeResult<()> {
    if words.is_empty() {
        return Err(UdpipeError::BinaryCodec(format!(
            "multiword splitter {label} must expand to at least 1 word"
        )));
    }
    if words.len() > usize::from(u8::MAX) {
        return Err(UdpipeError::BinaryCodec(format!(
            "multiword splitter {label} word count {} exceeds u8::MAX (255)",
            words.len()
        )));
    }
    Ok(())
}

fn read_rule_count(decoder: &mut BinaryDecoder<'_>, label: &str) -> UdpipeResult<usize> {
    let count = usize::try_from(decoder.next_u32()?).map_err(|_| {
        UdpipeError::BinaryCodec(format!("multiword splitter {label} count overflows usize"))
    })?;
    // Each rule occupies at least 2 bytes (1-byte key length + 1-byte word count).
    let min_bytes = count.checked_mul(2).ok_or_else(|| {
        UdpipeError::BinaryCodec(format!(
            "multiword splitter {label} count {count} overflows byte size check"
        ))
    })?;
    if min_bytes > decoder.limits().max_collection_bytes {
        return Err(UdpipeError::BinaryCodec(format!(
            "multiword splitter {label} minimum size {min_bytes} exceeds collection limit {}",
            decoder.limits().max_collection_bytes
        )));
    }
    if min_bytes > decoder.remaining() {
        return Err(UdpipeError::BinaryCodec(format!(
            "truncated multiword splitter {label}: needed at least {min_bytes} bytes, {} remaining",
            decoder.remaining()
        )));
    }
    Ok(count)
}

fn read_utf8_string(decoder: &mut BinaryDecoder<'_>) -> UdpipeResult<String> {
    let bytes = decoder.next_str_bytes()?;
    let s = validate_utf8(bytes).map_err(|err| {
        UdpipeError::BinaryCodec(format!(
            "invalid UTF-8 in multiword splitter payload: {err}"
        ))
    })?;
    Ok(s.to_string())
}

fn read_rule_words(decoder: &mut BinaryDecoder<'_>, label: &str) -> UdpipeResult<Vec<String>> {
    let word_count = usize::from(decoder.next_u8()?);
    if word_count == 0 {
        return Err(UdpipeError::BinaryCodec(format!(
            "multiword splitter {label} has invalid word_count == 0"
        )));
    }
    let mut words = Vec::with_capacity(word_count);
    for _ in 0..word_count {
        words.push(read_utf8_string(decoder)?);
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_v1_and_v2_payloads_and_sections() {
        let mut full = BTreeMap::new();
        full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
        full.insert(
            "abych".to_string(),
            vec!["aby".to_string(), "bych".to_string()],
        );

        let v1 = MultiwordSplitter::new(1, full.clone(), BTreeMap::new()).unwrap();
        let v1_bytes = v1.to_payload_bytes().unwrap();
        let v1_dec = MultiwordSplitter::from_payload(1, &v1_bytes).unwrap();
        assert_eq!(v1_dec, v1);
        assert_eq!(v1_dec.version(), 1);
        assert_eq!(v1_dec.full_rules_len(), 2);
        assert_eq!(v1_dec.suffix_rules_len(), 0);
        assert!(!v1_dec.is_empty());

        let mut suffix = BTreeMap::new();
        suffix.insert("lo".to_string(), vec!["".to_string(), "lo".to_string()]);
        suffix.insert(
            "melo".to_string(),
            vec!["".to_string(), "me".to_string(), "lo".to_string()],
        );

        let v2 = MultiwordSplitter::new(2, full, suffix).unwrap();
        let v2_bytes = v2.to_payload_bytes().unwrap();
        let sec = MultiwordSplitterSection::new(2, v2_bytes.clone()).unwrap();
        let v2_dec = MultiwordSplitter::from_section(&sec).unwrap();
        assert_eq!(v2_dec, v2);
        assert_eq!(v2_dec.full_rules_len(), 2);
        assert_eq!(v2_dec.suffix_rules_len(), 2);
        assert_eq!(v2_dec.to_payload_bytes().unwrap(), v2_bytes);

        let empty = MultiwordSplitter::new(2, BTreeMap::new(), BTreeMap::new()).unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn rejects_invalid_versions_word_counts_utf8_and_trailing_bytes() {
        // Out-of-range version and v1 with suffix_rules
        assert!(matches!(
            MultiwordSplitter::new(0, BTreeMap::new(), BTreeMap::new()),
            Err(UdpipeError::BinaryCodec(_))
        ));
        assert!(matches!(
            MultiwordSplitter::new(3, BTreeMap::new(), BTreeMap::new()),
            Err(UdpipeError::BinaryCodec(_))
        ));
        let mut sfx = BTreeMap::new();
        sfx.insert("lo".to_string(), vec!["".to_string(), "lo".to_string()]);
        assert!(matches!(
            MultiwordSplitter::new(1, BTreeMap::new(), sfx),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Empty word list and >255 words
        let mut bad_empty = BTreeMap::new();
        bad_empty.insert("x".to_string(), Vec::new());
        assert!(matches!(
            MultiwordSplitter::new(2, bad_empty, BTreeMap::new()),
            Err(UdpipeError::BinaryCodec(_))
        ));
        let mut bad_many = BTreeMap::new();
        bad_many.insert("x".to_string(), vec!["a".to_string(); 256]);
        assert!(matches!(
            MultiwordSplitter::new(2, bad_many, BTreeMap::new()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Payload with word_count == 0
        let mut enc_zero = BinaryEncoder::new();
        enc_zero.add_u32(1);
        enc_zero.add_str("del").unwrap();
        enc_zero.add_u8(0);
        assert!(matches!(
            MultiwordSplitter::from_payload(1, enc_zero.as_bytes()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Payload with invalid UTF-8 maps to BinaryCodec (not Unicode)
        let mut enc_utf8 = BinaryEncoder::new();
        enc_utf8.add_u32(1);
        enc_utf8.add_str_bytes(&[0xC3, 0x28]).unwrap();
        enc_utf8.add_u8(1);
        enc_utf8.add_str("a").unwrap();
        assert!(matches!(
            MultiwordSplitter::from_payload(1, enc_utf8.as_bytes()),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // Trailing bytes
        let empty = MultiwordSplitter::new(2, BTreeMap::new(), BTreeMap::new()).unwrap();
        let mut trailing = empty.to_payload_bytes().unwrap();
        trailing.push(0x99);
        assert!(matches!(
            MultiwordSplitter::from_payload(2, &trailing),
            Err(UdpipeError::BinaryCodec(_))
        ));
    }

    #[test]
    fn applies_full_suffix_casing_multibyte_prefix_and_misc_placement() {
        let mut full = BTreeMap::new();
        full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
        // Test word_count == 1 parity (creates 1-1 MultiwordToken)
        full.insert("uno".to_string(), vec!["un".to_string()]);

        let mut suffix = BTreeMap::new();
        suffix.insert("lo".to_string(), vec!["".to_string(), "lo".to_string()]);
        suffix.insert(
            "melo".to_string(),
            vec!["".to_string(), "me".to_string(), "lo".to_string()],
        );
        // Multibyte suffix rule in Czech
        suffix.insert("ž".to_string(), vec!["".to_string(), "že".to_string()]);

        let splitter = MultiwordSplitter::new(2, full, suffix).unwrap();
        let mut sent = Sentence::new();

        // 1. full_rule UPPER_FIRST + misc preserved on MWT only
        splitter
            .append_token("Del", "SpaceAfter=No|TokenRange=0:3", &mut sent)
            .unwrap();
        // 2. full_rule UPPER_ALL
        splitter.append_token("DEL", "", &mut sent).unwrap();
        // 3. suffix_rule longest match ("melo" over "lo") with UPPER_FIRST preserving original prefix
        splitter
            .append_token("Dámelo", "TokenRange=8:14", &mut sent)
            .unwrap();
        // 4. suffix_rule UPPER_ALL
        splitter.append_token("DÁMELO", "", &mut sent).unwrap();
        // 5. suffix_rule requires >= 1 byte prefix: "lo" itself must NOT trigger suffix rule
        splitter
            .append_token("lo", "SpaceAfter=No", &mut sent)
            .unwrap();
        // 6. Multibyte prefix with different lowercase UTF-8 length ('İ' U+0130 -> 'i') + suffix "ž"
        splitter.append_token("İž", "", &mut sent).unwrap();
        // 7. word_count == 1 full rule
        splitter.append_token("Uno", "", &mut sent).unwrap();

        let forms: Vec<&str> = sent.real_words().iter().map(|w| w.form.as_str()).collect();
        assert_eq!(
            forms,
            vec![
                "De", "el", "DE", "EL", "Dá", "me", "lo", "DÁ", "ME", "LO", "lo", "İ", "že", "Un"
            ]
        );
        // Only unmatched word "lo" (word id 11) carries its own misc; expanded words have empty misc
        assert_eq!(sent.words[1].misc, "");
        assert_eq!(sent.words[2].misc, "");
        assert_eq!(sent.words[11].misc, "SpaceAfter=No");

        assert_eq!(sent.multiword_tokens.len(), 6);
        assert_eq!(sent.multiword_tokens[0].id_first, 1);
        assert_eq!(sent.multiword_tokens[0].id_last, 2);
        assert_eq!(sent.multiword_tokens[0].form, "Del");
        assert_eq!(
            sent.multiword_tokens[0].misc,
            "SpaceAfter=No|TokenRange=0:3"
        );
        assert_eq!(sent.multiword_tokens[0].feats, "");

        assert_eq!(sent.multiword_tokens[2].id_first, 5);
        assert_eq!(sent.multiword_tokens[2].id_last, 7);
        assert_eq!(sent.multiword_tokens[2].form, "Dámelo");
        assert_eq!(sent.multiword_tokens[2].misc, "TokenRange=8:14");

        assert_eq!(sent.multiword_tokens[5].id_first, 14);
        assert_eq!(sent.multiword_tokens[5].id_last, 14);
        assert_eq!(sent.multiword_tokens[5].form, "Uno");
    }
}
