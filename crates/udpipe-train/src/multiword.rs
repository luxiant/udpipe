//! Pure safe Rust multiword token splitter trainer (`MultiwordSplitterTrainer`).
//!
//! Mirrors UDPipe 1's four-stage rule extraction and negative pruning algorithm
//! (`multiword_splitter_trainer.cpp`) using deterministic `BTreeMap` tables while
//! fixing the original C++ missing prefix-equality and mid-UTF-8 slicing bugs.

// DD:DQ-14 — Mark MultiwordSplitterTrainerConfig #[non_exhaustive].
// DD:DQ-59 — Implement deterministic BTreeMap MultiwordSplitterTrainer with UTF-8-safe suffix extraction.
// DD:F-1 — Reject unsupported versions, invalid penalty bounds, and malformed MWT spans explicitly.

use std::collections::BTreeMap;

use udpipe_resf_core::Sentence;
use udpipe_resf_infra::container::{
    MULTIWORD_SPLITTER_VERSION_MAX, MULTIWORD_SPLITTER_VERSION_MIN,
};
use udpipe_resf_infra::unicode::to_lowercase;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};
use udpipe_resf_tokenizer::MultiwordSplitter;

/// Default negative occurrence penalty applied when pruning suffix rules (`10`).
pub const DEFAULT_SUFFIX_NEGATIVE_PENALTY: usize = 10;

/// Configuration for [`MultiwordSplitterTrainer`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiwordSplitterTrainerConfig {
    /// Target serialized [`MultiwordSplitter`] format version (`1` or `2`).
    pub version: u8,
    /// Penalty subtracted from a suffix rule count per non-multiword token match (`>= 1`).
    pub suffix_negative_penalty: usize,
}

impl Default for MultiwordSplitterTrainerConfig {
    fn default() -> Self {
        Self {
            version: MULTIWORD_SPLITTER_VERSION_MAX,
            suffix_negative_penalty: DEFAULT_SUFFIX_NEGATIVE_PENALTY,
        }
    }
}

impl MultiwordSplitterTrainerConfig {
    /// Creates a [`MultiwordSplitterTrainerConfig`] using version `2` and penalty `10`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            version: MULTIWORD_SPLITTER_VERSION_MAX,
            suffix_negative_penalty: DEFAULT_SUFFIX_NEGATIVE_PENALTY,
        }
    }

    /// Returns a copy with an updated format `version` (`1` or `2`).
    #[must_use]
    pub const fn with_version(mut self, version: u8) -> Self {
        self.version = version;
        self
    }

    /// Returns a copy with an updated `suffix_negative_penalty` (`>= 1`).
    #[must_use]
    pub const fn with_suffix_negative_penalty(mut self, penalty: usize) -> Self {
        self.suffix_negative_penalty = penalty;
        self
    }

    /// Validates that `version` is in `1..=2` and `suffix_negative_penalty >= 1`.
    pub fn validate(&self) -> UdpipeResult<()> {
        if !(MULTIWORD_SPLITTER_VERSION_MIN..=MULTIWORD_SPLITTER_VERSION_MAX)
            .contains(&self.version)
        {
            return Err(UdpipeError::InvalidOption(format!(
                "unsupported multiword splitter version {} (expected {MULTIWORD_SPLITTER_VERSION_MIN}..={MULTIWORD_SPLITTER_VERSION_MAX})",
                self.version
            )));
        }
        if self.suffix_negative_penalty == 0 {
            return Err(UdpipeError::InvalidOption(
                "multiword splitter suffix_negative_penalty must be at least 1".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct RuleStats {
    words: Vec<String>,
    count: usize,
}

/// Deterministic trainer constructing a [`MultiwordSplitter`] from CoNLL-U annotations.
#[derive(Debug, Clone, Copy)]
pub struct MultiwordSplitterTrainer {
    config: MultiwordSplitterTrainerConfig,
}

impl MultiwordSplitterTrainer {
    /// Creates a validated [`MultiwordSplitterTrainer`].
    pub fn new(config: MultiwordSplitterTrainerConfig) -> UdpipeResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the active [`MultiwordSplitterTrainerConfig`].
    #[must_use]
    pub const fn config(&self) -> &MultiwordSplitterTrainerConfig {
        &self.config
    }

    /// Extracts full-form and (for `version >= 2`) suffix multiword expansion rules from `sentences`.
    pub fn train(&self, sentences: &[Sentence]) -> UdpipeResult<MultiwordSplitter> {
        self.config.validate()?;

        let mut full_rules: BTreeMap<String, RuleStats> = BTreeMap::new();

        // Stage 1: Collect lowercased full-form multiword rules (first-seen representative + count).
        for (sent_idx, sentence) in sentences.iter().enumerate() {
            for mwt in &sentence.multiword_tokens {
                if mwt.id_first == 0
                    || mwt.id_last < mwt.id_first
                    || mwt.id_last >= sentence.words.len()
                {
                    return Err(UdpipeError::Format {
                        format: "conllu".to_string(),
                        line: None,
                        message: format!(
                            "invalid multiword token range {}-{} in sentence {sent_idx}",
                            mwt.id_first, mwt.id_last
                        ),
                    });
                }
                let lc_form = to_lowercase(&mwt.form);
                let mut lc_words = Vec::with_capacity(mwt.id_last - mwt.id_first + 1);
                for word_id in mwt.id_first..=mwt.id_last {
                    lc_words.push(to_lowercase(&sentence.words[word_id].form));
                }

                match full_rules.get_mut(&lc_form) {
                    Some(stats) => {
                        if stats.words == lc_words {
                            stats.count = stats.count.saturating_add(1);
                        }
                    }
                    None => {
                        full_rules.insert(
                            lc_form,
                            RuleStats {
                                words: lc_words,
                                count: 1,
                            },
                        );
                    }
                }
            }
        }

        // Stage 2: Prune full rules that occur too frequently as non-multiword tokens.
        for sentence in sentences {
            visit_non_mwt_words(sentence, |word_form| {
                let lc_form = to_lowercase(word_form);
                let remove = if let Some(stats) = full_rules.get_mut(&lc_form) {
                    stats.count = stats.count.saturating_sub(1);
                    stats.count == 0
                } else {
                    false
                };
                if remove {
                    full_rules.remove(&lc_form);
                }
            });
        }

        let mut suffix_rules: BTreeMap<String, RuleStats> = BTreeMap::new();
        if self.config.version >= 2 {
            // Stage 3: Extract UTF-8-safe suffix rules along the true common prefix of key and words[0].
            for (key, stats) in &full_rules {
                let Some(word0) = stats.words.first() else {
                    continue;
                };
                let common_len = common_utf8_prefix_len(key, word0);
                // DD:DQ-61 — Restrict Stage 3 suffix_rules extraction to UTF-8 char boundaries on true common proper prefixes.
                for (byte_idx, _) in key.char_indices() {
                    if byte_idx == 0 {
                        continue;
                    }
                    if byte_idx > common_len {
                        break;
                    }
                    if !word0.is_char_boundary(byte_idx) {
                        continue;
                    }
                    let suffix = &key[byte_idx..];
                    if suffix.is_empty() {
                        continue;
                    }

                    let mut sub_words = stats.words.clone();
                    sub_words[0] = word0[byte_idx..].to_string();

                    match suffix_rules.get_mut(suffix) {
                        Some(s_stats) => {
                            if s_stats.words == sub_words {
                                s_stats.count = s_stats.count.saturating_add(1);
                            }
                        }
                        None => {
                            suffix_rules.insert(
                                suffix.to_string(),
                                RuleStats {
                                    words: sub_words,
                                    count: 1,
                                },
                            );
                        }
                    }
                }
            }

            // Stage 4: Prune suffix rules matching non-multiword words with configured penalty.
            let penalty = self.config.suffix_negative_penalty;
            for sentence in sentences {
                visit_non_mwt_words(sentence, |word_form| {
                    let lc_form = to_lowercase(word_form);
                    for (byte_idx, _) in lc_form.char_indices() {
                        if byte_idx == 0 {
                            continue;
                        }
                        let suffix = &lc_form[byte_idx..];
                        let remove = if let Some(stats) = suffix_rules.get_mut(suffix) {
                            if stats.count <= penalty {
                                true
                            } else {
                                stats.count -= penalty;
                                false
                            }
                        } else {
                            false
                        };
                        if remove {
                            suffix_rules.remove(suffix);
                        }
                    }
                });
            }
        }

        let full_map: BTreeMap<String, Vec<String>> =
            full_rules.into_iter().map(|(k, v)| (k, v.words)).collect();
        let suffix_map: BTreeMap<String, Vec<String>> = suffix_rules
            .into_iter()
            .map(|(k, v)| (k, v.words))
            .collect();

        MultiwordSplitter::new(self.config.version, full_map, suffix_map)
    }
}

fn visit_non_mwt_words(sentence: &Sentence, mut f: impl FnMut(&str)) {
    let mut i = 1usize;
    let mut mwt_idx = 0usize;
    while i < sentence.words.len() {
        if mwt_idx < sentence.multiword_tokens.len()
            && sentence.multiword_tokens[mwt_idx].id_first == i
        {
            i = sentence.multiword_tokens[mwt_idx].id_last + 1;
            mwt_idx += 1;
            continue;
        }
        f(&sentence.words[i].form);
        i += 1;
    }
}

/// Returns the longest byte length `p` such that `a[..p] == b[..p]` and `p` lies on a
/// UTF-8 character boundary in both `a` and `b`.
fn common_utf8_prefix_len(a: &str, b: &str) -> usize {
    let mut matched = 0usize;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        matched += ca.len_utf8();
    }
    matched
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_core::MultiwordToken;
    use udpipe_resf_tokenizer::MultiwordExpander;

    fn sent_with_mwt(mwt_form: &str, words: &[&str], extra_words: &[&str]) -> Sentence {
        let mut s = Sentence::new();
        let id_first = s.words.len();
        for &w in words {
            s.add_word(w);
        }
        let id_last = s.words.len() - 1;
        s.multiword_tokens
            .push(MultiwordToken::new(id_first, id_last, mwt_form, ""));
        for &w in extra_words {
            s.add_word(w);
        }
        s
    }

    #[test]
    fn trains_full_and_utf8_safe_suffix_rules_and_prunes_negatives() {
        let mut sentences = vec![
            sent_with_mwt("im", &["in", "dem"], &["Haus"]),
            sent_with_mwt("del", &["de", "el"], &["sol"]),
            // Multibyte mismatch case that crashed/corrupted UTF-8 in C++ ("au" vs "à"):
            sent_with_mwt("au", &["à", "le"], &["jour"]),
            // Spanish enclitic suffix examples sharing true common prefix -> suffix "melo":
            sent_with_mwt("dámelo", &["dá", "me", "lo"], &[]),
            sent_with_mwt("tráemelo", &["tráe", "me", "lo"], &[]),
            sent_with_mwt("cómpramelo", &["cómpra", "me", "lo"], &[]),
            // MWT that is overridden by non-MWT occurrences and must be pruned:
            sent_with_mwt("no", &["n", "o"], &["no", "no"]),
        ];
        // Add one more MWT with "im" to keep count positive if needed
        sentences.push(sent_with_mwt("Im", &["In", "dem"], &[]));

        let trainer =
            MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::default()).unwrap();
        let splitter = trainer.train(&sentences).unwrap();
        assert_eq!(splitter.version(), 2);
        assert!(splitter.full_rules_len() >= 6);
        assert!(splitter.suffix_rules_len() >= 1);

        let mut out = Sentence::new();
        splitter.append_token("Im", "", &mut out).unwrap();
        splitter.append_token("DEL", "", &mut out).unwrap();
        splitter.append_token("Au", "", &mut out).unwrap();
        // Unseen verb with learned enclitic suffix "-melo" generalizes cleanly:
        splitter.append_token("Dímelo", "", &mut out).unwrap();
        // Pruned token "no" stays unexpanded:
        splitter.append_token("no", "", &mut out).unwrap();

        let forms: Vec<&str> = out.real_words().iter().map(|w| w.form.as_str()).collect();
        assert_eq!(
            forms,
            vec!["In", "dem", "DE", "EL", "À", "le", "Dí", "me", "lo", "no"]
        );

        // Payload round-trip stays valid UTF-8 and deterministic.
        let payload = splitter.to_payload_bytes().unwrap();
        let reloaded = MultiwordSplitter::from_payload(2, &payload).unwrap();
        assert_eq!(reloaded, splitter);
    }

    #[test]
    fn enforces_v1_no_suffixes_and_rejects_invalid_versions() {
        let sentences = vec![sent_with_mwt("dámelo", &["dá", "me", "lo"], &[])];
        let v1_trainer =
            MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::new().with_version(1))
                .unwrap();
        let v1 = v1_trainer.train(&sentences).unwrap();
        assert_eq!(v1.version(), 1);
        assert_eq!(v1.full_rules_len(), 1);
        assert_eq!(v1.suffix_rules_len(), 0);

        assert!(matches!(
            MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::new().with_version(0)),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::new().with_version(3)),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            MultiwordSplitterTrainer::new(
                MultiwordSplitterTrainerConfig::new().with_suffix_negative_penalty(0)
            ),
            Err(UdpipeError::InvalidOption(_))
        ));
    }
}
