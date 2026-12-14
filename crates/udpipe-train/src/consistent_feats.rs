//! Dual-path `consistent_feats` boolean compatibility matrix generators.
//!
//! Produces row-major `[num_upos, num_feats]` compatibility tables matching
//! UDPipe 2's `scripts/gen_consistent_feats_tables.py` from either official
//! Universal Dependencies `valrules/feats.json` files or training corpus
//! `(UPOS, FEATS)` co-occurrences without introducing any new external crates.

// DD:DQ-14 — Mark ConsistentFeatsMode #[non_exhaustive] for forward generator modes.
// DD:DQ-65 — Implement valrules/feats.json and corpus co-occurrence consistent_feats generators.
// DD:DQ-66 — Parse valrules JSON solely via udpipe_infra::json::JsonValue with zero extra dependencies.
// DD:DQ-67 — Enforce STOP-0 valrules zero/false count rules, unknown-feature retention, and empty UPOS/FEATS normalization to "_".
// DD:F-1 — Reject malformed JSON, missing language keys, invalid FEATS syntax, and absent vocabularies explicitly.

use udpipe_resf_core::{DatasetMappings, FactorKind, PAD_TOKEN, ROOT_TOKEN, Sentence, UNK_TOKEN};
use udpipe_resf_infra::json::{JsonValue, from_json_str};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

const SPECIAL_FEATS_TOKENS: [&str; 4] = [PAD_TOKEN, UNK_TOKEN, ROOT_TOKEN, "_"];

/// Strategy controlling whether and how [`crate::Udpipe2Trainer`] builds a
/// `[num_upos, num_feats]` `consistent_feats` compatibility table.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ConsistentFeatsMode {
    /// Do not build or attach a `consistent_feats` table.
    #[default]
    None,
    /// Derive the compatibility matrix from observed `(UPOS, FEATS)` pairs in the training corpus.
    FromCorpus,
    /// Derive the compatibility matrix from a Universal Dependencies `valrules/feats.json` document.
    FromValrulesJson {
        /// Raw UTF-8 contents of `valrules/feats.json`.
        json: String,
        /// Target language key inside `["features"]` (for example, `"en"` or `"cs"`).
        language: String,
    },
}

impl ConsistentFeatsMode {
    /// Creates a [`Self::FromValrulesJson`] mode from raw JSON text and a UD language code.
    #[must_use]
    pub fn from_valrules_json(json: impl Into<String>, language: impl Into<String>) -> Self {
        Self::FromValrulesJson {
            json: json.into(),
            language: language.into(),
        }
    }
}

/// Generates a row-major `[num_upos, num_feats]` `consistent_feats` boolean vector from a
/// Universal Dependencies `valrules/feats.json` document and target `language`.
///
/// Follows `scripts/gen_consistent_feats_tables.py`:
/// - Initializes every `(UPOS, FEATS)` entry to `true`.
/// - Keeps the four special tokens (`"<pad>"`, `"<unk>"`, `"<root>"`, `"_"`) allowed for all UPOS tags.
/// - Leaves features absent from `["features"][language]` unfiltered (allowed).
/// - Disallows `(upos, feat)` whenever any `feature=values` entry has `upos` missing from
///   `byupos`, any comma-separated value missing from `byupos[upos]`, or its count equal to zero.
pub fn consistent_feats_from_valrules_json(
    mappings: &DatasetMappings,
    valrules_json: &str,
    language: &str,
) -> UdpipeResult<Vec<bool>> {
    if language.trim().is_empty() {
        return Err(UdpipeError::Config(
            "consistent_feats language key cannot be empty".to_string(),
        ));
    }
    let (upos_tokens, feats_tokens) = required_upos_and_feats_vocab(mappings)?;

    let root: JsonValue = from_json_str(valrules_json)?;
    let root_obj = match root {
        JsonValue::Object(map) => map,
        _ => {
            return Err(valrules_format_error(
                "valrules feats JSON root must be an object",
            ));
        }
    };
    let features_obj = match root_obj.get("features") {
        Some(JsonValue::Object(map)) => map,
        _ => {
            return Err(valrules_format_error(
                "valrules feats JSON missing top-level 'features' object",
            ));
        }
    };
    let lang_consistency = match features_obj.get(language) {
        Some(JsonValue::Object(map)) => map,
        _ => {
            return Err(valrules_format_error(format!(
                "valrules feats JSON missing language '{language}' under 'features'"
            )));
        }
    };

    let num_upos = upos_tokens.len();
    let num_feats = feats_tokens.len();
    let mut allowed = vec![true; num_upos * num_feats];

    for (feat_idx, feat) in feats_tokens.iter().enumerate() {
        if is_special_feat(feat) {
            continue;
        }
        if feat.is_empty() {
            return Err(valrules_format_error(
                "empty FEATS entry in vocabulary (expected '_' or 'Feature=Value')",
            ));
        }
        for feature_value in feat.split('|') {
            let (feature, values) = parse_feature_value(feature_value)?;
            let Some(feat_entry) = lang_consistency.get(feature) else {
                // Unknown feature is intentionally kept allowed (gen_consistent_feats_tables.py:40-41).
                continue;
            };
            let byupos = match feat_entry {
                JsonValue::Object(map) => match map.get("byupos") {
                    Some(JsonValue::Object(byupos_map)) => byupos_map,
                    _ => {
                        return Err(valrules_format_error(format!(
                            "valrules entry for feature '{feature}' missing 'byupos' object"
                        )));
                    }
                },
                _ => {
                    return Err(valrules_format_error(format!(
                        "valrules entry for feature '{feature}' must be an object"
                    )));
                }
            };

            let value_list: Vec<&str> = values.split(',').collect();
            if value_list.iter().any(|v| v.is_empty()) {
                return Err(valrules_format_error(format!(
                    "empty feature value in FEATS item '{feature_value}'"
                )));
            }

            for (upos_idx, upos_tag) in upos_tokens.iter().enumerate() {
                let is_valid = match byupos.get(upos_tag) {
                    None => false,
                    Some(JsonValue::Object(upos_values)) => {
                        let mut all_allowed = true;
                        for value in &value_list {
                            match upos_values.get(*value) {
                                None => {
                                    all_allowed = false;
                                    break;
                                }
                                Some(flag_val) => {
                                    if !is_valrules_count_allowed(
                                        flag_val, feature, upos_tag, value,
                                    )? {
                                        all_allowed = false;
                                        break;
                                    }
                                }
                            }
                        }
                        all_allowed
                    }
                    Some(_) => {
                        return Err(valrules_format_error(format!(
                            "valrules 'byupos.{upos_tag}' for feature '{feature}' must be an object"
                        )));
                    }
                };
                if !is_valid {
                    allowed[upos_idx * num_feats + feat_idx] = false;
                }
            }
        }
    }

    Ok(allowed)
}

/// Generates a row-major `[num_upos, num_feats]` `consistent_feats` boolean vector from
/// observed `(UPOS, FEATS)` co-occurrences in `sentences`.
///
/// Empty `word.upostag` and `word.feats` strings are normalized to `"_"` to match
/// `DatasetMappings`, and the four special tokens (`"<pad>"`, `"<unk>"`, `"<root>"`, `"_"`)
/// remain allowed for every UPOS row so unobserved UPOS rows are never masked completely.
pub fn consistent_feats_from_sentences(
    mappings: &DatasetMappings,
    sentences: &[Sentence],
) -> UdpipeResult<Vec<bool>> {
    let upos_vocab = mappings.factor_vocab(FactorKind::Upos).ok_or_else(|| {
        UdpipeError::Config(
            "dataset mappings missing UPOS vocabulary for consistent_feats".to_string(),
        )
    })?;
    let feats_vocab = mappings.factor_vocab(FactorKind::Feats).ok_or_else(|| {
        UdpipeError::Config(
            "dataset mappings missing FEATS vocabulary for consistent_feats".to_string(),
        )
    })?;
    if upos_vocab.is_empty() || feats_vocab.is_empty() {
        return Err(UdpipeError::Config(
            "UPOS and FEATS vocabularies must be non-empty for consistent_feats".to_string(),
        ));
    }

    let num_upos = upos_vocab.len();
    let num_feats = feats_vocab.len();
    let mut allowed = vec![false; num_upos * num_feats];

    // Always allow special FEATS tokens across every UPOS row.
    for (feat_idx, feat) in feats_vocab.tokens().iter().enumerate() {
        if is_special_feat(feat) {
            for upos_idx in 0..num_upos {
                allowed[upos_idx * num_feats + feat_idx] = true;
            }
        }
    }

    for sentence in sentences {
        for word in sentence.real_words() {
            let upos = if word.upostag.is_empty() {
                "_"
            } else {
                word.upostag.as_str()
            };
            let feats = if word.feats.is_empty() {
                "_"
            } else {
                word.feats.as_str()
            };
            if let (Some(u_id), Some(f_id)) = (upos_vocab.id_of(upos), feats_vocab.id_of(feats)) {
                allowed[u_id * num_feats + f_id] = true;
            }
        }
    }

    Ok(allowed)
}

fn required_upos_and_feats_vocab(
    mappings: &DatasetMappings,
) -> UdpipeResult<(&[String], &[String])> {
    let upos_vocab = mappings.factor_vocab(FactorKind::Upos).ok_or_else(|| {
        UdpipeError::Config(
            "dataset mappings missing UPOS vocabulary for consistent_feats".to_string(),
        )
    })?;
    let feats_vocab = mappings.factor_vocab(FactorKind::Feats).ok_or_else(|| {
        UdpipeError::Config(
            "dataset mappings missing FEATS vocabulary for consistent_feats".to_string(),
        )
    })?;
    if upos_vocab.is_empty() || feats_vocab.is_empty() {
        return Err(UdpipeError::Config(
            "UPOS and FEATS vocabularies must be non-empty for consistent_feats".to_string(),
        ));
    }
    Ok((upos_vocab.tokens(), feats_vocab.tokens()))
}

fn is_special_feat(feat: &str) -> bool {
    SPECIAL_FEATS_TOKENS.contains(&feat)
}

fn parse_feature_value(item: &str) -> UdpipeResult<(&str, &str)> {
    let mut parts = item.split('=');
    let Some(feature) = parts.next() else {
        return Err(valrules_format_error(format!(
            "invalid FEATS entry '{item}' (expected 'Feature=Value')"
        )));
    };
    let Some(values) = parts.next() else {
        return Err(valrules_format_error(format!(
            "FEATS entry '{item}' missing '=' separator"
        )));
    };
    if parts.next().is_some() || feature.is_empty() || values.is_empty() {
        return Err(valrules_format_error(format!(
            "malformed FEATS entry '{item}' (expected single non-empty 'Feature=Value')"
        )));
    }
    Ok((feature, values))
}

fn is_valrules_count_allowed(
    val: &JsonValue,
    feature: &str,
    upos: &str,
    value: &str,
) -> UdpipeResult<bool> {
    match val {
        JsonValue::Int(n) => Ok(*n != 0),
        JsonValue::Uint(n) => Ok(*n != 0),
        JsonValue::Float(f) => {
            if !f.is_finite() {
                return Err(valrules_format_error(format!(
                    "non-finite count for '{feature}.{upos}.{value}'"
                )));
            }
            Ok(*f != 0.0)
        }
        JsonValue::Bool(b) => Ok(*b),
        _ => Err(valrules_format_error(format!(
            "valrules count for '{feature}.byupos.{upos}.{value}' must be numeric or boolean"
        ))),
    }
}

fn valrules_format_error(message: impl Into<String>) -> UdpipeError {
    UdpipeError::Format {
        format: "valrules_feats_json".to_string(),
        line: None,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_core::{Dataset, DatasetOptions, FactorMapping, Vocabulary};
    use udpipe_resf_neural::ConsistentFeatsTable;

    fn sample_mappings_and_sentences() -> (DatasetMappings, Vec<Sentence>) {
        let mut s1 = Sentence::new();
        {
            let w = s1.add_word("dogs");
            w.lemma = "dog".to_string();
            w.upostag = "NOUN".to_string();
            w.xpostag = "NNS".to_string();
            w.feats = "Case=Nom|Number=Plur".to_string();
        }
        {
            let w = s1.add_word("ran");
            w.lemma = "run".to_string();
            w.upostag = "VERB".to_string();
            w.xpostag = "VBD".to_string();
            w.feats = "Gender=Fem,Masc|CustomFeat=Val".to_string();
        }
        {
            let w = s1.add_word(".");
            w.lemma = ".".to_string();
            w.upostag = "PUNCT".to_string();
            w.xpostag = ".".to_string();
            w.feats = String::new();
        }
        let sentences = vec![s1];
        let dataset = Dataset::from_sentences(
            &sentences,
            None,
            &DatasetOptions::new().with_min_form_frequency(1),
        )
        .unwrap();
        (dataset.mappings().clone(), sentences)
    }

    #[test]
    fn generates_consistent_feats_from_valrules_json_and_handles_edge_cases() {
        let (mappings, _) = sample_mappings_and_sentences();
        let valrules = r#"{
            "features": {
                "en": {
                    "Case": {
                        "byupos": {
                            "NOUN": { "Nom": 12, "Acc": 0 },
                            "VERB": { "Nom": 0 }
                        }
                    },
                    "Number": {
                        "byupos": {
                            "NOUN": { "Plur": 8 },
                            "VERB": { "Plur": 4 }
                        }
                    },
                    "Gender": {
                        "byupos": {
                            "NOUN": { "Fem": 1, "Masc": 0 },
                            "VERB": { "Fem": 2, "Masc": 3 }
                        }
                    }
                }
            }
        }"#;

        let allowed = consistent_feats_from_valrules_json(&mappings, valrules, "en").unwrap();
        let upos_vocab = mappings.factor_vocab(FactorKind::Upos).unwrap();
        let feats_vocab = mappings.factor_vocab(FactorKind::Feats).unwrap();
        let table =
            ConsistentFeatsTable::new(upos_vocab.len(), feats_vocab.len(), allowed).unwrap();

        let noun = upos_vocab.id_of("NOUN").unwrap();
        let verb = upos_vocab.id_of("VERB").unwrap();
        let punct = upos_vocab.id_of("PUNCT").unwrap();

        let f_case_num = feats_vocab.id_of("Case=Nom|Number=Plur").unwrap();
        let f_gender_custom = feats_vocab.id_of("Gender=Fem,Masc|CustomFeat=Val").unwrap();
        let f_underscore = feats_vocab.id_of("_").unwrap();

        // NOUN allows Case=Nom|Number=Plur, disallows Gender=Fem,Masc (Masc == 0).
        assert_eq!(table.is_allowed(noun, f_case_num), Some(true));
        assert_eq!(table.is_allowed(noun, f_gender_custom), Some(false));

        // VERB disallows Case=Nom (count 0), allows Gender=Fem,Masc (CustomFeat is unknown -> kept allowed).
        assert_eq!(table.is_allowed(verb, f_case_num), Some(false));
        assert_eq!(table.is_allowed(verb, f_gender_custom), Some(true));

        // PUNCT is absent from byupos -> both non-special feats disallowed, special tokens allowed.
        assert_eq!(table.is_allowed(punct, f_case_num), Some(false));
        assert_eq!(table.is_allowed(punct, f_gender_custom), Some(false));
        assert_eq!(table.is_allowed(punct, f_underscore), Some(true));

        // Special tokens (<pad>, <unk>, <root>, _) are allowed for every UPOS row.
        for u in 0..upos_vocab.len() {
            assert_eq!(table.is_allowed(u, 0), Some(true));
            assert_eq!(table.is_allowed(u, 1), Some(true));
            assert_eq!(table.is_allowed(u, 2), Some(true));
            assert_eq!(table.is_allowed(u, f_underscore), Some(true));
        }

        // Reject malformed JSON, missing language, and missing '=' in FEATS.
        assert!(matches!(
            consistent_feats_from_valrules_json(&mappings, "{bad", "en"),
            Err(UdpipeError::Format { .. })
        ));
        assert!(matches!(
            consistent_feats_from_valrules_json(&mappings, valrules, "fr"),
            Err(UdpipeError::Format { .. })
        ));
        assert!(matches!(
            consistent_feats_from_valrules_json(&mappings, valrules, ""),
            Err(UdpipeError::Config(_))
        ));

        let mut bad_mappings = mappings.clone();
        let mut bad_feats = FactorMapping::new(FactorKind::Feats);
        bad_feats.vocab = Vocabulary::from_tokens(vec![
            PAD_TOKEN.to_string(),
            UNK_TOKEN.to_string(),
            ROOT_TOKEN.to_string(),
            "BrokenFeatWithoutEquals".to_string(),
        ])
        .unwrap();
        bad_mappings.factors.insert(FactorKind::Feats, bad_feats);
        assert!(matches!(
            consistent_feats_from_valrules_json(&bad_mappings, valrules, "en"),
            Err(UdpipeError::Format { .. })
        ));
    }

    #[test]
    fn generates_consistent_feats_from_sentences_and_keeps_unobserved_upos_safe() {
        let (mut mappings, sentences) = sample_mappings_and_sentences();
        // Add an unobserved UPOS tag ("SYM") to mappings to verify it never becomes all-false.
        if let Some(upos_map) = mappings.factors.get_mut(&FactorKind::Upos) {
            upos_map.vocab.get_or_insert("SYM");
        }

        let allowed = consistent_feats_from_sentences(&mappings, &sentences).unwrap();
        let upos_vocab = mappings.factor_vocab(FactorKind::Upos).unwrap();
        let feats_vocab = mappings.factor_vocab(FactorKind::Feats).unwrap();
        let table =
            ConsistentFeatsTable::new(upos_vocab.len(), feats_vocab.len(), allowed).unwrap();

        let noun = upos_vocab.id_of("NOUN").unwrap();
        let verb = upos_vocab.id_of("VERB").unwrap();
        let punct = upos_vocab.id_of("PUNCT").unwrap();
        let sym = upos_vocab.id_of("SYM").unwrap();

        let f_case_num = feats_vocab.id_of("Case=Nom|Number=Plur").unwrap();
        let f_gender = feats_vocab.id_of("Gender=Fem,Masc|CustomFeat=Val").unwrap();
        let f_underscore = feats_vocab.id_of("_").unwrap();

        assert_eq!(table.is_allowed(noun, f_case_num), Some(true));
        assert_eq!(table.is_allowed(noun, f_gender), Some(false));
        assert_eq!(table.is_allowed(verb, f_gender), Some(true));
        assert_eq!(table.is_allowed(verb, f_case_num), Some(false));
        assert_eq!(table.is_allowed(punct, f_underscore), Some(true));

        // Unobserved SYM row allows special tokens (<pad>, <unk>, <root>, _) and disallows non-special feats.
        assert_eq!(table.is_allowed(sym, f_case_num), Some(false));
        assert_eq!(table.is_allowed(sym, f_underscore), Some(true));
        assert_eq!(table.is_allowed(sym, 0), Some(true));
    }
}
