//! Optional Czech PDT-C MorphoDiTa post-processing disambiguation boundary.
//!
//! Matches `UDPipe2.disambiguate_with_morphodita` (`udpipe2.py:403-454`) and
//! `czech_lemma_addinfo::lemma_id_len` (`czech_lemma_addinfo.h:45-57`) in pure
//! safe Rust without porting legacy C++ `.dict` compressed automata binaries.

// DD:DQ-47 — Implement MorphoAnalysis, MorphoDictionary, InMemoryMorphoDictionary, and post-processing disambiguation.
// DD:DQ-50 — Match udpipe2.py:403-454 grouping/margin rules, czech_lemma_addinfo::lemma_id_len, and versioned JSON schema.
// DD:O-3 — Consume optional Czech PDT-C MorphoDiTa post-processing boundary in udpipe-neural.
// DD:term:morpho-dictionary — Define Send + Sync MorphoDictionary trait and lemma_id boundary.
// DD:DQ-14 — Mark extensible morpho types #[non_exhaustive] and use self-describing versioned JSON.
// DD:F-1 — Validate logit shapes and finite values explicitly with deterministic tie-breaking.
// DD:F-2 — Keep serde/serde_json strictly isolated behind native Rust APIs.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use udpipe_resf_core::{Vocabulary, generate_lemma_rule};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::tensor::{Tensor, validate_slice_finite};

/// Self-describing format identifier for serialized [`InMemoryMorphoDictionary`] JSON.
pub const MORPHO_DICTIONARY_FORMAT: &str = "udpipe-morpho-dictionary";

/// Current schema version for serialized [`InMemoryMorphoDictionary`] JSON.
pub const MORPHO_DICTIONARY_VERSION: u32 = 1;

/// Logit margin (`+ 0.5`) required for an out-of-vocabulary lemma rule candidate
/// to override the best in-vocabulary lemma rule candidate (`udpipe2.py:450`).
pub const MORPHO_UNKNOWN_LEMMA_LOGIT_MARGIN: f32 = 0.5;

/// Single morphological analysis pair (`lemma`, `tag`) returned by a [`MorphoDictionary`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct MorphoAnalysis {
    /// Full dictionary lemma (possibly carrying Czech PDT-C sense numbers or comments).
    pub lemma: String,
    /// Language-specific morphological tag (`XPOS`).
    pub tag: String,
}

impl MorphoAnalysis {
    /// Creates a new morphological analysis candidate.
    #[must_use]
    pub fn new(lemma: impl Into<String>, tag: impl Into<String>) -> Self {
        Self {
            lemma: lemma.into(),
            tag: tag.into(),
        }
    }
}

/// Disambiguated `(xpos, lemma)` override produced for a single token.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphoDisambiguation {
    /// Selected language-specific `XPOS` tag string.
    pub xpos: String,
    /// Selected full dictionary `LEMMA` string (bypassing lemma edit-script application).
    pub lemma: String,
}

impl MorphoDisambiguation {
    /// Creates a new disambiguation override.
    #[must_use]
    pub fn new(xpos: impl Into<String>, lemma: impl Into<String>) -> Self {
        Self {
            xpos: xpos.into(),
            lemma: lemma.into(),
        }
    }
}

/// Computes the Czech MorphoDiTa lemma identifier slice matching
/// `czech_lemma_addinfo::lemma_id_len` (`czech_lemma_addinfo.h:45-57`).
///
/// Scans starting from byte offset `1` (never truncating at byte `0`):
/// - Stops immediately before `` ` `` or `_`.
/// - When `-` is immediately followed by one or more ASCII digits (`0..=9`),
///   keeps the `-<digits>` suffix and truncates immediately after those digits.
/// - Otherwise returns the entire `lemma` unchanged.
#[must_use]
pub fn czech_lemma_id(lemma: &str) -> &str {
    let bytes = lemma.as_bytes();
    let mut len = 1usize;
    while len < bytes.len() {
        let byte = bytes[len];
        if byte == b'`' || byte == b'_' {
            // ASCII delimiters never occur inside UTF-8 continuation bytes.
            return &lemma[..len];
        }
        if byte == b'-' && len + 1 < bytes.len() && bytes[len + 1].is_ascii_digit() {
            len += 2;
            while len < bytes.len() && bytes[len].is_ascii_digit() {
                len += 1;
            }
            return &lemma[..len];
        }
        len += 1;
    }
    lemma
}

/// Thread-safe morphological dictionary boundary used for optional post-processing
/// disambiguation of `XPOS` and `LEMMAS` predictions (`udpipe2.py:403-454`).
pub trait MorphoDictionary: Send + Sync {
    /// Looks up all dictionary analyses for surface `form` (`NO_GUESSER` semantics).
    ///
    /// Returns an empty vector when `form` is not present in the dictionary.
    fn analyze(&self, form: &str) -> Vec<MorphoAnalysis>;

    /// Extracts the stripped lemma identifier used for candidate grouping and
    /// lemma-rule matching.
    ///
    /// Defaults to [`czech_lemma_id`] (`czech_lemma_addinfo::lemma_id_len`).
    fn lemma_id<'a>(&self, lemma: &'a str) -> &'a str {
        czech_lemma_id(lemma)
    }
}

/// Deterministic in-memory [`MorphoDictionary`] backed by `BTreeMap`.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InMemoryMorphoDictionary {
    entries: BTreeMap<String, Vec<MorphoAnalysis>>,
}

impl InMemoryMorphoDictionary {
    /// Creates an empty in-memory morphological dictionary.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Creates a dictionary from a pre-populated deterministic map of surface forms to analyses.
    #[must_use]
    pub fn from_entries(entries: BTreeMap<String, Vec<MorphoAnalysis>>) -> Self {
        Self { entries }
    }

    /// Inserts or replaces all analyses associated with `form`.
    pub fn insert(&mut self, form: impl Into<String>, analyses: Vec<MorphoAnalysis>) {
        self.entries.insert(form.into(), analyses);
    }

    /// Appends a single [`MorphoAnalysis`] for `form`.
    pub fn add_analysis(&mut self, form: impl Into<String>, analysis: MorphoAnalysis) {
        self.entries.entry(form.into()).or_default().push(analysis);
    }

    /// Returns the number of distinct surface forms stored in the dictionary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the dictionary contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a read-only view of the underlying sorted entry map.
    #[must_use]
    pub fn entries(&self) -> &BTreeMap<String, Vec<MorphoAnalysis>> {
        &self.entries
    }

    /// Serializes this dictionary into deterministic versioned JSON.
    pub fn to_json_string(&self) -> UdpipeResult<String> {
        let mut entries = BTreeMap::new();
        for (form, analyses) in &self.entries {
            let items = analyses
                .iter()
                .map(|a| MorphoAnalysisDto {
                    lemma: a.lemma.clone(),
                    tag: a.tag.clone(),
                })
                .collect();
            entries.insert(form.clone(), items);
        }
        let dto = MorphoDictionaryDto {
            format: MORPHO_DICTIONARY_FORMAT.to_string(),
            version: MORPHO_DICTIONARY_VERSION,
            entries,
        };
        serde_json::to_string_pretty(&dto).map_err(UdpipeError::from)
    }

    /// Deserializes a dictionary from versioned JSON, rejecting unknown format names or versions.
    pub fn from_json_str(json: &str) -> UdpipeResult<Self> {
        let dto: MorphoDictionaryDto = serde_json::from_str(json)?;
        if dto.format != MORPHO_DICTIONARY_FORMAT {
            return Err(morpho_format_error(format!(
                "unsupported morpho dictionary format '{}'; expected '{MORPHO_DICTIONARY_FORMAT}'",
                dto.format
            )));
        }
        if dto.version != MORPHO_DICTIONARY_VERSION {
            return Err(morpho_format_error(format!(
                "unsupported morpho dictionary version {}; expected {MORPHO_DICTIONARY_VERSION}",
                dto.version
            )));
        }
        let mut entries = BTreeMap::new();
        for (form, items) in dto.entries {
            let analyses = items
                .into_iter()
                .map(|item| MorphoAnalysis::new(item.lemma, item.tag))
                .collect();
            entries.insert(form, analyses);
        }
        Ok(Self { entries })
    }

    /// Writes this dictionary as versioned JSON to `path`.
    pub fn save_json(&self, path: impl AsRef<Path>) -> UdpipeResult<()> {
        let path_ref = path.as_ref();
        let mut rendered = self.to_json_string()?;
        rendered.push('\n');
        fs::write(path_ref, rendered)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))
    }

    /// Loads a dictionary from a versioned JSON file at `path`.
    pub fn load_json(path: impl AsRef<Path>) -> UdpipeResult<Self> {
        let path_ref = path.as_ref();
        let raw = fs::read_to_string(path_ref)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))?;
        Self::from_json_str(&raw)
    }
}

impl MorphoDictionary for InMemoryMorphoDictionary {
    fn analyze(&self, form: &str) -> Vec<MorphoAnalysis> {
        match self.entries.get(form) {
            Some(analyses) => analyses.clone(),
            None => Vec::new(),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct MorphoAnalysisDto {
    lemma: String,
    tag: String,
}

#[derive(Serialize, Deserialize)]
struct MorphoDictionaryDto {
    format: String,
    version: u32,
    entries: BTreeMap<String, Vec<MorphoAnalysisDto>>,
}

/// Runs `udpipe2.py:411-454` MorphoDiTa post-processing disambiguation for a single token.
///
/// Returns `Ok(None)` when the form has zero dictionary analyses or when every candidate
/// in a multi-analysis entry has an `XPOS` tag outside `xpos_vocab`, signaling that the
/// caller should retain the raw neural prediction.
pub fn disambiguate_token(
    form: &str,
    dictionary: &dyn MorphoDictionary,
    xpos_vocab: &Vocabulary,
    lemma_vocab: &Vocabulary,
    allow_copy_lemma_rule: bool,
    tag_logits: &[f32],
    lemma_logits: &[f32],
) -> UdpipeResult<Option<MorphoDisambiguation>> {
    if tag_logits.len() != xpos_vocab.len() {
        return Err(UdpipeError::Tensor(format!(
            "morpho disambiguation tag_logits length {} does not match XPOS vocabulary size {}",
            tag_logits.len(),
            xpos_vocab.len()
        )));
    }
    if lemma_logits.len() != lemma_vocab.len() {
        return Err(UdpipeError::Tensor(format!(
            "morpho disambiguation lemma_logits length {} does not match LEMMAS vocabulary size {}",
            lemma_logits.len(),
            lemma_vocab.len()
        )));
    }
    validate_slice_finite(tag_logits)?;
    validate_slice_finite(lemma_logits)?;

    let analyses = dictionary.analyze(form);
    if analyses.is_empty() {
        return Ok(None);
    }

    // Single analysis: adopt dictionary tag and full lemma verbatim even if tag is outside xpos_vocab.
    if analyses.len() == 1 {
        return Ok(Some(MorphoDisambiguation {
            xpos: analyses[0].tag.clone(),
            lemma: analyses[0].lemma.clone(),
        }));
    }

    // Multiple analyses: group by stripped lemma_id preserving insertion order.
    // On strictly higher tag_logit for the same lemma_id, keep the first recorded
    // full_lemma and update only best_tag_id, matching udpipe2.py:430-432.
    let mut group_indices: BTreeMap<String, usize> = BTreeMap::new();
    let mut groups: Vec<(String, String, usize)> = Vec::new();
    for analysis in &analyses {
        let Some(tag_id) = xpos_vocab.id_of(&analysis.tag) else {
            continue;
        };
        let stripped = dictionary.lemma_id(&analysis.lemma);
        if let Some(&idx) = group_indices.get(stripped) {
            let best_tag_id = groups[idx].2;
            if tag_logits[tag_id] > tag_logits[best_tag_id] {
                groups[idx].2 = tag_id;
            }
        } else {
            let idx = groups.len();
            let stripped_owned = stripped.to_string();
            group_indices.insert(stripped_owned.clone(), idx);
            groups.push((stripped_owned, analysis.lemma.clone(), tag_id));
        }
    }

    if groups.is_empty() {
        return Ok(None);
    }

    if groups.len() == 1 {
        let (_, full_lemma, best_tag_id) = &groups[0];
        let xpos = xpos_vocab
            .token(*best_tag_id)
            .ok_or_else(|| {
                UdpipeError::Internal(format!(
                    "XPOS vocabulary missing resolved tag id {best_tag_id}"
                ))
            })?
            .to_string();
        return Ok(Some(MorphoDisambiguation {
            xpos,
            lemma: full_lemma.clone(),
        }));
    }

    // Multiple distinct lemma_ids: compare best in-vocabulary rule candidate
    // (lemma_logits + tag_logits) against best out-of-vocabulary rule candidate (tag_logits).
    let mut best_known: Option<(usize, f32, &str)> = None;
    let mut best_unknown: Option<(usize, &str)> = None;

    for (stripped_lemma, full_lemma, tag_id) in &groups {
        let rule = generate_lemma_rule(form, stripped_lemma, allow_copy_lemma_rule);
        match lemma_vocab.id_of(&rule) {
            None => {
                if best_unknown
                    .is_none_or(|(best_unk_id, _)| tag_logits[*tag_id] > tag_logits[best_unk_id])
                {
                    best_unknown = Some((*tag_id, full_lemma.as_str()));
                }
            }
            Some(rule_id) => {
                let combined = lemma_logits[rule_id] + tag_logits[*tag_id];
                if best_known.is_none_or(|(_, best_combined, _)| combined > best_combined) {
                    best_known = Some((*tag_id, combined, full_lemma.as_str()));
                }
            }
        }
    }

    let (chosen_tag_id, chosen_lemma) = match (best_known, best_unknown) {
        (Some((known_tag_id, _, known_lemma)), Some((unk_tag_id, unk_lemma))) => {
            if tag_logits[unk_tag_id] > tag_logits[known_tag_id] + MORPHO_UNKNOWN_LEMMA_LOGIT_MARGIN
            {
                (unk_tag_id, unk_lemma)
            } else {
                (known_tag_id, known_lemma)
            }
        }
        (Some((known_tag_id, _, known_lemma)), None) => (known_tag_id, known_lemma),
        (None, Some((unk_tag_id, unk_lemma))) => (unk_tag_id, unk_lemma),
        (None, None) => return Ok(None),
    };

    let xpos = xpos_vocab
        .token(chosen_tag_id)
        .ok_or_else(|| {
            UdpipeError::Internal(format!(
                "XPOS vocabulary missing chosen tag id {chosen_tag_id}"
            ))
        })?
        .to_string();
    Ok(Some(MorphoDisambiguation {
        xpos,
        lemma: chosen_lemma.to_string(),
    }))
}

/// Runs [`disambiguate_token`] across all tokens of a single sentence.
///
/// Expects 2D tensors `tag_logits` with shape `[forms.len(), xpos_vocab.len()]`
/// and `lemma_logits` with shape `[forms.len(), lemma_vocab.len()]`.
pub fn disambiguate_sentence(
    forms: &[&str],
    dictionary: &dyn MorphoDictionary,
    xpos_vocab: &Vocabulary,
    lemma_vocab: &Vocabulary,
    allow_copy_lemma_rule: bool,
    tag_logits: &Tensor,
    lemma_logits: &Tensor,
) -> UdpipeResult<Vec<Option<MorphoDisambiguation>>> {
    tag_logits.validate_finite()?;
    lemma_logits.validate_finite()?;
    let (tag_rows, tag_cols) = tag_logits.expect_2d()?;
    let (lemma_rows, lemma_cols) = lemma_logits.expect_2d()?;

    if tag_rows != forms.len() || tag_cols != xpos_vocab.len() {
        return Err(UdpipeError::Tensor(format!(
            "morpho disambiguation tag_logits shape {:?} does not match expected [{}, {}]",
            tag_logits.shape(),
            forms.len(),
            xpos_vocab.len()
        )));
    }
    if lemma_rows != forms.len() || lemma_cols != lemma_vocab.len() {
        return Err(UdpipeError::Tensor(format!(
            "morpho disambiguation lemma_logits shape {:?} does not match expected [{}, {}]",
            lemma_logits.shape(),
            forms.len(),
            lemma_vocab.len()
        )));
    }

    let tag_slice = tag_logits.as_slice();
    let lemma_slice = lemma_logits.as_slice();
    let mut results = Vec::with_capacity(forms.len());
    for (idx, &form) in forms.iter().enumerate() {
        let t_row = &tag_slice[idx * tag_cols..(idx + 1) * tag_cols];
        let l_row = &lemma_slice[idx * lemma_cols..(idx + 1) * lemma_cols];
        results.push(disambiguate_token(
            form,
            dictionary,
            xpos_vocab,
            lemma_vocab,
            allow_copy_lemma_rule,
            t_row,
            l_row,
        )?);
    }
    Ok(results)
}

fn morpho_format_error(message: impl Into<String>) -> UdpipeError {
    UdpipeError::Format {
        format: MORPHO_DICTIONARY_FORMAT.to_string(),
        line: None,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn czech_lemma_id_matches_original_truncation_rules() {
        assert_eq!(czech_lemma_id(""), "");
        assert_eq!(czech_lemma_id("-"), "-");
        assert_eq!(czech_lemma_id("_foo"), "_foo");
        assert_eq!(czech_lemma_id("`bar"), "`bar");
        assert_eq!(czech_lemma_id("-1"), "-1");
        assert_eq!(czech_lemma_id("pes_^(zvíře)"), "pes");
        assert_eq!(czech_lemma_id("Praha_;G"), "Praha");
        assert_eq!(czech_lemma_id("být-1_^(*2ýt)"), "být-1");
        assert_eq!(czech_lemma_id("stát-2_^(něco_se_přihodilo)"), "stát-2");
        assert_eq!(czech_lemma_id("stát-12`comment"), "stát-12");
        assert_eq!(czech_lemma_id("a-b_c"), "a-b");
        assert_eq!(czech_lemma_id("a-b`c"), "a-b");
        assert_eq!(czech_lemma_id("český-3-extra"), "český-3");
        assert_eq!(czech_lemma_id("prostý"), "prostý");
    }

    #[test]
    fn in_memory_dictionary_round_trips_json_and_rejects_bad_schema() {
        assert_send_sync::<InMemoryMorphoDictionary>();
        assert_send_sync::<MorphoAnalysis>();
        assert_send_sync::<MorphoDisambiguation>();

        let mut dict = InMemoryMorphoDictionary::new();
        assert!(dict.is_empty());
        dict.add_analysis("ženu", MorphoAnalysis::new("žena", "NNFS4-----A----"));
        dict.add_analysis(
            "ženu",
            MorphoAnalysis::new("hnát-2_^(pohyb)", "VB-S---1P-AA---"),
        );
        assert_eq!(dict.len(), 1);

        let json = dict.to_json_string().unwrap();
        let loaded = InMemoryMorphoDictionary::from_json_str(&json).unwrap();
        assert_eq!(loaded, dict);
        assert_eq!(loaded.analyze("ženu").len(), 2);
        assert!(loaded.analyze("unknown").is_empty());

        let bad_format = json.replace(MORPHO_DICTIONARY_FORMAT, "other-format");
        assert!(matches!(
            InMemoryMorphoDictionary::from_json_str(&bad_format),
            Err(UdpipeError::Format { .. })
        ));

        let bad_version = json.replace("\"version\": 1", "\"version\": 99");
        assert!(matches!(
            InMemoryMorphoDictionary::from_json_str(&bad_version),
            Err(UdpipeError::Format { .. })
        ));
    }

    #[test]
    fn disambiguate_handles_zero_single_filtered_and_multi_analysis_branches() {
        let mut xpos_vocab = Vocabulary::with_special_tokens();
        let t_noun = xpos_vocab.get_or_insert("NNFS4-----A----");
        let t_noun_alt = xpos_vocab.get_or_insert("NNFS1-----A----");
        let t_verb = xpos_vocab.get_or_insert("VB-S---1P-AA---");

        let mut lemma_vocab = Vocabulary::with_special_tokens();
        let rule_zena = generate_lemma_rule("ženu", "žena", true);
        let l_zena = lemma_vocab.get_or_insert(&rule_zena);

        let mut dict = InMemoryMorphoDictionary::new();
        // Single analysis with tag NOT in xpos_vocab -> still adopted verbatim.
        dict.insert("solo", vec![MorphoAnalysis::new("solo-1_;Y", "OOV_TAG")]);
        // Multi analysis where all tags are OOV -> falls back to None (keep neural prediction).
        dict.insert(
            "all_oov",
            vec![
                MorphoAnalysis::new("a", "OOV1"),
                MorphoAnalysis::new("b", "OOV2"),
            ],
        );
        // Same lemma_id with two tags: higher tag_logit wins, but first full_lemma is preserved.
        dict.insert(
            "same_id",
            vec![
                MorphoAnalysis::new("žena_;first", "NNFS1-----A----"),
                MorphoAnalysis::new("žena_;second", "NNFS4-----A----"),
            ],
        );
        // Multi lemma_id: known rule ("žena") vs unknown rule ("hnát-2").
        dict.insert(
            "ženu",
            vec![
                MorphoAnalysis::new("žena", "NNFS4-----A----"),
                MorphoAnalysis::new("hnát-2_^(pohyb)", "VB-S---1P-AA---"),
            ],
        );

        let mut tag_logits = vec![0.0f32; xpos_vocab.len()];
        tag_logits[t_noun] = 2.0;
        tag_logits[t_noun_alt] = 1.0;
        tag_logits[t_verb] = 2.5; // exactly +0.5 above t_noun -> strict `>` keeps known candidate

        let mut lemma_logits = vec![0.0f32; lemma_vocab.len()];
        lemma_logits[l_zena] = 3.0;

        // 0 analyses -> None
        assert_eq!(
            disambiguate_token(
                "missing",
                &dict,
                &xpos_vocab,
                &lemma_vocab,
                true,
                &tag_logits,
                &lemma_logits
            )
            .unwrap(),
            None
        );

        // 1 analysis -> direct adoption
        assert_eq!(
            disambiguate_token(
                "solo",
                &dict,
                &xpos_vocab,
                &lemma_vocab,
                true,
                &tag_logits,
                &lemma_logits
            )
            .unwrap(),
            Some(MorphoDisambiguation::new("OOV_TAG", "solo-1_;Y"))
        );

        // 2 analyses all OOV -> None
        assert_eq!(
            disambiguate_token(
                "all_oov",
                &dict,
                &xpos_vocab,
                &lemma_vocab,
                true,
                &tag_logits,
                &lemma_logits
            )
            .unwrap(),
            None
        );

        // Same lemma_id -> preserves first full_lemma ("žena_;first") with higher-logit tag
        assert_eq!(
            disambiguate_token(
                "same_id",
                &dict,
                &xpos_vocab,
                &lemma_vocab,
                true,
                &tag_logits,
                &lemma_logits
            )
            .unwrap(),
            Some(MorphoDisambiguation::new("NNFS4-----A----", "žena_;first"))
        );

        // Exact +0.5 tie (2.5 == 2.0 + 0.5) -> strict `>` keeps known candidate ("žena")
        assert_eq!(
            disambiguate_token(
                "ženu",
                &dict,
                &xpos_vocab,
                &lemma_vocab,
                true,
                &tag_logits,
                &lemma_logits
            )
            .unwrap(),
            Some(MorphoDisambiguation::new("NNFS4-----A----", "žena"))
        );

        // Strictly above +0.5 margin (2.51 > 2.0 + 0.5) -> switches to unknown candidate ("hnát-2_^(pohyb)")
        tag_logits[t_verb] = 2.51;
        assert_eq!(
            disambiguate_token(
                "ženu",
                &dict,
                &xpos_vocab,
                &lemma_vocab,
                true,
                &tag_logits,
                &lemma_logits
            )
            .unwrap(),
            Some(MorphoDisambiguation::new(
                "VB-S---1P-AA---",
                "hnát-2_^(pohyb)"
            ))
        );

        // Sentence wrapper validates shapes and rejects NaN
        let mut bad_tag_logits = tag_logits.clone();
        bad_tag_logits[0] = f32::NAN;
        assert!(matches!(
            disambiguate_token(
                "ženu",
                &dict,
                &xpos_vocab,
                &lemma_vocab,
                true,
                &bad_tag_logits,
                &lemma_logits
            ),
            Err(UdpipeError::Tensor(_))
        ));
    }
}
