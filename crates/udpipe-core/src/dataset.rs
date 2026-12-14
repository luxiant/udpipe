//! UDPipe 2 dataset representation, deterministic vocabulary mappings, and length-bucket batching.
//!
//! Connects directly to the lossless [`Sentence`] model and CoNLL-U reader while
//! isolating versioned JSON mapping serialization without Python `pickle` dependencies.

// DD:DQ-26 — Implement deterministic Vocabulary, 9-factor DatasetMappings, Dataset, and length-bucket batching.
// DD:DQ-29 — Adopt 9-factor FactorKind, PAD/UNK/ROOT constants, 5-field DatasetOptions, and versioned DatasetMappings JSON schema.
// DD:DQ-14 — Enforce #[non_exhaustive], versioned mapping format, and internal serde isolation.
// DD:F-1 — Guarantee deterministic lookup, reproducible PRNG shuffling, and explicit error propagation.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::input_format::new_conllu_input_format;
use crate::lemma::generate_lemma_rule;
use crate::sentence::Sentence;

/// Reserved vocabulary ID for padding entries (`"<pad>"`).
pub const PAD_ID: usize = 0;
/// Reserved vocabulary ID for unknown out-of-vocabulary entries (`"<unk>"`).
pub const UNK_ID: usize = 1;
/// Reserved vocabulary ID for the virtual sentence root (`"<root>"`).
pub const ROOT_ID: usize = 2;

/// Reserved token string for padding entries.
pub const PAD_TOKEN: &str = "<pad>";
/// Reserved token string for unknown entries.
pub const UNK_TOKEN: &str = "<unk>";
/// Reserved token string for the virtual sentence root.
pub const ROOT_TOKEN: &str = "<root>";

/// Default maximum number of characters retained per word form in character batches.
pub const DEFAULT_MAX_FORM_LENGTH: usize = 64;
/// Default minimum corpus frequency for keeping a word form in the `FORMS` vocabulary.
pub const DEFAULT_MIN_FORM_FREQUENCY: usize = 2;

/// Self-describing format identifier stored in serialized [`DatasetMappings`] JSON.
pub const DATASET_MAPPINGS_FORMAT: &str = "udpipe-dataset-mappings";
/// Current schema version of serialized [`DatasetMappings`] JSON.
pub const DATASET_MAPPINGS_VERSION: u32 = 1;

/// CoNLL-U factor kinds tracked by UDPipe 2 datasets (matching `UDPipe2Dataset.FACTORS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum FactorKind {
    /// Surface forms (`FORMS = 0`, carries virtual root and character sequences).
    Forms,
    /// Edit-script lemma rules (`LEMMAS = 1`).
    Lemmas,
    /// Universal part-of-speech tags (`UPOS = 2`).
    Upos,
    /// Language-specific part-of-speech tags (`XPOS = 3`).
    Xpos,
    /// Morphological features (`FEATS = 4`).
    Feats,
    /// Syntactic head indices (`HEAD = 5`, integer-encoded rather than vocabulary-mapped).
    Head,
    /// Universal dependency relations (`DEPREL = 6`).
    Deprel,
    /// Enhanced dependency graphs (`DEPS = 7`).
    Deps,
    /// Miscellaneous annotations (`MISC = 8`).
    Misc,
}

impl FactorKind {
    /// All nine UDPipe 2 factors in canonical column order.
    pub const ALL: [Self; 9] = [
        Self::Forms,
        Self::Lemmas,
        Self::Upos,
        Self::Xpos,
        Self::Feats,
        Self::Head,
        Self::Deprel,
        Self::Deps,
        Self::Misc,
    ];

    /// Returns the zero-based factor index matching `UDPipe2Dataset`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Forms => 0,
            Self::Lemmas => 1,
            Self::Upos => 2,
            Self::Xpos => 3,
            Self::Feats => 4,
            Self::Head => 5,
            Self::Deprel => 6,
            Self::Deps => 7,
            Self::Misc => 8,
        }
    }

    /// Returns the canonical uppercase factor name matching `UDPipe2Dataset.FACTORS_MAP`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Forms => "FORMS",
            Self::Lemmas => "LEMMAS",
            Self::Upos => "UPOS",
            Self::Xpos => "XPOS",
            Self::Feats => "FEATS",
            Self::Head => "HEAD",
            Self::Deprel => "DEPREL",
            Self::Deps => "DEPS",
            Self::Misc => "MISC",
        }
    }

    /// Parses a canonical uppercase factor name.
    pub fn parse_name(name: &str) -> UdpipeResult<Self> {
        match name {
            "FORMS" => Ok(Self::Forms),
            "LEMMAS" => Ok(Self::Lemmas),
            "UPOS" => Ok(Self::Upos),
            "XPOS" => Ok(Self::Xpos),
            "FEATS" => Ok(Self::Feats),
            "HEAD" => Ok(Self::Head),
            "DEPREL" => Ok(Self::Deprel),
            "DEPS" => Ok(Self::Deps),
            "MISC" => Ok(Self::Misc),
            other => Err(dataset_format_error(format!(
                "unknown dataset factor name '{other}'"
            ))),
        }
    }

    /// Returns `true` if sequences of this factor prepend [`ROOT_ID`] (`Forms` only).
    #[must_use]
    pub const fn has_root(self) -> bool {
        matches!(self, Self::Forms)
    }

    /// Returns `true` if this factor carries character-level encodings (`Forms` only).
    #[must_use]
    pub const fn has_characters(self) -> bool {
        matches!(self, Self::Forms)
    }
}

/// Deterministic string-to-integer vocabulary backed by `Vec<String>` and `BTreeMap`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Vocabulary {
    tokens: Vec<String>,
    token_to_id: BTreeMap<String, usize>,
}

impl Vocabulary {
    /// Creates an empty vocabulary.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tokens: Vec::new(),
            token_to_id: BTreeMap::new(),
        }
    }

    /// Creates a vocabulary pre-populated with `<pad>` (`0`), `<unk>` (`1`), and `<root>` (`2`).
    #[must_use]
    pub fn with_special_tokens() -> Self {
        let mut vocab = Self::new();
        let pad_id = vocab.get_or_insert(PAD_TOKEN);
        let unk_id = vocab.get_or_insert(UNK_TOKEN);
        let root_id = vocab.get_or_insert(ROOT_TOKEN);
        debug_assert_eq!(pad_id, PAD_ID);
        debug_assert_eq!(unk_id, UNK_ID);
        debug_assert_eq!(root_id, ROOT_ID);
        vocab
    }

    /// Builds a vocabulary from an ordered list of unique tokens.
    ///
    /// Returns [`UdpipeError::Format`] if duplicate tokens are encountered.
    pub fn from_tokens(tokens: Vec<String>) -> UdpipeResult<Self> {
        let mut token_to_id = BTreeMap::new();
        for (idx, token) in tokens.iter().enumerate() {
            if token_to_id.insert(token.clone(), idx).is_some() {
                return Err(dataset_format_error(format!(
                    "duplicate vocabulary entry '{token}' at index {idx}"
                )));
            }
        }
        Ok(Self {
            tokens,
            token_to_id,
        })
    }

    /// Returns the number of entries in this vocabulary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` if this vocabulary contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Returns the existing ID for `token`, or inserts it at the end and returns its new ID.
    pub fn get_or_insert(&mut self, token: &str) -> usize {
        if let Some(&id) = self.token_to_id.get(token) {
            return id;
        }
        let id = self.tokens.len();
        self.tokens.push(token.to_string());
        self.token_to_id.insert(token.to_string(), id);
        id
    }

    /// Looks up the ID for `token`, returning `None` if absent.
    #[must_use]
    pub fn id_of(&self, token: &str) -> Option<usize> {
        self.token_to_id.get(token).copied()
    }

    /// Looks up the ID for `token`, returning [`UNK_ID`] (`1`) when absent.
    #[must_use]
    pub fn id_or_unk(&self, token: &str) -> usize {
        self.token_to_id.get(token).copied().unwrap_or(UNK_ID)
    }

    /// Returns the token string at `id`, if within bounds.
    #[must_use]
    pub fn token(&self, id: usize) -> Option<&str> {
        self.tokens.get(id).map(String::as_str)
    }

    /// Returns all vocabulary tokens in ascending ID order.
    #[must_use]
    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    fn validate_special_tokens(&self, label: &str) -> UdpipeResult<()> {
        if self.token(PAD_ID) != Some(PAD_TOKEN)
            || self.token(UNK_ID) != Some(UNK_TOKEN)
            || self.token(ROOT_ID) != Some(ROOT_TOKEN)
        {
            return Err(dataset_format_error(format!(
                "vocabulary '{label}' must begin with ['{PAD_TOKEN}', '{UNK_TOKEN}', '{ROOT_TOKEN}']"
            )));
        }
        Ok(())
    }
}

/// Configuration controlling dataset encoding, truncation, and vocabulary construction.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DatasetOptions {
    /// Optional maximum number of tokens per sentence; excess tokens are truncated.
    pub max_sentence_len: Option<usize>,
    /// Maximum number of characters retained per word form in character batches (default `64`).
    pub max_form_length: usize,
    /// Minimum training-set frequency required to keep a word form in `FORMS` (default `2`).
    pub min_form_frequency: usize,
    /// Explicit lemma-rule `allow_copy` mode, or `None` to auto-select the smaller rule set.
    pub allow_copy_lemma_rule: Option<bool>,
    /// Optional variant name overriding `# variant = ...` comments on all sentences.
    pub override_variant: Option<String>,
}

impl Default for DatasetOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl DatasetOptions {
    /// Creates default UDPipe 2 dataset options.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_sentence_len: None,
            max_form_length: DEFAULT_MAX_FORM_LENGTH,
            min_form_frequency: DEFAULT_MIN_FORM_FREQUENCY,
            allow_copy_lemma_rule: None,
            override_variant: None,
        }
    }

    /// Sets `max_sentence_len`.
    #[must_use]
    pub const fn with_max_sentence_len(mut self, max_sentence_len: Option<usize>) -> Self {
        self.max_sentence_len = max_sentence_len;
        self
    }

    /// Sets `max_form_length`.
    #[must_use]
    pub const fn with_max_form_length(mut self, max_form_length: usize) -> Self {
        self.max_form_length = max_form_length;
        self
    }

    /// Sets `min_form_frequency`.
    #[must_use]
    pub const fn with_min_form_frequency(mut self, min_form_frequency: usize) -> Self {
        self.min_form_frequency = min_form_frequency;
        self
    }

    /// Sets `allow_copy_lemma_rule`.
    #[must_use]
    pub const fn with_allow_copy_lemma_rule(mut self, allow_copy: Option<bool>) -> Self {
        self.allow_copy_lemma_rule = allow_copy;
        self
    }

    /// Sets `override_variant`.
    #[must_use]
    pub fn with_override_variant(mut self, variant: Option<String>) -> Self {
        self.override_variant = variant;
        self
    }

    fn validate(&self) -> UdpipeResult<()> {
        if self.max_sentence_len == Some(0) {
            return Err(UdpipeError::InvalidOption(
                "max_sentence_len must be greater than zero when specified".to_string(),
            ));
        }
        if self.max_form_length == 0 {
            return Err(UdpipeError::InvalidOption(
                "max_form_length must be greater than zero".to_string(),
            ));
        }
        if self.min_form_frequency == 0 {
            return Err(UdpipeError::InvalidOption(
                "min_form_frequency must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

/// Per-factor metadata and vocabulary stored inside [`DatasetMappings`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FactorMapping {
    /// Factor kind represented by this mapping.
    pub kind: FactorKind,
    /// Whether encoded sequences prepend [`ROOT_ID`].
    pub with_root: bool,
    /// Whether this factor uses character-level encodings.
    pub characters: bool,
    /// Vocabulary for this factor.
    pub vocab: Vocabulary,
}

impl FactorMapping {
    /// Creates a new factor mapping initialized with standard UDPipe 2 special tokens.
    #[must_use]
    pub fn new(kind: FactorKind) -> Self {
        Self {
            kind,
            with_root: kind.has_root(),
            characters: kind.has_characters(),
            vocab: Vocabulary::with_special_tokens(),
        }
    }
}

/// Versioned vocabulary and configuration mappings replacing UDPipe 2's `mappings.pickle`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DatasetMappings {
    /// Self-describing format identifier (`"udpipe-dataset-mappings"`).
    pub format: String,
    /// Schema version (`1`).
    pub version: u32,
    /// Whether lemma edit scripts permit copy (`→`) operations.
    pub allow_copy_lemma_rule: bool,
    /// Dimension of external contextualized word embeddings (`0` when unused).
    pub embeddings_size: usize,
    /// Variant identifier vocabulary populated from `# variant = ...` comments.
    pub variants: Vocabulary,
    /// Factor vocabularies keyed by [`FactorKind`].
    pub factors: BTreeMap<FactorKind, FactorMapping>,
    /// Character alphabet vocabulary for [`FactorKind::Forms`].
    pub char_vocab: Vocabulary,
}

impl DatasetMappings {
    /// Creates a fresh empty mapping set initialized with UDPipe 2 special tokens.
    #[must_use]
    pub fn new(allow_copy_lemma_rule: bool) -> Self {
        let mut factors = BTreeMap::new();
        for kind in FactorKind::ALL {
            factors.insert(kind, FactorMapping::new(kind));
        }
        Self {
            format: DATASET_MAPPINGS_FORMAT.to_string(),
            version: DATASET_MAPPINGS_VERSION,
            allow_copy_lemma_rule,
            embeddings_size: 0,
            variants: Vocabulary::new(),
            factors,
            char_vocab: Vocabulary::with_special_tokens(),
        }
    }

    /// Returns the [`FactorMapping`] for `kind`, if present.
    #[must_use]
    pub fn factor(&self, kind: FactorKind) -> Option<&FactorMapping> {
        self.factors.get(&kind)
    }

    /// Returns the [`Vocabulary`] for `kind`, if present.
    #[must_use]
    pub fn factor_vocab(&self, kind: FactorKind) -> Option<&Vocabulary> {
        self.factors.get(&kind).map(|m| &m.vocab)
    }

    /// Serializes these mappings into deterministic versioned JSON.
    pub fn to_json_string(&self) -> UdpipeResult<String> {
        self.validate()?;
        let mut factors = Vec::with_capacity(FactorKind::ALL.len());
        for kind in FactorKind::ALL {
            let mapping = self.factors.get(&kind).ok_or_else(|| {
                dataset_format_error(format!("missing factor '{}' in mappings", kind.as_str()))
            })?;
            factors.push(FactorMappingDto {
                kind: kind.as_str().to_string(),
                with_root: mapping.with_root,
                characters: mapping.characters,
                tokens: mapping.vocab.tokens().to_vec(),
            });
        }
        let dto = DatasetMappingsDto {
            format: self.format.clone(),
            version: self.version,
            allow_copy_lemma_rule: self.allow_copy_lemma_rule,
            embeddings_size: self.embeddings_size,
            variants: self.variants.tokens().to_vec(),
            factors,
            char_vocab: self.char_vocab.tokens().to_vec(),
        };
        serde_json::to_string_pretty(&dto).map_err(UdpipeError::from)
    }

    /// Deserializes mappings from versioned JSON, rejecting unknown formats or versions.
    pub fn from_json_str(json: &str) -> UdpipeResult<Self> {
        let dto: DatasetMappingsDto = serde_json::from_str(json)?;
        if dto.format != DATASET_MAPPINGS_FORMAT {
            return Err(dataset_format_error(format!(
                "unsupported dataset mappings format '{}'; expected '{DATASET_MAPPINGS_FORMAT}'",
                dto.format
            )));
        }
        if dto.version != DATASET_MAPPINGS_VERSION {
            return Err(dataset_format_error(format!(
                "unsupported dataset mappings version {}; expected {DATASET_MAPPINGS_VERSION}",
                dto.version
            )));
        }

        let variants = Vocabulary::from_tokens(dto.variants)?;
        let char_vocab = Vocabulary::from_tokens(dto.char_vocab)?;
        char_vocab.validate_special_tokens("char_vocab")?;

        let mut factors = BTreeMap::new();
        for item in dto.factors {
            let kind = FactorKind::parse_name(&item.kind)?;
            let vocab = Vocabulary::from_tokens(item.tokens)?;
            vocab.validate_special_tokens(kind.as_str())?;
            let mapping = FactorMapping {
                kind,
                with_root: item.with_root,
                characters: item.characters,
                vocab,
            };
            if factors.insert(kind, mapping).is_some() {
                return Err(dataset_format_error(format!(
                    "duplicate factor '{}' in dataset mappings",
                    kind.as_str()
                )));
            }
        }

        let mappings = Self {
            format: dto.format,
            version: dto.version,
            allow_copy_lemma_rule: dto.allow_copy_lemma_rule,
            embeddings_size: dto.embeddings_size,
            variants,
            factors,
            char_vocab,
        };
        mappings.validate()?;
        Ok(mappings)
    }

    fn validate(&self) -> UdpipeResult<()> {
        if self.format != DATASET_MAPPINGS_FORMAT {
            return Err(dataset_format_error(format!(
                "unsupported dataset mappings format '{}'",
                self.format
            )));
        }
        if self.version != DATASET_MAPPINGS_VERSION {
            return Err(dataset_format_error(format!(
                "unsupported dataset mappings version {}",
                self.version
            )));
        }
        self.char_vocab.validate_special_tokens("char_vocab")?;
        for kind in FactorKind::ALL {
            let mapping = self.factors.get(&kind).ok_or_else(|| {
                dataset_format_error(format!(
                    "missing required factor '{}' in dataset mappings",
                    kind.as_str()
                ))
            })?;
            if mapping.kind != kind {
                return Err(dataset_format_error(format!(
                    "mismatched factor key '{}' and mapping kind '{}'",
                    kind.as_str(),
                    mapping.kind.as_str()
                )));
            }
            mapping.vocab.validate_special_tokens(kind.as_str())?;
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct FactorMappingDto {
    kind: String,
    with_root: bool,
    characters: bool,
    tokens: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct DatasetMappingsDto {
    format: String,
    version: u32,
    allow_copy_lemma_rule: bool,
    embeddings_size: usize,
    variants: Vec<String>,
    factors: Vec<FactorMappingDto>,
    char_vocab: Vec<String>,
}

/// Encoded integer representation of a single sentence in a [`Dataset`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodedSentence {
    /// Original zero-based sentence index in the source corpus.
    pub sentence_index: usize,
    /// Number of real words in this encoded sentence (excluding virtual root).
    pub word_count: usize,
    /// Variant vocabulary ID for this sentence.
    pub variant_id: usize,
    /// Surface form IDs (`length == word_count + 1`, prefixed with [`ROOT_ID`]).
    pub form_ids: Vec<usize>,
    /// Character vocabulary ID sequences (`length == word_count + 1`, prefixed with `[ROOT_ID]`).
    pub char_seqs: Vec<Vec<usize>>,
    /// Generated edit-script lemma rules (`length == word_count`).
    pub lemma_rules: Vec<String>,
    /// Lemma rule vocabulary IDs (`length == word_count`).
    pub lemma_rule_ids: Vec<usize>,
    /// UPOS tag vocabulary IDs (`length == word_count`).
    pub upos_ids: Vec<usize>,
    /// XPOS tag vocabulary IDs (`length == word_count`).
    pub xpos_ids: Vec<usize>,
    /// Morphological feature vocabulary IDs (`length == word_count`).
    pub feats_ids: Vec<usize>,
    /// Dependency head indices (`length == word_count`, `-1` when unset).
    pub heads: Vec<i32>,
    /// Dependency relation vocabulary IDs (`length == word_count`).
    pub deprel_ids: Vec<usize>,
    /// Enhanced dependency vocabulary IDs (`length == word_count`).
    pub deps_ids: Vec<usize>,
    /// MISC column vocabulary IDs (`length == word_count`).
    pub misc_ids: Vec<usize>,
}

impl EncodedSentence {
    /// Returns the encoded vocabulary ID slice for `kind`, or `None` for [`FactorKind::Head`].
    #[must_use]
    pub fn factor_ids(&self, kind: FactorKind) -> Option<&[usize]> {
        match kind {
            FactorKind::Forms => Some(&self.form_ids),
            FactorKind::Lemmas => Some(&self.lemma_rule_ids),
            FactorKind::Upos => Some(&self.upos_ids),
            FactorKind::Xpos => Some(&self.xpos_ids),
            FactorKind::Feats => Some(&self.feats_ids),
            FactorKind::Head => None,
            FactorKind::Deprel => Some(&self.deprel_ids),
            FactorKind::Deps => Some(&self.deps_ids),
            FactorKind::Misc => Some(&self.misc_ids),
        }
    }
}

/// Padded rectangular micro-batch produced by [`Dataset::batches`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DatasetBatch {
    /// Original corpus sentence indices included in this batch.
    pub sentence_indices: Vec<usize>,
    /// Number of sentences in this batch.
    pub batch_size: usize,
    /// Maximum real word count among sentences in this batch.
    pub max_word_len: usize,
    /// Real word count for each sentence in this batch (`length == batch_size`).
    pub sentence_lengths: Vec<usize>,
    /// Variant ID for each sentence in this batch (`length == batch_size`).
    pub variant_ids: Vec<usize>,
    /// Flattened `batch_size x (max_word_len + 1)` surface form ID matrix padded with [`PAD_ID`].
    pub form_ids: Vec<usize>,
    /// Flattened `batch_size x max_word_len` lemma rule ID matrix padded with [`PAD_ID`].
    pub lemma_rule_ids: Vec<usize>,
    /// Flattened `batch_size x max_word_len` UPOS ID matrix padded with [`PAD_ID`].
    pub upos_ids: Vec<usize>,
    /// Flattened `batch_size x max_word_len` XPOS ID matrix padded with [`PAD_ID`].
    pub xpos_ids: Vec<usize>,
    /// Flattened `batch_size x max_word_len` FEATS ID matrix padded with [`PAD_ID`].
    pub feats_ids: Vec<usize>,
    /// Flattened `batch_size x max_word_len` head index matrix padded with `0`.
    pub heads: Vec<i32>,
    /// Flattened `batch_size x max_word_len` DEPREL ID matrix padded with [`PAD_ID`].
    pub deprel_ids: Vec<usize>,
    /// Flattened `batch_size x max_word_len` DEPS ID matrix padded with [`PAD_ID`].
    pub deps_ids: Vec<usize>,
    /// Flattened `batch_size x max_word_len` MISC ID matrix padded with [`PAD_ID`].
    pub misc_ids: Vec<usize>,
    /// Flattened `batch_size x (max_word_len + 1)` indices into deduplicated `charseqs`.
    pub charseq_ids: Vec<usize>,
    /// Maximum character sequence length in `charseqs` (bounded by `max_form_length`).
    pub max_char_len: usize,
    /// Lengths of each deduplicated character sequence in `charseqs`.
    pub charseq_lengths: Vec<usize>,
    /// Flattened `charseq_lengths.len() x max_char_len` character ID matrix padded with [`PAD_ID`].
    pub charseqs: Vec<usize>,
}

/// Encoded UDPipe 2 corpus with deterministic vocabulary mappings and batch generation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Dataset {
    mappings: DatasetMappings,
    sentences: Vec<EncodedSentence>,
    max_form_length: usize,
}

impl Dataset {
    /// Encodes a slice of [`Sentence`] values into a [`Dataset`].
    ///
    /// When `mappings` is `None`, vocabularies, variant maps, and lemma copy mode are
    /// built from `sentences` (training mode). When `mappings` is `Some`, all lookups
    /// are frozen against the supplied mappings and unseen entries map to [`UNK_ID`].
    pub fn from_sentences(
        sentences: &[Sentence],
        mappings: Option<&DatasetMappings>,
        options: &DatasetOptions,
    ) -> UdpipeResult<Self> {
        options.validate()?;

        let mut active_mappings = match mappings {
            Some(existing) => {
                existing.validate()?;
                existing.clone()
            }
            None => {
                let allow_copy = match options.allow_copy_lemma_rule {
                    Some(explicit) => explicit,
                    None => choose_allow_copy(sentences, options.max_sentence_len),
                };
                DatasetMappings::new(allow_copy)
            }
        };
        let frozen = mappings.is_some();

        let form_counts = if frozen {
            BTreeMap::new()
        } else {
            count_forms(sentences, options.max_sentence_len)
        };

        let mut encoded = Vec::with_capacity(sentences.len());
        let mut current_variant = String::new();

        for (sentence_index, sentence) in sentences.iter().enumerate() {
            if let Some(found) = extract_variant_comment(sentence) {
                current_variant = found.to_string();
            }
            let effective_variant = options
                .override_variant
                .as_deref()
                .unwrap_or(current_variant.as_str());

            let variant_id = if frozen {
                active_mappings
                    .variants
                    .id_of(effective_variant)
                    .unwrap_or(0)
            } else {
                active_mappings.variants.get_or_insert(effective_variant)
            };

            let all_words = sentence.real_words();
            let word_limit = match options.max_sentence_len {
                Some(limit) => all_words.len().min(limit),
                None => all_words.len(),
            };
            let words = &all_words[..word_limit];

            let mut form_ids = Vec::with_capacity(word_limit + 1);
            let mut char_seqs = Vec::with_capacity(word_limit + 1);
            form_ids.push(ROOT_ID);
            char_seqs.push(vec![ROOT_ID]);

            let mut lemma_rules = Vec::with_capacity(word_limit);
            let mut lemma_rule_ids = Vec::with_capacity(word_limit);
            let mut upos_ids = Vec::with_capacity(word_limit);
            let mut xpos_ids = Vec::with_capacity(word_limit);
            let mut feats_ids = Vec::with_capacity(word_limit);
            let mut heads = Vec::with_capacity(word_limit);
            let mut deprel_ids = Vec::with_capacity(word_limit);
            let mut deps_ids = Vec::with_capacity(word_limit);
            let mut misc_ids = Vec::with_capacity(word_limit);

            for word in words {
                // Character sequence encoding for FORMS.
                let mut chars = Vec::new();
                for ch in word.form.chars() {
                    let ch_str = ch.to_string();
                    let ch_id = if frozen {
                        active_mappings.char_vocab.id_or_unk(&ch_str)
                    } else {
                        active_mappings.char_vocab.get_or_insert(&ch_str)
                    };
                    chars.push(ch_id);
                }
                char_seqs.push(chars);

                // FORMS vocabulary encoding with frequency cutoff in training mode.
                let form_id = if frozen {
                    lookup_factor_or_unk(&active_mappings, FactorKind::Forms, &word.form)?
                } else {
                    let freq = form_counts.get(word.form.as_str()).copied().unwrap_or(0);
                    if freq < options.min_form_frequency {
                        UNK_ID
                    } else {
                        insert_factor_token(&mut active_mappings, FactorKind::Forms, &word.form)?
                    }
                };
                form_ids.push(form_id);

                // LEMMAS edit-script rule encoding.
                let lemma_rule = generate_lemma_rule(
                    &word.form,
                    &word.lemma,
                    active_mappings.allow_copy_lemma_rule,
                );
                let lemma_id = encode_factor(
                    &mut active_mappings,
                    FactorKind::Lemmas,
                    &lemma_rule,
                    frozen,
                )?;
                lemma_rules.push(lemma_rule);
                lemma_rule_ids.push(lemma_id);

                upos_ids.push(encode_factor(
                    &mut active_mappings,
                    FactorKind::Upos,
                    conllu_or_underscore(&word.upostag),
                    frozen,
                )?);
                xpos_ids.push(encode_factor(
                    &mut active_mappings,
                    FactorKind::Xpos,
                    conllu_or_underscore(&word.xpostag),
                    frozen,
                )?);
                feats_ids.push(encode_factor(
                    &mut active_mappings,
                    FactorKind::Feats,
                    conllu_or_underscore(&word.feats),
                    frozen,
                )?);

                let head_val = match word.head {
                    Some(head) => i32::try_from(head).map_err(|_| {
                        dataset_format_error(format!(
                            "sentence {sentence_index} head index {head} exceeds i32::MAX"
                        ))
                    })?,
                    None => -1,
                };
                heads.push(head_val);

                deprel_ids.push(encode_factor(
                    &mut active_mappings,
                    FactorKind::Deprel,
                    conllu_or_underscore(&word.deprel),
                    frozen,
                )?);
                deps_ids.push(encode_factor(
                    &mut active_mappings,
                    FactorKind::Deps,
                    conllu_or_underscore(&word.deps),
                    frozen,
                )?);
                misc_ids.push(encode_factor(
                    &mut active_mappings,
                    FactorKind::Misc,
                    conllu_or_underscore(&word.misc),
                    frozen,
                )?);
            }

            encoded.push(EncodedSentence {
                sentence_index,
                word_count: word_limit,
                variant_id,
                form_ids,
                char_seqs,
                lemma_rules,
                lemma_rule_ids,
                upos_ids,
                xpos_ids,
                feats_ids,
                heads,
                deprel_ids,
                deps_ids,
                misc_ids,
            });
        }

        Ok(Self {
            mappings: active_mappings,
            sentences: encoded,
            max_form_length: options.max_form_length,
        })
    }

    /// Parses CoNLL-U text via the core CoNLL-U reader and encodes it into a [`Dataset`].
    pub fn from_conllu(
        text: &str,
        mappings: Option<&DatasetMappings>,
        options: &DatasetOptions,
    ) -> UdpipeResult<Self> {
        let mut reader = new_conllu_input_format("")?;
        let sentences = reader.read_sentences(text)?;
        Self::from_sentences(&sentences, mappings, options)
    }

    /// Returns the number of encoded sentences in this dataset.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sentences.len()
    }

    /// Returns `true` if this dataset contains no sentences.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty()
    }

    /// Returns the dataset's vocabulary and factor mappings.
    #[must_use]
    pub fn mappings(&self) -> &DatasetMappings {
        &self.mappings
    }

    /// Returns all encoded sentences in original corpus order.
    #[must_use]
    pub fn sentences(&self) -> &[EncodedSentence] {
        &self.sentences
    }

    /// Partitions sentences into padded micro-batches of size at most `batch_size`.
    ///
    /// - Returns [`UdpipeError::InvalidOption`] when `batch_size == 0`.
    /// - When `seed` is `None`, sentences are stably sorted by ascending word count
    ///   (length-bucketed) to minimize padding overhead during inference.
    /// - When `seed` is `Some(seed)`, sentence order is deterministically shuffled
    ///   using a pure safe Rust SplitMix64 PRNG without external crates.
    pub fn batches(&self, batch_size: usize, seed: Option<u64>) -> UdpipeResult<Vec<DatasetBatch>> {
        if batch_size == 0 {
            return Err(UdpipeError::InvalidOption(
                "batch_size must be greater than zero".to_string(),
            ));
        }
        if self.sentences.is_empty() {
            return Ok(Vec::new());
        }

        let mut order: Vec<usize> = (0..self.sentences.len()).collect();
        match seed {
            None => {
                order.sort_by_key(|&idx| (self.sentences[idx].word_count, idx));
            }
            Some(seed_val) => {
                deterministic_shuffle(&mut order, seed_val);
            }
        }

        let mut batches = Vec::with_capacity(order.len().div_ceil(batch_size));
        for chunk in order.chunks(batch_size) {
            batches.push(self.build_batch(chunk));
        }
        Ok(batches)
    }

    fn build_batch(&self, indices: &[usize]) -> DatasetBatch {
        let batch_size = indices.len();
        let max_word_len = indices
            .iter()
            .map(|&idx| self.sentences[idx].word_count)
            .max()
            .unwrap_or(0);
        let form_stride = max_word_len + 1;

        let mut sentence_indices = Vec::with_capacity(batch_size);
        let mut sentence_lengths = Vec::with_capacity(batch_size);
        let mut variant_ids = Vec::with_capacity(batch_size);

        let mut form_ids = vec![PAD_ID; batch_size * form_stride];
        let mut lemma_rule_ids = vec![PAD_ID; batch_size * max_word_len];
        let mut upos_ids = vec![PAD_ID; batch_size * max_word_len];
        let mut xpos_ids = vec![PAD_ID; batch_size * max_word_len];
        let mut feats_ids = vec![PAD_ID; batch_size * max_word_len];
        let mut heads = vec![0i32; batch_size * max_word_len];
        let mut deprel_ids = vec![PAD_ID; batch_size * max_word_len];
        let mut deps_ids = vec![PAD_ID; batch_size * max_word_len];
        let mut misc_ids = vec![PAD_ID; batch_size * max_word_len];

        let mut charseq_ids = vec![PAD_ID; batch_size * form_stride];
        let mut unique_charseq_map: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        let mut unique_charseqs: Vec<Vec<usize>> = Vec::new();

        for (row, &idx) in indices.iter().enumerate() {
            let sent = &self.sentences[idx];
            sentence_indices.push(sent.sentence_index);
            sentence_lengths.push(sent.word_count);
            variant_ids.push(sent.variant_id);

            let form_row_start = row * form_stride;
            let form_len = sent.form_ids.len();
            form_ids[form_row_start..form_row_start + form_len].copy_from_slice(&sent.form_ids);

            for (col, seq) in sent.char_seqs.iter().enumerate() {
                let truncated_len = seq.len().min(self.max_form_length);
                let key = seq[..truncated_len].to_vec();
                let seq_id = match unique_charseq_map.get(&key) {
                    Some(&existing) => existing,
                    None => {
                        let next_id = unique_charseqs.len();
                        unique_charseq_map.insert(key.clone(), next_id);
                        unique_charseqs.push(key);
                        next_id
                    }
                };
                charseq_ids[form_row_start + col] = seq_id;
            }

            if max_word_len > 0 && sent.word_count > 0 {
                let word_row_start = row * max_word_len;
                let word_row_end = word_row_start + sent.word_count;
                lemma_rule_ids[word_row_start..word_row_end].copy_from_slice(&sent.lemma_rule_ids);
                upos_ids[word_row_start..word_row_end].copy_from_slice(&sent.upos_ids);
                xpos_ids[word_row_start..word_row_end].copy_from_slice(&sent.xpos_ids);
                feats_ids[word_row_start..word_row_end].copy_from_slice(&sent.feats_ids);
                heads[word_row_start..word_row_end].copy_from_slice(&sent.heads);
                deprel_ids[word_row_start..word_row_end].copy_from_slice(&sent.deprel_ids);
                deps_ids[word_row_start..word_row_end].copy_from_slice(&sent.deps_ids);
                misc_ids[word_row_start..word_row_end].copy_from_slice(&sent.misc_ids);
            }
        }

        let charseq_lengths: Vec<usize> = unique_charseqs.iter().map(Vec::len).collect();
        let max_char_len = charseq_lengths.iter().copied().max().unwrap_or(0);
        let mut charseqs = vec![PAD_ID; unique_charseqs.len() * max_char_len];
        if max_char_len > 0 {
            for (seq_idx, seq) in unique_charseqs.iter().enumerate() {
                let row_start = seq_idx * max_char_len;
                charseqs[row_start..row_start + seq.len()].copy_from_slice(seq);
            }
        }

        DatasetBatch {
            sentence_indices,
            batch_size,
            max_word_len,
            sentence_lengths,
            variant_ids,
            form_ids,
            lemma_rule_ids,
            upos_ids,
            xpos_ids,
            feats_ids,
            heads,
            deprel_ids,
            deps_ids,
            misc_ids,
            charseq_ids,
            max_char_len,
            charseq_lengths,
            charseqs,
        }
    }
}

fn choose_allow_copy(sentences: &[Sentence], max_sentence_len: Option<usize>) -> bool {
    let mut with_copy = BTreeSet::new();
    let mut without_copy = BTreeSet::new();
    for sentence in sentences {
        let all_words = sentence.real_words();
        let limit = match max_sentence_len {
            Some(max_len) => all_words.len().min(max_len),
            None => all_words.len(),
        };
        for word in &all_words[..limit] {
            with_copy.insert(generate_lemma_rule(&word.form, &word.lemma, true));
            without_copy.insert(generate_lemma_rule(&word.form, &word.lemma, false));
        }
    }
    with_copy.len() < without_copy.len()
}

fn count_forms(sentences: &[Sentence], max_sentence_len: Option<usize>) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for sentence in sentences {
        let all_words = sentence.real_words();
        let limit = match max_sentence_len {
            Some(max_len) => all_words.len().min(max_len),
            None => all_words.len(),
        };
        for word in &all_words[..limit] {
            let entry = counts.entry(word.form.clone()).or_insert(0);
            *entry += 1;
        }
    }
    counts
}

fn extract_variant_comment(sentence: &Sentence) -> Option<&str> {
    let mut found = None;
    for comment in &sentence.comments {
        let trimmed = match comment.strip_prefix('#') {
            Some(rest) => rest.trim_start(),
            None => continue,
        };
        let after_key = match trimmed.strip_prefix("variant") {
            Some(rest) => rest.trim_start(),
            None => continue,
        };
        let after_eq = match after_key.strip_prefix('=') {
            Some(rest) => rest.trim_start(),
            None => continue,
        };
        if let Some(token) = after_eq.split_whitespace().next() {
            found = Some(token);
        }
    }
    found
}

fn conllu_or_underscore(value: &str) -> &str {
    if value.is_empty() { "_" } else { value }
}

fn encode_factor(
    mappings: &mut DatasetMappings,
    kind: FactorKind,
    token: &str,
    frozen: bool,
) -> UdpipeResult<usize> {
    if frozen {
        lookup_factor_or_unk(mappings, kind, token)
    } else {
        insert_factor_token(mappings, kind, token)
    }
}

fn lookup_factor_or_unk(
    mappings: &DatasetMappings,
    kind: FactorKind,
    token: &str,
) -> UdpipeResult<usize> {
    let mapping = mappings.factors.get(&kind).ok_or_else(|| {
        dataset_format_error(format!(
            "missing factor '{}' in dataset mappings",
            kind.as_str()
        ))
    })?;
    Ok(mapping.vocab.id_or_unk(token))
}

fn insert_factor_token(
    mappings: &mut DatasetMappings,
    kind: FactorKind,
    token: &str,
) -> UdpipeResult<usize> {
    let mapping = mappings.factors.get_mut(&kind).ok_or_else(|| {
        dataset_format_error(format!(
            "missing factor '{}' in dataset mappings",
            kind.as_str()
        ))
    })?;
    Ok(mapping.vocab.get_or_insert(token))
}

/// Pure safe Rust SplitMix64 generator for deterministic batch shuffling without external crates.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_index(&mut self, upper_bound_inclusive: usize) -> usize {
        let span = (upper_bound_inclusive as u64) + 1;
        // Rejection sampling avoids modulo bias across arbitrary corpus sizes.
        let zone = u64::MAX - (u64::MAX % span);
        loop {
            let candidate = self.next_u64();
            if candidate < zone {
                return (candidate % span) as usize;
            }
        }
    }
}

fn deterministic_shuffle(items: &mut [usize], seed: u64) {
    if items.len() <= 1 {
        return;
    }
    let mut rng = SplitMix64::new(seed);
    for i in (1..items.len()).rev() {
        let j = rng.gen_index(i);
        items.swap(i, j);
    }
}

fn dataset_format_error(message: impl Into<String>) -> UdpipeError {
    UdpipeError::Format {
        format: "dataset_mappings".to_string(),
        line: None,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_CONLLU: &str = "\
# sent_id = 1
# variant = news
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\t_

# sent_id = 2
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t0\troot\t_\t_

# sent_id = 3
# variant = blog
1\tHello\thello\tINTJ\tUH\t_\t0\troot\t_\t_

# sent_id = 4
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tsleep\tsleep\tVERB\tVBP\t_\t0\troot\t_\t_
4\tnow\tnow\tADV\tRB\t_\t3\tadvmod\t_\t_
";

    #[test]
    fn vocabulary_and_mappings_round_trip_json_and_reject_invalid_versions() {
        let mut vocab = Vocabulary::with_special_tokens();
        assert_eq!(vocab.len(), 3);
        assert!(!vocab.is_empty());
        assert_eq!(vocab.id_of(PAD_TOKEN), Some(PAD_ID));
        assert_eq!(vocab.id_of(UNK_TOKEN), Some(UNK_ID));
        assert_eq!(vocab.id_of(ROOT_TOKEN), Some(ROOT_ID));
        let noun_id = vocab.get_or_insert("NOUN");
        assert_eq!(noun_id, 3);
        assert_eq!(vocab.get_or_insert("NOUN"), 3);
        assert_eq!(vocab.id_or_unk("MISSING"), UNK_ID);
        assert_eq!(vocab.token(3), Some("NOUN"));

        let dataset = Dataset::from_conllu(SAMPLE_CONLLU, None, &DatasetOptions::new()).unwrap();
        let json = dataset.mappings().to_json_string().unwrap();
        let restored = DatasetMappings::from_json_str(&json).unwrap();
        assert_eq!(&restored, dataset.mappings());
        assert_eq!(restored.format, DATASET_MAPPINGS_FORMAT);
        assert_eq!(restored.version, DATASET_MAPPINGS_VERSION);

        let bad_format = json.replace(DATASET_MAPPINGS_FORMAT, "legacy-pickle");
        assert!(matches!(
            DatasetMappings::from_json_str(&bad_format),
            Err(UdpipeError::Format { ref format, .. }) if format == "dataset_mappings"
        ));

        let bad_version = json.replace("\"version\": 1", "\"version\": 99");
        assert!(matches!(
            DatasetMappings::from_json_str(&bad_version),
            Err(UdpipeError::Format { ref format, .. }) if format == "dataset_mappings"
        ));
    }

    #[test]
    fn builds_training_vocab_with_frequency_cutoff_and_freezes_inference_mappings() {
        let options = DatasetOptions::new();
        let train = Dataset::from_conllu(SAMPLE_CONLLU, None, &options).unwrap();
        assert_eq!(train.len(), 4);
        assert!(!train.is_empty());

        // "The" (3x) and "dogs" (2x) pass min_form_frequency=2; "cats" (1x) maps to UNK.
        let forms_vocab = train.mappings().factor_vocab(FactorKind::Forms).unwrap();
        assert!(forms_vocab.id_of("The").is_some());
        assert!(forms_vocab.id_of("dogs").is_some());
        assert_eq!(forms_vocab.id_of("cats"), None);
        assert_eq!(train.sentences()[0].form_ids[0], ROOT_ID);
        assert_eq!(train.sentences()[1].form_ids[2], UNK_ID);

        // Variant propagation: sent 0 & 1 -> "news", sent 2 & 3 -> "blog".
        assert_eq!(train.mappings().variants.tokens(), &["news", "blog"]);
        assert_eq!(train.sentences()[0].variant_id, 0);
        assert_eq!(train.sentences()[1].variant_id, 0);
        assert_eq!(train.sentences()[2].variant_id, 1);
        assert_eq!(train.sentences()[3].variant_id, 1);

        // Inference mode freezes mappings and maps unseen tokens to UNK_ID.
        let unseen = "\
1\tUnseenWord\tunseenword\tPROPN\tNNP\t_\t0\troot\t_\t_
";
        let eval = Dataset::from_conllu(unseen, Some(train.mappings()), &options).unwrap();
        assert_eq!(eval.mappings(), train.mappings());
        assert_eq!(eval.sentences()[0].form_ids[1], UNK_ID);
        assert_eq!(eval.sentences()[0].upos_ids[0], UNK_ID);
    }

    #[test]
    fn length_buckets_sort_deterministically_and_seeded_shuffle_reproduces() {
        let options = DatasetOptions::new().with_max_sentence_len(Some(3));
        let dataset = Dataset::from_conllu(SAMPLE_CONLLU, None, &options).unwrap();
        // Lengths after truncation to 3: sent0=3, sent1=2, sent2=1, sent3=3.
        assert_eq!(dataset.sentences()[3].word_count, 3);

        // Zero batch size is rejected.
        assert!(matches!(
            dataset.batches(0, None),
            Err(UdpipeError::InvalidOption(_))
        ));

        // Deterministic length-bucketed batches (seed == None).
        let buckets = dataset.batches(2, None).unwrap();
        assert_eq!(buckets.len(), 2);
        // Bucket 0: lengths [1, 2] -> sentence indices [2, 1], max_word_len = 2.
        assert_eq!(buckets[0].sentence_indices, vec![2, 1]);
        assert_eq!(buckets[0].sentence_lengths, vec![1, 2]);
        assert_eq!(buckets[0].max_word_len, 2);
        assert_eq!(buckets[0].form_ids.len(), 2 * 3);
        assert_eq!(buckets[0].upos_ids.len(), 2 * 2);
        // Second position of 1-word sentence is padded with PAD_ID.
        assert_eq!(buckets[0].upos_ids[1], PAD_ID);

        // Bucket 1: lengths [3, 3] -> sentence indices [0, 3], max_word_len = 3.
        assert_eq!(buckets[1].sentence_indices, vec![0, 3]);
        assert_eq!(buckets[1].sentence_lengths, vec![3, 3]);
        assert_eq!(buckets[1].max_word_len, 3);

        // Every sentence appears exactly once.
        let mut seen: Vec<usize> = buckets
            .iter()
            .flat_map(|b| b.sentence_indices.iter().copied())
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3]);

        // Seeded shuffle is reproducible across calls and covers every sentence once.
        let shuffled_a = dataset.batches(2, Some(42)).unwrap();
        let shuffled_b = dataset.batches(2, Some(42)).unwrap();
        assert_eq!(shuffled_a, shuffled_b);
        let mut shuffled_seen: Vec<usize> = shuffled_a
            .iter()
            .flat_map(|b| b.sentence_indices.iter().copied())
            .collect();
        shuffled_seen.sort_unstable();
        assert_eq!(shuffled_seen, vec![0, 1, 2, 3]);
    }
}
