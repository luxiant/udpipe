//! Deterministic JSON/JSONL helpers and UDPipe 2 `options.json` manifest schema.
//!
//! External `serde_json` types are kept strictly internal behind [`JsonValue`]
//! and [`UdpipeError`].

// DD:DQ-12 — Implement JSON/JSONL serialization utilities and UDPipe 2 options.json manifest.
// DD:F-1 — Preserve deterministic key order and reject invalid manifest field encodings explicitly.
// DD:F-2 — Isolate serde_json::Value behind native JsonValue enum.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::{BufRead, Write};
use std::path::Path;

use serde::de::{self, DeserializeOwned, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{UdpipeError, UdpipeResult};

/// Default UDPipe 2 character-level embedding dimension (`--cle_dim`).
pub const DEFAULT_CLE_DIM: usize = 256;
/// Default UDPipe 2 word embedding dimension (`--we_dim`).
pub const DEFAULT_WE_DIM: usize = 512;
/// Default UDPipe 2 variant embedding dimension (`--variant_dim`).
pub const DEFAULT_VARIANT_DIM: usize = 128;
/// Default UDPipe 2 RNN cell type (`--rnn_cell`).
pub const DEFAULT_RNN_CELL: &str = "LSTM";
/// Default UDPipe 2 RNN hidden dimension (`--rnn_cell_dim`).
pub const DEFAULT_RNN_CELL_DIM: usize = 512;
/// Default UDPipe 2 shared BiRNN layer count (`--rnn_layers`).
pub const DEFAULT_RNN_LAYERS: usize = 2;
/// Default UDPipe 2 tagger-specific BiRNN layer count (`--rnn_layers_tagger`).
pub const DEFAULT_RNN_LAYERS_TAGGER: usize = 0;
/// Default UDPipe 2 parser-specific BiRNN layer count (`--rnn_layers_parser`).
pub const DEFAULT_RNN_LAYERS_PARSER: usize = 1;
/// Default UDPipe 2 comma-separated tag targets (`--tags`).
pub const DEFAULT_TAGS: &str = "UPOS,XPOS,FEATS,LEMMAS";
/// Default UDPipe 2 tag projection layer count (`--tag_layers`).
pub const DEFAULT_TAG_LAYERS: usize = 1;
/// Default UDPipe 2 dependency parsing flag (`--parse`).
pub const DEFAULT_PARSE: bool = true;
/// Default UDPipe 2 parser projection layer count (`--parser_layers`).
pub const DEFAULT_PARSER_LAYERS: usize = 1;
/// Default UDPipe 2 parser deprel dimension (`--parser_deprel_dim`).
pub const DEFAULT_PARSER_DEPREL_DIM: usize = 128;
/// Default UDPipe 2 single-root constraint flag (`--single_root`).
pub const DEFAULT_SINGLE_ROOT: bool = true;
/// Default UDPipe 2 contextualized word embedding model (`--wembedding_model`).
pub const DEFAULT_WEMBEDDING_MODEL: &str = "bert-base-multilingual-uncased-last4";
/// Default UDPipe 2 batch size (`--batch_size`).
pub const DEFAULT_BATCH_SIZE: usize = 32;
/// Default UDPipe 2 random seed (`--seed`).
pub const DEFAULT_SEED: u64 = 42;
/// Default UDPipe 2 thread count (`--threads`).
pub const DEFAULT_THREADS: usize = 4;
/// Default UDPipe 2 maximum sentence length (`--max_sentence_len`).
pub const DEFAULT_MAX_SENTENCE_LEN: usize = 120;
/// Default UDPipe 2 dropout rate (`--dropout`).
pub const DEFAULT_DROPOUT: f64 = 0.5;
/// Default UDPipe 2 word dropout rate (`--word_dropout`).
pub const DEFAULT_WORD_DROPOUT: f64 = 0.2;
/// Default UDPipe 2 character dropout rate (`--char_dropout`).
pub const DEFAULT_CHAR_DROPOUT: f64 = 0.0;
/// Default UDPipe 2 epoch schedule (`--epochs`).
pub const DEFAULT_EPOCHS: &str = "40:1e-3,20:1e-4";
/// Default UDPipe 2 label smoothing factor (`--label_smoothing`).
pub const DEFAULT_LABEL_SMOOTHING: f64 = 0.03;
/// Default UDPipe 2 gradient clipping norm (`--clip_gradient`).
pub const DEFAULT_CLIP_GRADIENT: f64 = 2.0;
/// Default UDPipe 2 Adam beta-2 parameter (`--beta_2`).
pub const DEFAULT_BETA_2: f64 = 0.99;
/// Default UDPipe 2 minimum batches per epoch (`--min_epoch_batches`).
pub const DEFAULT_MIN_EPOCH_BATCHES: usize = 300;

/// Native JSON value representation isolating external `serde_json::Value`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` or `false`).
    Bool(bool),
    /// Signed 64-bit JSON integer.
    Int(i64),
    /// Unsigned 64-bit JSON integer for values above `i64::MAX`.
    Uint(u64),
    /// Floating-point JSON number.
    Float(f64),
    /// UTF-8 JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Deterministically sorted JSON object.
    Object(BTreeMap<String, JsonValue>),
}

// DD:DQ-13 — Type core options.json keys with 0/1 flag compatibility and lossless JsonValue extra map.
// DD:DQ-14 — Mark Udpipe2Manifest as #[non_exhaustive] for forward schema evolution.
/// UDPipe 2 `options.json` manifest representation.
///
/// Matches the 36-key `argparse.Namespace` schema produced by `udpipe2.py` while
/// preserving auxiliary and future extension keys losslessly in [`Self::extra`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Udpipe2Manifest {
    /// Mini-batch size (`batch_size`).
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    /// Adam optimizer beta-2 parameter (`beta_2`).
    #[serde(default = "default_beta_2")]
    pub beta_2: f64,
    /// Character-level dropout rate (`char_dropout`).
    #[serde(default = "default_char_dropout")]
    pub char_dropout: f64,
    /// Character-level BiGRU embedding dimension (`cle_dim`).
    #[serde(default = "default_cle_dim")]
    pub cle_dim: usize,
    /// Global gradient norm clipping threshold (`clip_gradient`).
    #[serde(default = "default_clip_gradient")]
    pub clip_gradient: f64,
    /// Recurrent and dense layer dropout rate (`dropout`).
    #[serde(default = "default_dropout")]
    pub dropout: f64,
    /// Training epoch and learning-rate schedule (`epochs`).
    #[serde(default = "default_epochs")]
    pub epochs: String,
    /// Label smoothing factor (`label_smoothing`).
    #[serde(default = "default_label_smoothing")]
    pub label_smoothing: f64,
    /// Maximum sentence length during training (`max_sentence_len`).
    #[serde(default = "default_max_sentence_len")]
    pub max_sentence_len: usize,
    /// Minimum number of batches per epoch (`min_epoch_batches`).
    #[serde(default = "default_min_epoch_batches")]
    pub min_epoch_batches: usize,
    /// Model directory or identifier path (`model`).
    #[serde(default)]
    pub model: String,
    /// Optional MorphoDiTa dictionary path for Czech PDT-C models (`morphodita`).
    #[serde(default)]
    pub morphodita: Option<String>,
    /// Whether dependency parsing is enabled (`parse`; serialized as `0`/`1`).
    #[serde(
        default = "default_parse",
        deserialize_with = "deserialize_int_or_bool",
        serialize_with = "serialize_bool_as_int"
    )]
    pub parse: bool,
    /// Biaffine dependency relation projection dimension (`parser_deprel_dim`).
    #[serde(default = "default_parser_deprel_dim")]
    pub parser_deprel_dim: usize,
    /// Number of dense projection layers in the parser (`parser_layers`).
    #[serde(default = "default_parser_layers")]
    pub parser_layers: usize,
    /// Recurrent cell type such as `"LSTM"` or `"GRU"` (`rnn_cell`).
    #[serde(default = "default_rnn_cell")]
    pub rnn_cell: String,
    /// Recurrent cell hidden dimension (`rnn_cell_dim`).
    #[serde(default = "default_rnn_cell_dim")]
    pub rnn_cell_dim: usize,
    /// Number of shared BiRNN layers (`rnn_layers`).
    #[serde(default = "default_rnn_layers")]
    pub rnn_layers: usize,
    /// Number of parser-specific BiRNN layers (`rnn_layers_parser`).
    #[serde(default = "default_rnn_layers_parser")]
    pub rnn_layers_parser: usize,
    /// Number of tagger-specific BiRNN layers (`rnn_layers_tagger`).
    #[serde(default = "default_rnn_layers_tagger")]
    pub rnn_layers_tagger: usize,
    /// Initial random seed (`seed`).
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Whether Chu-Liu-Edmonds decoding enforces a single root (`single_root`; serialized as `0`/`1`).
    #[serde(
        default = "default_single_root",
        deserialize_with = "deserialize_int_or_bool",
        serialize_with = "serialize_bool_as_int"
    )]
    pub single_root: bool,
    /// Additional dense projection layers per tag head (`tag_layers`).
    #[serde(default = "default_tag_layers")]
    pub tag_layers: usize,
    /// Comma-separated tag targets such as `"UPOS,XPOS,FEATS,LEMMAS"` (`tags`).
    #[serde(default = "default_tags")]
    pub tags: String,
    /// Maximum worker thread count (`threads`).
    #[serde(default = "default_threads")]
    pub threads: usize,
    /// Multi-treebank variant embedding dimension (`variant_dim`).
    #[serde(default = "default_variant_dim")]
    pub variant_dim: usize,
    /// Word embedding dimension (`we_dim`).
    #[serde(default = "default_we_dim")]
    pub we_dim: usize,
    /// Contextualized word embedding model identifier (`wembedding_model`).
    #[serde(default = "default_wembedding_model")]
    pub wembedding_model: String,
    /// Word-level dropout rate (`word_dropout`).
    #[serde(default = "default_word_dropout")]
    pub word_dropout: f64,
    /// Lossless map for remaining auxiliary keys (`dev`, `test`, `train`, `predict`, etc.)
    /// and unknown extension keys.
    #[serde(flatten)]
    pub extra: BTreeMap<String, JsonValue>,
}

impl Default for Udpipe2Manifest {
    fn default() -> Self {
        Self {
            batch_size: DEFAULT_BATCH_SIZE,
            beta_2: DEFAULT_BETA_2,
            char_dropout: DEFAULT_CHAR_DROPOUT,
            cle_dim: DEFAULT_CLE_DIM,
            clip_gradient: DEFAULT_CLIP_GRADIENT,
            dropout: DEFAULT_DROPOUT,
            epochs: default_epochs(),
            label_smoothing: DEFAULT_LABEL_SMOOTHING,
            max_sentence_len: DEFAULT_MAX_SENTENCE_LEN,
            min_epoch_batches: DEFAULT_MIN_EPOCH_BATCHES,
            model: String::new(),
            morphodita: None,
            parse: DEFAULT_PARSE,
            parser_deprel_dim: DEFAULT_PARSER_DEPREL_DIM,
            parser_layers: DEFAULT_PARSER_LAYERS,
            rnn_cell: default_rnn_cell(),
            rnn_cell_dim: DEFAULT_RNN_CELL_DIM,
            rnn_layers: DEFAULT_RNN_LAYERS,
            rnn_layers_parser: DEFAULT_RNN_LAYERS_PARSER,
            rnn_layers_tagger: DEFAULT_RNN_LAYERS_TAGGER,
            seed: DEFAULT_SEED,
            single_root: DEFAULT_SINGLE_ROOT,
            tag_layers: DEFAULT_TAG_LAYERS,
            tags: default_tags(),
            threads: DEFAULT_THREADS,
            variant_dim: DEFAULT_VARIANT_DIM,
            we_dim: DEFAULT_WE_DIM,
            wembedding_model: default_wembedding_model(),
            word_dropout: DEFAULT_WORD_DROPOUT,
            extra: BTreeMap::new(),
        }
    }
}

impl Udpipe2Manifest {
    /// Creates a new manifest with UDPipe 2 default hyperparameters for `model`.
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }

    /// Splits the comma-separated [`Self::tags`] field into individual non-empty tag names.
    #[must_use]
    pub fn tag_list(&self) -> Vec<&str> {
        self.tags
            .split(',')
            .map(str::trim)
            .filter(|tag| !tag.is_empty())
            .collect()
    }
}

const fn default_batch_size() -> usize {
    DEFAULT_BATCH_SIZE
}
const fn default_beta_2() -> f64 {
    DEFAULT_BETA_2
}
const fn default_char_dropout() -> f64 {
    DEFAULT_CHAR_DROPOUT
}
const fn default_cle_dim() -> usize {
    DEFAULT_CLE_DIM
}
const fn default_clip_gradient() -> f64 {
    DEFAULT_CLIP_GRADIENT
}
const fn default_dropout() -> f64 {
    DEFAULT_DROPOUT
}
fn default_epochs() -> String {
    DEFAULT_EPOCHS.to_string()
}
const fn default_label_smoothing() -> f64 {
    DEFAULT_LABEL_SMOOTHING
}
const fn default_max_sentence_len() -> usize {
    DEFAULT_MAX_SENTENCE_LEN
}
const fn default_min_epoch_batches() -> usize {
    DEFAULT_MIN_EPOCH_BATCHES
}
const fn default_parse() -> bool {
    DEFAULT_PARSE
}
const fn default_parser_deprel_dim() -> usize {
    DEFAULT_PARSER_DEPREL_DIM
}
const fn default_parser_layers() -> usize {
    DEFAULT_PARSER_LAYERS
}
fn default_rnn_cell() -> String {
    DEFAULT_RNN_CELL.to_string()
}
const fn default_rnn_cell_dim() -> usize {
    DEFAULT_RNN_CELL_DIM
}
const fn default_rnn_layers() -> usize {
    DEFAULT_RNN_LAYERS
}
const fn default_rnn_layers_parser() -> usize {
    DEFAULT_RNN_LAYERS_PARSER
}
const fn default_rnn_layers_tagger() -> usize {
    DEFAULT_RNN_LAYERS_TAGGER
}
const fn default_seed() -> u64 {
    DEFAULT_SEED
}
const fn default_single_root() -> bool {
    DEFAULT_SINGLE_ROOT
}
const fn default_tag_layers() -> usize {
    DEFAULT_TAG_LAYERS
}
fn default_tags() -> String {
    DEFAULT_TAGS.to_string()
}
const fn default_threads() -> usize {
    DEFAULT_THREADS
}
const fn default_variant_dim() -> usize {
    DEFAULT_VARIANT_DIM
}
const fn default_we_dim() -> usize {
    DEFAULT_WE_DIM
}
fn default_wembedding_model() -> String {
    DEFAULT_WEMBEDDING_MODEL.to_string()
}
const fn default_word_dropout() -> f64 {
    DEFAULT_WORD_DROPOUT
}

fn serialize_bool_as_int<S>(value: &bool, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_u8(u8::from(*value))
}

fn deserialize_int_or_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    struct IntOrBoolVisitor;

    impl Visitor<'_> for IntOrBoolVisitor {
        type Value = bool;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a boolean or integer 0/1")
        }

        fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
            Ok(v)
        }

        fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            match v {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(E::custom(format!(
                    "expected 0 or 1 for flag, found {other}"
                ))),
            }
        }

        fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            match v {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(E::custom(format!(
                    "expected 0 or 1 for flag, found {other}"
                ))),
            }
        }
    }

    deserializer.deserialize_any(IntOrBoolVisitor)
}

/// Serializes `value` into a compact JSON string.
pub fn to_json_string<T: Serialize>(value: &T) -> UdpipeResult<String> {
    Ok(serde_json::to_string(value)?)
}

/// Serializes `value` into a pretty-printed JSON string.
pub fn to_json_pretty<T: Serialize>(value: &T) -> UdpipeResult<String> {
    Ok(serde_json::to_string_pretty(value)?)
}

/// Deserializes a value of type `T` from a JSON string.
pub fn from_json_str<T: DeserializeOwned>(s: &str) -> UdpipeResult<T> {
    Ok(serde_json::from_str(s)?)
}

/// Reads and deserializes a JSON file from `path`.
pub fn read_json_file<T: DeserializeOwned>(path: impl AsRef<Path>) -> UdpipeResult<T> {
    let path_ref = path.as_ref();
    let raw = fs::read_to_string(path_ref)
        .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))?;
    from_json_str(&raw)
}

/// Serializes `value` as pretty JSON with a trailing newline and writes it to `path`.
pub fn write_json_file<T: Serialize>(path: impl AsRef<Path>, value: &T) -> UdpipeResult<()> {
    let path_ref = path.as_ref();
    let mut rendered = to_json_pretty(value)?;
    rendered.push('\n');
    fs::write(path_ref, rendered)
        .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))
}

/// Streams newline-delimited JSON (JSONL) items from `reader`.
///
/// Blank lines are skipped; any malformed JSON line returns
/// [`UdpipeError::Format`] annotated with its 1-based line number.
pub fn read_jsonl<T: DeserializeOwned>(reader: impl BufRead) -> UdpipeResult<Vec<T>> {
    let mut items = Vec::new();
    for (idx, line_result) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_result?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = serde_json::from_str::<T>(trimmed).map_err(|err| UdpipeError::Format {
            format: "jsonl".to_string(),
            line: Some(line_no),
            message: err.to_string(),
        })?;
        items.push(parsed);
    }
    Ok(items)
}

/// Writes `items` as compact newline-delimited JSON (JSONL) records to `writer`.
pub fn write_jsonl<T: Serialize>(writer: &mut impl Write, items: &[T]) -> UdpipeResult<()> {
    for item in items {
        let line = to_json_string(item)?;
        writeln!(writer, "{line}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::io::Cursor;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn udpipe2_manifest_parses_full_options_json_and_preserves_extra_keys() {
        let raw = r#"{
            "batch_size": 64,
            "beta_2": 0.99,
            "char_dropout": 0,
            "cle_dim": 256,
            "clip_gradient": 2.0,
            "dev": ["ud:dev.conllu"],
            "dropout": 0.5,
            "epochs": "40:1e-3,20:1e-4",
            "exp": null,
            "label_smoothing": 0.03,
            "max_sentence_len": 120,
            "min_epoch_batches": 300,
            "model": "models/en-ewt",
            "morphodita": null,
            "parse": 1,
            "parser_deprel_dim": 128,
            "parser_layers": 1,
            "predict": "no_parsing",
            "predict_input": null,
            "predict_output": null,
            "rnn_cell": "LSTM",
            "rnn_cell_dim": 512,
            "rnn_layers": 2,
            "rnn_layers_parser": 1,
            "rnn_layers_tagger": 0,
            "seed": 42,
            "single_root": 0,
            "tag_layers": 1,
            "tags": "UPOS,XPOS,FEATS,LEMMAS",
            "test": [],
            "threads": 8,
            "train": "train.conllu",
            "variant_dim": 128,
            "we_dim": 512,
            "wembedding_model": "bert-base-multilingual-uncased-last4",
            "word_dropout": 0.2,
            "custom_extension": {"nested": [1, true, null]}
        }"#;

        let manifest: Udpipe2Manifest = from_json_str(raw).unwrap();
        assert_eq!(manifest.model, "models/en-ewt");
        assert_eq!(manifest.batch_size, 64);
        assert!(manifest.parse);
        assert!(!manifest.single_root);
        assert_eq!(manifest.threads, 8);
        assert_eq!(manifest.tag_list(), vec!["UPOS", "XPOS", "FEATS", "LEMMAS"]);
        assert_eq!(
            manifest.extra.get("predict"),
            Some(&JsonValue::String("no_parsing".to_string()))
        );
        assert_eq!(
            manifest.extra.get("train"),
            Some(&JsonValue::String("train.conllu".to_string()))
        );
        assert!(manifest.extra.contains_key("custom_extension"));

        // Re-serialize and verify integer 0/1 compatibility and lossless extra fields
        let encoded = to_json_string(&manifest).unwrap();
        assert!(encoded.contains("\"parse\":1"));
        assert!(encoded.contains("\"single_root\":0"));
        let reparsed: Udpipe2Manifest = from_json_str(&encoded).unwrap();
        assert_eq!(reparsed, manifest);
    }

    #[test]
    fn udpipe2_manifest_fills_defaults_and_validates_flag_integers() {
        let minimal: Udpipe2Manifest =
            from_json_str(r#"{"model": "m", "parse": false, "single_root": true}"#).unwrap();
        assert_eq!(minimal.model, "m");
        assert!(!minimal.parse);
        assert!(minimal.single_root);
        assert_eq!(minimal.cle_dim, DEFAULT_CLE_DIM);
        assert_eq!(minimal.we_dim, DEFAULT_WE_DIM);
        assert_eq!(minimal.rnn_cell, DEFAULT_RNN_CELL);

        // Integer outside 0/1 must error
        let bad_flag = from_json_str::<Udpipe2Manifest>(r#"{"parse": 2}"#);
        assert!(matches!(bad_flag, Err(UdpipeError::Format { .. })));
    }

    #[test]
    fn jsonl_round_trips_and_reports_line_numbers_on_error() {
        let items = vec![
            JsonValue::Int(1),
            JsonValue::String("two".to_string()),
            JsonValue::Bool(true),
        ];
        let mut buf = Vec::new();
        write_jsonl(&mut buf, &items).unwrap();
        let decoded: Vec<JsonValue> = read_jsonl(Cursor::new(buf)).unwrap();
        assert_eq!(decoded, items);

        let broken = b"{\"a\": 1}\n\n{broken\n";
        let err = read_jsonl::<JsonValue>(Cursor::new(broken)).unwrap_err();
        assert!(matches!(
            err,
            UdpipeError::Format {
                format,
                line: Some(3),
                ..
            } if format == "jsonl"
        ));
    }

    #[test]
    fn json_file_read_write_round_trip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_path = env::temp_dir().join(format!(
            "udpipe_manifest_{}_{}.json",
            std::process::id(),
            nanos
        ));

        let manifest = Udpipe2Manifest::new("demo");
        write_json_file(&tmp_path, &manifest).unwrap();
        let loaded: Udpipe2Manifest = read_json_file(&tmp_path).unwrap();
        fs::remove_file(&tmp_path).unwrap();

        assert_eq!(loaded, manifest);
    }
}
