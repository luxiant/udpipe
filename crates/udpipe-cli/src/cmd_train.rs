//! Implementation of the optional `udpipe-resf train` subcommand (`feature = "train"`).

// DD:DQ-56 — Gate all training CLI commands cleanly behind the optional train feature.
// DD:DQ-69 — Connect train udpipe2 and train full to BundlePackager and train_and_package_bundle.
// DD:DQ-81 — Map CLI flags 1:1 to GruTokenizerTrainerConfig, MultiwordSplitterTrainerConfig, Udpipe2TrainerConfig, and FullTrainConfig.
// DD:DQ-84 — Include MultiwordSplitterTrainer by default with pack_tokenizer_udpipe_file, BundlePackager, and mutually exclusive full tokenizer options.
// DD:F-1 — Validate training flags, device specs, and mutually exclusive options prior to training.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use udpipe_resf::infra::container::CzechTokenizerLanguage;
use udpipe_resf::infra::json::{Udpipe2Manifest, from_json_str};
use udpipe_resf::train::{
    BundlePackager, ConsistentFeatsMode, DevMetric, EarlyStoppingConfig, EpochReport,
    FullTrainConfig, GruTokenizerTrainer, GruTokenizerTrainerConfig, MultiwordSplitterTrainer,
    MultiwordSplitterTrainerConfig, TokenizerPackInput, TokenizerTrainPlan, TrainDevice,
    TrainObserver, Udpipe2Trainer, Udpipe2TrainerConfig, pack_tokenizer_udpipe_file,
    train_and_package_bundle,
};
use udpipe_resf::{
    CzechTokenizer, GenericTokenizer, HttpWEmbeddingConfig, HttpWEmbeddingProvider, NoneProvider,
    PrecomputedProvider, Sentence, UdpipeError, WEmbeddingProvider, new_input_format,
};

use crate::args::{
    ArgCursor, ArgItem, CliError, CliResult, ParsedAction, parse_f32, parse_non_empty,
    parse_positive_usize, parse_u8, parse_u64, parse_usize,
};
use crate::io_util::{read_bytes_file, read_utf8_file};

/// Overview help text printed by `udpipe-resf train --help`.
pub const TRAIN_HELP: &str = "\
udpipe-resf train - Train UDPipe tokenizers, UDPipe 2 taggers/parsers, or full native bundles

USAGE:
    udpipe-resf train <tokenizer|udpipe2|full> [OPTIONS]

SUBCOMMANDS:
    tokenizer               Train a GRU tokenizer (+ optional MWT splitter) and save .udpipe v3
    udpipe2                 Train a UDPipe 2 neural tagger/lemmatizer/parser into Native Bundle v1
    full                    Train tokenizer + UDPipe 2 together into a verified Native Bundle v1

OPTIONS:
    -h, --help              Print help information and exit
";

/// Help text printed by `udpipe-resf train tokenizer --help`.
pub const TRAIN_TOKENIZER_HELP: &str = "\
udpipe-resf train tokenizer - Train a GRU tokenizer and optional multiword splitter (.udpipe v3)

USAGE:
    udpipe-resf train tokenizer --train <conllu> --output <path.udpipe> [OPTIONS]

OPTIONS:
    --train <path>              Training CoNLL-U file (required)
    --output <path>             Output .udpipe v3 file path (required)
    --heldout <path>            Optional heldout CoNLL-U file for early stopping
    --options <named_values>    UDPipe 1 semicolon-separated options forwarded to from_named_values
    --dimension <16|24|64>      GRU hidden/embedding dimension (default: 24)
    --segment-size <n>          Sliding window segment size >= 10 (default: 50)
    --epochs <n>                Maximum training epochs (default: 100)
    --batch-size <n>            Mini-batch size (default: 50)
    --instances-per-epoch <n>   Sliding-window instances per epoch (default: 10000)
    --learning-rate <f>         Initial Adam learning rate (default: 0.005)
    --learning-rate-final <f>   Final learning rate for exponential decay (default: 0.0)
    --dropout <f>               Dropout rate in [0, 1) (default: 0.1)
    --seed <u64>                Deterministic PRNG seed (default: 42)
    --device <spec>             Device: auto | cpu | cuda:N | metal:N (default: cpu)
    --no-url                    Disable shared URL/email detector
    --no-early-stopping         Disable heldout early stopping
    --patience <n>              Early stopping patience in epochs (default: 30)
    --no-multiword              Do not train/embed a MultiwordSplitter
    --mwt-version <1|2>         MultiwordSplitter format version (default: 2)
    --mwt-penalty <n>           MultiwordSplitter suffix negative penalty >= 1 (default: 10)
    -h, --help                  Print help information and exit
";

/// Help text printed by `udpipe-resf train udpipe2 --help`.
pub const TRAIN_UDPIPE2_HELP: &str = "\
udpipe-resf train udpipe2 - Train a UDPipe 2 multi-task neural model into UDPipe Native Bundle v1

USAGE:
    udpipe-resf train udpipe2 --train <conllu> --output <bundle> [OPTIONS]

OPTIONS:
    --train <path>              Training CoNLL-U file (required)
    --output <path>             Output UDPipe Native Bundle v1 path (required)
    --dev <path>                Optional development CoNLL-U file for heldout evaluation
    --manifest <options.json>   Optional base Udpipe2Manifest JSON file
    --tags <csv>                Comma-separated tag targets (default: UPOS,XPOS,FEATS,LEMMAS)
    --no-parse                  Disable dependency parsing head
    --rnn-cell <LSTM|GRU>       Recurrent cell type (default: LSTM)
    --rnn-cell-dim <n>          Recurrent cell hidden dimension (default: 512)
    --rnn-layers <n>            Shared BiRNN layer count (default: 2)
    --rnn-layers-tagger <n>     Tagger-specific BiRNN layers (default: 0)
    --rnn-layers-parser <n>     Parser-specific BiRNN layers (default: 1)
    --tag-layers <n>            Additional dense tag layers (default: 1)
    --parser-layers <n>         Additional dense parser layers (default: 1)
    --parser-deprel-dim <n>     Parser deprel projection dimension (default: 128)
    --we-dim <n>                Word embedding dimension (default: 512)
    --cle-dim <n>               Character-level embedding dimension (default: 256)
    --variant-dim <n>           Multi-treebank variant dimension (default: 128)
    --epochs <schedule>         Piecewise epoch:lr schedule (default: 40:1e-3,20:1e-4)
    --batch-size <n>            Mini-batch size in sentences (default: 32)
    --min-epoch-batches <n>     Minimum optimizer steps per epoch (default: 300)
    --dropout <f>               Internal inverted dropout rate (default: 0.5)
    --word-dropout <f>          Word/contextual input dropout rate (default: 0.2)
    --char-dropout <f>          Character input dropout rate (default: 0.0)
    --label-smoothing <f>       Cross-entropy label smoothing (default: 0.03)
    --clip-gradient <f>         Global L2 gradient clipping threshold (default: 2.0)
    --max-sentence-len <n>      Maximum training sentence length (default: 120)
    --min-form-frequency <n>    Minimum word form frequency for vocabulary (default: 2)
    --seed <u64>                Deterministic PRNG seed (default: 42)
    --device <spec>             Device: auto | cpu | cuda:N | metal:N (default: auto)
    --patience <n>              Early stopping patience in epochs (default: 30)
    --no-early-stopping         Disable heldout early stopping
    --dev-metric <name>         Metric: auto | las-mlas-blex | all-tags | las | upos
    --consistent-feats <mode>   Mode: none (default) | corpus | valrules
    --valrules-json <path>      UD valrules/feats.json path (for --consistent-feats valrules)
    --valrules-lang <lang>      Language key inside valrules/feats.json
    --wembedding-server <url>   Optional http:// contextual wembedding service URL
    --wembedding-model <name>   Contextual wembedding model identifier for --wembedding-server
    --wembedding-npz <path>     Precomputed .npz embeddings file (repeatable)
    --tokenizer-file <path>     Optional .udpipe tokenizer file to embed in the bundle
    --no-verify-reload          Skip reload verification after serializing bundle
    -h, --help                  Print help information and exit
";

/// Help text printed by `udpipe-resf train full --help`.
pub const TRAIN_FULL_HELP: &str = "\
udpipe-resf train full - Train tokenizer and UDPipe 2 model together into a verified Native Bundle v1

USAGE:
    udpipe-resf train full --train <conllu> --output <bundle> [OPTIONS]

TOKENIZER OPTIONS:
    --tokenizer-mode <mode>     gru (default) | generic | czech | none
    --tokenizer-file <path>     Embed an existing .udpipe file (mutually exclusive with --tokenizer-mode)
    --tok-options <nv>          UDPipe 1 NamedValues options for GRU tokenizer training
    --tok-dimension <16|24|64>  GRU tokenizer dimension override
    --tok-segment-size <n>      GRU tokenizer segment size override
    --tok-epochs <n>            GRU tokenizer epoch count override
    --tok-batch-size <n>        GRU tokenizer batch size override
    --tok-instances-per-epoch <n> GRU tokenizer instances per epoch override
    --tok-learning-rate <f>     GRU tokenizer learning rate override
    --tok-dropout <f>           GRU tokenizer dropout override
    --tok-seed <u64>            GRU tokenizer seed override
    --no-multiword              Disable MultiwordSplitter training in gru mode
    --mwt-version <1|2>         MultiwordSplitter version (default: 2)
    --mwt-penalty <n>           MultiwordSplitter suffix negative penalty (default: 10)

All `udpipe-resf train udpipe2` flags (--train, --dev, --output, --manifest, --epochs, --device,
--consistent-feats, --wembedding-*, etc.) are also accepted.
";

/// Tokenizer strategy selectable via `udpipe-resf train full --tokenizer-mode`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FullTokenizerMode {
    /// Train a bidirectional GRU tokenizer (+ optional MWT splitter).
    Gru,
    /// Embed the rule-based generic tokenizer.
    Generic,
    /// Embed the rule-based Czech tokenizer.
    Czech,
    /// Do not embed any tokenizer.
    None,
}

/// Validated options for `udpipe-resf train tokenizer`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TrainTokenizerOptions {
    /// Training CoNLL-U file path.
    pub train_path: PathBuf,
    /// Output `.udpipe` v3 file path.
    pub output_path: PathBuf,
    /// Optional heldout CoNLL-U file path.
    pub heldout_path: Option<PathBuf>,
    /// Validated GRU tokenizer trainer config.
    pub gru_config: GruTokenizerTrainerConfig,
    /// Optional multiword splitter trainer config (`None` when `--no-multiword`).
    pub mwt_config: Option<MultiwordSplitterTrainerConfig>,
}

/// Validated options for `udpipe-resf train udpipe2`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TrainUdpipe2Options {
    /// Training CoNLL-U file path.
    pub train_path: PathBuf,
    /// Output `UDPipe Native Bundle` v1 file path.
    pub output_path: PathBuf,
    /// Optional development CoNLL-U file path.
    pub dev_path: Option<PathBuf>,
    /// Optional base `options.json` manifest path.
    pub manifest_path: Option<PathBuf>,
    /// Trainer hyperparameters and architectural overrides.
    pub config: Udpipe2TrainerConfig,
    /// Raw CLI flag overrides re-applied when `--manifest` loads a base file.
    overrides: Udpipe2FlagOverrides,
    /// Mode string (`"none"`, `"corpus"`, `"valrules"`).
    pub consistent_feats_mode: String,
    /// Optional UD `valrules/feats.json` path.
    pub valrules_json_path: Option<PathBuf>,
    /// Optional UD language key for `valrules/feats.json`.
    pub valrules_lang: Option<String>,
    /// Optional `http://` wembedding server URL.
    pub wembedding_server: Option<String>,
    /// Optional explicit wembedding model identifier.
    pub wembedding_model: Option<String>,
    /// Optional precomputed `.npz` wembedding paths.
    pub wembedding_npz: Vec<PathBuf>,
    /// Optional `.udpipe` tokenizer file path to embed.
    pub tokenizer_file: Option<PathBuf>,
    /// Whether to verify reload via `BundlePackager`.
    pub verify_reload: bool,
}

/// Validated options for `udpipe-resf train full`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TrainFullOptions {
    /// Core UDPipe 2 training options.
    pub udpipe2: TrainUdpipe2Options,
    /// Explicit tokenizer mode (`None` when `--tokenizer-file` is used).
    pub tokenizer_mode: Option<FullTokenizerMode>,
    /// GRU tokenizer trainer configuration (used when mode is `Gru`).
    pub gru_config: GruTokenizerTrainerConfig,
    /// Optional multiword splitter trainer configuration (used when mode is `Gru`).
    pub mwt_config: Option<MultiwordSplitterTrainerConfig>,
}

/// Parses a `--device` specification (`auto`, `cpu`, `cuda`, `cuda:N`, `metal`, `metal:N`).
pub fn parse_train_device(spec: &str) -> CliResult<TrainDevice> {
    let lower = spec.to_ascii_lowercase();
    if lower == "auto" {
        return Ok(TrainDevice::Auto);
    }
    if lower == "cpu" {
        return Ok(TrainDevice::Cpu);
    }
    if lower == "cuda" {
        return Ok(TrainDevice::Cuda(0));
    }
    if let Some(id_str) = lower.strip_prefix("cuda:") {
        let id = parse_usize("--device", id_str)?;
        return Ok(TrainDevice::Cuda(id));
    }
    if lower == "metal" {
        return Ok(TrainDevice::Metal(0));
    }
    if let Some(id_str) = lower.strip_prefix("metal:") {
        let id = parse_usize("--device", id_str)?;
        return Ok(TrainDevice::Metal(id));
    }
    Err(CliError::usage(format!(
        "invalid --device '{spec}' (expected auto, cpu, cuda:N, or metal:N)"
    )))
}

fn parse_dev_metric(spec: &str) -> CliResult<DevMetric> {
    match spec.to_ascii_lowercase().as_str() {
        "auto" => Ok(DevMetric::Auto),
        "las-mlas-blex" | "las_mlas_blex" => Ok(DevMetric::LasMlasBlexMean),
        "all-tags" | "all_tags" | "alltags" => Ok(DevMetric::AllTags),
        "las" => Ok(DevMetric::Las),
        "upos" => Ok(DevMetric::Upos),
        other => Err(CliError::usage(format!(
            "invalid --dev-metric '{other}' (expected auto, las-mlas-blex, all-tags, las, or upos)"
        ))),
    }
}

fn parse_full_tokenizer_mode(spec: &str) -> CliResult<FullTokenizerMode> {
    match spec.to_ascii_lowercase().as_str() {
        "gru" => Ok(FullTokenizerMode::Gru),
        "generic" => Ok(FullTokenizerMode::Generic),
        "czech" => Ok(FullTokenizerMode::Czech),
        "none" => Ok(FullTokenizerMode::None),
        other => Err(CliError::usage(format!(
            "invalid --tokenizer-mode '{other}' (expected gru, generic, czech, or none)"
        ))),
    }
}

struct StderrObserver {
    stage: &'static str,
}

impl TrainObserver for StderrObserver {
    fn on_epoch_end(&mut self, report: &EpochReport) {
        match report.dev_score {
            Some(score) => {
                let best_tag = if report.is_best { " *best*" } else { "" };
                eprintln!(
                    "[{}] epoch {}: loss={:.6}, lr={:.6}, dev={:.4}{best_tag}",
                    self.stage, report.epoch, report.train_loss, report.learning_rate, score
                );
            }
            None => {
                eprintln!(
                    "[{}] epoch {}: loss={:.6}, lr={:.6}",
                    self.stage, report.epoch, report.train_loss, report.learning_rate
                );
            }
        }
    }
}

/// Parses CLI arguments for `udpipe-resf train tokenizer`.
pub fn parse_train_tokenizer_args(
    args: &[String],
) -> CliResult<ParsedAction<TrainTokenizerOptions>> {
    let mut train_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut heldout_path: Option<PathBuf> = None;
    let mut gru_cfg = GruTokenizerTrainerConfig::new();
    let mut enable_mwt = true;
    let mut mwt_cfg = MultiwordSplitterTrainerConfig::new();

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => {
                return Err(CliError::usage(format!(
                    "unexpected positional argument '{pos}' for 'udpipe-resf train tokenizer'"
                )));
            }
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "--train" => {
                    let val = cursor.require_value("--train", inline_value)?;
                    train_path = Some(PathBuf::from(parse_non_empty("--train", val)?));
                }
                "--output" => {
                    let val = cursor.require_value("--output", inline_value)?;
                    output_path = Some(PathBuf::from(parse_non_empty("--output", val)?));
                }
                "--heldout" => {
                    let val = cursor.require_value("--heldout", inline_value)?;
                    heldout_path = Some(PathBuf::from(parse_non_empty("--heldout", val)?));
                }
                "--options" => {
                    let val = cursor.require_value("--options", inline_value)?;
                    let parsed = GruTokenizerTrainerConfig::from_named_values(val)
                        .map_err(|err| CliError::usage(err.to_string()))?;
                    let prev_device = gru_cfg.device;
                    gru_cfg = parsed.with_device(prev_device);
                }
                "--dimension" => {
                    let val = cursor.require_value("--dimension", inline_value)?;
                    gru_cfg.dimension = parse_positive_usize("--dimension", val)?;
                }
                "--segment-size" => {
                    let val = cursor.require_value("--segment-size", inline_value)?;
                    gru_cfg.segment_size = parse_positive_usize("--segment-size", val)?;
                }
                "--epochs" => {
                    let val = cursor.require_value("--epochs", inline_value)?;
                    gru_cfg.epochs = parse_positive_usize("--epochs", val)?;
                }
                "--batch-size" => {
                    let val = cursor.require_value("--batch-size", inline_value)?;
                    gru_cfg.batch_size = parse_positive_usize("--batch-size", val)?;
                }
                "--instances-per-epoch" => {
                    let val = cursor.require_value("--instances-per-epoch", inline_value)?;
                    gru_cfg.instances_per_epoch =
                        parse_positive_usize("--instances-per-epoch", val)?;
                }
                "--learning-rate" => {
                    let val = cursor.require_value("--learning-rate", inline_value)?;
                    gru_cfg.learning_rate = parse_f32("--learning-rate", val)?;
                }
                "--learning-rate-final" => {
                    let val = cursor.require_value("--learning-rate-final", inline_value)?;
                    gru_cfg.learning_rate_final = parse_f32("--learning-rate-final", val)?;
                }
                "--dropout" => {
                    let val = cursor.require_value("--dropout", inline_value)?;
                    gru_cfg.dropout = parse_f32("--dropout", val)?;
                }
                "--seed" => {
                    let val = cursor.require_value("--seed", inline_value)?;
                    gru_cfg.seed = parse_u64("--seed", val)?;
                }
                "--device" => {
                    let val = cursor.require_value("--device", inline_value)?;
                    gru_cfg.device = parse_train_device(val)?;
                }
                "--no-url" => {
                    ArgCursor::forbid_inline_value("--no-url", inline_value)?;
                    gru_cfg.tokenize_url = false;
                }
                "--no-early-stopping" => {
                    ArgCursor::forbid_inline_value("--no-early-stopping", inline_value)?;
                    gru_cfg.early_stopping = false;
                }
                "--patience" => {
                    let val = cursor.require_value("--patience", inline_value)?;
                    gru_cfg.early_stopping_patience = parse_positive_usize("--patience", val)?;
                }
                "--no-multiword" => {
                    ArgCursor::forbid_inline_value("--no-multiword", inline_value)?;
                    enable_mwt = false;
                }
                "--mwt-version" => {
                    let val = cursor.require_value("--mwt-version", inline_value)?;
                    mwt_cfg.version = parse_u8("--mwt-version", val)?;
                }
                "--mwt-penalty" => {
                    let val = cursor.require_value("--mwt-penalty", inline_value)?;
                    mwt_cfg.suffix_negative_penalty = parse_positive_usize("--mwt-penalty", val)?;
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for 'udpipe-resf train tokenizer'"
                    )));
                }
            },
        }
    }

    let Some(train_path) = train_path else {
        return Err(CliError::usage(
            "missing required --train <conllu> for 'udpipe-resf train tokenizer'",
        ));
    };
    let Some(output_path) = output_path else {
        return Err(CliError::usage(
            "missing required --output <path.udpipe> for 'udpipe-resf train tokenizer'",
        ));
    };

    gru_cfg
        .validate()
        .map_err(|err| CliError::usage(err.to_string()))?;
    if enable_mwt {
        mwt_cfg
            .validate()
            .map_err(|err| CliError::usage(err.to_string()))?;
    }

    Ok(ParsedAction::Run(TrainTokenizerOptions {
        train_path,
        output_path,
        heldout_path,
        gru_config: gru_cfg,
        mwt_config: if enable_mwt { Some(mwt_cfg) } else { None },
    }))
}

#[derive(Debug, Clone, PartialEq, Default)]
struct Udpipe2FlagOverrides {
    tags: Option<String>,
    no_parse: bool,
    rnn_cell: Option<String>,
    rnn_cell_dim: Option<usize>,
    rnn_layers: Option<usize>,
    rnn_layers_tagger: Option<usize>,
    rnn_layers_parser: Option<usize>,
    tag_layers: Option<usize>,
    parser_layers: Option<usize>,
    parser_deprel_dim: Option<usize>,
    we_dim: Option<usize>,
    cle_dim: Option<usize>,
    variant_dim: Option<usize>,
    epochs_schedule: Option<String>,
    batch_size: Option<usize>,
    min_epoch_batches: Option<usize>,
    dropout: Option<f32>,
    word_dropout: Option<f32>,
    char_dropout: Option<f32>,
    label_smoothing: Option<f32>,
    clip_gradient: Option<f32>,
    max_sentence_len: Option<usize>,
    min_form_frequency: Option<usize>,
    seed: Option<u64>,
    device: Option<TrainDevice>,
    patience: Option<usize>,
    no_early_stopping: bool,
    dev_metric: Option<DevMetric>,
}

impl Udpipe2FlagOverrides {
    fn apply_to_config(
        &self,
        mut manifest: Udpipe2Manifest,
        wembedding_model: Option<&str>,
        has_wembeddings: bool,
        has_explicit_manifest: bool,
    ) -> Udpipe2TrainerConfig {
        if let Some(tags) = &self.tags {
            manifest.tags = tags.clone();
        }
        if self.no_parse {
            manifest.parse = false;
        }
        if let Some(cell) = &self.rnn_cell {
            manifest.rnn_cell = cell.clone();
        }
        if let Some(v) = self.rnn_cell_dim {
            manifest.rnn_cell_dim = v;
        }
        if let Some(v) = self.rnn_layers {
            manifest.rnn_layers = v;
        }
        if let Some(v) = self.rnn_layers_tagger {
            manifest.rnn_layers_tagger = v;
        }
        if let Some(v) = self.rnn_layers_parser {
            manifest.rnn_layers_parser = v;
        }
        if let Some(v) = self.tag_layers {
            manifest.tag_layers = v;
        }
        if let Some(v) = self.parser_layers {
            manifest.parser_layers = v;
        }
        if let Some(v) = self.parser_deprel_dim {
            manifest.parser_deprel_dim = v;
        }
        if let Some(v) = self.we_dim {
            manifest.we_dim = v;
        }
        if let Some(v) = self.cle_dim {
            manifest.cle_dim = v;
        }
        if let Some(v) = self.variant_dim {
            manifest.variant_dim = v;
        }
        if let Some(wm) = wembedding_model {
            manifest.wembedding_model = wm.to_string();
        } else if !has_wembeddings && !has_explicit_manifest {
            manifest.wembedding_model.clear();
        }

        let mut cfg = Udpipe2TrainerConfig::from_manifest(manifest);
        if let Some(sched) = &self.epochs_schedule {
            cfg.epochs_schedule = sched.clone();
        }
        if let Some(v) = self.batch_size {
            cfg.batch_size = v;
        }
        if let Some(v) = self.min_epoch_batches {
            cfg.min_epoch_batches = v;
        }
        if let Some(v) = self.dropout {
            cfg.dropout = v;
        }
        if let Some(v) = self.word_dropout {
            cfg.word_dropout = v;
        }
        if let Some(v) = self.char_dropout {
            cfg.char_dropout = v;
        }
        if let Some(v) = self.label_smoothing {
            cfg.label_smoothing = v;
        }
        if let Some(v) = self.clip_gradient {
            cfg.clip_gradient = v;
        }
        if let Some(v) = self.max_sentence_len {
            cfg.max_sentence_len = v;
        }
        if let Some(v) = self.min_form_frequency {
            cfg.min_form_frequency = v;
        }
        if let Some(v) = self.seed {
            cfg.seed = v;
        }
        if let Some(dev) = self.device {
            cfg.device = dev;
        }
        if self.no_early_stopping {
            cfg.early_stopping = EarlyStoppingConfig::disabled();
        } else if let Some(p) = self.patience {
            cfg.early_stopping = EarlyStoppingConfig::new(p);
        }
        if let Some(m) = self.dev_metric {
            cfg.dev_metric = m;
        }
        cfg
    }
}

/// Parses CLI arguments for `udpipe-resf train udpipe2`.
pub fn parse_train_udpipe2_args(args: &[String]) -> CliResult<ParsedAction<TrainUdpipe2Options>> {
    match parse_train_udpipe2_or_full(args, false)? {
        ParsedAction::Help => Ok(ParsedAction::Help),
        ParsedAction::Run((u2, _, _, _)) => Ok(ParsedAction::Run(u2)),
    }
}

/// Parses CLI arguments for `udpipe-resf train full`.
pub fn parse_train_full_args(args: &[String]) -> CliResult<ParsedAction<TrainFullOptions>> {
    match parse_train_udpipe2_or_full(args, true)? {
        ParsedAction::Help => Ok(ParsedAction::Help),
        ParsedAction::Run((udpipe2, tokenizer_mode, gru_config, mwt_config)) => {
            Ok(ParsedAction::Run(TrainFullOptions {
                udpipe2,
                tokenizer_mode,
                gru_config,
                mwt_config,
            }))
        }
    }
}

#[allow(clippy::type_complexity)]
fn parse_train_udpipe2_or_full(
    args: &[String],
    allow_full_flags: bool,
) -> CliResult<
    ParsedAction<(
        TrainUdpipe2Options,
        Option<FullTokenizerMode>,
        GruTokenizerTrainerConfig,
        Option<MultiwordSplitterTrainerConfig>,
    )>,
> {
    let cmd_name = if allow_full_flags {
        "udpipe-resf train full"
    } else {
        "udpipe-resf train udpipe2"
    };

    let mut train_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut dev_path: Option<PathBuf> = None;
    let mut manifest_path: Option<PathBuf> = None;
    let mut ov = Udpipe2FlagOverrides::default();
    let mut consistent_feats_mode = "none".to_string();
    let mut valrules_json_path: Option<PathBuf> = None;
    let mut valrules_lang: Option<String> = None;
    let mut wembedding_server: Option<String> = None;
    let mut wembedding_model: Option<String> = None;
    let mut wembedding_npz: Vec<PathBuf> = Vec::new();
    let mut tokenizer_file: Option<PathBuf> = None;
    let mut verify_reload = true;

    let mut explicit_tok_mode: Option<FullTokenizerMode> = None;
    let mut gru_cfg = GruTokenizerTrainerConfig::new();
    let mut enable_mwt = true;
    let mut mwt_cfg = MultiwordSplitterTrainerConfig::new();

    let mut cursor = ArgCursor::new(args);
    while let Some(item) = cursor.next_item() {
        match item {
            ArgItem::Positional(pos) => {
                return Err(CliError::usage(format!(
                    "unexpected positional argument '{pos}' for '{cmd_name}'"
                )));
            }
            ArgItem::Flag { name, inline_value } => match name {
                "-h" | "--help" => return Ok(ParsedAction::Help),
                "--train" => {
                    let val = cursor.require_value("--train", inline_value)?;
                    train_path = Some(PathBuf::from(parse_non_empty("--train", val)?));
                }
                "--output" => {
                    let val = cursor.require_value("--output", inline_value)?;
                    output_path = Some(PathBuf::from(parse_non_empty("--output", val)?));
                }
                "--dev" => {
                    let val = cursor.require_value("--dev", inline_value)?;
                    dev_path = Some(PathBuf::from(parse_non_empty("--dev", val)?));
                }
                "--manifest" => {
                    let val = cursor.require_value("--manifest", inline_value)?;
                    manifest_path = Some(PathBuf::from(parse_non_empty("--manifest", val)?));
                }
                "--tags" => {
                    let val = cursor.require_value("--tags", inline_value)?;
                    ov.tags = Some(val.to_string());
                }
                "--no-parse" => {
                    ArgCursor::forbid_inline_value("--no-parse", inline_value)?;
                    ov.no_parse = true;
                }
                "--rnn-cell" => {
                    let val = cursor.require_value("--rnn-cell", inline_value)?;
                    ov.rnn_cell = Some(parse_non_empty("--rnn-cell", val)?.to_string());
                }
                "--rnn-cell-dim" => {
                    let val = cursor.require_value("--rnn-cell-dim", inline_value)?;
                    ov.rnn_cell_dim = Some(parse_positive_usize("--rnn-cell-dim", val)?);
                }
                "--rnn-layers" => {
                    let val = cursor.require_value("--rnn-layers", inline_value)?;
                    ov.rnn_layers = Some(parse_usize("--rnn-layers", val)?);
                }
                "--rnn-layers-tagger" => {
                    let val = cursor.require_value("--rnn-layers-tagger", inline_value)?;
                    ov.rnn_layers_tagger = Some(parse_usize("--rnn-layers-tagger", val)?);
                }
                "--rnn-layers-parser" => {
                    let val = cursor.require_value("--rnn-layers-parser", inline_value)?;
                    ov.rnn_layers_parser = Some(parse_usize("--rnn-layers-parser", val)?);
                }
                "--tag-layers" => {
                    let val = cursor.require_value("--tag-layers", inline_value)?;
                    ov.tag_layers = Some(parse_usize("--tag-layers", val)?);
                }
                "--parser-layers" => {
                    let val = cursor.require_value("--parser-layers", inline_value)?;
                    ov.parser_layers = Some(parse_usize("--parser-layers", val)?);
                }
                "--parser-deprel-dim" => {
                    let val = cursor.require_value("--parser-deprel-dim", inline_value)?;
                    ov.parser_deprel_dim = Some(parse_positive_usize("--parser-deprel-dim", val)?);
                }
                "--we-dim" => {
                    let val = cursor.require_value("--we-dim", inline_value)?;
                    ov.we_dim = Some(parse_usize("--we-dim", val)?);
                }
                "--cle-dim" => {
                    let val = cursor.require_value("--cle-dim", inline_value)?;
                    ov.cle_dim = Some(parse_usize("--cle-dim", val)?);
                }
                "--variant-dim" => {
                    let val = cursor.require_value("--variant-dim", inline_value)?;
                    ov.variant_dim = Some(parse_usize("--variant-dim", val)?);
                }
                "--epochs" => {
                    let val = cursor.require_value("--epochs", inline_value)?;
                    ov.epochs_schedule = Some(parse_non_empty("--epochs", val)?.to_string());
                }
                "--batch-size" => {
                    let val = cursor.require_value("--batch-size", inline_value)?;
                    ov.batch_size = Some(parse_positive_usize("--batch-size", val)?);
                }
                "--min-epoch-batches" => {
                    let val = cursor.require_value("--min-epoch-batches", inline_value)?;
                    ov.min_epoch_batches = Some(parse_positive_usize("--min-epoch-batches", val)?);
                }
                "--dropout" => {
                    let val = cursor.require_value("--dropout", inline_value)?;
                    ov.dropout = Some(parse_f32("--dropout", val)?);
                }
                "--word-dropout" => {
                    let val = cursor.require_value("--word-dropout", inline_value)?;
                    ov.word_dropout = Some(parse_f32("--word-dropout", val)?);
                }
                "--char-dropout" => {
                    let val = cursor.require_value("--char-dropout", inline_value)?;
                    ov.char_dropout = Some(parse_f32("--char-dropout", val)?);
                }
                "--label-smoothing" => {
                    let val = cursor.require_value("--label-smoothing", inline_value)?;
                    ov.label_smoothing = Some(parse_f32("--label-smoothing", val)?);
                }
                "--clip-gradient" => {
                    let val = cursor.require_value("--clip-gradient", inline_value)?;
                    ov.clip_gradient = Some(parse_f32("--clip-gradient", val)?);
                }
                "--max-sentence-len" => {
                    let val = cursor.require_value("--max-sentence-len", inline_value)?;
                    ov.max_sentence_len = Some(parse_positive_usize("--max-sentence-len", val)?);
                }
                "--min-form-frequency" => {
                    let val = cursor.require_value("--min-form-frequency", inline_value)?;
                    ov.min_form_frequency =
                        Some(parse_positive_usize("--min-form-frequency", val)?);
                }
                "--seed" => {
                    let val = cursor.require_value("--seed", inline_value)?;
                    ov.seed = Some(parse_u64("--seed", val)?);
                }
                "--device" => {
                    let val = cursor.require_value("--device", inline_value)?;
                    let dev = parse_train_device(val)?;
                    ov.device = Some(dev);
                    gru_cfg.device = dev;
                }
                "--patience" => {
                    let val = cursor.require_value("--patience", inline_value)?;
                    ov.patience = Some(parse_positive_usize("--patience", val)?);
                }
                "--no-early-stopping" => {
                    ArgCursor::forbid_inline_value("--no-early-stopping", inline_value)?;
                    ov.no_early_stopping = true;
                }
                "--dev-metric" => {
                    let val = cursor.require_value("--dev-metric", inline_value)?;
                    ov.dev_metric = Some(parse_dev_metric(val)?);
                }
                "--consistent-feats" => {
                    let val = cursor.require_value("--consistent-feats", inline_value)?;
                    let lower = val.to_ascii_lowercase();
                    if !matches!(lower.as_str(), "none" | "corpus" | "valrules") {
                        return Err(CliError::usage(format!(
                            "invalid --consistent-feats '{val}' (expected none, corpus, or valrules)"
                        )));
                    }
                    consistent_feats_mode = lower;
                }
                "--valrules-json" => {
                    let val = cursor.require_value("--valrules-json", inline_value)?;
                    valrules_json_path =
                        Some(PathBuf::from(parse_non_empty("--valrules-json", val)?));
                }
                "--valrules-lang" => {
                    let val = cursor.require_value("--valrules-lang", inline_value)?;
                    valrules_lang = Some(parse_non_empty("--valrules-lang", val)?.to_string());
                }
                "--wembedding-server" => {
                    let val = cursor.require_value("--wembedding-server", inline_value)?;
                    if !val.starts_with("http://") {
                        return Err(CliError::usage(format!(
                            "invalid --wembedding-server '{val}': only 'http://' URLs are supported"
                        )));
                    }
                    wembedding_server = Some(val.to_string());
                }
                "--wembedding-model" => {
                    let val = cursor.require_value("--wembedding-model", inline_value)?;
                    wembedding_model =
                        Some(parse_non_empty("--wembedding-model", val)?.to_string());
                }
                "--wembedding-npz" => {
                    let val = cursor.require_value("--wembedding-npz", inline_value)?;
                    wembedding_npz.push(PathBuf::from(parse_non_empty("--wembedding-npz", val)?));
                }
                "--tokenizer-file" => {
                    let val = cursor.require_value("--tokenizer-file", inline_value)?;
                    tokenizer_file = Some(PathBuf::from(parse_non_empty("--tokenizer-file", val)?));
                }
                "--no-verify-reload" => {
                    ArgCursor::forbid_inline_value("--no-verify-reload", inline_value)?;
                    verify_reload = false;
                }
                "--tokenizer-mode" if allow_full_flags => {
                    let val = cursor.require_value("--tokenizer-mode", inline_value)?;
                    explicit_tok_mode = Some(parse_full_tokenizer_mode(val)?);
                }
                "--tok-options" if allow_full_flags => {
                    let val = cursor.require_value("--tok-options", inline_value)?;
                    let parsed = GruTokenizerTrainerConfig::from_named_values(val)
                        .map_err(|err| CliError::usage(err.to_string()))?;
                    let prev_device = gru_cfg.device;
                    gru_cfg = parsed.with_device(prev_device);
                }
                "--tok-dimension" if allow_full_flags => {
                    let val = cursor.require_value("--tok-dimension", inline_value)?;
                    gru_cfg.dimension = parse_positive_usize("--tok-dimension", val)?;
                }
                "--tok-segment-size" if allow_full_flags => {
                    let val = cursor.require_value("--tok-segment-size", inline_value)?;
                    gru_cfg.segment_size = parse_positive_usize("--tok-segment-size", val)?;
                }
                "--tok-epochs" if allow_full_flags => {
                    let val = cursor.require_value("--tok-epochs", inline_value)?;
                    gru_cfg.epochs = parse_positive_usize("--tok-epochs", val)?;
                }
                "--tok-batch-size" if allow_full_flags => {
                    let val = cursor.require_value("--tok-batch-size", inline_value)?;
                    gru_cfg.batch_size = parse_positive_usize("--tok-batch-size", val)?;
                }
                "--tok-instances-per-epoch" if allow_full_flags => {
                    let val = cursor.require_value("--tok-instances-per-epoch", inline_value)?;
                    gru_cfg.instances_per_epoch =
                        parse_positive_usize("--tok-instances-per-epoch", val)?;
                }
                "--tok-learning-rate" if allow_full_flags => {
                    let val = cursor.require_value("--tok-learning-rate", inline_value)?;
                    gru_cfg.learning_rate = parse_f32("--tok-learning-rate", val)?;
                }
                "--tok-dropout" if allow_full_flags => {
                    let val = cursor.require_value("--tok-dropout", inline_value)?;
                    gru_cfg.dropout = parse_f32("--tok-dropout", val)?;
                }
                "--tok-seed" if allow_full_flags => {
                    let val = cursor.require_value("--tok-seed", inline_value)?;
                    gru_cfg.seed = parse_u64("--tok-seed", val)?;
                }
                "--no-multiword" if allow_full_flags => {
                    ArgCursor::forbid_inline_value("--no-multiword", inline_value)?;
                    enable_mwt = false;
                }
                "--mwt-version" if allow_full_flags => {
                    let val = cursor.require_value("--mwt-version", inline_value)?;
                    mwt_cfg.version = parse_u8("--mwt-version", val)?;
                }
                "--mwt-penalty" if allow_full_flags => {
                    let val = cursor.require_value("--mwt-penalty", inline_value)?;
                    mwt_cfg.suffix_negative_penalty = parse_positive_usize("--mwt-penalty", val)?;
                }
                other => {
                    return Err(CliError::usage(format!(
                        "unknown flag '{other}' for '{cmd_name}'"
                    )));
                }
            },
        }
    }

    let Some(train_path) = train_path else {
        return Err(CliError::usage(format!(
            "missing required --train <conllu> for '{cmd_name}'"
        )));
    };
    let Some(output_path) = output_path else {
        return Err(CliError::usage(format!(
            "missing required --output <bundle> for '{cmd_name}'"
        )));
    };

    if wembedding_server.is_some() && !wembedding_npz.is_empty() {
        return Err(CliError::usage(
            "--wembedding-server and --wembedding-npz cannot be specified together",
        ));
    }

    if consistent_feats_mode == "valrules" {
        if valrules_json_path.is_none() || valrules_lang.is_none() {
            return Err(CliError::usage(
                "--consistent-feats valrules requires both --valrules-json <path> and --valrules-lang <lang>",
            ));
        }
    } else if valrules_json_path.is_some() || valrules_lang.is_some() {
        return Err(CliError::usage(
            "--valrules-json and --valrules-lang are only valid with --consistent-feats valrules",
        ));
    }

    if allow_full_flags && explicit_tok_mode.is_some() && tokenizer_file.is_some() {
        return Err(CliError::usage(
            "--tokenizer-mode and --tokenizer-file are mutually exclusive in 'udpipe-resf train full'",
        ));
    }

    let has_wembeddings = wembedding_server.is_some() || !wembedding_npz.is_empty();
    let config = ov.apply_to_config(
        Udpipe2Manifest::default(),
        wembedding_model.as_deref(),
        has_wembeddings,
        manifest_path.is_some(),
    );

    let effective_tok_mode = if allow_full_flags {
        if tokenizer_file.is_some() {
            None
        } else {
            Some(explicit_tok_mode.unwrap_or(FullTokenizerMode::Gru))
        }
    } else {
        None
    };

    if effective_tok_mode == Some(FullTokenizerMode::Gru) {
        gru_cfg
            .validate()
            .map_err(|err| CliError::usage(err.to_string()))?;
        if enable_mwt {
            mwt_cfg
                .validate()
                .map_err(|err| CliError::usage(err.to_string()))?;
        }
    }

    Ok(ParsedAction::Run((
        TrainUdpipe2Options {
            train_path,
            output_path,
            dev_path,
            manifest_path,
            config,
            overrides: ov,
            consistent_feats_mode,
            valrules_json_path,
            valrules_lang,
            wembedding_server,
            wembedding_model,
            wembedding_npz,
            tokenizer_file,
            verify_reload,
        },
        effective_tok_mode,
        gru_cfg,
        if enable_mwt { Some(mwt_cfg) } else { None },
    )))
}

/// Executes `udpipe-resf train <tokenizer|udpipe2|full> ...`.
pub fn execute_train(args: &[String]) -> CliResult<()> {
    let Some((subcmd, rest)) = args.split_first() else {
        return Err(CliError::usage(
            "missing train subcommand (expected 'tokenizer', 'udpipe2', or 'full')",
        ));
    };
    match subcmd.as_str() {
        "-h" | "--help" => {
            print!("{TRAIN_HELP}");
            Ok(())
        }
        "tokenizer" => execute_train_tokenizer(rest),
        "udpipe2" => execute_train_udpipe2(rest),
        "full" => execute_train_full(rest),
        other => Err(CliError::usage(format!(
            "unknown 'udpipe-resf train' subcommand '{other}' (expected 'tokenizer', 'udpipe2', or 'full')"
        ))),
    }
}

fn load_conllu_sentences(path: &Path) -> CliResult<Vec<Sentence>> {
    let text = read_utf8_file(path)?;
    let mut reader = new_input_format("conllu")?;
    let sentences = reader.read_sentences(&text)?;
    Ok(sentences)
}

fn build_wembedding_provider(
    opts: &TrainUdpipe2Options,
    manifest: &Udpipe2Manifest,
) -> CliResult<Arc<dyn WEmbeddingProvider>> {
    if let Some(url) = &opts.wembedding_server {
        let model_name = opts
            .wembedding_model
            .clone()
            .unwrap_or_else(|| manifest.wembedding_model.clone());
        if model_name.is_empty() {
            return Err(CliError::from(UdpipeError::Config(
                "specify --wembedding-model or manifest.wembedding_model when using --wembedding-server"
                    .to_string(),
            )));
        }
        let cfg = HttpWEmbeddingConfig::new(url.clone(), model_name);
        Ok(Arc::new(HttpWEmbeddingProvider::new(cfg)?))
    } else if !opts.wembedding_npz.is_empty() {
        Ok(Arc::new(PrecomputedProvider::from_npz_files(
            &opts.wembedding_npz,
        )?))
    } else {
        Ok(Arc::new(NoneProvider::new()))
    }
}

fn finalize_udpipe2_config(opts: &TrainUdpipe2Options) -> CliResult<Udpipe2TrainerConfig> {
    let mut cfg = if let Some(manifest_path) = &opts.manifest_path {
        let raw = read_utf8_file(manifest_path)?;
        let loaded_manifest: Udpipe2Manifest = from_json_str(&raw)?;
        let has_wembeddings = opts.wembedding_server.is_some() || !opts.wembedding_npz.is_empty();
        opts.overrides.apply_to_config(
            loaded_manifest,
            opts.wembedding_model.as_deref(),
            has_wembeddings,
            true,
        )
    } else {
        opts.config.clone()
    };

    cfg.consistent_feats = match opts.consistent_feats_mode.as_str() {
        "none" => ConsistentFeatsMode::None,
        "corpus" => ConsistentFeatsMode::FromCorpus,
        "valrules" => {
            let Some(json_path) = &opts.valrules_json_path else {
                return Err(CliError::usage(
                    "missing --valrules-json for --consistent-feats valrules",
                ));
            };
            let Some(lang) = &opts.valrules_lang else {
                return Err(CliError::usage(
                    "missing --valrules-lang for --consistent-feats valrules",
                ));
            };
            let raw_json = read_utf8_file(json_path)?;
            ConsistentFeatsMode::from_valrules_json(raw_json, lang.clone())
        }
        other => {
            return Err(CliError::usage(format!(
                "invalid --consistent-feats '{other}'"
            )));
        }
    };

    cfg.validate()?;
    Ok(cfg)
}

fn execute_train_tokenizer(args: &[String]) -> CliResult<()> {
    let opts = match parse_train_tokenizer_args(args)? {
        ParsedAction::Help => {
            print!("{TRAIN_TOKENIZER_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let train_sents = load_conllu_sentences(&opts.train_path)?;
    let heldout_sents = match &opts.heldout_path {
        Some(path) => Some(load_conllu_sentences(path)?),
        None => None,
    };

    let trainer = GruTokenizerTrainer::new(opts.gru_config)?;
    let mut observer = StderrObserver { stage: "tokenizer" };
    let gru_out =
        trainer.train_with_observer(&train_sents, heldout_sents.as_deref(), &mut observer)?;

    let mwt = match opts.mwt_config {
        Some(mwt_cfg) => Some(MultiwordSplitterTrainer::new(mwt_cfg)?.train(&train_sents)?),
        None => None,
    };

    pack_tokenizer_udpipe_file(
        &opts.output_path,
        &TokenizerPackInput::from_gru(gru_out.tokenizer),
        mwt.as_ref(),
    )?;

    eprintln!(
        "trained GRU tokenizer (best_epoch={}, mwt={}) -> {}",
        gru_out.best_epoch,
        mwt.is_some(),
        opts.output_path.display()
    );
    Ok(())
}

fn execute_train_udpipe2(args: &[String]) -> CliResult<()> {
    let opts = match parse_train_udpipe2_args(args)? {
        ParsedAction::Help => {
            print!("{TRAIN_UDPIPE2_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let cfg = finalize_udpipe2_config(&opts)?;
    let train_sents = load_conllu_sentences(&opts.train_path)?;
    let dev_sents = match &opts.dev_path {
        Some(path) => Some(load_conllu_sentences(path)?),
        None => None,
    };
    let provider = build_wembedding_provider(&opts, &cfg.manifest)?;

    let trainer = Udpipe2Trainer::new(cfg)?;
    let mut observer = StderrObserver { stage: "udpipe2" };
    let out = trainer.train(
        &train_sents,
        dev_sents.as_deref(),
        provider.as_ref(),
        Some(&mut observer),
    )?;
    let best_epoch = out.best_epoch;
    let best_dev = out.best_dev_score;

    let mut packager = BundlePackager::new(out).with_verify_reload(opts.verify_reload);
    if let Some(tok_path) = &opts.tokenizer_file {
        packager = packager.with_tokenizer_bytes(read_bytes_file(tok_path)?);
    }
    let _bundle = packager.write_bundle_file(&opts.output_path)?;

    match best_dev {
        Some(score) => eprintln!(
            "trained UDPipe 2 bundle (best_epoch={best_epoch}, best_dev={score:.4}) -> {}",
            opts.output_path.display()
        ),
        None => eprintln!(
            "trained UDPipe 2 bundle (best_epoch={best_epoch}) -> {}",
            opts.output_path.display()
        ),
    }
    Ok(())
}

fn execute_train_full(args: &[String]) -> CliResult<()> {
    let opts = match parse_train_full_args(args)? {
        ParsedAction::Help => {
            print!("{TRAIN_FULL_HELP}");
            return Ok(());
        }
        ParsedAction::Run(opts) => opts,
    };

    let u2_cfg = finalize_udpipe2_config(&opts.udpipe2)?;
    let train_sents = load_conllu_sentences(&opts.udpipe2.train_path)?;
    let dev_sents = match &opts.udpipe2.dev_path {
        Some(path) => Some(load_conllu_sentences(path)?),
        None => None,
    };
    let provider = build_wembedding_provider(&opts.udpipe2, &u2_cfg.manifest)?;

    let tok_plan = if let Some(tok_path) = &opts.udpipe2.tokenizer_file {
        TokenizerTrainPlan::PrepackedUdpipe(read_bytes_file(tok_path)?)
    } else {
        match opts.tokenizer_mode.unwrap_or(FullTokenizerMode::Gru) {
            FullTokenizerMode::Gru => TokenizerTrainPlan::TrainGru {
                gru: opts.gru_config,
                multiword: opts.mwt_config,
            },
            FullTokenizerMode::Generic => TokenizerTrainPlan::Rule(TokenizerPackInput::Generic {
                version: GenericTokenizer::DEFAULT_VERSION,
            }),
            FullTokenizerMode::Czech => TokenizerTrainPlan::Rule(TokenizerPackInput::Czech {
                language: CzechTokenizerLanguage::Czech,
                version: CzechTokenizer::DEFAULT_VERSION,
            }),
            FullTokenizerMode::None => TokenizerTrainPlan::None,
        }
    };

    let full_cfg = FullTrainConfig::new(u2_cfg)
        .with_tokenizer(tok_plan)
        .with_verify_bundle_reload(opts.udpipe2.verify_reload);

    let mut observer = StderrObserver { stage: "full" };
    let full_out = train_and_package_bundle(
        &full_cfg,
        &train_sents,
        dev_sents.as_deref(),
        provider.as_ref(),
        Some(&mut observer),
    )?;

    fs::write(&opts.udpipe2.output_path, &full_out.bundle_bytes).map_err(|err| {
        CliError::from(UdpipeError::io_with_path(
            opts.udpipe2.output_path.display().to_string(),
            &err,
        ))
    })?;

    eprintln!(
        "trained full UDPipe 2 bundle (bytes={}, best_epoch={}) -> {}",
        full_out.bundle_bytes.len(),
        full_out.udpipe2_output.best_epoch,
        opts.udpipe2.output_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parses_device_and_train_subcommand_flags() {
        assert_eq!(parse_train_device("auto").unwrap(), TrainDevice::Auto);
        assert_eq!(parse_train_device("cpu").unwrap(), TrainDevice::Cpu);
        assert_eq!(parse_train_device("cuda:1").unwrap(), TrainDevice::Cuda(1));
        assert_eq!(
            parse_train_device("metal:0").unwrap(),
            TrainDevice::Metal(0)
        );
        assert!(matches!(
            parse_train_device("tpu:0"),
            Err(CliError::Usage(_))
        ));

        let ParsedAction::Run(tok) = parse_train_tokenizer_args(&s(&[
            "--train",
            "train.conllu",
            "--output",
            "tok.udpipe",
            "--dimension",
            "16",
            "--epochs",
            "5",
            "--no-multiword",
        ]))
        .unwrap() else {
            panic!("expected Run");
        };
        assert_eq!(tok.gru_config.dimension, 16);
        assert_eq!(tok.gru_config.epochs, 5);
        assert!(tok.mwt_config.is_none());

        assert!(matches!(
            parse_train_full_args(&s(&[
                "--train",
                "t.conllu",
                "--output",
                "out.udpipe2",
                "--tokenizer-mode",
                "generic",
                "--tokenizer-file",
                "tok.udpipe"
            ])),
            Err(CliError::Usage(_))
        ));
    }
}
