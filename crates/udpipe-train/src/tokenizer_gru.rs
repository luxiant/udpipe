//! Bidirectional GRU neural tokenizer trainer (`GruTokenizerTrainer`).
//!
//! Combines UDPipe 1's CoNLL-U text/3-class label construction, character
//! vocabulary and `unknown_chars` fallback generation, sliding-window sampling,
//! and heldout token/sentence F1 early stopping with `candle-core` automatic
//! differentiation and [`crate::optim::AdamConfig`]-backed Adam optimization.

// DD:DQ-14 — Mark GruTokenizerTrainerConfig and GruTokenizerTrainOutput #[non_exhaustive].
// DD:DQ-58 — Implement GruTokenizerTrainer with original data dynamics, candle-core BPTT, and GruTokenizerParams export.
// DD:DQ-61 — Enforce measured UDPipe 1 defaults, full vocab, deterministic unknown_chars, fixed unused biases, and two-stage pure-f32 parity.
// DD:F-1 — Reject invalid hyperparameters, unknown options, and undersized corpora deterministically.
// DD:F-2 — Keep candle_core tensors and variables strictly internal to the trainer.

use std::collections::BTreeMap;

use candle_core::{Device, Tensor, Var};
use udpipe_resf_core::{Sentence, TokenMisc};
use udpipe_resf_infra::unicode::{CategoryMask, category_mask};
use udpipe_resf_infra::{NamedValues, UdpipeError, UdpipeResult};
use udpipe_resf_tokenizer::gru::GRU_SUPPORTED_DIMS;
use udpipe_resf_tokenizer::{GruCellWeights, GruMatrix, GruTokenizer, GruTokenizerParams};

use crate::device::{TrainDevice, map_candle_err, tensor_log_softmax, tensor_sigmoid};
use crate::metrics::{
    DEFAULT_EARLY_STOPPING_PATIENCE, EarlyStopper, EarlyStoppingConfig, EpochReport, NoopObserver,
    TrainObserver,
};
use crate::optim::{AdamConfig, AdamOptimizer, ParamSpec};
use crate::rng::{DEFAULT_SEED, TrainRng, var_from_f32};
use crate::schedule::LrSchedule;

/// Default GRU tokenizer hidden and embedding dimension (`24`).
pub const DEFAULT_GRU_DIMENSION: usize = 24;
/// Default sliding window segment size in characters (`50`).
pub const DEFAULT_GRU_SEGMENT_SIZE: usize = 50;
/// Minimum valid sliding window segment size matching `gru_tokenizer_network_trainer.h` (`10`).
pub const MIN_GRU_SEGMENT_SIZE: usize = 10;
/// Default number of training epochs (`100`).
pub const DEFAULT_GRU_EPOCHS: usize = 100;
/// Default batch size in sliding-window instances (`50`).
pub const DEFAULT_GRU_BATCH_SIZE: usize = 50;
/// Default number of sliding-window instances sampled per epoch (`10_000`).
pub const DEFAULT_GRU_INSTANCES_PER_EPOCH: usize = 10_000;
/// Default initial Adam learning rate (`0.005`).
pub const DEFAULT_GRU_LEARNING_RATE: f32 = 0.005;
/// Default final learning rate (`0.0` disables exponential decay).
pub const DEFAULT_GRU_LEARNING_RATE_FINAL: f32 = 0.0;
/// Default inverted dropout rate applied to embeddings and GRU outputs (`0.1`).
pub const DEFAULT_GRU_DROPOUT: f32 = 0.1;
/// Default symmetric uniform weight initialization bound (`0.5`).
pub const DEFAULT_GRU_INIT_RANGE: f32 = 0.5;

const NUM_CLASSES: usize = 3;
const CLASS_NO_SPLIT: u32 = 0;
const CLASS_END_OF_TOKEN: u32 = 1;
const CLASS_END_OF_SENTENCE: u32 = 2;
const URL_EMAIL_LATEST: u8 = 2;
const GRU_FORMAT_VERSION: u8 = 2;
const WINDOW_BACKOFF_MARGIN: usize = 5;

/// Hyperparameter configuration for [`GruTokenizerTrainer`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GruTokenizerTrainerConfig {
    /// Character embedding and GRU hidden dimension (`16`, `24`, or `64`).
    pub dimension: usize,
    /// Sliding window size in characters (`>= 10` and `<= u16::MAX`).
    pub segment_size: usize,
    /// Maximum number of training epochs (`>= 1`).
    pub epochs: usize,
    /// Number of sliding windows processed per optimizer step (`>= 1`).
    pub batch_size: usize,
    /// Number of sliding-window instances sampled per epoch (`>= 1`).
    pub instances_per_epoch: usize,
    /// Initial Adam learning rate (`> 0.0`).
    pub learning_rate: f32,
    /// Final learning rate for exponential decay (`0.0` disables decay).
    pub learning_rate_final: f32,
    /// Inverted dropout rate (`[0.0, 1.0)`).
    pub dropout: f32,
    /// Symmetric uniform initialization bound `[-r, +r]` (`>= 0.0`).
    pub initialization_range: f32,
    /// Whether to enable the shared URL/email detector (`version = 2` vs `0`).
    pub tokenize_url: bool,
    /// Whether tokens may contain internal spaces (`None` auto-detects from training `Zs` chars).
    pub allow_spaces: Option<bool>,
    /// Whether heldout F1 early stopping and best-epoch restoration are enabled.
    pub early_stopping: bool,
    /// Early stopping patience in epochs (`>= 1` when `early_stopping` is enabled).
    pub early_stopping_patience: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Target execution device.
    pub device: TrainDevice,
}

impl Default for GruTokenizerTrainerConfig {
    fn default() -> Self {
        Self {
            dimension: DEFAULT_GRU_DIMENSION,
            segment_size: DEFAULT_GRU_SEGMENT_SIZE,
            epochs: DEFAULT_GRU_EPOCHS,
            batch_size: DEFAULT_GRU_BATCH_SIZE,
            instances_per_epoch: DEFAULT_GRU_INSTANCES_PER_EPOCH,
            learning_rate: DEFAULT_GRU_LEARNING_RATE,
            learning_rate_final: DEFAULT_GRU_LEARNING_RATE_FINAL,
            dropout: DEFAULT_GRU_DROPOUT,
            initialization_range: DEFAULT_GRU_INIT_RANGE,
            tokenize_url: true,
            allow_spaces: None,
            early_stopping: true,
            early_stopping_patience: DEFAULT_EARLY_STOPPING_PATIENCE,
            seed: DEFAULT_SEED,
            device: TrainDevice::Cpu,
        }
    }
}

impl GruTokenizerTrainerConfig {
    /// Creates a [`GruTokenizerTrainerConfig`] with original UDPipe 1 defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses UDPipe-style `NamedValues` tokenizer training options (`key=value;...`).
    ///
    /// Rejects unknown option keys and invalid values with [`UdpipeError::InvalidOption`].
    pub fn from_named_values(options: &str) -> UdpipeResult<Self> {
        let map = NamedValues::parse(options)?;
        let mut cfg = Self::default();

        for (key, value) in map.iter() {
            match key {
                "model" => {
                    if !value.is_empty() && value != "gru" {
                        return Err(UdpipeError::InvalidOption(format!(
                            "unsupported GRU tokenizer model option '{value}' (expected '' or 'gru')"
                        )));
                    }
                }
                "dimension" => {
                    cfg.dimension = parse_usize_opt(key, value)?;
                }
                "segment_size" => {
                    cfg.segment_size = parse_usize_opt(key, value)?;
                }
                "epochs" => {
                    cfg.epochs = parse_usize_opt(key, value)?;
                }
                "batch_size" => {
                    cfg.batch_size = parse_usize_opt(key, value)?;
                }
                "instances_per_epoch" => {
                    cfg.instances_per_epoch = parse_usize_opt(key, value)?;
                }
                "learning_rate" => {
                    cfg.learning_rate = parse_f32_opt(key, value)?;
                }
                "learning_rate_final" => {
                    cfg.learning_rate_final = parse_f32_opt(key, value)?;
                }
                "dropout" => {
                    cfg.dropout = parse_f32_opt(key, value)?;
                }
                "initialization_range" => {
                    cfg.initialization_range = parse_f32_opt(key, value)?;
                }
                "tokenize_url" => {
                    cfg.tokenize_url = parse_bool_opt(key, value)?;
                }
                "allow_spaces" => {
                    cfg.allow_spaces = Some(parse_bool_opt(key, value)?);
                }
                "early_stopping" => {
                    cfg.early_stopping = parse_bool_opt(key, value)?;
                }
                "early_stopping_patience" => {
                    cfg.early_stopping_patience = parse_usize_opt(key, value)?;
                }
                "seed" => {
                    cfg.seed = value.parse::<u64>().map_err(|_| {
                        UdpipeError::InvalidOption(format!(
                            "option 'seed' expects an unsigned integer, got '{value}'"
                        ))
                    })?;
                }
                unknown => {
                    return Err(UdpipeError::InvalidOption(format!(
                        "unknown GRU tokenizer training option '{unknown}'"
                    )));
                }
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Returns a copy with an updated `dimension`.
    #[must_use]
    pub const fn with_dimension(mut self, dimension: usize) -> Self {
        self.dimension = dimension;
        self
    }

    /// Returns a copy with an updated `segment_size`.
    #[must_use]
    pub const fn with_segment_size(mut self, segment_size: usize) -> Self {
        self.segment_size = segment_size;
        self
    }

    /// Returns a copy with an updated `epochs`.
    #[must_use]
    pub const fn with_epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// Returns a copy with an updated `batch_size`.
    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Returns a copy with an updated `instances_per_epoch`.
    #[must_use]
    pub const fn with_instances_per_epoch(mut self, instances_per_epoch: usize) -> Self {
        self.instances_per_epoch = instances_per_epoch;
        self
    }

    /// Returns a copy with an updated `learning_rate`.
    #[must_use]
    pub const fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Returns a copy with an updated `learning_rate_final`.
    #[must_use]
    pub const fn with_learning_rate_final(mut self, learning_rate_final: f32) -> Self {
        self.learning_rate_final = learning_rate_final;
        self
    }

    /// Returns a copy with an updated `dropout`.
    #[must_use]
    pub const fn with_dropout(mut self, dropout: f32) -> Self {
        self.dropout = dropout;
        self
    }

    /// Returns a copy with an updated `initialization_range`.
    #[must_use]
    pub const fn with_initialization_range(mut self, initialization_range: f32) -> Self {
        self.initialization_range = initialization_range;
        self
    }

    /// Returns a copy with an updated `tokenize_url` flag.
    #[must_use]
    pub const fn with_tokenize_url(mut self, tokenize_url: bool) -> Self {
        self.tokenize_url = tokenize_url;
        self
    }

    /// Returns a copy with an explicit `allow_spaces` override.
    #[must_use]
    pub const fn with_allow_spaces(mut self, allow_spaces: Option<bool>) -> Self {
        self.allow_spaces = allow_spaces;
        self
    }

    /// Returns a copy with updated early-stopping settings.
    #[must_use]
    pub const fn with_early_stopping(mut self, enabled: bool, patience: usize) -> Self {
        self.early_stopping = enabled;
        self.early_stopping_patience = patience;
        self
    }

    /// Returns a copy with an updated deterministic `seed`.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns a copy with an updated [`TrainDevice`].
    #[must_use]
    pub const fn with_device(mut self, device: TrainDevice) -> Self {
        self.device = device;
        self
    }

    /// Validates all hyperparameters against UDPipe 1 and numerical bounds.
    pub fn validate(&self) -> UdpipeResult<()> {
        if !GRU_SUPPORTED_DIMS.contains(&self.dimension) {
            return Err(UdpipeError::InvalidOption(format!(
                "unsupported GRU tokenizer dimension {} (expected one of {GRU_SUPPORTED_DIMS:?})",
                self.dimension
            )));
        }
        if self.segment_size < MIN_GRU_SEGMENT_SIZE || self.segment_size > usize::from(u16::MAX) {
            return Err(UdpipeError::InvalidOption(format!(
                "GRU tokenizer segment_size must be in {MIN_GRU_SEGMENT_SIZE}..={}, got {}",
                u16::MAX,
                self.segment_size
            )));
        }
        if self.epochs == 0 {
            return Err(UdpipeError::InvalidOption(
                "GRU tokenizer epochs must be at least 1".to_string(),
            ));
        }
        if self.batch_size == 0 {
            return Err(UdpipeError::InvalidOption(
                "GRU tokenizer batch_size must be at least 1".to_string(),
            ));
        }
        if self.instances_per_epoch == 0 {
            return Err(UdpipeError::InvalidOption(
                "GRU tokenizer instances_per_epoch must be at least 1".to_string(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(UdpipeError::InvalidOption(format!(
                "GRU tokenizer learning_rate must be finite and > 0, got {}",
                self.learning_rate
            )));
        }
        if !self.learning_rate_final.is_finite() || self.learning_rate_final < 0.0 {
            return Err(UdpipeError::InvalidOption(format!(
                "GRU tokenizer learning_rate_final must be finite and >= 0, got {}",
                self.learning_rate_final
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(UdpipeError::InvalidOption(format!(
                "GRU tokenizer dropout must be in [0.0, 1.0), got {}",
                self.dropout
            )));
        }
        if !self.initialization_range.is_finite() || self.initialization_range < 0.0 {
            return Err(UdpipeError::InvalidOption(format!(
                "GRU tokenizer initialization_range must be finite and >= 0, got {}",
                self.initialization_range
            )));
        }
        if self.early_stopping && self.early_stopping_patience == 0 {
            return Err(UdpipeError::Config(
                "GRU tokenizer early_stopping_patience must be at least 1 when early_stopping is enabled"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// Output produced by [`GruTokenizerTrainer::train`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct GruTokenizerTrainOutput {
    /// Ready-to-use pure safe Rust [`GruTokenizer`] constructed from [`Self::params`].
    pub tokenizer: GruTokenizer,
    /// Canonical extracted [`GruTokenizerParams`] matching [`Self::tokenizer`].
    pub params: GruTokenizerParams,
    /// Per-epoch loss, learning rate, and optional heldout F1 history.
    pub history: Vec<EpochReport>,
    /// 1-based epoch selected as the final model (best heldout epoch or final epoch).
    pub best_epoch: usize,
    /// Best combined heldout score (`tokens_f1 + sentences_f1`), if a heldout set was supplied.
    pub best_dev_score: Option<f64>,
}

/// Neural bidirectional GRU tokenizer trainer backed by `candle-core` autograd.
#[derive(Debug, Clone)]
pub struct GruTokenizerTrainer {
    config: GruTokenizerTrainerConfig,
}

impl GruTokenizerTrainer {
    /// Creates a validated [`GruTokenizerTrainer`].
    pub fn new(config: GruTokenizerTrainerConfig) -> UdpipeResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the active [`GruTokenizerTrainerConfig`].
    #[must_use]
    pub const fn config(&self) -> &GruTokenizerTrainerConfig {
        &self.config
    }

    /// Trains a [`GruTokenizer`] on CoNLL-U `training` sentences and optional `heldout` sentences.
    pub fn train(
        &self,
        training: &[Sentence],
        heldout: Option<&[Sentence]>,
    ) -> UdpipeResult<GruTokenizerTrainOutput> {
        let mut observer = NoopObserver;
        self.train_with_observer(training, heldout, &mut observer)
    }

    /// Trains a [`GruTokenizer`], reporting each completed epoch to `observer`.
    pub fn train_with_observer(
        &self,
        training: &[Sentence],
        heldout: Option<&[Sentence]>,
        observer: &mut dyn TrainObserver,
    ) -> UdpipeResult<GruTokenizerTrainOutput> {
        self.config.validate()?;
        let device = self.config.device.resolve()?;

        let (train_sents, spaces_in_training) = build_tokenized_sentences(training)?;
        let total_chars: usize = train_sents.iter().map(|s| s.chars.len()).sum();
        if train_sents.is_empty() || total_chars < self.config.segment_size {
            return Err(UdpipeError::Config(format!(
                "insufficient GRU tokenizer training data: need at least {} characters across non-empty sentences, found {total_chars}",
                self.config.segment_size
            )));
        }

        let heldout_sents = match heldout {
            Some(sents) if !sents.is_empty() => {
                let (parsed, _) = build_tokenized_sentences(sents)?;
                if parsed.is_empty() {
                    None
                } else {
                    Some(parsed)
                }
            }
            _ => None,
        };

        let allow_spaces = self.config.allow_spaces.unwrap_or(spaces_in_training);
        let url_email_version = if self.config.tokenize_url {
            URL_EMAIL_LATEST
        } else {
            0
        };

        // Build deterministic character vocabulary (no frequency cutoff) and category unknown_chars.
        let (vocab_chars, char_to_id, unknown_chars) = build_char_vocab_and_fallbacks(&train_sents);
        let mut rng = TrainRng::new(self.config.seed);

        let model = GruTrainModel::init(
            vocab_chars.len(),
            self.config.dimension,
            self.config.initialization_range,
            &mut rng,
            &device,
        )?;
        let adam_cfg = AdamConfig::new(self.config.learning_rate);
        let mut optimizer = AdamOptimizer::new(model.param_specs(), adam_cfg)?;

        let lr_schedule = if self.config.learning_rate_final > 0.0
            && (self.config.learning_rate_final - self.config.learning_rate).abs() > f32::EPSILON
        {
            LrSchedule::ExponentialDecay {
                initial: self.config.learning_rate,
                final_lr: self.config.learning_rate_final,
                total_steps: self.config.epochs,
            }
        } else {
            LrSchedule::Constant(self.config.learning_rate)
        };
        lr_schedule.validate()?;

        let es_cfg = if self.config.early_stopping && heldout_sents.is_some() {
            EarlyStoppingConfig::new(self.config.early_stopping_patience)
        } else {
            EarlyStoppingConfig::disabled()
        };
        let mut stopper = EarlyStopper::new(es_cfg)?;

        let mut sampler = WindowSampler::new(&train_sents, &char_to_id, self.config.segment_size);
        let mut history = Vec::with_capacity(self.config.epochs);
        let mut best_params: Option<GruTokenizerParams> = None;
        let mut best_epoch = 0usize;
        let mut best_dev_score: Option<f64> = None;

        for epoch_idx in 0..self.config.epochs {
            let epoch_num = epoch_idx + 1;
            let lr = lr_schedule.lr_at(epoch_idx);

            let mut epoch_loss_sum = 0.0_f64;
            let mut epoch_positions = 0usize;
            let mut epoch_correct = 0usize;
            let mut remaining = self.config.instances_per_epoch;

            while remaining > 0 {
                let batch_n = remaining.min(self.config.batch_size);
                remaining -= batch_n;

                let (batch_ids, batch_targets) = sampler.sample_batch(batch_n, &mut rng);
                let logits = model.forward(
                    &batch_ids,
                    batch_n,
                    self.config.segment_size,
                    self.config.dropout,
                    true,
                    &mut rng,
                    &device,
                )?;

                let (loss, batch_loss_val, batch_correct) =
                    cross_entropy_and_accuracy(&logits, &batch_targets, &device)?;
                let grads = loss
                    .backward()
                    .map_err(|err| map_candle_err("GRU tokenizer backward", err))?;
                let _ = optimizer.step(&grads, lr)?;

                let n_pos = batch_n * self.config.segment_size;
                epoch_loss_sum += batch_loss_val * (n_pos as f64);
                epoch_positions += n_pos;
                epoch_correct += batch_correct;
            }

            let mean_loss = if epoch_positions > 0 {
                epoch_loss_sum / (epoch_positions as f64)
            } else {
                0.0
            };
            let train_acc = if epoch_positions > 0 {
                (epoch_correct as f64) / (epoch_positions as f64)
            } else {
                0.0
            };

            let mut report = EpochReport::new(epoch_num, mean_loss, lr, None, false)
                .with_detail("train_acc", train_acc);
            let mut should_stop = false;

            if let Some(ref dev_sents) = heldout_sents {
                let candidate_params = model.export_params(
                    url_email_version,
                    self.config.segment_size as u16,
                    allow_spaces,
                    &vocab_chars,
                    &unknown_chars,
                )?;
                let candidate_tok = GruTokenizer::from_params(candidate_params.clone())?;
                let (tok_f1, sent_f1) = evaluate_heldout(&candidate_tok, dev_sents);
                let combined = tok_f1 + sent_f1;

                report.dev_score = Some(combined);
                report = report
                    .with_detail("tokens_f1", tok_f1)
                    .with_detail("sentences_f1", sent_f1);

                let decision = stopper.observe(epoch_num, combined);
                if decision.is_best {
                    report.is_best = true;
                    best_params = Some(candidate_params);
                    best_epoch = epoch_num;
                    best_dev_score = Some(combined);
                } else if !self.config.early_stopping {
                    best_epoch = epoch_num;
                    best_dev_score = Some(combined);
                }
                should_stop = decision.should_stop;
            } else {
                best_epoch = epoch_num;
            }

            observer.on_epoch_end(&report);
            history.push(report);

            if should_stop {
                break;
            }
        }

        let final_params = match best_params {
            Some(params) if self.config.early_stopping => params,
            _ => model.export_params(
                url_email_version,
                self.config.segment_size as u16,
                allow_spaces,
                &vocab_chars,
                &unknown_chars,
            )?,
        };
        let final_best_epoch = if stopper.best_epoch() > 0 {
            stopper.best_epoch()
        } else if best_epoch > 0 {
            best_epoch
        } else {
            history.len()
        };
        let tokenizer = GruTokenizer::from_params(final_params.clone())?;

        Ok(GruTokenizerTrainOutput {
            tokenizer,
            params: final_params,
            history,
            best_epoch: final_best_epoch,
            best_dev_score: stopper.best_score().or(best_dev_score),
        })
    }
}

#[derive(Debug, Clone)]
struct TokenRange {
    start: usize,
    len: usize,
}

#[derive(Debug, Clone)]
struct TokenizedSentence {
    chars: Vec<char>,
    tokens: Vec<TokenRange>,
}

fn build_tokenized_sentences(
    sentences: &[Sentence],
) -> UdpipeResult<(Vec<TokenizedSentence>, bool)> {
    let mut out = Vec::with_capacity(sentences.len());
    let mut spaces_in_training = false;

    for (sent_idx, sentence) in sentences.iter().enumerate() {
        let mut chars = Vec::new();
        let mut tokens = Vec::new();

        let mut i = 1usize;
        let mut mwt_idx = 0usize;
        while i < sentence.words.len() {
            let (form, space_after, next_i) = if mwt_idx < sentence.multiword_tokens.len()
                && sentence.multiword_tokens[mwt_idx].id_first == i
            {
                let mwt = &sentence.multiword_tokens[mwt_idx];
                if mwt.id_last < mwt.id_first || mwt.id_last >= sentence.words.len() {
                    return Err(UdpipeError::Format {
                        format: "conllu".to_string(),
                        line: None,
                        message: format!(
                            "invalid multiword token span {}-{} in sentence {sent_idx}",
                            mwt.id_first, mwt.id_last
                        ),
                    });
                }
                mwt_idx += 1;
                (mwt.form.as_str(), mwt.space_after(), mwt.id_last + 1)
            } else {
                let word = &sentence.words[i];
                (word.form.as_str(), word.space_after(), i + 1)
            };

            let start = chars.len();
            for ch in form.chars() {
                if category_mask(ch).intersects(CategoryMask::ZS) {
                    spaces_in_training = true;
                }
                chars.push(ch);
            }
            let len = chars.len() - start;
            if len > 0 {
                tokens.push(TokenRange { start, len });
            }
            if space_after {
                chars.push(' ');
            }
            i = next_i;
        }

        if sent_idx + 1 < sentences.len()
            && (sentences[sent_idx + 1].has_new_doc() || sentences[sent_idx + 1].has_new_par())
        {
            chars.push('\n');
            chars.push('\n');
        }

        if !tokens.is_empty() {
            out.push(TokenizedSentence { chars, tokens });
        }
    }

    Ok((out, spaces_in_training))
}

fn build_char_vocab_and_fallbacks(
    sentences: &[TokenizedSentence],
) -> (Vec<char>, BTreeMap<char, u32>, BTreeMap<u32, char>) {
    let mut cat_counts: BTreeMap<u32, BTreeMap<char, usize>> = BTreeMap::new();
    let mut unique_chars: BTreeMap<char, ()> = BTreeMap::new();

    for sent in sentences {
        for &ch in &sent.chars {
            unique_chars.insert(ch, ());
            let cat_bits = category_mask(ch).bits();
            *cat_counts
                .entry(cat_bits)
                .or_default()
                .entry(ch)
                .or_insert(0) += 1;
        }
    }

    let vocab_chars: Vec<char> = unique_chars.into_keys().collect();
    let mut char_to_id = BTreeMap::new();
    for (idx, &ch) in vocab_chars.iter().enumerate() {
        char_to_id.insert(ch, idx as u32);
    }

    let mut unknown_chars = BTreeMap::new();
    for (cat_bits, counts) in cat_counts {
        let mut best_char: Option<char> = None;
        let mut best_count = 0usize;
        // BTreeMap iterates chars in ascending Unicode scalar order; strict '>' preserves lowest scalar on ties.
        for (ch, count) in counts {
            if count > best_count {
                best_count = count;
                best_char = Some(ch);
            }
        }
        if let Some(ch) = best_char {
            unknown_chars.insert(cat_bits, ch);
        }
    }

    (vocab_chars, char_to_id, unknown_chars)
}

struct WindowSampler<'a> {
    sentences: &'a [TokenizedSentence],
    char_to_id: &'a BTreeMap<char, u32>,
    segment: usize,
    permutation: Vec<usize>,
    stream_ids: Vec<u32>,
    stream_chars: Vec<char>,
    stream_labels: Vec<u32>,
    offset: usize,
}

impl<'a> WindowSampler<'a> {
    fn new(
        sentences: &'a [TokenizedSentence],
        char_to_id: &'a BTreeMap<char, u32>,
        segment: usize,
    ) -> Self {
        Self {
            sentences,
            char_to_id,
            segment,
            permutation: (0..sentences.len()).collect(),
            stream_ids: Vec::new(),
            stream_chars: Vec::new(),
            stream_labels: Vec::new(),
            offset: 0,
        }
    }

    fn refill_stream(&mut self, rng: &mut TrainRng) {
        rng.shuffle(&mut self.permutation);
        self.stream_ids.clear();
        self.stream_chars.clear();
        self.stream_labels.clear();

        for &sent_idx in &self.permutation {
            let sent = &self.sentences[sent_idx];
            if sent.tokens.is_empty() {
                continue;
            }
            let base = self.stream_chars.len();
            for &ch in &sent.chars {
                let id = self.char_to_id.get(&ch).copied().unwrap_or(0);
                self.stream_ids.push(id);
                self.stream_chars.push(ch);
                self.stream_labels.push(CLASS_NO_SPLIT);
            }
            for (t_idx, tok) in sent.tokens.iter().enumerate() {
                if tok.len == 0 {
                    continue;
                }
                let end_pos = base + tok.start + tok.len - 1;
                self.stream_labels[end_pos] = if t_idx + 1 < sent.tokens.len() {
                    CLASS_END_OF_TOKEN
                } else {
                    CLASS_END_OF_SENTENCE
                };
            }
        }
        self.offset = 0;
    }

    fn sample_batch(&mut self, batch_size: usize, rng: &mut TrainRng) -> (Vec<u32>, Vec<u32>) {
        let mut batch_ids = Vec::with_capacity(batch_size * self.segment);
        let mut batch_targets = Vec::with_capacity(batch_size * self.segment);

        for _ in 0..batch_size {
            if self.offset + self.segment > self.stream_ids.len() {
                self.refill_stream(rng);
            }
            let start = self.offset;
            let end = start + self.segment;
            batch_ids.extend_from_slice(&self.stream_ids[start..end]);
            batch_targets.extend_from_slice(&self.stream_labels[start..end]);

            // Match gru_tokenizer_network_trainer.h:160-163 window shift heuristic.
            let mut shift = self.segment.saturating_sub(WINDOW_BACKOFF_MARGIN).max(1);
            let min_shift = (self.segment / 2).max(1);
            while shift > min_shift {
                let idx = start + shift - 1;
                if self.stream_labels[idx] != CLASS_NO_SPLIT || self.stream_chars[idx] == ' ' {
                    break;
                }
                shift -= 1;
            }
            self.offset += shift;
        }

        (batch_ids, batch_targets)
    }
}

struct GruDirectionVars {
    x_w: Var,
    x_b: Var,
    xr_w: Var,
    xr_b: Var,
    xz_w: Var,
    xz_b: Var,
    h_w: Var,
    hr_w: Var,
    hz_w: Var,
    // Fixed unused biases preserved to match original .udpipe layout.
    h_b_fixed: Vec<f32>,
    hr_b_fixed: Vec<f32>,
    hz_b_fixed: Vec<f32>,
    proj_w: Var,
}

impl GruDirectionVars {
    fn init(dim: usize, range: f32, rng: &mut TrainRng, device: &Device) -> UdpipeResult<Self> {
        let x_w = var_from_f32(
            rng.init_uniform_range(dim * dim, range)?,
            &[dim, dim],
            device,
        )?;
        let x_b = var_from_f32(TrainRng::init_constant(dim, 0.0)?, &[dim], device)?;
        let xr_w = var_from_f32(
            rng.init_uniform_range(dim * dim, range)?,
            &[dim, dim],
            device,
        )?;
        let xr_b = var_from_f32(TrainRng::init_constant(dim, 1.0)?, &[dim], device)?;
        let xz_w = var_from_f32(
            rng.init_uniform_range(dim * dim, range)?,
            &[dim, dim],
            device,
        )?;
        let xz_b = var_from_f32(TrainRng::init_constant(dim, 1.0)?, &[dim], device)?;
        let h_w = var_from_f32(
            rng.init_uniform_range(dim * dim, range)?,
            &[dim, dim],
            device,
        )?;
        let hr_w = var_from_f32(
            rng.init_uniform_range(dim * dim, range)?,
            &[dim, dim],
            device,
        )?;
        let hz_w = var_from_f32(
            rng.init_uniform_range(dim * dim, range)?,
            &[dim, dim],
            device,
        )?;
        let proj_w = var_from_f32(
            rng.init_uniform_range(NUM_CLASSES * dim, range)?,
            &[NUM_CLASSES, dim],
            device,
        )?;
        Ok(Self {
            x_w,
            x_b,
            xr_w,
            xr_b,
            xz_w,
            xz_b,
            h_w,
            hr_w,
            hz_w,
            h_b_fixed: vec![0.0_f32; dim],
            hr_b_fixed: vec![1.0_f32; dim],
            hz_b_fixed: vec![1.0_f32; dim],
            proj_w,
        })
    }

    fn push_param_specs(&self, out: &mut Vec<ParamSpec>) {
        out.push(ParamSpec::dense(self.x_w.clone()));
        out.push(ParamSpec::bias(self.x_b.clone()));
        out.push(ParamSpec::dense(self.xr_w.clone()));
        out.push(ParamSpec::bias(self.xr_b.clone()));
        out.push(ParamSpec::dense(self.xz_w.clone()));
        out.push(ParamSpec::bias(self.xz_b.clone()));
        out.push(ParamSpec::dense(self.h_w.clone()));
        out.push(ParamSpec::dense(self.hr_w.clone()));
        out.push(ParamSpec::dense(self.hz_w.clone()));
        out.push(ParamSpec::dense(self.proj_w.clone()));
    }

    fn forward_sequence(
        &self,
        emb_2d: &Tensor,
        batch_size: usize,
        seq_len: usize,
        dim: usize,
        reverse: bool,
        device: &Device,
    ) -> UdpipeResult<Tensor> {
        let x_w_t = self
            .x_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU x_w.t", err))?;
        let xr_w_t = self
            .xr_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU xr_w.t", err))?;
        let xz_w_t = self
            .xz_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU xz_w.t", err))?;
        let h_w_t = self
            .h_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU h_w.t", err))?;
        let hr_w_t = self
            .hr_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU hr_w.t", err))?;
        let hz_w_t = self
            .hz_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU hz_w.t", err))?;

        let x_all = emb_2d
            .matmul(&x_w_t)
            .and_then(|t| t.broadcast_add(self.x_b.as_tensor()))
            .and_then(|t| t.reshape((batch_size, seq_len, dim)))
            .map_err(|err| map_candle_err("GRU preproject x", err))?;
        let xr_all = emb_2d
            .matmul(&xr_w_t)
            .and_then(|t| t.broadcast_add(self.xr_b.as_tensor()))
            .and_then(|t| t.reshape((batch_size, seq_len, dim)))
            .map_err(|err| map_candle_err("GRU preproject xr", err))?;
        let xz_all = emb_2d
            .matmul(&xz_w_t)
            .and_then(|t| t.broadcast_add(self.xz_b.as_tensor()))
            .and_then(|t| t.reshape((batch_size, seq_len, dim)))
            .map_err(|err| map_candle_err("GRU preproject xz", err))?;

        let mut state = Tensor::zeros((batch_size, dim), candle_core::DType::F32, device)
            .map_err(|err| map_candle_err("GRU init state", err))?;
        let mut step_states = Vec::with_capacity(seq_len);

        for step in 0..seq_len {
            let pos = if reverse { seq_len - 1 - step } else { step };
            let x_step = x_all
                .narrow(1, pos, 1)
                .and_then(|t| t.squeeze(1))
                .map_err(|err| map_candle_err("GRU narrow x", err))?;
            let xr_step = xr_all
                .narrow(1, pos, 1)
                .and_then(|t| t.squeeze(1))
                .map_err(|err| map_candle_err("GRU narrow xr", err))?;
            let xz_step = xz_all
                .narrow(1, pos, 1)
                .and_then(|t| t.squeeze(1))
                .map_err(|err| map_candle_err("GRU narrow xz", err))?;

            let u_pre = state
                .matmul(&hz_w_t)
                .and_then(|h_proj| xz_step.add(&h_proj))
                .map_err(|err| map_candle_err("GRU update gate pre", err))?;
            let r_pre = state
                .matmul(&hr_w_t)
                .and_then(|h_proj| xr_step.add(&h_proj))
                .map_err(|err| map_candle_err("GRU reset gate pre", err))?;

            let u = tensor_sigmoid(&u_pre)?;
            let r = tensor_sigmoid(&r_pre)?;
            let reset_state = r
                .mul(&state)
                .map_err(|err| map_candle_err("GRU reset_state", err))?;

            let c = reset_state
                .matmul(&h_w_t)
                .and_then(|h_proj| x_step.add(&h_proj))
                .and_then(|pre| pre.tanh())
                .map_err(|err| map_candle_err("GRU candidate", err))?;
            let one_minus_u = u
                .affine(-1.0, 1.0)
                .map_err(|err| map_candle_err("GRU 1-u", err))?;
            state = u
                .mul(&state)
                .and_then(|keep| keep.add(&one_minus_u.mul(&c)?))
                .map_err(|err| map_candle_err("GRU next state", err))?;

            step_states.push(
                state
                    .unsqueeze(1)
                    .map_err(|err| map_candle_err("GRU unsqueeze state", err))?,
            );
        }

        if reverse {
            step_states.reverse();
        }
        Tensor::cat(&step_states, 1).map_err(|err| map_candle_err("GRU cat states", err))
    }

    fn export_cell(&self, dim: usize) -> UdpipeResult<GruCellWeights> {
        let x = GruMatrix::new(
            dim,
            dim,
            var_to_flat_f32(&self.x_w)?,
            var_to_flat_f32(&self.x_b)?,
        )?;
        let x_r = GruMatrix::new(
            dim,
            dim,
            var_to_flat_f32(&self.xr_w)?,
            var_to_flat_f32(&self.xr_b)?,
        )?;
        let x_z = GruMatrix::new(
            dim,
            dim,
            var_to_flat_f32(&self.xz_w)?,
            var_to_flat_f32(&self.xz_b)?,
        )?;
        let h = GruMatrix::new(
            dim,
            dim,
            var_to_flat_f32(&self.h_w)?,
            self.h_b_fixed.clone(),
        )?;
        let h_r = GruMatrix::new(
            dim,
            dim,
            var_to_flat_f32(&self.hr_w)?,
            self.hr_b_fixed.clone(),
        )?;
        let h_z = GruMatrix::new(
            dim,
            dim,
            var_to_flat_f32(&self.hz_w)?,
            self.hz_b_fixed.clone(),
        )?;
        Ok(GruCellWeights::new(x, x_r, x_z, h, h_r, h_z))
    }
}

struct GruTrainModel {
    dim: usize,
    embeddings: Var,
    fwd: GruDirectionVars,
    bwd: GruDirectionVars,
    proj_fwd_b: Var,
    proj_bwd_b_fixed: Vec<f32>,
}

impl GruTrainModel {
    fn init(
        vocab_size: usize,
        dim: usize,
        range: f32,
        rng: &mut TrainRng,
        device: &Device,
    ) -> UdpipeResult<Self> {
        let emb_data = rng.init_uniform_range(vocab_size * dim, range)?;
        let embeddings = var_from_f32(emb_data, &[vocab_size, dim], device)?;
        let fwd = GruDirectionVars::init(dim, range, rng, device)?;
        let bwd = GruDirectionVars::init(dim, range, rng, device)?;
        let proj_fwd_b = var_from_f32(vec![1.0_f32, 0.0, 0.0], &[NUM_CLASSES], device)?;
        Ok(Self {
            dim,
            embeddings,
            fwd,
            bwd,
            proj_fwd_b,
            proj_bwd_b_fixed: vec![1.0_f32, 0.0, 0.0],
        })
    }

    fn param_specs(&self) -> Vec<ParamSpec> {
        let mut specs = Vec::with_capacity(22);
        specs.push(ParamSpec::embedding(self.embeddings.clone()));
        self.fwd.push_param_specs(&mut specs);
        self.bwd.push_param_specs(&mut specs);
        specs.push(ParamSpec::bias(self.proj_fwd_b.clone()));
        specs
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        flat_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
        dropout: f32,
        training: bool,
        rng: &mut TrainRng,
        device: &Device,
    ) -> UdpipeResult<Tensor> {
        let total = batch_size * seq_len;
        let ids_tensor = Tensor::from_slice(flat_ids, (total,), device)
            .map_err(|err| map_candle_err("GRU ids tensor", err))?;
        let mut emb_2d = self
            .embeddings
            .as_tensor()
            .index_select(&ids_tensor, 0)
            .map_err(|err| map_candle_err("GRU embedding lookup", err))?;

        if training && dropout > 0.0 {
            let mask_vec = rng.dropout_mask(total * self.dim, dropout)?;
            let mask = Tensor::from_vec(mask_vec, (total, self.dim), device)
                .map_err(|err| map_candle_err("GRU emb dropout mask", err))?;
            emb_2d = emb_2d
                .mul(&mask)
                .map_err(|err| map_candle_err("GRU emb dropout mul", err))?;
        }

        let mut fwd_states = self
            .fwd
            .forward_sequence(&emb_2d, batch_size, seq_len, self.dim, false, device)?
            .reshape((total, self.dim))
            .map_err(|err| map_candle_err("GRU fwd reshape", err))?;
        let mut bwd_states = self
            .bwd
            .forward_sequence(&emb_2d, batch_size, seq_len, self.dim, true, device)?
            .reshape((total, self.dim))
            .map_err(|err| map_candle_err("GRU bwd reshape", err))?;

        if training && dropout > 0.0 {
            let fwd_mask = Tensor::from_vec(
                rng.dropout_mask(total * self.dim, dropout)?,
                (total, self.dim),
                device,
            )
            .map_err(|err| map_candle_err("GRU fwd dropout mask", err))?;
            let bwd_mask = Tensor::from_vec(
                rng.dropout_mask(total * self.dim, dropout)?,
                (total, self.dim),
                device,
            )
            .map_err(|err| map_candle_err("GRU bwd dropout mask", err))?;
            fwd_states = fwd_states
                .mul(&fwd_mask)
                .map_err(|err| map_candle_err("GRU fwd dropout mul", err))?;
            bwd_states = bwd_states
                .mul(&bwd_mask)
                .map_err(|err| map_candle_err("GRU bwd dropout mul", err))?;
        }

        let proj_fwd_t = self
            .fwd
            .proj_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU proj_fwd.t", err))?;
        let proj_bwd_t = self
            .bwd
            .proj_w
            .as_tensor()
            .t()
            .map_err(|err| map_candle_err("GRU proj_bwd.t", err))?;

        let fwd_logits = fwd_states
            .matmul(&proj_fwd_t)
            .map_err(|err| map_candle_err("GRU fwd projection", err))?;
        let bwd_logits = bwd_states
            .matmul(&proj_bwd_t)
            .map_err(|err| map_candle_err("GRU bwd projection", err))?;

        fwd_logits
            .add(&bwd_logits)
            .and_then(|sum| sum.broadcast_add(self.proj_fwd_b.as_tensor()))
            .map_err(|err| map_candle_err("GRU output logits", err))
    }

    fn export_params(
        &self,
        url_email_version: u8,
        segment: u16,
        allow_spaces: bool,
        vocab_chars: &[char],
        unknown_chars: &BTreeMap<u32, char>,
    ) -> UdpipeResult<GruTokenizerParams> {
        let mut params = GruTokenizerParams::new(
            GRU_FORMAT_VERSION,
            url_email_version,
            segment,
            allow_spaces,
            self.dim,
        )?;
        let emb_flat = var_to_flat_f32(&self.embeddings)?;
        for (idx, &ch) in vocab_chars.iter().enumerate() {
            let start = idx * self.dim;
            params
                .embeddings
                .insert(ch, emb_flat[start..start + self.dim].to_vec());
        }
        params.gru_fwd = self.fwd.export_cell(self.dim)?;
        params.gru_bwd = self.bwd.export_cell(self.dim)?;
        params.projection_fwd = GruMatrix::new(
            NUM_CLASSES,
            self.dim,
            var_to_flat_f32(&self.fwd.proj_w)?,
            var_to_flat_f32(&self.proj_fwd_b)?,
        )?;
        params.projection_bwd = GruMatrix::new(
            NUM_CLASSES,
            self.dim,
            var_to_flat_f32(&self.bwd.proj_w)?,
            self.proj_bwd_b_fixed.clone(),
        )?;
        params.unknown_chars = unknown_chars.clone();
        Ok(params)
    }
}

fn var_to_flat_f32(var: &Var) -> UdpipeResult<Vec<f32>> {
    var.as_detached_tensor()
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|err| map_candle_err("Var to_vec1<f32>", err))
}

fn cross_entropy_and_accuracy(
    logits: &Tensor,
    targets: &[u32],
    device: &Device,
) -> UdpipeResult<(Tensor, f64, usize)> {
    let n = targets.len();
    let log_probs = tensor_log_softmax(logits, 1)?;
    let target_tensor = Tensor::from_slice(targets, (n, 1), device)
        .map_err(|err| map_candle_err("GRU targets tensor", err))?;
    let loss = log_probs
        .gather(&target_tensor, 1)
        .and_then(|picked| picked.neg())
        .and_then(|nll| nll.mean_all())
        .map_err(|err| map_candle_err("GRU cross-entropy loss", err))?;

    let loss_scalar = loss
        .to_scalar::<f32>()
        .map_err(|err| map_candle_err("GRU loss scalar", err))?;

    let logits_cpu = logits
        .detach()
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|err| map_candle_err("GRU logits accuracy read", err))?;
    let mut correct = 0usize;
    for (idx, &gold) in targets.iter().enumerate() {
        let base = idx * NUM_CLASSES;
        let w0 = logits_cpu[base];
        let w1 = logits_cpu[base + 1];
        let w2 = logits_cpu[base + 2];
        let mut pred = if w1 > w0 { 1u32 } else { 0u32 };
        if w2 > logits_cpu[base + pred as usize] {
            pred = 2;
        }
        if pred == gold {
            correct += 1;
        }
    }

    Ok((loss, f64::from(loss_scalar), correct))
}

fn evaluate_heldout(tokenizer: &GruTokenizer, heldout: &[TokenizedSentence]) -> (f64, f64) {
    let mut gold_tokens = Vec::new();
    let mut gold_sentences = Vec::new();
    let mut text = String::new();
    let mut char_offset = 0usize;

    for sent in heldout {
        if sent.tokens.is_empty() {
            continue;
        }
        let first = &sent.tokens[0];
        let last = &sent.tokens[sent.tokens.len() - 1];
        gold_sentences.push(TokenRange {
            start: char_offset + first.start,
            len: last.start + last.len - first.start,
        });
        for tok in &sent.tokens {
            gold_tokens.push(TokenRange {
                start: char_offset + tok.start,
                len: tok.len,
            });
        }
        for &ch in &sent.chars {
            text.push(ch);
        }
        char_offset += sent.chars.len();
    }

    let mut raw = tokenizer.new_raw_tokenizer();
    raw.set_text(&text);
    let mut sys_tokens = Vec::new();
    let mut sys_sentences = Vec::new();
    let mut spans = Vec::new();

    while raw.next_sentence(&mut spans) {
        if let (Some(first), Some(last)) = (spans.first(), spans.last()) {
            sys_sentences.push(TokenRange {
                start: first.char_start,
                len: last.char_start + last.char_len - first.char_start,
            });
            for sp in &spans {
                sys_tokens.push(TokenRange {
                    start: sp.char_start,
                    len: sp.char_len,
                });
            }
        }
    }

    (
        span_f1(&sys_tokens, &gold_tokens),
        span_f1(&sys_sentences, &gold_sentences),
    )
}

fn span_f1(system: &[TokenRange], gold: &[TokenRange]) -> f64 {
    let mut both = 0usize;
    let mut si = 0usize;
    let mut gi = 0usize;
    while si < system.len() && gi < gold.len() {
        if system[si].start < gold[gi].start {
            si += 1;
        } else if gold[gi].start < system[si].start {
            gi += 1;
        } else {
            if system[si].len == gold[gi].len {
                both += 1;
            }
            si += 1;
            gi += 1;
        }
    }
    let denom = system.len() + gold.len();
    if denom == 0 {
        0.0
    } else {
        (2 * both) as f64 / (denom as f64)
    }
}

fn parse_usize_opt(key: &str, value: &str) -> UdpipeResult<usize> {
    value.parse::<usize>().map_err(|_| {
        UdpipeError::InvalidOption(format!(
            "option '{key}' expects a non-negative integer, got '{value}'"
        ))
    })
}

fn parse_f32_opt(key: &str, value: &str) -> UdpipeResult<f32> {
    value.parse::<f32>().map_err(|_| {
        UdpipeError::InvalidOption(format!(
            "option '{key}' expects a floating-point number, got '{value}'"
        ))
    })
}

fn parse_bool_opt(key: &str, value: &str) -> UdpipeResult<bool> {
    match value {
        "" | "1" | "true" | "True" | "TRUE" => Ok(true),
        "0" | "false" | "False" | "FALSE" => Ok(false),
        other => Err(UdpipeError::InvalidOption(format!(
            "option '{key}' expects a boolean ('0'/'1'/'true'/'false'), got '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use udpipe_resf_core::Tokenizer;

    fn make_sentence(tokens: &[(&str, bool)]) -> Sentence {
        let mut s = Sentence::new();
        for &(form, space_after) in tokens {
            let w = s.add_word(form);
            if !space_after {
                w.set_space_after(false);
            }
        }
        s
    }

    fn sample_corpus() -> Vec<Sentence> {
        let base = vec![
            make_sentence(&[("Hello", false), (",", true), ("world", false), (".", true)]),
            make_sentence(&[("Cats", true), ("run", false), ("!", true)]),
            make_sentence(&[
                ("Dogs", true),
                ("sleep", false),
                (",", true),
                ("now", false),
                (".", true),
            ]),
            make_sentence(&[("Rust", true), ("works", false), (".", true)]),
        ];
        let mut corpus = Vec::new();
        for _ in 0..4 {
            corpus.extend(base.clone());
        }
        corpus
    }

    /// Reference pure-f32 forward pass implementing the exact equation of
    /// `udpipe_resf_tokenizer::gru::GruNetworkData::classify` over `GruTokenizerParams`.
    fn pure_f32_reference_logits(params: &GruTokenizerParams, chars: &[char]) -> Vec<[f32; 3]> {
        let n = chars.len();
        let dim = params.dim;
        let zero_emb = vec![0.0_f32; dim];
        let init = [
            params.projection_fwd.bias[0],
            params.projection_fwd.bias[1],
            params.projection_fwd.bias[2],
        ];
        let mut logits = vec![init; n];

        for dir in 0..2 {
            let (gru, proj) = if dir == 0 {
                (&params.gru_fwd, &params.projection_fwd)
            } else {
                (&params.gru_bwd, &params.projection_bwd)
            };
            let mut state = vec![0.0_f32; dim];
            let mut update = vec![0.0_f32; dim];
            let mut reset = vec![0.0_f32; dim];
            let mut cand = vec![0.0_f32; dim];

            for step in 0..n {
                let pos = if dir == 0 { step } else { n - 1 - step };
                let e = params.embeddings.get(&chars[pos]).unwrap_or(&zero_emb);

                for j in 0..dim {
                    let mut u = gru.x_z.bias[j];
                    let mut r = gru.x_r.bias[j];
                    for k in 0..dim {
                        u += e[k] * gru.x_z.weights[j * dim + k]
                            + state[k] * gru.h_z.weights[j * dim + k];
                        r += e[k] * gru.x_r.weights[j * dim + k]
                            + state[k] * gru.h_r.weights[j * dim + k];
                    }
                    update[j] = 1.0_f32 / (1.0_f32 + (-u).exp());
                    let r_sig = 1.0_f32 / (1.0_f32 + (-r).exp());
                    reset[j] = r_sig * state[j];
                }

                for j in 0..dim {
                    let mut c = gru.x.bias[j];
                    for k in 0..dim {
                        c += e[k] * gru.x.weights[j * dim + k]
                            + reset[k] * gru.h.weights[j * dim + k];
                    }
                    cand[j] = c.tanh();
                    state[j] = update[j] * state[j] + (1.0_f32 - update[j]) * cand[j];
                }

                for (j, slot) in logits[pos].iter_mut().enumerate() {
                    let mut acc = *slot;
                    for (k, &s_val) in state.iter().enumerate() {
                        acc += proj.weights[j * dim + k] * s_val;
                    }
                    *slot = acc;
                }
            }
        }
        logits
    }

    #[test]
    fn candle_eval_logits_match_pure_f32_reference_and_tokenizer_output() {
        let corpus = sample_corpus();
        let (tok_sents, _) = build_tokenized_sentences(&corpus).unwrap();
        let (vocab_chars, char_to_id, unknown_chars) = build_char_vocab_and_fallbacks(&tok_sents);
        let dev = Device::Cpu;
        let mut rng = TrainRng::new(99);
        let model = GruTrainModel::init(vocab_chars.len(), 16, 0.5, &mut rng, &dev).unwrap();

        let text_chars: Vec<char> = "Hello, world. Cats run! ".chars().collect();
        let ids: Vec<u32> = text_chars.iter().map(|c| char_to_id[c]).collect();

        let candle_logits = model
            .forward(&ids, 1, text_chars.len(), 0.0, false, &mut rng, &dev)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let exported = model
            .export_params(URL_EMAIL_LATEST, 50, false, &vocab_chars, &unknown_chars)
            .unwrap();

        // Stage 1: Exact f32 logit parity against GruNetworkData::classify equation (< 1e-5).
        let ref_logits = pure_f32_reference_logits(&exported, &text_chars);
        let mut max_diff = 0.0_f32;
        for (c_row, r_row) in candle_logits.iter().zip(ref_logits.iter()) {
            for k in 0..3 {
                let diff = (c_row[k] - r_row[k]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        assert!(
            max_diff < 1e-5,
            "candle vs pure-f32 GRU logit max abs diff {max_diff} >= 1e-5"
        );

        // Stage 2: Preserved fixed unused biases and valid GruTokenizer construction.
        assert_eq!(exported.gru_fwd.h.bias, vec![0.0_f32; 16]);
        assert_eq!(exported.gru_fwd.h_r.bias, vec![1.0_f32; 16]);
        assert_eq!(exported.gru_fwd.h_z.bias, vec![1.0_f32; 16]);
        assert_eq!(exported.projection_bwd.bias, vec![1.0_f32, 0.0, 0.0]);
        let tok = GruTokenizer::from_params(exported).unwrap();
        let mut reader = tok.new_tokenizer("").unwrap();
        let sents = reader.read_sentences("Hello, world. Cats run!").unwrap();
        assert!(!sents.is_empty());
    }

    #[test]
    fn trains_convergently_and_is_byte_deterministic_for_identical_seed() {
        let corpus = sample_corpus();
        let heldout = corpus[..4].to_vec();

        let cfg = GruTokenizerTrainerConfig::from_named_values(
            "dimension=16;segment_size=24;epochs=10;batch_size=8;instances_per_epoch=32;learning_rate=0.03;learning_rate_final=0.01;dropout=0.0;seed=7",
        )
        .unwrap();
        let trainer = GruTokenizerTrainer::new(cfg.clone()).unwrap();

        let out_a = trainer.train(&corpus, Some(&heldout)).unwrap();
        let out_b = trainer.train(&corpus, Some(&heldout)).unwrap();

        // Loss drops substantially and heldout F1 converges strongly.
        let first_loss = out_a.history.first().unwrap().train_loss;
        let last_loss = out_a.history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss * 0.5,
            "expected training loss to drop: first={first_loss}, last={last_loss}"
        );
        let best_dev = out_a.best_dev_score.unwrap();
        assert!(
            best_dev > 1.5,
            "expected combined token+sentence F1 > 1.5 on small corpus, got {best_dev}"
        );

        // End-to-end tokenization parity with trained GruTokenizer.
        let mut reader = out_a.tokenizer.new_tokenizer("").unwrap();
        let predicted = reader.read_sentences("Hello, world. Cats run!").unwrap();
        assert_eq!(predicted.len(), 2);
        let words0: Vec<&str> = predicted[0]
            .real_words()
            .iter()
            .map(|w| w.form.as_str())
            .collect();
        let words1: Vec<&str> = predicted[1]
            .real_words()
            .iter()
            .map(|w| w.form.as_str())
            .collect();
        assert_eq!(words0, vec!["Hello", ",", "world", "."]);
        assert_eq!(words1, vec!["Cats", "run", "!"]);

        // Identical seed produces byte-for-byte identical serialized payload.
        assert_eq!(
            out_a.tokenizer.to_payload_bytes().unwrap(),
            out_b.tokenizer.to_payload_bytes().unwrap()
        );
    }

    #[test]
    fn rejects_invalid_options_and_undersized_or_empty_corpora() {
        assert!(matches!(
            GruTokenizerTrainerConfig::from_named_values("unknown_key=1"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            GruTokenizerTrainerConfig::from_named_values("dimension=32"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            GruTokenizerTrainerConfig::from_named_values("segment_size=0"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            GruTokenizerTrainerConfig::from_named_values("segment_size=9"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            GruTokenizerTrainerConfig::from_named_values("instances_per_epoch=0"),
            Err(UdpipeError::InvalidOption(_))
        ));
        assert!(matches!(
            GruTokenizerTrainerConfig::from_named_values("dropout=1.0"),
            Err(UdpipeError::InvalidOption(_))
        ));

        let trainer = GruTokenizerTrainer::new(
            GruTokenizerTrainerConfig::new()
                .with_dimension(16)
                .with_segment_size(20)
                .with_epochs(1)
                .with_instances_per_epoch(4),
        )
        .unwrap();
        assert!(matches!(
            trainer.train(&[], None),
            Err(UdpipeError::Config(_))
        ));
        let tiny = vec![make_sentence(&[("Hi", false), (".", false)])];
        assert!(matches!(
            trainer.train(&tiny, None),
            Err(UdpipeError::Config(_))
        ));
    }
}
