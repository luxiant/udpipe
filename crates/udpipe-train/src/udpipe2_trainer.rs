//! Unified UDPipe 2 multi-task neural trainer (`Udpipe2Trainer`).
//!
//! Coordinates deterministic vocabulary/dataset construction, one-shot contextual
//! word embedding caching via [`WEmbeddingProvider`], `candle-core` multi-task
//! training with `LazyAdam` and global-norm clipping, optional `consistent_feats`
//! generation, official UD [`Evaluator`] heldout validation, and early stopping.

// DD:DQ-14 — Mark Udpipe2TrainerConfig, Udpipe2TrainOutput, and DevMetric #[non_exhaustive].
// DD:DQ-64 — Implement Udpipe2Trainer with one-shot WEmbeddingProvider caching, LazyAdam, piecewise LR, and Evaluator early stopping.
// DD:DQ-65 — Integrate optional ConsistentFeatsMode table generation into training outputs and bundles.
// DD:DQ-67 — Enforce STOP-0 rulings on LazyAdam embedding scope, min_epoch_batches >= 1, from_manifest, and output manifest sync.
// DD:F-1 — Validate all hyperparameters, embedding dims, schedules, and non-empty corpora before training.
// DD:F-2 — Keep candle_core types strictly internal behind UdpipeError and pure-Rust Udpipe2Weights/Udpipe2Bundle.

use udpipe_resf_core::{
    AnnotationTasks, Dataset, DatasetMappings, DatasetOptions, EvaluationOptions, EvaluationReport,
    Evaluator, FactorKind, Sentence,
};
use udpipe_resf_infra::json::Udpipe2Manifest;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};
use udpipe_resf_neural::{
    ConsistentFeatsTable, NoneProvider, PrecomputedProvider, PredictOptions,
    Tensor as NeuralTensor, Udpipe2Bundle, Udpipe2Network, Udpipe2Weights, WEmbeddingProvider,
};

use crate::consistent_feats::{
    ConsistentFeatsMode, consistent_feats_from_sentences, consistent_feats_from_valrules_json,
};
use crate::device::{TrainDevice, map_candle_err};
use crate::metrics::{EarlyStopper, EarlyStoppingConfig, EpochReport, NoopObserver, TrainObserver};
use crate::optim::{AdamConfig, AdamOptimizer, GradClip};
use crate::rng::{DEFAULT_SEED, TrainRng};
use crate::schedule::LrSchedule;
use crate::udpipe2_graph::{
    ForwardTrainOptions, Udpipe2Graph, pack_batch_contextual_embeddings, parse_manifest_tags,
};

/// Default UDPipe 2 training mini-batch size (`32`).
pub const DEFAULT_UDPIPE2_BATCH_SIZE: usize = 32;
/// Default UDPipe 2 piecewise epoch/learning-rate schedule (`"40:1e-3,20:1e-4"`).
pub const DEFAULT_UDPIPE2_EPOCHS_SCHEDULE: &str = "40:1e-3,20:1e-4";
/// Default UDPipe 2 minimum batches per epoch (`300`).
pub const DEFAULT_UDPIPE2_MIN_EPOCH_BATCHES: usize = 300;
/// Default UDPipe 2 Adam first-moment decay (`0.9`).
pub const DEFAULT_UDPIPE2_BETA1: f32 = 0.9;
/// Default UDPipe 2 Adam second-moment decay (`0.99`).
pub const DEFAULT_UDPIPE2_BETA2: f32 = 0.99;
/// Default UDPipe 2 Adam numerical stability constant (`1e-8`).
pub const DEFAULT_UDPIPE2_EPS: f32 = 1e-8;
/// Default UDPipe 2 global gradient norm clipping threshold (`2.0`).
pub const DEFAULT_UDPIPE2_CLIP_GRADIENT: f32 = 2.0;
/// Default UDPipe 2 internal inverted dropout rate (`0.5`).
pub const DEFAULT_UDPIPE2_DROPOUT: f32 = 0.5;
/// Default UDPipe 2 word-level input dropout rate (`0.2`).
pub const DEFAULT_UDPIPE2_WORD_DROPOUT: f32 = 0.2;
/// Default UDPipe 2 character-level input dropout rate (`0.0`).
pub const DEFAULT_UDPIPE2_CHAR_DROPOUT: f32 = 0.0;
/// Default UDPipe 2 cross-entropy label smoothing factor (`0.03`).
pub const DEFAULT_UDPIPE2_LABEL_SMOOTHING: f32 = 0.03;
/// Default UDPipe 2 maximum sentence length during training (`120`).
pub const DEFAULT_UDPIPE2_MAX_SENTENCE_LEN: usize = 120;
/// Default UDPipe 2 maximum characters retained per word form (`64`).
pub const DEFAULT_UDPIPE2_MAX_FORM_LENGTH: usize = 64;
/// Default UDPipe 2 minimum word frequency to enter the `FORMS` vocabulary (`2`).
pub const DEFAULT_UDPIPE2_MIN_FORM_FREQUENCY: usize = 2;

/// Validation metric tracked by [`Udpipe2Trainer`] for heldout evaluation and early stopping.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevMetric {
    /// Selects `(LAS + MLAS + BLEX) / 3` when `manifest.parse` is enabled, otherwise `AllTags` (`udpipe2.py:464-467`).
    #[default]
    Auto,
    /// Mean of `LAS`, `MLAS`, and `BLEX` F1 scores.
    LasMlasBlexMean,
    /// Official Universal Dependencies `AllTags` F1 score.
    AllTags,
    /// Official Universal Dependencies `LAS` F1 score.
    Las,
    /// Official Universal Dependencies `UPOS` F1 score.
    Upos,
}

impl DevMetric {
    /// Extracts the scalar score in `[0.0, 1.0]` from an [`EvaluationReport`].
    #[must_use]
    pub fn extract(self, report: &EvaluationReport, parse_enabled: bool) -> f64 {
        match self {
            Self::Auto => {
                if parse_enabled {
                    (report.las.f1 + report.mlas.f1 + report.blex.f1) / 3.0
                } else {
                    report.all_tags.f1
                }
            }
            Self::LasMlasBlexMean => (report.las.f1 + report.mlas.f1 + report.blex.f1) / 3.0,
            Self::AllTags => report.all_tags.f1,
            Self::Las => report.las.f1,
            Self::Upos => report.upos.f1,
        }
    }
}

/// Complete hyperparameter configuration for [`Udpipe2Trainer`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Udpipe2TrainerConfig {
    /// UDPipe 2 architectural and metadata manifest (`options.json` schema).
    pub manifest: Udpipe2Manifest,
    /// Mini-batch size in sentences (`>= 1`, default `32`).
    pub batch_size: usize,
    /// Piecewise epoch/learning-rate schedule string (default `"40:1e-3,20:1e-4"`).
    pub epochs_schedule: String,
    /// Minimum optimizer batches per epoch (`>= 1`, default `300`).
    pub min_epoch_batches: usize,
    /// Adam `beta1` (`[0.0, 1.0)`, default `0.9`).
    pub beta1: f32,
    /// Adam `beta2` (`[0.0, 1.0)`, default `0.99`).
    pub beta2: f32,
    /// Adam numerical stability constant `eps` (`> 0.0`, default `1e-8`).
    pub eps: f32,
    /// Global gradient norm clipping threshold (`>= 0.0`; `0.0` disables clipping, default `2.0`).
    pub clip_gradient: f32,
    /// Internal inverted dropout rate (`[0.0, 1.0)`, default `0.5`).
    pub dropout: f32,
    /// Word-level and contextual-embedding input dropout rate (`[0.0, 1.0)`, default `0.2`).
    pub word_dropout: f32,
    /// Character-level input dropout rate (`[0.0, 1.0)`, default `0.0`).
    pub char_dropout: f32,
    /// Cross-entropy label smoothing factor (`[0.0, 1.0)`, default `0.03`).
    pub label_smoothing: f32,
    /// Maximum number of words per training sentence (`>= 1`, default `120`).
    pub max_sentence_len: usize,
    /// Maximum characters retained per word form in CLE batches (`>= 1`, default `64`).
    pub max_form_length: usize,
    /// Minimum training-set frequency for retaining a word form in `FORMS` (`>= 1`, default `2`).
    pub min_form_frequency: usize,
    /// Deterministic PRNG seed (default `42`).
    pub seed: u64,
    /// Execution device selector (default [`TrainDevice::Auto`]).
    pub device: TrainDevice,
    /// Validation early-stopping policy.
    pub early_stopping: EarlyStoppingConfig,
    /// Heldout evaluation metric tracked for best-checkpoint selection.
    pub dev_metric: DevMetric,
    /// Strategy for generating an optional `consistent_feats` compatibility table.
    pub consistent_feats: ConsistentFeatsMode,
}

impl Default for Udpipe2TrainerConfig {
    fn default() -> Self {
        Self {
            manifest: Udpipe2Manifest::default(),
            batch_size: DEFAULT_UDPIPE2_BATCH_SIZE,
            epochs_schedule: DEFAULT_UDPIPE2_EPOCHS_SCHEDULE.to_string(),
            min_epoch_batches: DEFAULT_UDPIPE2_MIN_EPOCH_BATCHES,
            beta1: DEFAULT_UDPIPE2_BETA1,
            beta2: DEFAULT_UDPIPE2_BETA2,
            eps: DEFAULT_UDPIPE2_EPS,
            clip_gradient: DEFAULT_UDPIPE2_CLIP_GRADIENT,
            dropout: DEFAULT_UDPIPE2_DROPOUT,
            word_dropout: DEFAULT_UDPIPE2_WORD_DROPOUT,
            char_dropout: DEFAULT_UDPIPE2_CHAR_DROPOUT,
            label_smoothing: DEFAULT_UDPIPE2_LABEL_SMOOTHING,
            max_sentence_len: DEFAULT_UDPIPE2_MAX_SENTENCE_LEN,
            max_form_length: DEFAULT_UDPIPE2_MAX_FORM_LENGTH,
            min_form_frequency: DEFAULT_UDPIPE2_MIN_FORM_FREQUENCY,
            seed: DEFAULT_SEED,
            device: TrainDevice::Auto,
            early_stopping: EarlyStoppingConfig::default(),
            dev_metric: DevMetric::Auto,
            consistent_feats: ConsistentFeatsMode::None,
        }
    }
}

impl Udpipe2TrainerConfig {
    /// Creates a [`Udpipe2TrainerConfig`] initialized from `manifest`, copying its
    /// training hyperparameters into the corresponding config fields.
    #[must_use]
    pub fn from_manifest(manifest: Udpipe2Manifest) -> Self {
        Self {
            batch_size: manifest.batch_size,
            epochs_schedule: manifest.epochs.clone(),
            min_epoch_batches: manifest.min_epoch_batches,
            beta2: manifest.beta_2 as f32,
            clip_gradient: manifest.clip_gradient as f32,
            dropout: manifest.dropout as f32,
            word_dropout: manifest.word_dropout as f32,
            char_dropout: manifest.char_dropout as f32,
            label_smoothing: manifest.label_smoothing as f32,
            max_sentence_len: manifest.max_sentence_len,
            seed: manifest.seed,
            manifest,
            ..Self::default()
        }
    }

    /// Creates a [`Udpipe2TrainerConfig`] initialized from `manifest`.
    #[must_use]
    pub fn new(manifest: Udpipe2Manifest) -> Self {
        Self::from_manifest(manifest)
    }

    /// Validates all training hyperparameters, schedule syntax, device availability,
    /// and architectural consistency prior to starting training.
    pub fn validate(&self) -> UdpipeResult<()> {
        if self.batch_size == 0 {
            return Err(UdpipeError::Config(
                "Udpipe2TrainerConfig batch_size must be at least 1".to_string(),
            ));
        }
        if self.min_epoch_batches == 0 {
            return Err(UdpipeError::Config(
                "Udpipe2TrainerConfig min_epoch_batches must be at least 1".to_string(),
            ));
        }
        if self.max_sentence_len == 0 {
            return Err(UdpipeError::Config(
                "Udpipe2TrainerConfig max_sentence_len must be at least 1".to_string(),
            ));
        }
        if self.max_form_length == 0 {
            return Err(UdpipeError::Config(
                "Udpipe2TrainerConfig max_form_length must be at least 1".to_string(),
            ));
        }
        if self.min_form_frequency == 0 {
            return Err(UdpipeError::Config(
                "Udpipe2TrainerConfig min_form_frequency must be at least 1".to_string(),
            ));
        }

        LrSchedule::parse_piecewise(&self.epochs_schedule).map_err(|err| {
            UdpipeError::Config(format!(
                "invalid epochs_schedule '{}': {err}",
                self.epochs_schedule
            ))
        })?;

        if !self.beta1.is_finite() || !(0.0..1.0).contains(&self.beta1) {
            return Err(UdpipeError::Config(format!(
                "beta1 must be finite and in [0.0, 1.0), got {}",
                self.beta1
            )));
        }
        if !self.beta2.is_finite() || !(0.0..1.0).contains(&self.beta2) {
            return Err(UdpipeError::Config(format!(
                "beta2 must be finite and in [0.0, 1.0), got {}",
                self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(UdpipeError::Config(format!(
                "eps must be finite and > 0.0, got {}",
                self.eps
            )));
        }
        if !self.clip_gradient.is_finite() || self.clip_gradient < 0.0 {
            return Err(UdpipeError::Config(format!(
                "clip_gradient must be finite and >= 0.0, got {}",
                self.clip_gradient
            )));
        }
        for (name, rate) in [
            ("dropout", self.dropout),
            ("word_dropout", self.word_dropout),
            ("char_dropout", self.char_dropout),
            ("label_smoothing", self.label_smoothing),
        ] {
            if !rate.is_finite() || !(0.0..1.0).contains(&rate) {
                return Err(UdpipeError::Config(format!(
                    "{name} must be finite and in [0.0, 1.0), got {rate}"
                )));
            }
        }

        self.early_stopping.validate()?;

        if self.manifest.rnn_cell != "LSTM" && self.manifest.rnn_cell != "GRU" {
            return Err(UdpipeError::Config(format!(
                "unsupported manifest.rnn_cell '{}' (expected 'LSTM' or 'GRU')",
                self.manifest.rnn_cell
            )));
        }
        let active_tags = parse_manifest_tags(&self.manifest.tags)
            .map_err(|err| UdpipeError::Config(format!("invalid manifest.tags: {err}")))?;
        if active_tags.is_empty() && !self.manifest.parse {
            return Err(UdpipeError::Config(
                "manifest must enable at least one tag in manifest.tags or manifest.parse = true"
                    .to_string(),
            ));
        }
        if active_tags.is_empty() && self.manifest.rnn_layers_tagger > 0 {
            return Err(UdpipeError::Config(
                "manifest specifies rnn_layers_tagger > 0 while manifest.tags is empty".to_string(),
            ));
        }

        if !matches!(self.consistent_feats, ConsistentFeatsMode::None) {
            if !active_tags.contains(&FactorKind::Upos) || !active_tags.contains(&FactorKind::Feats)
            {
                return Err(UdpipeError::Config(
                    "consistent_feats generation requires both UPOS and FEATS in manifest.tags"
                        .to_string(),
                ));
            }
            if let ConsistentFeatsMode::FromValrulesJson { language, .. } = &self.consistent_feats
                && language.trim().is_empty()
            {
                return Err(UdpipeError::Config(
                    "ConsistentFeatsMode::FromValrulesJson language cannot be empty".to_string(),
                ));
            }
        }

        // Validate device availability eagerly so uncompiled GPU selections fail before data prep.
        let _ = self.device.resolve()?;
        Ok(())
    }

    /// Returns a copy of `self.manifest` synchronized with the actual training hyperparameters.
    #[must_use]
    fn synced_manifest(&self) -> Udpipe2Manifest {
        let mut out = self.manifest.clone();
        out.batch_size = self.batch_size;
        out.epochs = self.epochs_schedule.clone();
        out.min_epoch_batches = self.min_epoch_batches;
        out.beta_2 = f64::from(self.beta2);
        out.clip_gradient = f64::from(self.clip_gradient);
        out.dropout = f64::from(self.dropout);
        out.word_dropout = f64::from(self.word_dropout);
        out.char_dropout = f64::from(self.char_dropout);
        out.label_smoothing = f64::from(self.label_smoothing);
        out.max_sentence_len = self.max_sentence_len;
        out.seed = self.seed;
        out
    }
}

/// Output produced by [`Udpipe2Trainer::train`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Udpipe2TrainOutput {
    /// Synchronized UDPipe 2 manifest ready for bundling.
    pub manifest: Udpipe2Manifest,
    /// Trained dataset vocabulary and factor mappings (with `embeddings_size` populated).
    pub mappings: DatasetMappings,
    /// Final or best-validation canonical pure-Rust `f32` weights (including `consistent_feats` if built).
    pub weights: Udpipe2Weights,
    /// Optional row-major `[num_upos, num_feats]` `consistent_feats` boolean matrix.
    pub consistent_feats: Option<Vec<bool>>,
    /// Per-epoch loss, learning rate, and optional heldout validation reports.
    pub history: Vec<EpochReport>,
    /// 1-based epoch index of the selected weights.
    pub best_epoch: usize,
    /// Best heldout validation score observed during training, if a dev set was provided.
    pub best_dev_score: Option<f64>,
}

impl Udpipe2TrainOutput {
    /// Constructs an executable pure-Rust [`Udpipe2Network`] from the trained outputs.
    pub fn to_network(&self) -> UdpipeResult<Udpipe2Network> {
        Udpipe2Network::new(
            self.manifest.clone(),
            self.mappings.clone(),
            self.weights.clone(),
        )
    }

    /// Packages the trained model and optional embedded `.udpipe` tokenizer bytes into a
    /// `UDPipe Native Bundle` v1 archive.
    pub fn to_bundle(&self, tokenizer_bytes: Option<Vec<u8>>) -> UdpipeResult<Udpipe2Bundle> {
        Udpipe2Bundle::new(
            self.manifest.clone(),
            self.mappings.clone(),
            self.weights.clone(),
            tokenizer_bytes,
        )
    }
}

/// Pure safe Rust UDPipe 2 multi-task neural trainer backed by internal `candle-core` autograd.
#[derive(Debug, Clone)]
pub struct Udpipe2Trainer {
    config: Udpipe2TrainerConfig,
}

impl Udpipe2Trainer {
    /// Creates a validated [`Udpipe2Trainer`] from `config`.
    pub fn new(config: Udpipe2TrainerConfig) -> UdpipeResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the trainer's configuration.
    #[must_use]
    pub fn config(&self) -> &Udpipe2TrainerConfig {
        &self.config
    }

    /// Convenience wrapper around [`Self::train`] with no observer attached.
    pub fn train_without_observer(
        &self,
        train_sentences: &[Sentence],
        dev_sentences: Option<&[Sentence]>,
        wembeddings: &dyn WEmbeddingProvider,
    ) -> UdpipeResult<Udpipe2TrainOutput> {
        let mut noop = NoopObserver;
        self.train(train_sentences, dev_sentences, wembeddings, Some(&mut noop))
    }

    /// Trains a UDPipe 2 multi-task network on `train_sentences` with optional heldout
    /// `dev_sentences`, contextual [`WEmbeddingProvider`], and [`TrainObserver`].
    pub fn train(
        &self,
        train_sentences: &[Sentence],
        dev_sentences: Option<&[Sentence]>,
        wembeddings: &dyn WEmbeddingProvider,
        mut observer: Option<&mut dyn TrainObserver>,
    ) -> UdpipeResult<Udpipe2TrainOutput> {
        self.config.validate()?;
        let device = self.config.device.resolve()?;

        if train_sentences.is_empty() || train_sentences.iter().all(|s| s.real_words().is_empty()) {
            return Err(UdpipeError::Config(
                "train_sentences must contain at least one non-empty sentence".to_string(),
            ));
        }
        if let Some(dev) = dev_sentences
            && (dev.is_empty() || dev.iter().all(|s| s.real_words().is_empty()))
        {
            return Err(UdpipeError::Config(
                "dev_sentences must contain at least one non-empty sentence when provided"
                    .to_string(),
            ));
        }

        // 1. Build training Dataset and vocabularies.
        let ds_opts = DatasetOptions::new()
            .with_max_sentence_len(Some(self.config.max_sentence_len))
            .with_max_form_length(self.config.max_form_length)
            .with_min_form_frequency(self.config.min_form_frequency);
        let train_dataset = Dataset::from_sentences(train_sentences, None, &ds_opts)?;

        // 2. Collect and cache contextual word embeddings ONCE for train and ONCE for dev.
        let train_forms: Vec<Vec<String>> = train_sentences
            .iter()
            .map(|s| {
                s.real_words()
                    .iter()
                    .take(self.config.max_sentence_len)
                    .map(|w| w.form.clone())
                    .collect()
            })
            .collect();
        let train_lens: Vec<usize> = train_forms.iter().map(Vec::len).collect();
        let train_emb_batch = wembeddings.compute_embeddings(&train_forms)?;
        train_emb_batch.validate_against(&train_lens)?;
        if let Some(declared_dim) = wembeddings.embedding_dim()
            && declared_dim != train_emb_batch.dim
        {
            return Err(UdpipeError::Config(format!(
                "WEmbeddingProvider declared embedding_dim {declared_dim} but returned {}",
                train_emb_batch.dim
            )));
        }
        let emb_dim = train_emb_batch.dim;
        let train_emb_cache: Vec<NeuralTensor> = train_emb_batch.sentences;

        let dev_provider_cached: Option<PrecomputedProvider> = match dev_sentences {
            Some(dev) => {
                let dev_forms: Vec<Vec<String>> = dev
                    .iter()
                    .map(|s| s.real_words().iter().map(|w| w.form.clone()).collect())
                    .collect();
                let dev_lens: Vec<usize> = dev_forms.iter().map(Vec::len).collect();
                let dev_emb_batch = wembeddings.compute_embeddings(&dev_forms)?;
                dev_emb_batch.validate_against(&dev_lens)?;
                if dev_emb_batch.dim != emb_dim {
                    return Err(UdpipeError::Config(format!(
                        "WEmbeddingProvider returned dev embedding dim {}, expected {emb_dim} matching train",
                        dev_emb_batch.dim
                    )));
                }
                if emb_dim > 0 {
                    Some(PrecomputedProvider::from_sentences(
                        dev_emb_batch.sentences,
                    )?)
                } else {
                    None
                }
            }
            None => None,
        };

        // 3. Finalize mappings (with embeddings_size) and optional consistent_feats table.
        let mut mappings = train_dataset.mappings().clone();
        mappings.embeddings_size = emb_dim;

        let consistent_feats_vec: Option<Vec<bool>> = match &self.config.consistent_feats {
            ConsistentFeatsMode::None => None,
            ConsistentFeatsMode::FromCorpus => {
                Some(consistent_feats_from_sentences(&mappings, train_sentences)?)
            }
            ConsistentFeatsMode::FromValrulesJson { json, language } => Some(
                consistent_feats_from_valrules_json(&mappings, json, language)?,
            ),
        };
        let consistent_feats_table: Option<ConsistentFeatsTable> = match &consistent_feats_vec {
            Some(vec) => {
                let num_upos = mappings
                    .factor_vocab(FactorKind::Upos)
                    .map(|v| v.len())
                    .ok_or_else(|| {
                        UdpipeError::Config(
                            "missing UPOS vocabulary for consistent_feats".to_string(),
                        )
                    })?;
                let num_feats = mappings
                    .factor_vocab(FactorKind::Feats)
                    .map(|v| v.len())
                    .ok_or_else(|| {
                        UdpipeError::Config(
                            "missing FEATS vocabulary for consistent_feats".to_string(),
                        )
                    })?;
                Some(ConsistentFeatsTable::new(num_upos, num_feats, vec.clone())?)
            }
            None => None,
        };

        // 4. Initialize graph, optimizer (LazyAdam + GlobalNorm clip), and LR schedule.
        let synced_manifest = self.config.synced_manifest();
        let mut rng = TrainRng::new(self.config.seed);
        let graph = Udpipe2Graph::new_initialized(&synced_manifest, &mappings, &device, &mut rng)?;

        let schedule = LrSchedule::parse_piecewise(&self.config.epochs_schedule)?;
        let epoch_lrs = expand_piecewise_epochs(&schedule)?;
        let initial_lr = epoch_lrs.first().copied().unwrap_or(1e-3);

        let grad_clip = if self.config.clip_gradient > 0.0 {
            GradClip::GlobalNorm(self.config.clip_gradient)
        } else {
            GradClip::None
        };
        let adam_cfg = AdamConfig::lazy_adam(initial_lr, self.config.beta2)
            .with_beta1(self.config.beta1)
            .with_eps(self.config.eps)
            .with_grad_clip(grad_clip);
        let mut optimizer = AdamOptimizer::new(graph.param_specs(), adam_cfg)?;
        let mut early_stopper = EarlyStopper::new(self.config.early_stopping)?;

        let train_opts = ForwardTrainOptions {
            training: true,
            dropout: self.config.dropout,
            word_dropout: self.config.word_dropout,
            char_dropout: self.config.char_dropout,
            label_smoothing: self.config.label_smoothing,
        };
        let eval_opts = EvaluationOptions::new().with_single_root(synced_manifest.single_root);
        let predict_opts = PredictOptions::new().with_max_form_length(self.config.max_form_length);

        let mut history = Vec::with_capacity(epoch_lrs.len());
        let mut best_weights: Option<Udpipe2Weights> = None;
        let mut last_epoch = 0usize;
        let mut last_dev_score: Option<f64> = None;

        // 5. Epoch loop matching udpipe2.py:318-347, 589-598.
        for (zero_idx, lr) in epoch_lrs.into_iter().enumerate() {
            let epoch = zero_idx + 1;
            last_epoch = epoch;

            let mut batches_done = 0usize;
            let mut at_least_one_pass = false;
            let mut loss_sum = 0.0_f64;
            let mut loss_steps = 0usize;

            loop {
                let shuffle_seed = rng.next_u64();
                let batches = train_dataset.batches(self.config.batch_size, Some(shuffle_seed))?;
                for batch in &batches {
                    let batch_emb = if emb_dim > 0 {
                        Some(pack_batch_contextual_embeddings(
                            batch,
                            &train_emb_cache,
                            emb_dim,
                        )?)
                    } else {
                        None
                    };
                    if let Some(loss_tensor) =
                        graph.forward_and_loss(batch, batch_emb.as_deref(), train_opts, &mut rng)?
                    {
                        let loss_val = loss_tensor
                            .to_scalar::<f32>()
                            .map_err(|err| map_candle_err("train loss to_scalar", err))?;
                        if !loss_val.is_finite() {
                            return Err(UdpipeError::Tensor(format!(
                                "non-finite training loss ({loss_val}) at epoch {epoch}"
                            )));
                        }
                        let grads = loss_tensor
                            .backward()
                            .map_err(|err| map_candle_err("train loss backward", err))?;
                        optimizer.step(&grads, lr)?;
                        loss_sum += f64::from(loss_val);
                        loss_steps += 1;
                    }
                    batches_done += 1;
                    if at_least_one_pass && batches_done >= self.config.min_epoch_batches {
                        break;
                    }
                }
                at_least_one_pass = true;
                if batches_done >= self.config.min_epoch_batches {
                    break;
                }
            }

            let mean_loss = if loss_steps > 0 {
                loss_sum / (loss_steps as f64)
            } else {
                0.0
            };

            let mut dev_score = None;
            let mut is_best = false;
            let mut should_stop = false;
            let mut report = EpochReport::new(epoch, mean_loss, lr, None, false)
                .with_detail("batches", batches_done as f64);

            if let Some(dev) = dev_sentences {
                let mut candidate_weights = graph.export_weights()?;
                if let Some(cf) = &consistent_feats_table {
                    candidate_weights = candidate_weights.with_consistent_feats(cf.clone());
                }
                let eval_net = Udpipe2Network::new(
                    synced_manifest.clone(),
                    mappings.clone(),
                    candidate_weights.clone(),
                )?;
                let eval_tasks = AnnotationTasks::new(
                    eval_net.supports_tagging(),
                    eval_net.supports_lemmatization(),
                    eval_net.supports_parsing(),
                );
                let dev_none = NoneProvider::new();
                let dev_provider: &dyn WEmbeddingProvider = match &dev_provider_cached {
                    Some(pre) => pre,
                    None => &dev_none,
                };
                let preds = eval_net.predict_sentences_with_options(
                    dev,
                    eval_tasks,
                    dev_provider,
                    None,
                    &predict_opts,
                )?;
                let mut predicted_sents: Vec<Sentence> =
                    dev.iter().map(clone_bare_sentence_for_eval).collect();
                preds.apply_to_sentences(&mut predicted_sents, eval_tasks)?;

                let eval_report =
                    Evaluator::evaluate_sentences_with_options(dev, &predicted_sents, &eval_opts)?;
                let score = self
                    .config
                    .dev_metric
                    .extract(&eval_report, synced_manifest.parse);
                dev_score = Some(score);
                last_dev_score = Some(score);

                report = report
                    .with_detail("UPOS", eval_report.upos.f1)
                    .with_detail("AllTags", eval_report.all_tags.f1)
                    .with_detail("Lemmas", eval_report.lemmas.f1)
                    .with_detail("UAS", eval_report.uas.f1)
                    .with_detail("LAS", eval_report.las.f1)
                    .with_detail("MLAS", eval_report.mlas.f1)
                    .with_detail("BLEX", eval_report.blex.f1);

                let decision = early_stopper.observe(epoch, score);
                is_best = decision.is_best;
                should_stop = decision.should_stop;
                if is_best {
                    best_weights = Some(candidate_weights);
                }
            }

            report.dev_score = dev_score;
            report.is_best = is_best;
            if let Some(obs) = observer.as_deref_mut() {
                obs.on_epoch_end(&report);
            }
            history.push(report);

            if should_stop {
                break;
            }
        }

        let (final_weights, best_epoch, best_dev_score) = match best_weights {
            Some(best) => (best, early_stopper.best_epoch(), early_stopper.best_score()),
            None => {
                let mut weights = graph.export_weights()?;
                if let Some(cf) = consistent_feats_table {
                    weights = weights.with_consistent_feats(cf);
                }
                (weights, last_epoch, last_dev_score)
            }
        };

        Ok(Udpipe2TrainOutput {
            manifest: synced_manifest,
            mappings,
            weights: final_weights,
            consistent_feats: consistent_feats_vec,
            history,
            best_epoch,
            best_dev_score,
        })
    }
}

fn expand_piecewise_epochs(schedule: &LrSchedule) -> UdpipeResult<Vec<f32>> {
    match schedule {
        LrSchedule::PiecewiseConstant(stages) => {
            let mut lrs = Vec::new();
            for &(duration, lr) in stages {
                for _ in 0..duration {
                    lrs.push(lr);
                }
            }
            if lrs.is_empty() {
                return Err(UdpipeError::Config(
                    "epochs_schedule produced zero training epochs".to_string(),
                ));
            }
            Ok(lrs)
        }
        _ => Err(UdpipeError::Internal(
            "parse_piecewise must produce LrSchedule::PiecewiseConstant".to_string(),
        )),
    }
}

fn clone_bare_sentence_for_eval(src: &Sentence) -> Sentence {
    let mut dst = Sentence::new();
    dst.comments = src.comments.clone();
    dst.multiword_tokens = src.multiword_tokens.clone();
    dst.empty_nodes = src.empty_nodes.clone();
    for word in src.real_words() {
        let added = dst.add_word(&word.form);
        added.misc = word.misc.clone();
    }
    dst
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use udpipe_resf_core::new_conllu_input_format;
    use udpipe_resf_neural::{WEmbeddingBatch, WEmbeddingProvider};

    use super::*;

    const MINI_TREEBANK: &str = "\
# sent_id = 1
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\t_
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 2
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\t_
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 3
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\t_
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 4
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\t_
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_
";

    fn parse_treebank() -> Vec<Sentence> {
        let mut reader = new_conllu_input_format("").unwrap();
        reader.read_sentences(MINI_TREEBANK).unwrap()
    }

    fn small_manifest() -> Udpipe2Manifest {
        let mut m = Udpipe2Manifest::new("mini-udpipe2");
        m.we_dim = 16;
        m.cle_dim = 8;
        m.variant_dim = 0;
        m.rnn_cell = "LSTM".to_string();
        m.rnn_cell_dim = 16;
        m.rnn_layers = 1;
        m.rnn_layers_tagger = 0;
        m.rnn_layers_parser = 1;
        m.tag_layers = 1;
        m.parser_layers = 1;
        m.parser_deprel_dim = 8;
        m.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
        m.parse = true;
        m.single_root = true;
        m
    }

    struct CountingProvider {
        dim: usize,
        calls: AtomicUsize,
    }

    impl CountingProvider {
        fn new(dim: usize) -> Self {
            Self {
                dim,
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl WEmbeddingProvider for CountingProvider {
        fn embedding_dim(&self) -> Option<usize> {
            Some(self.dim)
        }

        fn compute_embeddings(&self, sentences: &[Vec<String>]) -> UdpipeResult<WEmbeddingBatch> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut out = Vec::with_capacity(sentences.len());
            for sent in sentences {
                let mut data = Vec::with_capacity(sent.len() * self.dim);
                for tok in sent {
                    let seed = tok.bytes().fold(1u32, |acc, b| {
                        acc.wrapping_mul(31).wrapping_add(u32::from(b))
                    });
                    for d in 0..self.dim {
                        let v = (((seed.wrapping_add(d as u32 * 17)) % 100) as f32 / 100.0) - 0.5;
                        data.push(v);
                    }
                }
                out.push(NeuralTensor::from_vec(vec![sent.len(), self.dim], data)?);
            }
            WEmbeddingBatch::new(self.dim, out)
        }
    }

    struct RecordingObserver {
        reports: Vec<EpochReport>,
    }

    impl TrainObserver for RecordingObserver {
        fn on_epoch_end(&mut self, report: &EpochReport) {
            self.reports.push(report.clone());
        }
    }

    #[test]
    fn trains_convergently_with_one_shot_wembeddings_observer_and_byte_determinism() {
        let sentences = parse_treebank();
        let dev = sentences[..2].to_vec();

        let mut cfg = Udpipe2TrainerConfig::from_manifest(small_manifest());
        cfg.batch_size = 2;
        cfg.epochs_schedule = "14:2e-2,6:5e-3".to_string();
        cfg.min_epoch_batches = 4;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg.char_dropout = 0.0;
        cfg.label_smoothing = 0.03;
        cfg.min_form_frequency = 1;
        cfg.seed = 42;
        cfg.device = TrainDevice::Cpu;
        cfg.early_stopping = EarlyStoppingConfig::new(25);
        cfg.consistent_feats = ConsistentFeatsMode::FromCorpus;

        let trainer = Udpipe2Trainer::new(cfg.clone()).unwrap();
        let provider_a = CountingProvider::new(4);
        let mut observer = RecordingObserver {
            reports: Vec::new(),
        };
        let out_a = trainer
            .train(&sentences, Some(&dev), &provider_a, Some(&mut observer))
            .unwrap();

        // WEmbeddingProvider must be called exactly twice: once for train, once for dev.
        assert_eq!(provider_a.calls(), 2);
        assert_eq!(out_a.mappings.embeddings_size, 4);
        assert_eq!(observer.reports.len(), out_a.history.len());
        assert_eq!(out_a.history.len(), 20);
        assert_eq!(out_a.manifest.epochs, cfg.epochs_schedule);
        assert_eq!(out_a.manifest.min_epoch_batches, cfg.min_epoch_batches);
        assert!(out_a.consistent_feats.is_some());
        assert!(out_a.weights.consistent_feats.is_some());

        // Loss decreases significantly and heldout metric reaches high accuracy.
        let first_loss = out_a.history.first().unwrap().train_loss;
        let last_loss = out_a.history.last().unwrap().train_loss;
        assert!(
            last_loss < first_loss * 0.25,
            "expected loss drop: first={first_loss}, last={last_loss}"
        );
        let best_score = out_a.best_dev_score.unwrap();
        assert!(
            best_score > 0.85,
            "expected high dev LAS/MLAS/BLEX mean, got {best_score}"
        );

        // Identical seed must produce bit-identical Udpipe2Bundle bytes.
        let provider_b = CountingProvider::new(4);
        let out_b = trainer
            .train_without_observer(&sentences, Some(&dev), &provider_b)
            .unwrap();
        assert_eq!(provider_b.calls(), 2);
        let bytes_a = out_a.to_bundle(None).unwrap().to_bytes().unwrap();
        let bytes_b = out_b.to_bundle(None).unwrap().to_bytes().unwrap();
        assert_eq!(bytes_a, bytes_b);
    }

    #[test]
    fn triggers_early_stopping_and_rejects_invalid_configurations() {
        let sentences = parse_treebank();
        let dev = sentences[..2].to_vec();

        // Trigger early stopping with lr = 0.0 (constant weights -> no improvement after epoch 1).
        let mut cfg = Udpipe2TrainerConfig::from_manifest(small_manifest());
        cfg.batch_size = 4;
        cfg.epochs_schedule = "10:0.0".to_string();
        cfg.min_epoch_batches = 1;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg.min_form_frequency = 1;
        cfg.device = TrainDevice::Cpu;
        cfg.early_stopping = EarlyStoppingConfig::new(2);
        cfg.dev_metric = DevMetric::Upos;

        let trainer = Udpipe2Trainer::new(cfg).unwrap();
        let out = trainer
            .train_without_observer(&sentences, Some(&dev), &NoneProvider::new())
            .unwrap();
        // Epoch 1 = best, Epochs 2 & 3 = non-improving, Epoch 4 = epochs_since_best (3) > patience (2) -> stop.
        assert_eq!(out.history.len(), 4);
        assert_eq!(out.best_epoch, 1);

        // Invalid config rejections.
        let mut bad_zero_batches = Udpipe2TrainerConfig::from_manifest(small_manifest());
        bad_zero_batches.min_epoch_batches = 0;
        bad_zero_batches.device = TrainDevice::Cpu;
        assert!(matches!(
            bad_zero_batches.validate(),
            Err(UdpipeError::Config(_))
        ));

        let mut bad_sched = Udpipe2TrainerConfig::from_manifest(small_manifest());
        bad_sched.epochs_schedule = "not-a-schedule".to_string();
        bad_sched.device = TrainDevice::Cpu;
        assert!(matches!(bad_sched.validate(), Err(UdpipeError::Config(_))));

        let mut bad_nan = Udpipe2TrainerConfig::from_manifest(small_manifest());
        bad_nan.dropout = f32::NAN;
        bad_nan.device = TrainDevice::Cpu;
        assert!(matches!(bad_nan.validate(), Err(UdpipeError::Config(_))));

        let mut bad_cf = Udpipe2TrainerConfig::from_manifest(small_manifest());
        bad_cf.manifest.tags = "UPOS".to_string();
        bad_cf.consistent_feats = ConsistentFeatsMode::FromCorpus;
        bad_cf.device = TrainDevice::Cpu;
        assert!(matches!(bad_cf.validate(), Err(UdpipeError::Config(_))));

        if !TrainDevice::is_cuda_compiled() {
            let mut bad_gpu = Udpipe2TrainerConfig::from_manifest(small_manifest());
            bad_gpu.device = TrainDevice::Cuda(0);
            assert!(matches!(bad_gpu.validate(), Err(UdpipeError::Config(_))));
        }

        // Empty training corpus rejection.
        let mut ok_cfg = Udpipe2TrainerConfig::from_manifest(small_manifest());
        ok_cfg.epochs_schedule = "1:1e-3".to_string();
        ok_cfg.min_epoch_batches = 1;
        ok_cfg.device = TrainDevice::Cpu;
        let ok_trainer = Udpipe2Trainer::new(ok_cfg).unwrap();
        assert!(matches!(
            ok_trainer.train_without_observer(&[], None, &NoneProvider::new()),
            Err(UdpipeError::Config(_))
        ));

        // Mismatched embedding_dim between provider declaration and returned batch.
        struct BadDimProvider;
        impl WEmbeddingProvider for BadDimProvider {
            fn embedding_dim(&self) -> Option<usize> {
                Some(8)
            }
            fn compute_embeddings(
                &self,
                sentences: &[Vec<String>],
            ) -> UdpipeResult<WEmbeddingBatch> {
                NoneProvider::new().compute_embeddings(sentences)
            }
        }
        assert!(matches!(
            ok_trainer.train_without_observer(&sentences, None, &BadDimProvider),
            Err(UdpipeError::Config(_))
        ));
    }
}
