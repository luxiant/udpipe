//! Official `UDPipe Native Bundle` v1 packager ([`BundlePackager`]) and unified
//! end-to-end training-and-packaging pipeline ([`train_and_package_bundle`]).
//!
//! Combines `training-1` tokenizer/multiword training and `.udpipe` v3 Section 1
//! packaging with `training-2` UDPipe 2 multi-task training and `consistent_feats`
//! generation into a single declarative, verified bundle production path.

// DD:DQ-14 — Mark TokenizerTrainPlan, FullTrainConfig, FullTrainOutput, and BundlePackager #[non_exhaustive].
// DD:DQ-69 — Implement BundlePackager, FullTrainConfig, FullTrainOutput, and train_and_package_bundle.
// DD:DQ-72 — Keep lower four crates unchanged and verify bundle integrity via Udpipe2Bundle::new, to_network, and Model::from_bytes_with_limits.
// DD:O-2 — Complete native UDPipe Native Bundle v1 packaging and verification flow.
// DD:F-1 — Validate embedded .udpipe bytes, consistent_feats dimensions, network shapes, and bundle reload integrity.

use std::fs;
use std::path::Path;

use udpipe_resf_core::{FactorKind, Sentence};
use udpipe_resf_infra::{UdpipeError, UdpipeResult};
use udpipe_resf_neural::{Model, ModelLimits, Udpipe2Bundle, WEmbeddingProvider};
use udpipe_resf_tokenizer::{MultiwordSplitter, TokenizerModel};

use crate::metrics::TrainObserver;
use crate::multiword::{MultiwordSplitterTrainer, MultiwordSplitterTrainerConfig};
use crate::tokenizer_gru::{
    GruTokenizerTrainOutput, GruTokenizerTrainer, GruTokenizerTrainerConfig,
};
use crate::udpipe_pack::{TokenizerPackInput, pack_tokenizer_udpipe_bytes};
use crate::udpipe2_trainer::{Udpipe2TrainOutput, Udpipe2Trainer, Udpipe2TrainerConfig};

/// Tokenizer provisioning plan for [`FullTrainConfig`] and [`train_and_package_bundle`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub enum TokenizerTrainPlan {
    /// Do not embed a tokenizer inside the produced `UDPipe Native Bundle` v1.
    None,
    /// Embed already-serialized `.udpipe` tokenizer bytes (validated via [`TokenizerModel::from_bytes`]).
    PrepackedUdpipe(Vec<u8>),
    /// Package a rule-based or pre-built [`TokenizerPackInput`] into `.udpipe` v3 Section 1 bytes.
    Rule(TokenizerPackInput),
    /// Train a bidirectional GRU neural tokenizer and optional multiword splitter from the training corpus.
    TrainGru {
        /// Hyperparameter configuration for [`GruTokenizerTrainer`].
        gru: GruTokenizerTrainerConfig,
        /// Optional hyperparameter configuration for [`MultiwordSplitterTrainer`].
        multiword: Option<MultiwordSplitterTrainerConfig>,
    },
}

/// Declarative configuration for full end-to-end training and `UDPipe Native Bundle` v1 packaging.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct FullTrainConfig {
    /// Tokenizer training or embedding plan.
    pub tokenizer: TokenizerTrainPlan,
    /// UDPipe 2 multi-task neural tagger/lemmatizer/parser trainer configuration.
    pub udpipe2: Udpipe2TrainerConfig,
    /// Whether to verify serialized bundle bytes via `Udpipe2Bundle::from_bytes` and `Model::from_bytes` (default `true`).
    pub verify_bundle_reload: bool,
}

impl FullTrainConfig {
    /// Creates a [`FullTrainConfig`] with `TokenizerTrainPlan::None` and `verify_bundle_reload = true`.
    #[must_use]
    pub fn new(udpipe2: Udpipe2TrainerConfig) -> Self {
        Self {
            tokenizer: TokenizerTrainPlan::None,
            udpipe2,
            verify_bundle_reload: true,
        }
    }

    /// Sets the [`TokenizerTrainPlan`].
    #[must_use]
    pub fn with_tokenizer(mut self, tokenizer: TokenizerTrainPlan) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// Sets `verify_bundle_reload`.
    #[must_use]
    pub const fn with_verify_bundle_reload(mut self, verify: bool) -> Self {
        self.verify_bundle_reload = verify;
        self
    }

    /// Validates both tokenizer and UDPipe 2 trainer configurations prior to starting training.
    pub fn validate(&self) -> UdpipeResult<()> {
        self.udpipe2.validate()?;
        match &self.tokenizer {
            TokenizerTrainPlan::None | TokenizerTrainPlan::Rule(_) => {}
            TokenizerTrainPlan::PrepackedUdpipe(bytes) => {
                let _ = TokenizerModel::from_bytes(bytes)?;
            }
            TokenizerTrainPlan::TrainGru { gru, multiword } => {
                gru.validate()?;
                if let Some(mwt_cfg) = multiword {
                    mwt_cfg.validate()?;
                }
            }
        }
        Ok(())
    }
}

/// Complete output produced by [`train_and_package_bundle`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct FullTrainOutput {
    /// Validated `UDPipe Native Bundle` v1 archive ready for inference or saving.
    pub bundle: Udpipe2Bundle,
    /// Deterministic serialized bytes of [`Self::bundle`].
    pub bundle_bytes: Vec<u8>,
    /// Trained GRU tokenizer diagnostics when [`TokenizerTrainPlan::TrainGru`] was used.
    pub tokenizer_output: Option<GruTokenizerTrainOutput>,
    /// Trained UDPipe 2 model weights, mappings, manifest, and training history.
    pub udpipe2_output: Udpipe2TrainOutput,
}

#[derive(Debug, Clone)]
enum PendingTokenizer {
    Bytes(Vec<u8>),
    Pack {
        input: TokenizerPackInput,
        multiword: Option<MultiwordSplitter>,
    },
}

/// Validating builder that packages a [`Udpipe2TrainOutput`] and an optional `.udpipe`
/// tokenizer into a verified `UDPipe Native Bundle` v1 archive.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct BundlePackager {
    udpipe2_output: Udpipe2TrainOutput,
    tokenizer: Option<PendingTokenizer>,
    verify_reload: bool,
    model_limits: ModelLimits,
}

impl BundlePackager {
    /// Creates a new [`BundlePackager`] from a trained [`Udpipe2TrainOutput`].
    #[must_use]
    pub fn new(udpipe2_output: Udpipe2TrainOutput) -> Self {
        Self {
            udpipe2_output,
            tokenizer: None,
            verify_reload: true,
            model_limits: ModelLimits::default(),
        }
    }

    /// Attaches raw `.udpipe` tokenizer bytes to validate and embed in the bundle.
    #[must_use]
    pub fn with_tokenizer_bytes(mut self, bytes: Vec<u8>) -> Self {
        self.tokenizer = Some(PendingTokenizer::Bytes(bytes));
        self
    }

    /// Attaches a [`TokenizerPackInput`] and optional [`MultiwordSplitter`] to pack into
    /// `.udpipe` v3 Section 1 bytes and embed in the bundle.
    #[must_use]
    pub fn with_tokenizer_pack(
        mut self,
        input: TokenizerPackInput,
        multiword: Option<MultiwordSplitter>,
    ) -> Self {
        self.tokenizer = Some(PendingTokenizer::Pack { input, multiword });
        self
    }

    /// Controls whether [`Self::build_verified_bytes`] and [`Self::write_bundle_file`] reload
    /// the serialized bytes through `Udpipe2Bundle::from_bytes_with_limits` and `Model::from_bytes_with_limits`.
    #[must_use]
    pub const fn with_verify_reload(mut self, verify_reload: bool) -> Self {
        self.verify_reload = verify_reload;
        self
    }

    /// Configures the [`ModelLimits`] enforced during tokenizer and bundle reload verification.
    #[must_use]
    pub const fn with_model_limits(mut self, limits: ModelLimits) -> Self {
        self.model_limits = limits;
        self
    }

    /// Validates embedded tokenizer bytes, `consistent_feats` dimensions, and network shapes,
    /// returning a validated [`Udpipe2Bundle`].
    pub fn build_bundle(self) -> UdpipeResult<Udpipe2Bundle> {
        let (bundle, _limits, _verify) = self.build_bundle_inner()?;
        Ok(bundle)
    }

    /// Builds the bundle, serializes it to deterministic v1 bytes, and (when `verify_reload` is
    /// enabled) verifies round-trip reload through [`Udpipe2Bundle::from_bytes_with_limits`] and
    /// [`Model::from_bytes_with_limits`].
    pub fn build_verified_bytes(self) -> UdpipeResult<(Udpipe2Bundle, Vec<u8>)> {
        let (bundle, limits, verify_reload) = self.build_bundle_inner()?;
        let bytes = bundle.to_bytes()?;
        if verify_reload {
            let _ = Udpipe2Bundle::from_bytes_with_limits(&bytes, limits.bundle)?;
            let _ = Model::from_bytes_with_limits(&bytes, limits)?;
        }
        Ok((bundle, bytes))
    }

    /// Builds, verifies, and writes the `UDPipe Native Bundle` v1 archive to `path`.
    pub fn write_bundle_file(self, path: impl AsRef<Path>) -> UdpipeResult<Udpipe2Bundle> {
        let (bundle, bytes) = self.build_verified_bytes()?;
        let path_ref = path.as_ref();
        fs::write(path_ref, &bytes)
            .map_err(|err| UdpipeError::io_with_path(path_ref.display().to_string(), &err))?;
        Ok(bundle)
    }

    fn build_bundle_inner(self) -> UdpipeResult<(Udpipe2Bundle, ModelLimits, bool)> {
        let limits = self.model_limits;
        let verify_reload = self.verify_reload;
        let out = self.udpipe2_output;

        // 1. Validate consistent_feats dimensions against UPOS and FEATS vocabularies if present.
        if let Some(cf_table) = &out.weights.consistent_feats {
            let num_upos = out
                .mappings
                .factor_vocab(FactorKind::Upos)
                .map(|v| v.len())
                .ok_or_else(|| {
                    UdpipeError::Model(
                        "bundle packaging requires UPOS vocabulary when consistent_feats is present"
                            .to_string(),
                    )
                })?;
            let num_feats = out
                .mappings
                .factor_vocab(FactorKind::Feats)
                .map(|v| v.len())
                .ok_or_else(|| {
                    UdpipeError::Model(
                        "bundle packaging requires FEATS vocabulary when consistent_feats is present"
                            .to_string(),
                    )
                })?;
            if cf_table.num_upos() != num_upos || cf_table.num_feats() != num_feats {
                return Err(UdpipeError::Model(format!(
                    "consistent_feats dimensions [{}, {}] do not match UPOS/FEATS vocabularies [{num_upos}, {num_feats}]",
                    cf_table.num_upos(),
                    cf_table.num_feats()
                )));
            }
            if let Some(cf_vec) = &out.consistent_feats
                && cf_vec.as_slice() != cf_table.as_slice()
            {
                return Err(UdpipeError::Model(
                    "Udpipe2TrainOutput consistent_feats vector does not match weights.consistent_feats table"
                        .to_string(),
                ));
            }
        } else if let Some(cf_vec) = &out.consistent_feats {
            let num_upos = out
                .mappings
                .factor_vocab(FactorKind::Upos)
                .map(|v| v.len())
                .unwrap_or(0);
            let num_feats = out
                .mappings
                .factor_vocab(FactorKind::Feats)
                .map(|v| v.len())
                .unwrap_or(0);
            if cf_vec.len() != num_upos.saturating_mul(num_feats) {
                return Err(UdpipeError::Model(format!(
                    "consistent_feats vector length {} does not match [{num_upos}, {num_feats}]",
                    cf_vec.len()
                )));
            }
        }

        // 2. Pack and validate optional embedded .udpipe tokenizer bytes.
        let tokenizer_bytes = match self.tokenizer {
            None => None,
            Some(PendingTokenizer::Bytes(bytes)) => {
                let _ = TokenizerModel::from_bytes_with_limits(&bytes, limits.binary, limits.lzma)?;
                Some(bytes)
            }
            Some(PendingTokenizer::Pack { input, multiword }) => {
                let bytes = pack_tokenizer_udpipe_bytes(&input, multiword.as_ref())?;
                let _ = TokenizerModel::from_bytes_with_limits(&bytes, limits.binary, limits.lzma)?;
                Some(bytes)
            }
        };

        // 3. Construct Udpipe2Bundle and verify network dimensional invariants via bundle.to_network().
        let bundle = Udpipe2Bundle::new(out.manifest, out.mappings, out.weights, tokenizer_bytes)?;
        let _ = bundle.to_network()?;
        Ok((bundle, limits, verify_reload))
    }
}

/// Runs the full end-to-end training and `UDPipe Native Bundle` v1 packaging pipeline
/// (optional GRU tokenizer + multiword splitter training, UDPipe 2 multi-task training,
/// optional `consistent_feats` generation, and verified bundle serialization).
pub fn train_and_package_bundle(
    config: &FullTrainConfig,
    train_sentences: &[Sentence],
    dev_sentences: Option<&[Sentence]>,
    wembeddings: &dyn WEmbeddingProvider,
    observer: Option<&mut dyn TrainObserver>,
) -> UdpipeResult<FullTrainOutput> {
    config.validate()?;

    let (tokenizer_bytes, tokenizer_output) = match &config.tokenizer {
        TokenizerTrainPlan::None => (None, None),
        TokenizerTrainPlan::PrepackedUdpipe(bytes) => {
            let _ = TokenizerModel::from_bytes(bytes)?;
            (Some(bytes.clone()), None)
        }
        TokenizerTrainPlan::Rule(input) => {
            let bytes = pack_tokenizer_udpipe_bytes(input, None)?;
            (Some(bytes), None)
        }
        TokenizerTrainPlan::TrainGru { gru, multiword } => {
            let gru_out =
                GruTokenizerTrainer::new(gru.clone())?.train(train_sentences, dev_sentences)?;
            let mwt = match multiword {
                Some(mwt_cfg) => {
                    Some(MultiwordSplitterTrainer::new(*mwt_cfg)?.train(train_sentences)?)
                }
                None => None,
            };
            let bytes = pack_tokenizer_udpipe_bytes(
                &TokenizerPackInput::from_gru(gru_out.tokenizer.clone()),
                mwt.as_ref(),
            )?;
            (Some(bytes), Some(gru_out))
        }
    };

    let udpipe2_output = Udpipe2Trainer::new(config.udpipe2.clone())?.train(
        train_sentences,
        dev_sentences,
        wembeddings,
        observer,
    )?;

    let mut packager =
        BundlePackager::new(udpipe2_output.clone()).with_verify_reload(config.verify_bundle_reload);
    if let Some(tok_bytes) = tokenizer_bytes {
        packager = packager.with_tokenizer_bytes(tok_bytes);
    }
    let (bundle, bundle_bytes) = packager.build_verified_bytes()?;

    Ok(FullTrainOutput {
        bundle,
        bundle_bytes,
        tokenizer_output,
        udpipe2_output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    use udpipe_resf_core::{MultiwordToken, Pipeline, TokenMisc};
    use udpipe_resf_infra::json::Udpipe2Manifest;
    use udpipe_resf_neural::{ConsistentFeatsTable, NoneProvider};

    use crate::consistent_feats::ConsistentFeatsMode;
    use crate::metrics::EarlyStoppingConfig;

    fn sample_training_corpus() -> Vec<Sentence> {
        let mut s1 = Sentence::new();
        {
            let w = s1.add_word("de");
            w.lemma = "de".to_string();
            w.upostag = "ADP".to_string();
            w.xpostag = "SP".to_string();
            w.feats = "_".to_string();
        }
        {
            let w = s1.add_word("el");
            w.lemma = "el".to_string();
            w.upostag = "DET".to_string();
            w.xpostag = "DA".to_string();
            w.feats = "Definite=Def".to_string();
        }
        s1.multiword_tokens
            .push(MultiwordToken::new(1, 2, "del", ""));
        {
            let w = s1.add_word("sol");
            w.lemma = "sol".to_string();
            w.upostag = "NOUN".to_string();
            w.xpostag = "NC".to_string();
            w.feats = "Number=Sing".to_string();
            w.set_space_after(false);
        }
        {
            let w = s1.add_word(".");
            w.lemma = ".".to_string();
            w.upostag = "PUNCT".to_string();
            w.xpostag = "FP".to_string();
            w.feats = "_".to_string();
        }
        s1.set_head(1, Some(3), "case").unwrap();
        s1.set_head(2, Some(3), "det").unwrap();
        s1.set_head(3, Some(0), "root").unwrap();
        s1.set_head(4, Some(3), "punct").unwrap();

        let mut s2 = Sentence::new();
        {
            let w = s2.add_word("el");
            w.lemma = "el".to_string();
            w.upostag = "DET".to_string();
            w.xpostag = "DA".to_string();
            w.feats = "Definite=Def".to_string();
        }
        {
            let w = s2.add_word("sol");
            w.lemma = "sol".to_string();
            w.upostag = "NOUN".to_string();
            w.xpostag = "NC".to_string();
            w.feats = "Number=Sing".to_string();
            w.set_space_after(false);
        }
        {
            let w = s2.add_word(".");
            w.lemma = ".".to_string();
            w.upostag = "PUNCT".to_string();
            w.xpostag = "FP".to_string();
            w.feats = "_".to_string();
        }
        s2.set_head(1, Some(2), "det").unwrap();
        s2.set_head(2, Some(0), "root").unwrap();
        s2.set_head(3, Some(2), "punct").unwrap();

        let mut out = Vec::new();
        for _ in 0..4 {
            out.push(s1.clone());
            out.push(s2.clone());
        }
        out
    }

    fn tiny_udpipe2_config() -> Udpipe2TrainerConfig {
        let mut manifest = Udpipe2Manifest::new("bundle-pack-test");
        manifest.we_dim = 8;
        manifest.cle_dim = 4;
        manifest.rnn_cell = "GRU".to_string();
        manifest.rnn_cell_dim = 8;
        manifest.rnn_layers = 1;
        manifest.rnn_layers_tagger = 0;
        manifest.rnn_layers_parser = 0;
        manifest.tag_layers = 0;
        manifest.parser_layers = 0;
        manifest.parser_deprel_dim = 4;
        manifest.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
        manifest.parse = true;
        manifest.single_root = true;

        let mut cfg = Udpipe2TrainerConfig::from_manifest(manifest);
        cfg.batch_size = 4;
        cfg.epochs_schedule = "2:1e-2".to_string();
        cfg.min_epoch_batches = 2;
        cfg.dropout = 0.0;
        cfg.word_dropout = 0.0;
        cfg.char_dropout = 0.0;
        cfg.label_smoothing = 0.0;
        cfg.min_form_frequency = 1;
        cfg.seed = 19;
        cfg.early_stopping = EarlyStoppingConfig::disabled();
        cfg.consistent_feats = ConsistentFeatsMode::FromCorpus;
        cfg
    }

    #[test]
    fn bundle_packager_validates_tokenizer_consistent_feats_and_file_reload() {
        let corpus = sample_training_corpus();
        let trainer = Udpipe2Trainer::new(tiny_udpipe2_config()).unwrap();
        let trained = trainer
            .train_without_observer(&corpus, None, &NoneProvider::new())
            .unwrap();

        // 1. Package without tokenizer
        let (bundle_no_tok, bytes_no_tok) = BundlePackager::new(trained.clone())
            .build_verified_bytes()
            .unwrap();
        assert!(bundle_no_tok.tokenizer_bytes().is_none());
        let model_no_tok = Model::from_bytes(&bytes_no_tok).unwrap();
        assert!(model_no_tok.is_udpipe2());
        assert!(!model_no_tok.has_tokenizer());

        // 2. Package with rule tokenizer and write to file, then reload via Model::load
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let bundle_path = env::temp_dir().join(format!(
            "udpipe_pack_test_{}_{nanos}.udpipe2",
            std::process::id()
        ));
        let bundle_with_tok = BundlePackager::new(trained.clone())
            .with_tokenizer_pack(TokenizerPackInput::Generic { version: 2 }, None)
            .write_bundle_file(&bundle_path)
            .unwrap();
        assert!(bundle_with_tok.tokenizer_bytes().is_some());
        let loaded = Model::load(&bundle_path).unwrap();
        assert!(loaded.is_udpipe2());
        assert!(loaded.has_tokenizer());
        let _ = fs::remove_file(&bundle_path);

        // 3. Reject corrupt embedded .udpipe bytes
        assert!(matches!(
            BundlePackager::new(trained.clone())
                .with_tokenizer_bytes(b"not-a-valid-udpipe".to_vec())
                .build_bundle(),
            Err(UdpipeError::BinaryCodec(_))
        ));

        // 4. Reject consistent_feats dimension mismatch
        let mut bad_cf = trained;
        bad_cf.weights.consistent_feats =
            Some(ConsistentFeatsTable::new(1, 1, vec![true]).unwrap());
        assert!(matches!(
            BundlePackager::new(bad_cf).build_bundle(),
            Err(UdpipeError::Model(_))
        ));
    }

    #[test]
    fn train_and_package_bundle_runs_full_pipeline_and_reloads_through_model_and_pipeline() {
        let corpus = sample_training_corpus();
        let gru_cfg = GruTokenizerTrainerConfig::new()
            .with_dimension(16)
            .with_segment_size(16)
            .with_epochs(4)
            .with_batch_size(4)
            .with_instances_per_epoch(16)
            .with_learning_rate(0.03)
            .with_dropout(0.0)
            .with_seed(17);

        let full_cfg = FullTrainConfig::new(tiny_udpipe2_config()).with_tokenizer(
            TokenizerTrainPlan::TrainGru {
                gru: gru_cfg,
                multiword: Some(MultiwordSplitterTrainerConfig::default()),
            },
        );

        let out = train_and_package_bundle(
            &full_cfg,
            &corpus,
            Some(&corpus[..2]),
            &NoneProvider::new(),
            None,
        )
        .unwrap();
        assert!(out.tokenizer_output.is_some());
        assert!(out.bundle.tokenizer_bytes().is_some());
        assert!(out.bundle.weights().consistent_feats.is_some());

        let model = Model::from_bytes(&out.bundle_bytes).unwrap();
        assert!(model.is_udpipe2());
        assert!(model.has_tokenizer());
        let pipeline = Pipeline::new(
            &model,
            "tokenize",
            Pipeline::DEFAULT,
            Pipeline::DEFAULT,
            "conllu",
        )
        .unwrap();
        let conllu = pipeline.process("del sol.").unwrap();
        assert!(conllu.contains("1-2\tdel\t"));
        assert!(conllu.contains("\tsol\t"));
    }
}
