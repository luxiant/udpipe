//! External integration tests verifying the optional `udpipe::train` facade surface.
//!
//! Validates end-to-end GRU tokenizer and multiword splitter training, `.udpipe` v3
//! packaging, auto-detecting `udpipe::Model::from_bytes` reload, `udpipe::Pipeline`
//! execution, and strict isolation of `candle_core` types and explicit GPU device errors.

// DD:DQ-56 — Verify optional udpipe::train isolation and explicit GPU device error reporting.
// DD:DQ-58 — Verify GruTokenizerTrainer convergence and determinism through the top-level facade.
// DD:DQ-59 — Verify MultiwordSplitterTrainer and .udpipe v3 Section 1 packaging end-to-end.
// DD:DQ-60 — Verify top-level udpipe::train facade with required-features = ["train"].

use udpipe::train::{
    AdamConfig, EarlyStoppingConfig, EpochReport, GradClip, GruTokenizerTrainer,
    GruTokenizerTrainerConfig, LrSchedule, MultiwordSplitterTrainer,
    MultiwordSplitterTrainerConfig, TokenizerPackInput, TrainDevice, TrainObserver, TrainRng,
    pack_tokenizer_udpipe_bytes,
};
use udpipe::{Model, MultiwordToken, Pipeline, Sentence, TokenMisc, UdpipeError};

struct RecordingObserver {
    epochs: Vec<EpochReport>,
}

impl TrainObserver for RecordingObserver {
    fn on_epoch_end(&mut self, report: &EpochReport) {
        self.epochs.push(report.clone());
    }
}

fn build_training_corpus() -> Vec<Sentence> {
    let mut s1 = Sentence::new();
    s1.add_word("de");
    s1.add_word("el");
    s1.multiword_tokens
        .push(MultiwordToken::new(1, 2, "del", ""));
    let w3 = s1.add_word("sol");
    w3.set_space_after(false);
    s1.add_word(".");

    let mut s2 = Sentence::new();
    s2.add_word("de");
    s2.add_word("el");
    s2.multiword_tokens
        .push(MultiwordToken::new(1, 2, "del", ""));
    let w4 = s2.add_word("mar");
    w4.set_space_after(false);
    s2.add_word("!");

    let mut corpus = Vec::new();
    for _ in 0..6 {
        corpus.push(s1.clone());
        corpus.push(s2.clone());
    }
    corpus
}

#[test]
fn facade_trains_gru_and_mwt_packs_udpipe_and_runs_pipeline_end_to_end() {
    let corpus = build_training_corpus();
    let heldout = corpus[..2].to_vec();

    let gru_cfg = GruTokenizerTrainerConfig::from_named_values(
        "dimension=16;segment_size=16;epochs=12;batch_size=8;instances_per_epoch=32;learning_rate=0.04;dropout=0.0;seed=42",
    )
    .unwrap();
    let trainer = GruTokenizerTrainer::new(gru_cfg).unwrap();

    let mut observer = RecordingObserver { epochs: Vec::new() };
    let train_out = trainer
        .train_with_observer(&corpus, Some(&heldout), &mut observer)
        .unwrap();
    assert!(!observer.epochs.is_empty());
    assert!(train_out.best_epoch >= 1);
    assert!(train_out.best_dev_score.unwrap() > 1.0);

    let mwt_trainer =
        MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::default()).unwrap();
    let splitter = mwt_trainer.train(&corpus).unwrap();
    assert_eq!(splitter.full_rules_len(), 1);

    let udpipe_bytes = pack_tokenizer_udpipe_bytes(
        &TokenizerPackInput::from_gru(train_out.tokenizer),
        Some(&splitter),
    )
    .unwrap();

    let model = Model::from_bytes(&udpipe_bytes).unwrap();
    assert!(!model.is_udpipe2());
    assert!(model.has_tokenizer());

    let pipe = Pipeline::new(
        &model,
        "tokenizer",
        Pipeline::NONE,
        Pipeline::NONE,
        "conllu",
    )
    .unwrap();
    let conllu = pipe.process("del sol. del mar!").unwrap();
    assert!(
        conllu.contains("1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n"),
        "{conllu}"
    );
    assert!(
        conllu.contains("1\tde\t_\t_\t_\t_\t_\t_\t_\t_\n"),
        "{conllu}"
    );
    assert!(
        conllu.contains("2\tel\t_\t_\t_\t_\t_\t_\t_\t_\n"),
        "{conllu}"
    );
}

#[test]
fn facade_exposes_isolated_common_training_types_and_rejects_uncompiled_gpu() {
    // Verify common training types work cleanly without referencing candle_core.
    assert_eq!(TrainDevice::Cpu.resolved_description().unwrap(), "cpu");
    let _auto = TrainDevice::Auto.resolved_description().unwrap();

    if !TrainDevice::is_cuda_compiled() {
        let err = TrainDevice::Cuda(0).resolved_description().unwrap_err();
        assert!(matches!(err, UdpipeError::Config(_)));
    }
    if !TrainDevice::is_metal_compiled() {
        let err = TrainDevice::Metal(0).resolved_description().unwrap_err();
        assert!(matches!(err, UdpipeError::Config(_)));
    }

    let mut rng = TrainRng::new(7);
    let init = rng.init_glorot_uniform(8, 16).unwrap();
    assert_eq!(init.len(), 128);

    let adam = AdamConfig::adamw(1e-3, 1e-2).with_grad_clip(GradClip::GlobalNorm(2.0));
    adam.validate().unwrap();

    let schedule = LrSchedule::parse_piecewise("40:1e-3,20:1e-4").unwrap();
    assert!((schedule.lr_at(0) - 1e-3).abs() < 1e-7);
    assert!((schedule.lr_at(40) - 1e-4).abs() < 1e-7);

    let es = EarlyStoppingConfig::new(10).with_min_delta(1e-4);
    es.validate().unwrap();
}
