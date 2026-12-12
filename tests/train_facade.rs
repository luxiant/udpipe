//! External integration tests verifying the optional `udpipe::train` facade surface.
//!
//! Validates end-to-end GRU tokenizer and multiword splitter training, `.udpipe` v3
//! packaging, auto-detecting `udpipe::Model::from_bytes` reload, `udpipe::Pipeline`
//! execution, and strict isolation of `candle_core` types and explicit GPU device errors.

// DD:DQ-56 — Verify optional udpipe::train isolation and explicit GPU device error reporting.
// DD:DQ-58 — Verify GruTokenizerTrainer convergence and determinism through the top-level facade.
// DD:DQ-59 — Verify MultiwordSplitterTrainer and .udpipe v3 Section 1 packaging end-to-end.
// DD:DQ-60 — Verify top-level udpipe::train facade with required-features = ["train"].
// DD:DQ-64 — Verify Udpipe2Trainer end-to-end training, bundle serialization, and determinism.
// DD:DQ-65 — Verify ConsistentFeatsMode and valrules/corpus generators through udpipe::train.
// DD:DQ-66 — Verify full train -> Udpipe2Bundle -> Model::from_bytes -> Pipeline -> Evaluator flow.

use udpipe::infra::json::Udpipe2Manifest;
use udpipe::train::{
    AdamConfig, ConsistentFeatsMode, DevMetric, EarlyStoppingConfig, EpochReport, GradClip,
    GruTokenizerTrainer, GruTokenizerTrainerConfig, LrSchedule, MultiwordSplitterTrainer,
    MultiwordSplitterTrainerConfig, TokenizerPackInput, TrainDevice, TrainObserver, TrainRng,
    Udpipe2Trainer, Udpipe2TrainerConfig, consistent_feats_from_sentences,
    consistent_feats_from_valrules_json, pack_tokenizer_udpipe_bytes,
};
use udpipe::{
    Evaluator, GenericTokenizer, Model, MultiwordToken, NoneProvider, Pipeline, Sentence,
    TokenMisc, UdpipeError, new_input_format,
};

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

#[test]
fn facade_trains_udpipe2_bundles_reloads_model_runs_pipeline_and_evaluates() {
    let conllu_gold = "\
# sent_id = 1
# text = The dogs ran.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = The cats sleep.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 3
# text = The dogs sleep.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tsleep\tsleep\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_

# sent_id = 4
# text = The cats ran.
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tcats\tcat\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\t.\t_\t3\tpunct\t_\t_
";

    let mut reader = new_input_format("conllu").unwrap();
    let train_sents = reader.read_sentences(conllu_gold).unwrap();
    let dev_sents = train_sents[..2].to_vec();

    let mut manifest = Udpipe2Manifest::new("facade-udpipe2");
    manifest.we_dim = 16;
    manifest.cle_dim = 8;
    manifest.variant_dim = 0;
    manifest.rnn_cell = "LSTM".to_string();
    manifest.rnn_cell_dim = 16;
    manifest.rnn_layers = 1;
    manifest.rnn_layers_tagger = 0;
    manifest.rnn_layers_parser = 1;
    manifest.tag_layers = 1;
    manifest.parser_layers = 1;
    manifest.parser_deprel_dim = 8;
    manifest.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
    manifest.parse = true;
    manifest.single_root = true;

    let mut cfg = Udpipe2TrainerConfig::from_manifest(manifest);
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
    cfg.dev_metric = DevMetric::Auto;
    cfg.consistent_feats = ConsistentFeatsMode::FromCorpus;

    let trainer = Udpipe2Trainer::new(cfg).unwrap();
    let mut observer = RecordingObserver { epochs: Vec::new() };
    let out_a = trainer
        .train(
            &train_sents,
            Some(&dev_sents),
            &NoneProvider::new(),
            Some(&mut observer),
        )
        .unwrap();
    assert_eq!(observer.epochs.len(), out_a.history.len());
    assert!(out_a.best_dev_score.unwrap() > 0.85);

    // Verify public consistent_feats helper functions through the top-level facade.
    let corpus_cf = consistent_feats_from_sentences(&out_a.mappings, &train_sents).unwrap();
    assert_eq!(Some(corpus_cf), out_a.consistent_feats);
    let valrules_json = r#"{
        "features": {
            "en": {
                "Definite": { "byupos": { "DET": { "Def": 5 } } },
                "Number": { "byupos": { "NOUN": { "Plur": 5 } } },
                "Tense": { "byupos": { "VERB": { "Past": 5, "Pres": 5 } } }
            }
        }
    }"#;
    let valrules_cf =
        consistent_feats_from_valrules_json(&out_a.mappings, valrules_json, "en").unwrap();
    assert_eq!(
        valrules_cf.len(),
        out_a.consistent_feats.as_ref().unwrap().len()
    );

    // Pack GenericTokenizer into Section 1 .udpipe bytes and embed into UDPipe Native Bundle v1.
    let packed_tok = pack_tokenizer_udpipe_bytes(
        &TokenizerPackInput::from_generic(&GenericTokenizer::new()),
        None,
    )
    .unwrap();
    let bundle_bytes_a = out_a
        .to_bundle(Some(packed_tok.clone()))
        .unwrap()
        .to_bytes()
        .unwrap();

    // Verify identical seed produces bit-identical bundle bytes.
    let out_b = trainer
        .train_without_observer(&train_sents, Some(&dev_sents), &NoneProvider::new())
        .unwrap();
    let bundle_bytes_b = out_b
        .to_bundle(Some(packed_tok))
        .unwrap()
        .to_bytes()
        .unwrap();
    assert_eq!(bundle_bytes_a, bundle_bytes_b);

    // Reload through default inference Model::from_bytes -> Pipeline -> Evaluator.
    let model = Model::from_bytes(&bundle_bytes_a).unwrap();
    assert!(model.is_udpipe2());
    assert!(model.has_tokenizer());

    let pipe = Pipeline::new(
        &model,
        "tokenizer",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )
    .unwrap();
    let raw_text = "The dogs ran. The cats sleep. The dogs sleep. The cats ran.";
    let predicted_conllu = pipe.process(raw_text).unwrap();
    let report = Evaluator::evaluate_conllu(conllu_gold, &predicted_conllu).unwrap();
    assert!(
        report.upos.f1 > 0.90 && report.las.f1 > 0.85 && report.lemmas.f1 > 0.90,
        "unexpectedly low E2E scores:\n{}",
        report.format_table()
    );
}
