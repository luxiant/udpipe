//! External integration tests verifying the optional `udpipe_resf::train` facade surface.
//!
//! Validates end-to-end GRU tokenizer and multiword splitter training, `.udpipe` v3
//! packaging, auto-detecting `udpipe_resf::Model::from_bytes` reload, `udpipe_resf::Pipeline`
//! execution, and strict isolation of `candle_core` types and explicit GPU device errors.

// DD:DQ-56 — Verify optional udpipe::train isolation and explicit GPU device error reporting.
// DD:DQ-58 — Verify GruTokenizerTrainer convergence and determinism through the top-level facade.
// DD:DQ-59 — Verify MultiwordSplitterTrainer and .udpipe v3 Section 1 packaging end-to-end.
// DD:DQ-60 — Verify top-level udpipe::train facade with required-features = ["train"].
// DD:DQ-64 — Verify Udpipe2Trainer end-to-end training, bundle serialization, and determinism.
// DD:DQ-65 — Verify ConsistentFeatsMode and valrules/corpus generators through udpipe::train.
// DD:DQ-66 — Verify full train -> Udpipe2Bundle -> Model::from_bytes -> Pipeline -> Evaluator flow.
// DD:DQ-68 — Verify pure-Rust offline conversion from legacy TF v2 UDPipe 2 directory via udpipe::train.
// DD:DQ-69 — Verify FullTrainConfig, BundlePackager, and train_and_package_bundle through udpipe::train.
// DD:DQ-71 — Verify completed udpipe::train facade end-to-end determinism and conversion integration tests.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use udpipe_resf::infra::json::{Udpipe2Manifest, to_json_string};
use udpipe_resf::train::{
    AdamConfig, ConsistentFeatsMode, ConvertOptions, DevMetric, EarlyStoppingConfig, EpochReport,
    FullTrainConfig, GradClip, GruTokenizerTrainer, GruTokenizerTrainerConfig, LrSchedule,
    MultiwordSplitterTrainer, MultiwordSplitterTrainerConfig, TokenizerPackInput,
    TokenizerTrainPlan, TrainDevice, TrainObserver, TrainRng, Udpipe2Trainer, Udpipe2TrainerConfig,
    consistent_feats_from_sentences, consistent_feats_from_valrules_json,
    convert_udpipe2_dir_to_file, pack_tokenizer_udpipe_bytes, train_and_package_bundle,
};
use udpipe_resf::{
    DatasetMappings, Evaluator, FactorKind, GenericTokenizer, Model, MultiwordToken, NoneProvider,
    Pipeline, Sentence, TokenMisc, UdpipeError, generate_lemma_rule, new_input_format,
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

#[test]
fn facade_runs_full_train_and_package_pipeline_deterministically() {
    let conllu_gold = "\
# sent_id = 1
# text = del sol.
1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_
1\tde\tde\tADP\tSP\t_\t3\tcase\t_\t_
2\tel\tel\tDET\tDA\tDefinite=Def\t3\tdet\t_\t_
3\tsol\tsol\tNOUN\tNC\tNumber=Sing\t0\troot\t_\tSpaceAfter=No
4\t.\t.\tPUNCT\tFP\t_\t3\tpunct\t_\t_

# sent_id = 2
# text = del mar!
1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_
1\tde\tde\tADP\tSP\t_\t3\tcase\t_\t_
2\tel\tel\tDET\tDA\tDefinite=Def\t3\tdet\t_\t_
3\tmar\tmar\tNOUN\tNC\tNumber=Sing\t0\troot\t_\tSpaceAfter=No
4\t!\t!\tPUNCT\tFP\t_\t3\tpunct\t_\t_
";

    let mut reader = new_input_format("conllu").unwrap();
    let base_sents = reader.read_sentences(conllu_gold).unwrap();
    let mut train_sents = Vec::new();
    for _ in 0..4 {
        train_sents.extend(base_sents.iter().cloned());
    }

    let gru_cfg = GruTokenizerTrainerConfig::new()
        .with_dimension(16)
        .with_segment_size(16)
        .with_epochs(10)
        .with_batch_size(8)
        .with_instances_per_epoch(32)
        .with_learning_rate(0.04)
        .with_dropout(0.0)
        .with_seed(23);

    let mut manifest = Udpipe2Manifest::new("facade-full-pipeline");
    manifest.we_dim = 12;
    manifest.cle_dim = 6;
    manifest.variant_dim = 0;
    manifest.rnn_cell = "LSTM".to_string();
    manifest.rnn_cell_dim = 12;
    manifest.rnn_layers = 1;
    manifest.rnn_layers_tagger = 0;
    manifest.rnn_layers_parser = 1;
    manifest.tag_layers = 1;
    manifest.parser_layers = 1;
    manifest.parser_deprel_dim = 6;
    manifest.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
    manifest.parse = true;
    manifest.single_root = true;

    let mut ud2_cfg = Udpipe2TrainerConfig::from_manifest(manifest);
    ud2_cfg.batch_size = 4;
    ud2_cfg.epochs_schedule = "12:2e-2".to_string();
    ud2_cfg.min_epoch_batches = 4;
    ud2_cfg.dropout = 0.0;
    ud2_cfg.word_dropout = 0.0;
    ud2_cfg.char_dropout = 0.0;
    ud2_cfg.label_smoothing = 0.02;
    ud2_cfg.min_form_frequency = 1;
    ud2_cfg.seed = 23;
    ud2_cfg.device = TrainDevice::Cpu;
    ud2_cfg.early_stopping = EarlyStoppingConfig::disabled();
    ud2_cfg.consistent_feats = ConsistentFeatsMode::FromCorpus;

    let full_cfg = FullTrainConfig::new(ud2_cfg).with_tokenizer(TokenizerTrainPlan::TrainGru {
        gru: gru_cfg,
        multiword: Some(MultiwordSplitterTrainerConfig::default()),
    });

    let out_a = train_and_package_bundle(
        &full_cfg,
        &train_sents,
        Some(&base_sents),
        &NoneProvider::new(),
        None,
    )
    .unwrap();
    let out_b = train_and_package_bundle(
        &full_cfg,
        &train_sents,
        Some(&base_sents),
        &NoneProvider::new(),
        None,
    )
    .unwrap();

    assert_eq!(out_a.bundle_bytes, out_b.bundle_bytes);
    assert!(out_a.tokenizer_output.is_some());
    assert!(out_a.bundle.tokenizer_bytes().is_some());
    assert!(out_a.bundle.weights().consistent_feats.is_some());

    let model = Model::from_bytes(&out_a.bundle_bytes).unwrap();
    assert!(model.is_udpipe2());
    assert!(model.has_tokenizer());

    let pipe = Pipeline::new(
        &model,
        "tokenize",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )
    .unwrap();
    let pred_conllu = pipe.process("del sol. del mar!").unwrap();
    assert!(pred_conllu.contains("1-2\tdel\t"), "{pred_conllu}");

    let eval = Evaluator::evaluate_conllu(conllu_gold, &pred_conllu).unwrap();
    assert!(
        eval.tokens.f1 > 0.99 && eval.upos.f1 > 0.85 && eval.las.f1 > 0.80,
        "unexpectedly low full pipeline scores:\n{}",
        eval.format_table()
    );
}

#[test]
fn facade_converts_synthetic_tf_v2_udpipe2_dir_to_bundle_and_runs_pipeline() {
    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn crc32c(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0x82F6_3B78
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn mask_crc32c(c: u32) -> u32 {
        c.rotate_right(15).wrapping_add(0xa282_ead8)
    }

    fn enc_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let byte = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
    }

    fn enc_proto_varint(out: &mut Vec<u8>, field: u64, val: u64) {
        enc_varint(out, field << 3);
        enc_varint(out, val);
    }

    fn enc_proto_bytes(out: &mut Vec<u8>, field: u64, data: &[u8]) {
        enc_varint(out, (field << 3) | 2);
        enc_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    fn enc_proto_fixed32(out: &mut Vec<u8>, field: u64, val: u32) {
        enc_varint(out, (field << 3) | 5);
        out.extend_from_slice(&val.to_le_bytes());
    }

    fn enc_gzip_stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x1F, 0x8B, 0x08, 0, 0, 0, 0, 0, 0, 255];
        out.push(0x01); // final stored block
        let len = data.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(data);
        out.extend_from_slice(&crc32_ieee(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    fn enc_npy_bool(rows: usize, cols: usize, data: &[u8]) -> Vec<u8> {
        let mut dict =
            format!("{{'descr': '|b1', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend_from_slice(data);
        out
    }

    fn push_p3_str(out: &mut Vec<u8>, s: &str) {
        out.push(0x58);
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base_dir = env::temp_dir().join(format!(
        "udpipe_train_facade_convert_{}_{nanos}",
        std::process::id()
    ));
    let legacy_dir = base_dir.join("legacy");
    fs::create_dir_all(&legacy_dir).unwrap();

    let mut manifest = Udpipe2Manifest::new("facade-converted");
    manifest.we_dim = 4;
    manifest.cle_dim = 2;
    manifest.variant_dim = 0;
    manifest.rnn_cell = "LSTM".to_string();
    manifest.rnn_cell_dim = 4;
    manifest.rnn_layers = 1;
    manifest.rnn_layers_tagger = 0;
    manifest.rnn_layers_parser = 1;
    manifest.tag_layers = 0;
    manifest.parser_layers = 0;
    manifest.parser_deprel_dim = 3;
    manifest.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
    manifest.parse = true;
    manifest.single_root = true;
    fs::write(
        legacy_dir.join("options.json"),
        to_json_string(&manifest).unwrap(),
    )
    .unwrap();

    let mut mappings = DatasetMappings::new(true);
    mappings.variants.get_or_insert("");
    for ch in ["d", "o", "g", "."] {
        mappings.char_vocab.get_or_insert(ch);
    }
    for w in ["dog", "."] {
        mappings
            .factors
            .get_mut(&FactorKind::Forms)
            .unwrap()
            .vocab
            .get_or_insert(w);
    }
    for u in ["NOUN", "PUNCT"] {
        mappings
            .factors
            .get_mut(&FactorKind::Upos)
            .unwrap()
            .vocab
            .get_or_insert(u);
    }
    for x in ["NN", "."] {
        mappings
            .factors
            .get_mut(&FactorKind::Xpos)
            .unwrap()
            .vocab
            .get_or_insert(x);
    }
    for f in ["_", "Number=Sing"] {
        mappings
            .factors
            .get_mut(&FactorKind::Feats)
            .unwrap()
            .vocab
            .get_or_insert(f);
    }
    let id_rule = generate_lemma_rule("dog", "dog", true);
    mappings
        .factors
        .get_mut(&FactorKind::Lemmas)
        .unwrap()
        .vocab
        .get_or_insert(&id_rule);
    for d in ["root", "punct"] {
        mappings
            .factors
            .get_mut(&FactorKind::Deprel)
            .unwrap()
            .vocab
            .get_or_insert(d);
    }

    // Write protocol 3 mappings.pickle with builtins.getattr(UDPipe2Dataset, "_Factor")
    let mut p3 = vec![0x80, 3, 0x63];
    p3.extend_from_slice(b"udpipe2_dataset\nUDPipe2Dataset\n");
    p3.extend_from_slice(&[0x29, 0x81, 0x7D, 0x28]);
    push_p3_str(&mut p3, "_lr_allow_copy");
    p3.push(0x88);
    push_p3_str(&mut p3, "_embeddings_size");
    p3.extend_from_slice(&[0x4B, 0]);
    push_p3_str(&mut p3, "_variant_map");
    p3.extend_from_slice(&[0x7D, 0x28]);
    push_p3_str(&mut p3, "");
    p3.extend_from_slice(&[0x4B, 0, 0x75]);
    push_p3_str(&mut p3, "_factors");
    p3.extend_from_slice(&[0x5D, 0x28]);
    for (idx, kind) in FactorKind::ALL.iter().enumerate() {
        let fm = mappings.factor(*kind).unwrap();
        if idx == 0 {
            p3.push(0x63);
            p3.extend_from_slice(b"builtins\ngetattr\n");
            p3.push(0x63);
            p3.extend_from_slice(b"udpipe2_dataset\nUDPipe2Dataset\n");
            push_p3_str(&mut p3, "_Factor");
            p3.extend_from_slice(&[0x86, 0x52, 0x71, 7]);
        } else {
            p3.extend_from_slice(&[0x68, 7]);
        }
        p3.extend_from_slice(&[0x29, 0x81, 0x7D, 0x28]);
        push_p3_str(&mut p3, "with_root");
        p3.push(if fm.with_root { 0x88 } else { 0x89 });
        push_p3_str(&mut p3, "characters");
        p3.push(if fm.characters { 0x88 } else { 0x89 });
        push_p3_str(&mut p3, "words");
        p3.extend_from_slice(&[0x5D, 0x28]);
        for w in fm.vocab.tokens() {
            push_p3_str(&mut p3, w);
        }
        p3.push(0x65);
        if fm.characters {
            push_p3_str(&mut p3, "alphabet");
            p3.extend_from_slice(&[0x5D, 0x28]);
            for c in mappings.char_vocab.tokens() {
                push_p3_str(&mut p3, c);
            }
            p3.push(0x65);
        }
        p3.extend_from_slice(&[0x75, 0x62]);
    }
    p3.extend_from_slice(&[0x65, 0x75, 0x62, 0x2E]);
    fs::write(legacy_dir.join("mappings.pickle"), &p3).unwrap();

    // Write gzip consistent_feats.table
    let n_upos = mappings.factor_vocab(FactorKind::Upos).unwrap().len();
    let n_feats = mappings.factor_vocab(FactorKind::Feats).unwrap().len();
    let cf_raw = vec![1u8; n_upos * n_feats];
    fs::write(
        legacy_dir.join("consistent_feats.table"),
        enc_gzip_stored(&enc_npy_bool(n_upos, n_feats, &cf_raw)),
    )
    .unwrap();

    // Write .tokenizer file
    let tok_bytes = pack_tokenizer_udpipe_bytes(
        &TokenizerPackInput::from_generic(&GenericTokenizer::new()),
        None,
    )
    .unwrap();
    fs::write(legacy_dir.join("en_tiny.tokenizer"), &tok_bytes).unwrap();

    // Write synthetic TF BundleV2 checkpoint (weights.index + weights.data-00000-of-00001)
    let n_words = mappings.factor_vocab(FactorKind::Forms).unwrap().len();
    let n_chars = mappings.char_vocab.len();
    let n_xpos = mappings.factor_vocab(FactorKind::Xpos).unwrap().len();
    let n_lemmas = mappings.factor_vocab(FactorKind::Lemmas).unwrap().len();
    let n_deprels = mappings.factor_vocab(FactorKind::Deprel).unwrap().len();

    let mut vars: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let add_var = |vars: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
                   name: &str,
                   shape: Vec<usize>,
                   val: f32| {
        let len: usize = shape.iter().product();
        vars.insert(name.to_string(), (shape, vec![val; len]));
    };
    add_var(&mut vars, "word_embeddings", vec![n_words, 4], 0.1);
    add_var(&mut vars, "character_embeddings", vec![n_chars, 2], 0.1);
    for dir in ["fw", "bw"] {
        add_var(
            &mut vars,
            &format!("bidirectional_rnn/{dir}/gru_cell/gates/kernel"),
            vec![4, 4],
            0.0,
        );
        add_var(
            &mut vars,
            &format!("bidirectional_rnn/{dir}/gru_cell/gates/bias"),
            vec![4],
            1.0,
        );
        add_var(
            &mut vars,
            &format!("bidirectional_rnn/{dir}/gru_cell/candidate/kernel"),
            vec![4, 2],
            0.0,
        );
        add_var(
            &mut vars,
            &format!("bidirectional_rnn/{dir}/gru_cell/candidate/bias"),
            vec![2],
            0.0,
        );
        add_var(
            &mut vars,
            &format!("word-level-rnn-0/{dir}/lstm_cell/kernel"),
            vec![8, 16],
            0.0,
        );
        add_var(
            &mut vars,
            &format!("word-level-rnn-0/{dir}/lstm_cell/bias"),
            vec![16],
            0.0,
        );
        add_var(
            &mut vars,
            &format!("word-level-rnn-parser-0/{dir}/lstm_cell/kernel"),
            vec![8, 16],
            0.0,
        );
        add_var(
            &mut vars,
            &format!("word-level-rnn-parser-0/{dir}/lstm_cell/bias"),
            vec![16],
            0.0,
        );
    }
    // Tag outputs: dense (UPOS), dense_1 (XPOS), dense_2 (FEATS), dense_3 (LEMMAS)
    let mut upos_b = vec![0.0f32; n_upos];
    upos_b[3] = 5.0; // NOUN
    vars.insert(
        "dense/kernel".to_string(),
        (vec![4, n_upos], vec![0.0; 4 * n_upos]),
    );
    vars.insert("dense/bias".to_string(), (vec![n_upos], upos_b));
    let mut xpos_b = vec![0.0f32; n_xpos];
    xpos_b[3] = 5.0; // NN
    vars.insert(
        "dense_1/kernel".to_string(),
        (vec![4, n_xpos], vec![0.0; 4 * n_xpos]),
    );
    vars.insert("dense_1/bias".to_string(), (vec![n_xpos], xpos_b));
    let mut feats_b = vec![0.0f32; n_feats];
    feats_b[4] = 5.0; // Number=Sing
    vars.insert(
        "dense_2/kernel".to_string(),
        (vec![4, n_feats], vec![0.0; 4 * n_feats]),
    );
    vars.insert("dense_2/bias".to_string(), (vec![n_feats], feats_b));
    let mut lemma_b = vec![0.0f32; n_lemmas];
    lemma_b[3] = 5.0; // identity rule
    vars.insert(
        "dense_3/kernel".to_string(),
        (vec![8, n_lemmas], vec![0.0; 8 * n_lemmas]),
    );
    vars.insert("dense_3/bias".to_string(), (vec![n_lemmas], lemma_b));

    add_var(&mut vars, "head_deps_bias", vec![4], 0.0);
    add_var(&mut vars, "head_roots_bias", vec![4], 0.0);
    add_var(&mut vars, "head_biaffine", vec![4, 4], 0.0);
    // Deprel dense_4 (dep) and dense_5 (root)
    add_var(&mut vars, "dense_4/kernel", vec![4, 3], 0.0);
    add_var(&mut vars, "dense_4/bias", vec![3], 0.0);
    add_var(&mut vars, "dense_5/kernel", vec![4, 3], 0.0);
    add_var(&mut vars, "dense_5/bias", vec![3], 0.0);
    add_var(&mut vars, "deprel_deps_bias", vec![3], 1.0);
    add_var(&mut vars, "deprel_roots_bias", vec![3], 1.0);
    let mut db = vec![0.0f32; 3 * n_deprels * 3];
    db[3 * 3] = 5.0; // "root"
    vars.insert("deprel_biaffine".to_string(), (vec![3, n_deprels * 3], db));
    // Extra non-inference Adam slot (must be skipped cleanly)
    add_var(&mut vars, "word_embeddings/Adam", vec![n_words, 4], 0.0);

    let mut shard = Vec::new();
    let mut idx_entries = BTreeMap::<String, Vec<u8>>::new();
    let mut header = Vec::new();
    enc_proto_varint(&mut header, 1, 1);
    enc_proto_varint(&mut header, 2, 0);
    idx_entries.insert(String::new(), header);

    for (name, (shape, vals)) in &vars {
        let off = shard.len() as u64;
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let crc = mask_crc32c(crc32c(&raw));
        shard.extend_from_slice(&raw);

        let mut shape_p = Vec::new();
        for &d in shape {
            let mut dim_p = Vec::new();
            enc_proto_varint(&mut dim_p, 1, d as u64);
            enc_proto_bytes(&mut shape_p, 2, &dim_p);
        }
        let mut entry = Vec::new();
        enc_proto_varint(&mut entry, 1, 1);
        enc_proto_bytes(&mut entry, 2, &shape_p);
        if off > 0 {
            enc_proto_varint(&mut entry, 4, off);
        }
        enc_proto_varint(&mut entry, 5, raw.len() as u64);
        enc_proto_fixed32(&mut entry, 6, crc);
        idx_entries.insert(name.clone(), entry);
    }

    let build_block = |items: &[(Vec<u8>, Vec<u8>)]| -> Vec<u8> {
        let mut b = Vec::new();
        for (k, v) in items {
            enc_varint(&mut b, 0);
            enc_varint(&mut b, k.len() as u64);
            enc_varint(&mut b, v.len() as u64);
            b.extend_from_slice(k);
            b.extend_from_slice(v);
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b
    };

    let kv: Vec<(Vec<u8>, Vec<u8>)> = idx_entries
        .into_iter()
        .map(|(k, v)| (k.into_bytes(), v))
        .collect();
    let data_blk = build_block(&kv);
    let mut table = Vec::new();
    let data_off = 0u64;
    let data_sz = data_blk.len() as u64;
    table.extend_from_slice(&data_blk);
    table.push(0x00);
    let data_crc = mask_crc32c(crc32c(&table));
    table.extend_from_slice(&data_crc.to_le_bytes());

    let meta_off = table.len() as u64;
    let meta_blk = build_block(&[]);
    let meta_sz = meta_blk.len() as u64;
    table.extend_from_slice(&meta_blk);
    table.push(0x00);
    let meta_crc = mask_crc32c(crc32c(&table[meta_off as usize..]));
    table.extend_from_slice(&meta_crc.to_le_bytes());

    let mut data_handle = Vec::new();
    enc_varint(&mut data_handle, data_off);
    enc_varint(&mut data_handle, data_sz);
    let idx_blk = build_block(&[(kv.last().unwrap().0.clone(), data_handle)]);
    let idx_off = table.len() as u64;
    let idx_sz = idx_blk.len() as u64;
    table.extend_from_slice(&idx_blk);
    table.push(0x00);
    let idx_crc = mask_crc32c(crc32c(&table[idx_off as usize..]));
    table.extend_from_slice(&idx_crc.to_le_bytes());

    let mut footer = Vec::with_capacity(48);
    enc_varint(&mut footer, meta_off);
    enc_varint(&mut footer, meta_sz);
    enc_varint(&mut footer, idx_off);
    enc_varint(&mut footer, idx_sz);
    footer.resize(40, 0);
    footer.extend_from_slice(&0xdb47_7524_8b80_fb57u64.to_le_bytes());
    table.extend_from_slice(&footer);

    fs::write(legacy_dir.join("weights.index"), &table).unwrap();
    fs::write(legacy_dir.join("weights.data-00000-of-00001"), &shard).unwrap();

    // Run pure-Rust offline conversion and reload through default inference Model::load -> Pipeline
    let bundle_path = base_dir.join("converted.udpipe2");
    let report =
        convert_udpipe2_dir_to_file(&legacy_dir, &bundle_path, &ConvertOptions::default()).unwrap();
    assert_eq!(report.mapped_tensor_count, vars.len() - 1);
    assert_eq!(report.skipped_checkpoint_var_count, 1);
    assert!(report.has_consistent_feats);
    assert!(report.has_embedded_tokenizer);

    let model = Model::load(&bundle_path).unwrap();
    assert!(model.is_udpipe2());
    assert!(model.has_tokenizer());
    let pipe = Pipeline::new(
        &model,
        "tokenize",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )
    .unwrap();
    let out = pipe.process("dog.").unwrap();
    assert!(
        out.contains("1\tdog\tdog\tNOUN\tNN\tNumber=Sing\t"),
        "{out}"
    );
    assert!(out.contains("\troot\t_\t"), "{out}");

    let _ = fs::remove_dir_all(&base_dir);
}
