//! End-to-end GRU tokenizer + UDPipe 2 training, Native Bundle v1 packaging,
//! inference reload, and Universal Dependencies evaluation example.
//!
//! Run with: `cargo run --example train_and_bundle --features train`

// DD:DQ-82 — Provide runnable train_and_bundle example gated behind required-features = ["train"].

use udpipe_resf::train::{
    ConsistentFeatsMode, EarlyStoppingConfig, FullTrainConfig, GruTokenizerTrainerConfig,
    MultiwordSplitterTrainerConfig, TokenizerTrainPlan, TrainDevice, Udpipe2TrainerConfig,
    train_and_package_bundle,
};
use udpipe_resf::{
    Evaluator, Model, NoneProvider, Pipeline, Sentence, TokenMisc, Udpipe2Manifest, UdpipeResult,
};

fn build_tiny_treebank() -> UdpipeResult<Vec<Sentence>> {
    let mut s1 = Sentence::new();
    let w1 = s1.add_word("Dogs");
    w1.lemma = "dog".to_string();
    w1.upostag = "NOUN".to_string();
    w1.xpostag = "NNS".to_string();
    w1.feats = "Number=Plur".to_string();
    let w2 = s1.add_word("run");
    w2.lemma = "run".to_string();
    w2.upostag = "VERB".to_string();
    w2.xpostag = "VBP".to_string();
    w2.feats = "Tense=Pres".to_string();
    w2.set_space_after(false);
    let w3 = s1.add_word(".");
    w3.lemma = ".".to_string();
    w3.upostag = "PUNCT".to_string();
    w3.xpostag = ".".to_string();
    w3.feats = "_".to_string();
    s1.set_head(1, Some(2), "nsubj")?;
    s1.set_head(2, Some(0), "root")?;
    s1.set_head(3, Some(2), "punct")?;

    let mut s2 = Sentence::new();
    let w1 = s2.add_word("Cats");
    w1.lemma = "cat".to_string();
    w1.upostag = "NOUN".to_string();
    w1.xpostag = "NNS".to_string();
    w1.feats = "Number=Plur".to_string();
    let w2 = s2.add_word("sleep");
    w2.lemma = "sleep".to_string();
    w2.upostag = "VERB".to_string();
    w2.xpostag = "VBP".to_string();
    w2.feats = "Tense=Pres".to_string();
    w2.set_space_after(false);
    let w3 = s2.add_word(".");
    w3.lemma = ".".to_string();
    w3.upostag = "PUNCT".to_string();
    w3.xpostag = ".".to_string();
    w3.feats = "_".to_string();
    s2.set_head(1, Some(2), "nsubj")?;
    s2.set_head(2, Some(0), "root")?;
    s2.set_head(3, Some(2), "punct")?;

    let mut corpus = Vec::new();
    for _ in 0..4 {
        corpus.push(s1.clone());
        corpus.push(s2.clone());
    }
    Ok(corpus)
}

fn main() -> UdpipeResult<()> {
    let corpus = build_tiny_treebank()?;

    // 1. Configure a compact UDPipe 2 architecture + GRU tokenizer for fast local training.
    let mut manifest = Udpipe2Manifest::new("tiny-example");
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
    manifest.wembedding_model.clear();

    let mut u2_cfg = Udpipe2TrainerConfig::from_manifest(manifest);
    u2_cfg.epochs_schedule = "4:1e-2".to_string();
    u2_cfg.batch_size = 4;
    u2_cfg.min_epoch_batches = 2;
    u2_cfg.dropout = 0.0;
    u2_cfg.word_dropout = 0.0;
    u2_cfg.min_form_frequency = 1;
    u2_cfg.seed = 7;
    u2_cfg.device = TrainDevice::Cpu;
    u2_cfg.early_stopping = EarlyStoppingConfig::disabled();
    u2_cfg.consistent_feats = ConsistentFeatsMode::FromCorpus;

    let gru_cfg = GruTokenizerTrainerConfig::new()
        .with_dimension(16)
        .with_segment_size(12)
        .with_epochs(3)
        .with_batch_size(4)
        .with_instances_per_epoch(12)
        .with_learning_rate(0.03)
        .with_dropout(0.0)
        .with_seed(7)
        .with_device(TrainDevice::Cpu);

    let full_cfg = FullTrainConfig::new(u2_cfg).with_tokenizer(TokenizerTrainPlan::TrainGru {
        gru: gru_cfg,
        multiword: Some(MultiwordSplitterTrainerConfig::new()),
    });

    // 2. Train tokenizer + UDPipe 2 model and verify UDPipe Native Bundle v1 serialization.
    let output = train_and_package_bundle(&full_cfg, &corpus, None, &NoneProvider::new(), None)?;
    println!(
        "Packaged UDPipe Native Bundle v1: {} bytes (best_epoch={})",
        output.bundle_bytes.len(),
        output.udpipe2_output.best_epoch
    );

    // 3. Reload via top-level Model::from_bytes and execute a full Pipeline.
    let model = Model::from_bytes(&output.bundle_bytes)?;
    let pipeline = Pipeline::new(
        &model,
        "tokenizer",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )?;
    let predicted = pipeline.process("Dogs run.\n")?;
    println!("=== Predicted CoNLL-U ===\n{predicted}");

    // 4. Evaluate self-consistency with Evaluator.
    let report = Evaluator::evaluate_conllu(&predicted, &predicted)?;
    println!("Self-consistency LAS F1: {:.2}%", 100.0 * report.las.f1);
    Ok(())
}
