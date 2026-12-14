//! External integration tests exercising `udpipe-resf` top-level core facade re-exports.

use std::sync::atomic::{AtomicUsize, Ordering};

use udpipe_resf::{
    AnnotationTasks, AnnotatorOptions, Dataset, DatasetBatch, DatasetMappings, DatasetOptions,
    EmptyNode, EncodedSentence, EvaluationOptions, EvaluationReport, Evaluator, FactorKind,
    InputFormat, MetricScore, ModelBackend, MultiwordToken, NoopModelBackend, PAD_ID, Pipeline,
    ROOT_ID, Sentence, TokenMisc, UNK_ID, UdpipeError, UdpipeResult, Vocabulary, apply_lemma_rule,
    generate_lemma_rule, new_input_format, new_output_format,
};

struct CountingFacadeBackend {
    calls: AtomicUsize,
}

impl CountingFacadeBackend {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }
}

impl ModelBackend for CountingFacadeBackend {
    fn new_tokenizer(&self, _options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        new_input_format("horizontal")
    }

    fn annotate_batch(
        &self,
        sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        _options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        for sentence in sentences {
            if tasks.tag {
                for word in sentence.real_words_mut() {
                    word.upostag = "NOUN".to_string();
                }
            }
            if tasks.lemma {
                for word in sentence.real_words_mut() {
                    word.lemma = word.form.to_lowercase();
                }
            }
            if tasks.parse && sentence.words.len() > 1 {
                sentence.set_head(1, Some(0), "root")?;
                for id in 2..sentence.words.len() {
                    sentence.set_head(id, Some(1), "dep")?;
                }
            }
        }
        Ok(())
    }

    fn supports_tokenizer(&self) -> bool {
        true
    }

    fn supports_tasks(&self, _tasks: AnnotationTasks) -> bool {
        true
    }
}

#[test]
fn facade_constructs_non_exhaustive_sentence_types_and_round_trips_conllu() {
    let mut sentence = Sentence::new();
    sentence.set_new_doc(true, Some("facade-doc"));
    sentence.set_new_par(true, None);
    sentence.set_sent_id(Some("s1"));
    sentence.set_text(Some("del mundo!"));

    let mut mwt = MultiwordToken::new(1, 2, "del", "");
    mwt.feats = "Typo=Yes".to_string();
    sentence.multiword_tokens.push(mwt);

    {
        let w1 = sentence.add_word("de");
        w1.lemma = "de".to_string();
        w1.upostag = "ADP".to_string();
    }
    {
        let w2 = sentence.add_word("el");
        w2.lemma = "el".to_string();
        w2.upostag = "DET".to_string();
    }
    {
        let w3 = sentence.add_word("mundo");
        w3.lemma = "mundo".to_string();
        w3.upostag = "NOUN".to_string();
        w3.set_space_after(false);
        w3.set_token_range(Some((4, 9)));
    }
    {
        let w4 = sentence.add_word("!");
        w4.lemma = "!".to_string();
        w4.upostag = "PUNCT".to_string();
    }
    sentence.set_head(3, Some(0), "root").unwrap();
    sentence.set_head(1, Some(3), "case").unwrap();
    sentence.set_head(2, Some(3), "det").unwrap();
    sentence.set_head(4, Some(3), "punct").unwrap();

    let mut empty = EmptyNode::new(4, 1);
    empty.form = "e1".to_string();
    empty.lemma = "e1".to_string();
    empty.upostag = "VERB".to_string();
    empty.deps = "3:conj".to_string();
    sentence.empty_nodes.push(empty);

    let mut conllu_out = new_output_format("conllu").unwrap();
    let rendered = conllu_out
        .write_sentences_to_string(std::slice::from_ref(&sentence))
        .unwrap();

    let mut conllu_in = new_input_format("conllu").unwrap();
    let parsed = conllu_in.read_sentences(&rendered).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0], sentence);
}

#[test]
fn facade_renders_all_six_output_formats_cleanly() {
    let mut sentence = Sentence::new();
    sentence.set_new_doc(true, None);
    sentence.set_sent_id(Some("1"));
    {
        let w1 = sentence.add_word("Hello");
        w1.lemma = "hello".to_string();
        w1.upostag = "INTJ".to_string();
        w1.set_token_range(Some((0, 5)));
    }
    {
        let w2 = sentence.add_word("world");
        w2.lemma = "world".to_string();
        w2.upostag = "NOUN".to_string();
        w2.set_space_after(false);
    }
    sentence.set_head(1, Some(0), "root").unwrap();
    sentence.set_head(2, Some(1), "vocative").unwrap();

    for fmt in [
        "conllu",
        "horizontal",
        "vertical",
        "plaintext=normalized_spaces",
        "epe",
        "matxin",
    ] {
        let mut writer = new_output_format(fmt).unwrap();
        let output = writer
            .write_sentences_to_string(std::slice::from_ref(&sentence))
            .unwrap();
        assert!(!output.is_empty(), "format {fmt} produced empty output");
    }
}

#[test]
fn facade_pipeline_runs_single_batch_and_rejects_unsupported_noop_requests() {
    let backend = CountingFacadeBackend::new();
    let mut pipeline = Pipeline::new(
        &backend,
        "tokenizer",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )
    .unwrap();
    pipeline.set_document_id("ext-doc");

    let output = pipeline
        .process("First sentence\nSecond sentence\n")
        .unwrap();
    assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    assert!(output.contains("# newdoc id = ext-doc\n"));
    assert!(output.contains("1\tFirst\tfirst\tNOUN\t_\t_\t0\troot\t_\t_"));

    let noop = NoopModelBackend;
    assert!(matches!(
        Pipeline::new(&noop, "tokenizer", Pipeline::NONE, Pipeline::NONE, "conllu"),
        Err(UdpipeError::Model(_))
    ));
    let conv = Pipeline::new(
        &noop,
        "horizontal",
        Pipeline::NONE,
        Pipeline::NONE,
        "vertical",
    )
    .unwrap();
    assert_eq!(conv.process("A B\n").unwrap(), "A\nB\n\n");

    // Verify udpipe_resf::core module path is also accessible
    assert_eq!(udpipe_resf::core::ROOT_FORM, "<root>");
}

#[test]
fn facade_exposes_lemma_rules_dataset_batching_and_ud_evaluator() {
    // 1. Lemma rule round-trip and error reporting via top-level facade.
    let rule = generate_lemma_rule("děti", "dítě", true);
    assert_eq!(rule, "↓0;d¦-+í→-+ě");
    assert_eq!(apply_lemma_rule("děti", &rule).unwrap(), "dítě");
    assert!(matches!(
        apply_lemma_rule("ab", "bad-rule"),
        Err(UdpipeError::Format { .. })
    ));

    // 2. Dataset construction, mappings JSON round-trip, and length-bucketed batching.
    assert_eq!((PAD_ID, UNK_ID, ROOT_ID), (0, 1, 2));
    let mut vocab = Vocabulary::with_special_tokens();
    let noun_id = vocab.get_or_insert("NOUN");
    assert_eq!(vocab.id_or_unk("NOUN"), noun_id);
    assert_eq!(vocab.id_or_unk("OOV"), UNK_ID);

    let conllu = "\
# sent_id = s1
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t3\tnsubj\t_\t_
3\tran\trun\tVERB\tVBD\tTense=Past\t0\troot\t_\t_

# sent_id = s2
1\tHi\thi\tINTJ\tUH\t_\t0\troot\t_\t_

# sent_id = s3
1\tThe\tthe\tDET\tDT\tDefinite=Def\t2\tdet\t_\t_
2\tdogs\tdog\tNOUN\tNNS\tNumber=Plur\t0\troot\t_\t_

";
    let options = DatasetOptions::new().with_max_sentence_len(Some(120));
    let dataset = Dataset::from_conllu(conllu, None, &options).unwrap();
    assert_eq!(dataset.len(), 3);
    let sent0: &EncodedSentence = &dataset.sentences()[0];
    assert_eq!(sent0.factor_ids(FactorKind::Forms).unwrap()[0], ROOT_ID);

    let mappings_json = dataset.mappings().to_json_string().unwrap();
    let restored_mappings = DatasetMappings::from_json_str(&mappings_json).unwrap();
    assert_eq!(&restored_mappings, dataset.mappings());

    let batches: Vec<DatasetBatch> = dataset.batches(2, None).unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].sentence_lengths, vec![1, 2]);
    assert_eq!(batches[1].sentence_lengths, vec![3]);
    assert_eq!(
        dataset.batches(2, Some(7)).unwrap(),
        dataset.batches(2, Some(7)).unwrap()
    );

    // 3. Official UD evaluator (13 metrics + table formatting) under #[non_exhaustive].
    let eval_opts = EvaluationOptions::new().with_single_root(true);
    let report: EvaluationReport =
        Evaluator::evaluate_conllu_with_options(conllu, conllu, &eval_opts).unwrap();
    assert_eq!(report.metrics().len(), 13);
    let las: &MetricScore = report.metric("LAS").unwrap();
    assert!((las.f1 - 1.0).abs() < 1e-12);
    assert!(report.metric("AllTags").is_some());
    assert!(report.format_table().contains("Metric     | Precision"));
    assert!(
        report
            .format_counts_table()
            .contains("Metric     | Correct")
    );
}
