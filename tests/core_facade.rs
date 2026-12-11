//! External integration tests exercising `udpipe` top-level core facade re-exports.

use std::sync::atomic::{AtomicUsize, Ordering};

use udpipe::{
    AnnotationTasks, AnnotatorOptions, EmptyNode, InputFormat, ModelBackend, MultiwordToken,
    NoopModelBackend, Pipeline, Sentence, TokenMisc, UdpipeError, UdpipeResult, new_input_format,
    new_output_format,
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

    // Verify udpipe::core module path is also accessible
    assert_eq!(udpipe::core::ROOT_FORM, "<root>");
}
