//! External-crate integration tests verifying the top-level `udpipe` tokenizer facade.

// DD:DQ-30 — Verify Send + Sync contracts and TokenizerOptions/TokenizerInputFormat usability.
// DD:DQ-31 — Verify GenericTokenizer, CzechTokenizer, and unified new_input_format routing.
// DD:DQ-32 — Verify Detokenizer external API usability and error propagation.
// DD:DQ-33 — Verify top-level udpipe::tokenizer re-exports and promoted new_input_format.

use udpipe::infra::container::{CzechTokenizerLanguage, TokenizerSection};
use udpipe::{
    AnnotationTasks, AnnotatorOptions, CzechTokenizer, Detokenizer, GenericTokenizer, InputFormat,
    ModelBackend, Pipeline, Sentence, TokenMisc, Tokenizer, TokenizerOptions, UdpipeError,
    UdpipeResult, new_generic_tokenizer, new_input_format,
};

struct GenericTokenizerBackend {
    tokenizer: GenericTokenizer,
}

impl ModelBackend for GenericTokenizerBackend {
    fn new_tokenizer(&self, options: &str) -> UdpipeResult<Box<dyn InputFormat>> {
        self.tokenizer.new_tokenizer(options)
    }

    fn annotate_batch(
        &self,
        _sentences: &mut [Sentence],
        tasks: AnnotationTasks,
        _options: &AnnotatorOptions,
    ) -> UdpipeResult<()> {
        if tasks.is_empty() {
            Ok(())
        } else {
            Err(UdpipeError::Model(
                "tokenizer-only backend does not support tagging or parsing".to_string(),
            ))
        }
    }

    fn supports_tokenizer(&self) -> bool {
        true
    }
}

#[test]
fn tokenizer_types_satisfy_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<GenericTokenizer>();
    assert_send_sync::<CzechTokenizer>();
    assert_send_sync::<Detokenizer>();
    assert_send_sync::<TokenizerOptions>();
    assert_send_sync::<GenericTokenizerBackend>();
}

#[test]
fn facade_new_input_format_supports_generic_tokenizer_while_core_keeps_layer2_boundary() {
    let mut reader = new_input_format("generic_tokenizer").unwrap();
    let sents = reader
        .read_sentences("Hello, world! Second sentence.")
        .unwrap();
    assert_eq!(sents.len(), 2);
    assert_eq!(sents[0].text(), Some("Hello, world!"));
    assert_eq!(sents[1].text(), Some("Second sentence."));

    let mut ranged = new_input_format("generic_tokenizer=ranges;normalized_spaces").unwrap();
    let rsents = ranged
        .read_sentences("Visit https://example.org/test.")
        .unwrap();
    assert_eq!(rsents.len(), 1);
    assert_eq!(rsents[0].words[2].form, "https://example.org/test");
    assert_eq!(rsents[0].words[2].misc, "SpaceAfter=No|TokenRange=6:30");

    // Layer 2 udpipe::core::new_input_format still rejects generic_tokenizer with UdpipeError::Model.
    let layer2_err = udpipe::core::new_input_format("generic_tokenizer")
        .err()
        .unwrap();
    assert!(matches!(layer2_err, UdpipeError::Model(_)));

    // Direct factory rejects unknown options.
    let bad_opt = new_generic_tokenizer("joint_with_parsing").err().unwrap();
    assert!(matches!(bad_opt, UdpipeError::InvalidOption(_)));
}

#[test]
fn facade_generic_tokenizer_integrates_with_pipeline_and_czech_tokenizer_handles_languages() {
    let backend = GenericTokenizerBackend {
        tokenizer: GenericTokenizer::new(),
    };
    let pipeline = Pipeline::new(
        &backend,
        "tokenizer=ranges",
        Pipeline::NONE,
        Pipeline::NONE,
        "conllu",
    )
    .unwrap();
    let conllu = pipeline.process("Hello, world!\n\nNext line.").unwrap();
    assert!(conllu.contains("# newdoc\n# newpar\n# sent_id = 1\n# text = Hello, world!\n"));
    assert!(conllu.contains("TokenRange=0:5"));
    assert!(conllu.contains("# newpar\n# sent_id = 2\n# text = Next line.\n"));

    let cz = CzechTokenizer::from_section(&TokenizerSection::Czech {
        language: CzechTokenizerLanguage::Czech,
        version: 2,
    })
    .unwrap();
    let mut cz_reader = cz.new_tokenizer("presegmented").unwrap();
    let cz_sents = cz_reader
        .read_sentences("Prof. Novák měl 12,5 bodu. Další věta na stejném řádku.\nDruhý řádek.")
        .unwrap();
    assert_eq!(cz_sents.len(), 2);
    assert_eq!(cz_sents[0].words[5].form, "12,5");

    let sk = CzechTokenizer::new(CzechTokenizerLanguage::Slovak);
    let mut sk_reader = sk.new_tokenizer("").unwrap();
    let sk_sents = sk_reader
        .read_sentences("Juž. Slovensko. Druhá veta.")
        .unwrap();
    assert_eq!(sk_sents.len(), 2);
}

#[test]
fn facade_detokenizer_restores_spacing_round_trip() {
    let raw_text = "Ahoj, světe! (Toto je test: 3,14.)\n";
    let detok = Detokenizer::new(raw_text);

    let mut reader = CzechTokenizer::new(CzechTokenizerLanguage::Czech)
        .new_tokenizer("")
        .unwrap();
    let mut sents = reader.read_sentences(raw_text).unwrap();
    assert_eq!(sents.len(), 2);

    // Strip all MISC spacing markers and let Detokenizer restore SpaceAfter=No.
    for sent in &mut sents {
        for word in sent.real_words_mut() {
            word.misc.clear();
        }
        detok.detokenize(sent).unwrap();
    }

    assert!(!sents[0].words[1].space_after()); // "Ahoj" before ","
    assert!(sents[0].words[2].space_after()); // "," before "světe"
    assert!(!sents[0].words[3].space_after()); // "světe" before "!"
    assert!(!sents[1].words[1].space_after()); // "(" before "Toto"
    assert!(!sents[1].words[4].space_after()); // "test" before ":"
    assert!(!sents[1].words[6].space_after()); // "3,14" before "."
    assert!(!sents[1].words[7].space_after()); // "." before ")"
}
