//! External-crate integration tests verifying the top-level `udpipe-resf` tokenizer facade.

// DD:DQ-30 — Verify Send + Sync contracts and TokenizerOptions/TokenizerInputFormat usability.
// DD:DQ-31 — Verify GenericTokenizer, CzechTokenizer, and unified new_input_format routing.
// DD:DQ-32 — Verify Detokenizer external API usability and error propagation.
// DD:DQ-33 — Verify top-level udpipe::tokenizer re-exports and promoted new_input_format.
// DD:DQ-35 — Verify external construction and inference of GruTokenizer via public params.
// DD:DQ-36 — Verify external MultiwordSplitter construction and expansion via TokenizerModel.
// DD:DQ-37 — Verify TokenizerModel loading from LZMA1-compressed .udpipe bytes and Pipeline integration.
// DD:DQ-38 — Verify completed top-level udpipe tokenizer facade and Send + Sync contracts.

use std::collections::BTreeMap;

use udpipe_resf::infra::container::{
    CzechTokenizerLanguage, MultiwordSplitterSection, TokenizerSection,
};
use udpipe_resf::infra::unicode::CategoryMask;
use udpipe_resf::{
    AnnotationTasks, AnnotatorOptions, CzechTokenizer, Detokenizer, GenericTokenizer,
    GruCellWeights, GruMatrix, GruTokenizer, GruTokenizerParams, InputFormat, ModelBackend,
    MultiwordSplitter, Pipeline, Sentence, TokenMisc, Tokenizer, TokenizerModel, TokenizerOptions,
    UdpipeContainer, UdpipeError, UdpipeResult, new_generic_tokenizer, new_input_format,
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
    assert_send_sync::<GruTokenizer>();
    assert_send_sync::<GruMatrix>();
    assert_send_sync::<GruCellWeights>();
    assert_send_sync::<GruTokenizerParams>();
    assert_send_sync::<MultiwordSplitter>();
    assert_send_sync::<TokenizerModel>();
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

    // Layer 2 udpipe_resf::core::new_input_format still rejects generic_tokenizer with UdpipeError::Model.
    let layer2_err = udpipe_resf::core::new_input_format("generic_tokenizer")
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

#[test]
fn facade_loads_synthetic_lzma_gru_and_mwt_udpipe_model_through_pipeline() {
    // Construct a synthetic 16-dim BiGRU tokenizer purely via public #[non_exhaustive] constructors:
    // - Forward GRU emits END_OF_TOKEN on ',' and END_OF_SENTENCE on '.'
    // - Backward GRU emits END_OF_TOKEN on the character immediately preceding ',' or '.'
    let dim = 16usize;
    let mut params = GruTokenizerParams::new(2, 2, 50, false, dim).unwrap();
    for j in 0..dim {
        params.gru_fwd.x_z.bias[j] = -10.0;
        params.gru_fwd.x.weights[j * dim + j] = 2.0;

        params.gru_bwd.x_z.bias[j] = -10.0;
        params.gru_bwd.x_r.bias[j] = 10.0;
    }
    params.gru_bwd.x.weights[0] = 2.0; // row 0, col 0 -> state_bwd[0] on ','
    params.gru_bwd.x.weights[dim + 1] = 2.0; // row 1, col 1 -> state_bwd[1] on '.'
    params.gru_bwd.h.weights[3 * dim] = 2.0; // row 3, col 0 -> predecessor of ','
    params.gru_bwd.h.weights[3 * dim + 1] = 2.0; // row 3, col 1 -> predecessor of '.'

    params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
    params.projection_fwd.weights[dim] = 5.0; // dim 0 -> END_OF_TOKEN
    params.projection_fwd.weights[2 * dim + 1] = 5.0; // dim 1 -> END_OF_SENTENCE
    params.projection_bwd.weights[dim + 3] = 5.0; // bwd dim 3 -> END_OF_TOKEN before punct

    let mut e_eot = vec![0.0_f32; dim];
    e_eot[0] = 1.0;
    let mut e_eos = vec![0.0_f32; dim];
    e_eos[1] = 1.0;
    params.embeddings.insert(',', e_eot);
    params.embeddings.insert('.', e_eos);
    params.unknown_chars.insert(CategoryMask::PO.bits(), ',');

    let gru = GruTokenizer::from_params(params).unwrap();

    // Construct a v2 MultiwordSplitter with full and suffix rules.
    let mut full = BTreeMap::new();
    full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
    let mut suffix = BTreeMap::new();
    suffix.insert("lo".to_string(), vec!["".to_string(), "lo".to_string()]);
    let splitter = MultiwordSplitter::new(2, full, suffix).unwrap();

    // Package both into a real LZMA1-compressed .udpipe container binary.
    let container = UdpipeContainer::new_tokenizer_only(
        3,
        Some(TokenizerSection::Gru {
            version: 2,
            payload: gru.to_payload_bytes().unwrap(),
        }),
        Some(MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap()),
    )
    .unwrap();
    let udpipe_bytes = container.to_tokenizer_only_bytes().unwrap();

    // Load via top-level TokenizerModel and run through udpipe_resf::Pipeline.
    let model = TokenizerModel::from_bytes(&udpipe_bytes).unwrap();
    assert_eq!(model.model_version(), 3);
    assert!(model.has_tokenizer());
    assert!(model.has_multiword_splitter());
    assert!(model.supports_tokenizer());
    assert!(model.supports_tasks(AnnotationTasks::NONE));
    assert!(!model.supports_tasks(AnnotationTasks::ALL));

    let pipeline = Pipeline::new(
        &model,
        "tokenizer=ranges",
        Pipeline::NONE,
        Pipeline::NONE,
        "conllu",
    )
    .unwrap();
    let conllu = pipeline.process("Del dálo, sol. Fin.").unwrap();
    assert!(conllu.contains("# newdoc\n# newpar\n# sent_id = 1\n# text = Del dálo, sol.\n"));
    assert!(conllu.contains("1-2\tDel\t_\t_\t_\t_\t_\t_\t_\tTokenRange=0:3\n"));
    assert!(conllu.contains("1\tDe\t_\t_\t_\t_\t_\t_\t_\t_\n"));
    assert!(conllu.contains("2\tel\t_\t_\t_\t_\t_\t_\t_\t_\n"));
    assert!(conllu.contains("3-4\tdálo\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No|TokenRange=4:8\n"));
    assert!(conllu.contains("3\tdá\t_\t_\t_\t_\t_\t_\t_\t_\n"));
    assert!(conllu.contains("4\tlo\t_\t_\t_\t_\t_\t_\t_\t_\n"));
    assert!(conllu.contains("5\t,\t_\t_\t_\t_\t_\t_\t_\tTokenRange=8:9\n"));
    assert!(conllu.contains("6\tsol\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No|TokenRange=10:13\n"));
    assert!(conllu.contains("7\t.\t_\t_\t_\t_\t_\t_\t_\tTokenRange=13:14\n"));
    assert!(conllu.contains("# sent_id = 2\n# text = Fin.\n"));
    assert!(conllu.contains("1\tFin\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No|TokenRange=15:18\n"));
    assert!(conllu.contains("2\t.\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No|TokenRange=18:19\n"));
}
