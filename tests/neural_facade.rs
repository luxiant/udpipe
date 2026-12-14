//! External crate integration tests for the `udpipe-resf` neural facade (`neural-1`, `neural-2`, and `neural-3`).

// DD:DQ-40 — Verify pure safe Rust f32 neural primitives from external crate boundary.
// DD:DQ-41 — Verify tensor, ops, Biaffine, and LSTM/GRU kernels via facade exports.
// DD:DQ-42 — Verify Chu-Liu-Edmonds MST decoding and RootConstraint modes via facade.
// DD:DQ-43 — Verify WEmbeddingProvider trait and all three built-in providers via facade.
// DD:DQ-44 — Verify top-level udpipe::neural re-exports, #[non_exhaustive] ergonomics, and Send + Sync.
// DD:DQ-46 — Verify Udpipe2Network end-to-end batch inference and Sentence application via facade.
// DD:DQ-47 — Verify MorphoDictionary and InMemoryMorphoDictionary post-processing via facade.
// DD:DQ-48 — Verify UDPipe Native Bundle v1 serialization and file round-trip via facade.
// DD:DQ-49 — Verify neural-2 facade re-exports, Evaluator integration, and Send + Sync.
// DD:DQ-51 — Verify unified Udpipe2Model single-batch joint inference and Pipeline integration via facade.
// DD:DQ-52 — Verify auto-detecting top-level Model and ModelLimits across bundle and .udpipe inputs.
// DD:DQ-53 — Verify single-pass counting WEmbeddingProvider and multi-threaded Pipeline byte determinism.
// DD:DQ-54 — Verify complete top-level udpipe facade from Model::load through Evaluator.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use udpipe_resf::infra::container::{MultiwordSplitterSection, TokenizerSection, UdpipeContainer};
use udpipe_resf::infra::json::Udpipe2Manifest;
use udpipe_resf::neural::{
    BiRnnMerge, BiaffineArcWeights, BiaffineLabelWeights, GruWeights, LstmWeights, bi_gru, bi_lstm,
    biaffine_arc, biaffine_label, log_softmax_last_dim,
};
use udpipe_resf::{
    AnnotationTasks, BUNDLE_FORMAT_VERSION, BUNDLE_MAGIC, BatchPrediction, BinaryLimits,
    BundleLimits, ConsistentFeatsTable, DatasetMappings, DenseWeights, EvaluationOptions,
    Evaluator, FactorKind, GruTokenizer, GruTokenizerParams, HttpWEmbeddingConfig,
    HttpWEmbeddingProvider, InMemoryMorphoDictionary, LzmaLimits, Model, ModelLimits,
    MorphoAnalysis, MorphoDictionary, MorphoDisambiguation, MstOptions, MstResult,
    MultiwordSplitter, NoneProvider, ParserTagEmbeddings, ParserWeights, Pipeline,
    PrecomputedProvider, PredictOptions, RnnLayerWeights, RootConstraint, Sentence,
    SentencePrediction, TagHeadWeights, Tensor, Udpipe2Bundle, Udpipe2Model, Udpipe2Network,
    Udpipe2Weights, UdpipeError, UdpipeResult, WEmbeddingBatch, WEmbeddingProvider,
    chu_liu_edmonds, chu_liu_edmonds_with_options, generate_lemma_rule,
};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn neural_public_types_satisfy_send_and_sync() {
    assert_send_sync::<Tensor>();
    assert_send_sync::<LstmWeights>();
    assert_send_sync::<GruWeights>();
    assert_send_sync::<BiaffineArcWeights>();
    assert_send_sync::<BiaffineLabelWeights>();
    assert_send_sync::<MstOptions>();
    assert_send_sync::<MstResult>();
    assert_send_sync::<RootConstraint>();
    assert_send_sync::<WEmbeddingBatch>();
    assert_send_sync::<NoneProvider>();
    assert_send_sync::<PrecomputedProvider>();
    assert_send_sync::<HttpWEmbeddingConfig>();
    assert_send_sync::<HttpWEmbeddingProvider>();
    assert_send_sync::<MorphoAnalysis>();
    assert_send_sync::<MorphoDisambiguation>();
    assert_send_sync::<InMemoryMorphoDictionary>();
    assert_send_sync::<DenseWeights>();
    assert_send_sync::<RnnLayerWeights>();
    assert_send_sync::<TagHeadWeights>();
    assert_send_sync::<ParserTagEmbeddings>();
    assert_send_sync::<ParserWeights>();
    assert_send_sync::<ConsistentFeatsTable>();
    assert_send_sync::<Udpipe2Weights>();
    assert_send_sync::<Udpipe2Network>();
    assert_send_sync::<PredictOptions>();
    assert_send_sync::<SentencePrediction>();
    assert_send_sync::<BatchPrediction>();
    assert_send_sync::<BundleLimits>();
    assert_send_sync::<Udpipe2Bundle>();
    assert_send_sync::<ModelLimits>();
    assert_send_sync::<Udpipe2Model>();
    assert_send_sync::<Model>();
}

#[test]
fn facade_runs_rnn_biaffine_and_mst_end_to_end() {
    // 1 sentence of 3 tokens (plus root = 4 timesteps), input_dim = 2, hidden_dim = 2
    let inputs = Tensor::from_vec(
        vec![1, 4, 2],
        vec![0.1, -0.2, 0.5, 0.3, -0.4, 0.8, 0.2, -0.6],
    )
    .unwrap();
    let fwd_lstm = LstmWeights::zeros(2, 2).unwrap();
    let bwd_lstm = LstmWeights::zeros(2, 2).unwrap();
    let lstm_out = bi_lstm(&inputs, &[4], &fwd_lstm, &bwd_lstm, BiRnnMerge::Sum).unwrap();
    assert_eq!(lstm_out.outputs.shape(), &[1, 4, 2]);

    let fwd_gru = GruWeights::new(
        2,
        2,
        Tensor::from_vec(vec![4, 4], vec![0.15; 16]).unwrap(),
        Tensor::from_vec(vec![4], vec![0.1; 4]).unwrap(),
        Tensor::from_vec(vec![4, 2], vec![0.25; 8]).unwrap(),
        Tensor::from_vec(vec![2], vec![0.05; 2]).unwrap(),
    )
    .unwrap();
    let bwd_gru = GruWeights::zeros(2, 2).unwrap();
    let gru_out = bi_gru(&inputs, &[4], &fwd_gru, &bwd_gru, BiRnnMerge::Sum).unwrap();
    assert_eq!(gru_out.outputs.shape(), &[1, 4, 2]);
    assert_eq!(gru_out.final_states_concat().unwrap().shape(), &[1, 4]);

    // Biaffine arc scoring + log_softmax + Chu-Liu-Edmonds MST
    let deps = Tensor::from_vec(vec![3, 2], gru_out.outputs.as_slice()[2..8].to_vec()).unwrap();
    let roots = gru_out.outputs.slice_axis0(0).unwrap();
    let arc_w = BiaffineArcWeights::new(
        Tensor::from_vec(vec![2], vec![0.1, -0.1]).unwrap(),
        Tensor::from_vec(vec![2], vec![-0.2, 0.2]).unwrap(),
        Tensor::from_vec(vec![2, 2], vec![1.0, 0.25, -0.5, 0.75]).unwrap(),
    )
    .unwrap();
    let arc_logits = biaffine_arc(&deps, &roots, &arc_w).unwrap();
    let arc_logs = log_softmax_last_dim(&arc_logits).unwrap();
    assert_eq!(arc_logs.shape(), &[3, 4]);

    // Pad artificial root row 0 -> (4, 4)
    let mut padded = vec![0.0f32; 4];
    padded.extend_from_slice(arc_logs.as_slice());
    let score_mat = Tensor::from_vec(vec![4, 4], padded).unwrap();

    let exact = chu_liu_edmonds(&score_mat, true).unwrap();
    assert_eq!(exact.heads.len(), 4);
    assert_eq!(exact.heads[0], 0);
    assert_eq!(exact.word_heads().iter().filter(|&&h| h == 0).count(), 1);

    let greedy =
        chu_liu_edmonds_with_options(&score_mat, &MstOptions::udpipe2_single_root()).unwrap();
    assert_eq!(greedy.word_heads().iter().filter(|&&h| h == 0).count(), 1);
    assert!(greedy.score <= exact.score + 1e-6);

    // Label Biaffine over 5 dependency relations
    let label_w = BiaffineLabelWeights::zeros(5, 2).unwrap();
    let label_scores = biaffine_label(&deps, &deps, &label_w).unwrap();
    assert_eq!(label_scores.shape(), &[3, 5]);
}

#[test]
fn facade_exposes_all_three_wembedding_providers_including_loopback_http() {
    // 1. NoneProvider
    let none = NoneProvider::new();
    let none_batch = none.compute_embeddings_str(&[&["hello", "world"]]).unwrap();
    assert_eq!(none_batch.dim, 0);
    assert_eq!(none_batch.sentences[0].shape(), &[2, 0]);

    // 2. PrecomputedProvider
    let pre_t = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let pre = PrecomputedProvider::from_sentences(vec![pre_t.clone()]).unwrap();
    assert_eq!(pre.embedding_dim(), Some(3));
    let pre_batch = pre.compute_embeddings_str(&[&["hello", "world"]]).unwrap();
    assert_eq!(pre_batch.sentences[0], pre_t);

    // 3. HttpWEmbeddingProvider against loopback mock server returning real .npy bytes
    let npy_bytes = {
        let dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
        let pad = (64 - ((10 + dict.len() + 1) % 64)) % 64;
        let hdr_len = dict.len() + pad + 1;
        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(hdr_len as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend(std::iter::repeat_n(b' ', pad));
        out.push(b'\n');
        for &v in pre_t.as_slice() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server_payload = npy_bytes;
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        // Drain the complete HTTP request (headers + body) before responding so the
        // kernel never sends TCP RST on unread request bytes during close.
        let mut req = Vec::new();
        let mut buf = [0u8; 2048];
        let mut expected_total: Option<usize> = None;
        loop {
            let n = stream.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            req.extend_from_slice(&buf[..n]);
            if expected_total.is_none()
                && let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n")
            {
                let header_end = pos + 4;
                let header_str = std::str::from_utf8(&req[..pos]).unwrap();
                let content_len = header_str
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        if k.eq_ignore_ascii_case("content-length") {
                            v.trim().parse::<usize>().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                expected_total = Some(header_end + content_len);
            }
            if let Some(total) = expected_total
                && req.len() >= total
            {
                break;
            }
        }
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet_stream\r\n\r\n",
            )
            .unwrap();
        stream.write_all(&server_payload).unwrap();
        stream.flush().unwrap();
        let _ = stream.shutdown(std::net::Shutdown::Write);
    });

    let http = HttpWEmbeddingProvider::new(
        HttpWEmbeddingConfig::new(format!("http://{addr}"), "mbert")
            .with_timeout(Duration::from_secs(5)),
    )
    .unwrap();
    let http_batch = http.compute_embeddings_str(&[&["hello", "world"]]).unwrap();
    assert_eq!(http_batch.dim, 3);
    assert_eq!(http_batch.sentences[0], pre_t);
    server.join().unwrap();

    // Unsupported scheme must fail cleanly.
    assert!(matches!(
        HttpWEmbeddingProvider::new(HttpWEmbeddingConfig::new("https://example.com", "mbert")),
        Err(UdpipeError::InvalidOption(_))
    ));
}

#[test]
fn facade_bundle_round_trip_inference_morpho_and_evaluator_end_to_end() {
    assert_eq!(&BUNDLE_MAGIC, b"UDPIPE2\0");
    assert_eq!(BUNDLE_FORMAT_VERSION, 1);

    let mut manifest = Udpipe2Manifest::new("facade-e2e");
    manifest.we_dim = 4;
    manifest.cle_dim = 2; // 2 * 2 == 4 -> WE + CLE sum
    manifest.variant_dim = 0;
    manifest.rnn_cell = "LSTM".to_string();
    manifest.rnn_cell_dim = 4;
    manifest.rnn_layers = 1;
    manifest.rnn_layers_tagger = 0;
    manifest.rnn_layers_parser = 1;
    manifest.tag_layers = 1;
    manifest.parse = true;
    manifest.parser_layers = 1;
    manifest.parser_deprel_dim = 3;
    manifest.single_root = true;

    let mut mappings = DatasetMappings::new(true);
    mappings.variants.get_or_insert("");
    for ch in ["p", "e", "s", "b", "ě", "ž", "í"] {
        mappings.char_vocab.get_or_insert(ch);
    }
    for w in ["pes", "běží"] {
        mappings
            .factors
            .get_mut(&FactorKind::Forms)
            .unwrap()
            .vocab
            .get_or_insert(w);
    }
    for t in ["NOUN", "VERB"] {
        mappings
            .factors
            .get_mut(&FactorKind::Upos)
            .unwrap()
            .vocab
            .get_or_insert(t);
    }
    for t in ["NNMS1", "VB-S"] {
        mappings
            .factors
            .get_mut(&FactorKind::Xpos)
            .unwrap()
            .vocab
            .get_or_insert(t);
    }
    for f in ["Case=Nom", "Tense=Pres"] {
        mappings
            .factors
            .get_mut(&FactorKind::Feats)
            .unwrap()
            .vocab
            .get_or_insert(f);
    }
    for (f, l) in [("pes", "pes"), ("běží", "běžet")] {
        let r = generate_lemma_rule(f, l, true);
        mappings
            .factors
            .get_mut(&FactorKind::Lemmas)
            .unwrap()
            .vocab
            .get_or_insert(&r);
    }
    for d in ["root", "nsubj"] {
        mappings
            .factors
            .get_mut(&FactorKind::Deprel)
            .unwrap()
            .vocab
            .get_or_insert(d);
    }

    let num_words = mappings.factor_vocab(FactorKind::Forms).unwrap().len();
    let num_chars = mappings.char_vocab.len();
    let num_upos = mappings.factor_vocab(FactorKind::Upos).unwrap().len();
    let num_xpos = mappings.factor_vocab(FactorKind::Xpos).unwrap().len();
    let num_feats = mappings.factor_vocab(FactorKind::Feats).unwrap().len();
    let num_lemmas = mappings.factor_vocab(FactorKind::Lemmas).unwrap().len();
    let num_deprels = mappings.factor_vocab(FactorKind::Deprel).unwrap().len();

    // Bias final heads toward valid UPOS/XPOS/FEATS/LEMMAS/DEPREL entries so Evaluator scores cleanly.
    let mut upos_bias = vec![0.0f32; num_upos];
    upos_bias[3] = 5.0; // NOUN
    let mut xpos_bias = vec![0.0f32; num_xpos];
    xpos_bias[3] = 5.0; // NNMS1
    let mut feats_bias = vec![0.0f32; num_feats];
    feats_bias[3] = 5.0; // Case=Nom
    let mut lemma_bias = vec![0.0f32; num_lemmas];
    lemma_bias[3] = 5.0; // rule for pes -> pes
    let mut deprel_bias = vec![0.0f32; num_deprels];
    deprel_bias[3] = 5.0; // root

    let mut weights = Udpipe2Weights::new()
        .with_word_embeddings(Tensor::full(vec![num_words, 4], 0.1).unwrap())
        .with_cle(
            Tensor::full(vec![num_chars, 2], 0.1).unwrap(),
            GruWeights::zeros(2, 2).unwrap(),
            GruWeights::zeros(2, 2).unwrap(),
        )
        .with_shared_rnn(vec![
            RnnLayerWeights::lstm(
                LstmWeights::zeros(4, 4).unwrap(),
                LstmWeights::zeros(4, 4).unwrap(),
            )
            .unwrap(),
        ])
        .with_tag_head(
            FactorKind::Upos,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![4, num_upos]).unwrap(),
                    Tensor::from_vec(vec![num_upos], upos_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_tag_head(
            FactorKind::Xpos,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![4, num_xpos]).unwrap(),
                    Tensor::from_vec(vec![num_xpos], xpos_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_tag_head(
            FactorKind::Feats,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![4, num_feats]).unwrap(),
                    Tensor::from_vec(vec![num_feats], feats_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_tag_head(
            FactorKind::Lemmas,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![8, num_lemmas]).unwrap(),
                    Tensor::from_vec(vec![num_lemmas], lemma_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_consistent_feats(
            ConsistentFeatsTable::new(num_upos, num_feats, vec![true; num_upos * num_feats])
                .unwrap(),
        );

    let mut deprel_biaffine_w = vec![0.0f32; 3 * num_deprels * 3];
    // Give label index 3 ("root") a positive bilinear response via deps_bias/roots_bias.
    deprel_biaffine_w[3 * 3] = 4.0;
    let parser = ParserWeights::new(
        None,
        vec![
            RnnLayerWeights::lstm(
                LstmWeights::zeros(4, 4).unwrap(),
                LstmWeights::zeros(4, 4).unwrap(),
            )
            .unwrap(),
        ],
        vec![DenseWeights::zeros(4, 4).unwrap()],
        vec![DenseWeights::zeros(4, 4).unwrap()],
        BiaffineArcWeights::zeros(4).unwrap(),
        vec![DenseWeights::zeros(4, 3).unwrap()],
        vec![DenseWeights::zeros(4, 3).unwrap()],
        BiaffineLabelWeights::new(
            num_deprels,
            Tensor::from_vec(vec![3], vec![1.0, 0.0, 0.0]).unwrap(),
            Tensor::from_vec(vec![3], vec![1.0, 0.0, 0.0]).unwrap(),
            Tensor::from_vec(vec![3, num_deprels * 3], deprel_biaffine_w).unwrap(),
        )
        .unwrap(),
    );
    weights = weights.with_parser(parser);

    let bundle =
        Udpipe2Bundle::new(manifest, mappings, weights, Some(b"tok-stub".to_vec())).unwrap();

    // Save and reload via file with explicit BundleLimits
    let mut bundle_path = std::env::temp_dir();
    bundle_path.push(format!(
        "udpipe_facade_bundle_{}.udpipe2",
        std::process::id()
    ));
    bundle.save(&bundle_path).unwrap();
    let loaded = Udpipe2Bundle::load_with_limits(&bundle_path, BundleLimits::new()).unwrap();
    let _ = fs::remove_file(&bundle_path);
    assert_eq!(loaded, bundle);
    assert_eq!(loaded.tokenizer_bytes(), Some(b"tok-stub".as_slice()));

    let network = loaded.into_network().unwrap();

    // Build MorphoDictionary JSON round-trip and override "běží" via post-processing
    let mut dict = InMemoryMorphoDictionary::new();
    dict.add_analysis("běží", MorphoAnalysis::new("běžet-1_;S", "VB-S"));
    let dict_json = dict.to_json_string().unwrap();
    let dict_reloaded = InMemoryMorphoDictionary::from_json_str(&dict_json).unwrap();
    assert_eq!(dict_reloaded.lemma_id("běžet-1_;S"), "běžet-1");

    let mut sent = Sentence::new();
    sent.add_word("pes");
    sent.add_word("běží");

    let pred = network
        .predict_sentences_with_options(
            std::slice::from_ref(&sent),
            AnnotationTasks::ALL,
            &NoneProvider::new(),
            Some(&dict_reloaded),
            &PredictOptions::new().with_include_logits(true),
        )
        .unwrap();

    let mut predicted_sents = vec![sent];
    pred.apply_to_sentences(&mut predicted_sents, AnnotationTasks::ALL)
        .unwrap();

    assert_eq!(predicted_sents[0].real_words()[0].upostag, "NOUN");
    assert_eq!(predicted_sents[0].real_words()[0].lemma, "pes");
    assert_eq!(predicted_sents[0].real_words()[1].xpostag, "VB-S");
    assert_eq!(predicted_sents[0].real_words()[1].lemma, "běžet-1_;S");

    // Self-evaluation via udpipe-resf-core Evaluator confirms valid single-root tree and CoNLL-U fields
    let report = Evaluator::evaluate_sentences_with_options(
        &predicted_sents,
        &predicted_sents,
        &EvaluationOptions::new(),
    )
    .unwrap();
    assert!((report.las.f1 - 1.0).abs() < 1e-9);
    assert!((report.all_tags.f1 - 1.0).abs() < 1e-9);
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
            let mut vals = Vec::with_capacity(sent.len() * self.dim);
            for (r, word) in sent.iter().enumerate() {
                let base = (word.len() + r) as f32 * 0.03;
                for c in 0..self.dim {
                    vals.push(base + (c as f32) * 0.02);
                }
            }
            out.push(Tensor::from_vec(vec![sent.len(), self.dim], vals)?);
        }
        WEmbeddingBatch::new(self.dim, out)
    }
}

fn make_facade_gru_mwt_udpipe_bytes() -> Vec<u8> {
    let mut params = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
    for j in 0..16 {
        params.gru_fwd.x_z.bias[j] = -10.0;
        params.gru_fwd.x.weights[j * 16 + j] = 2.0;
    }
    params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
    params.projection_fwd.weights[16] = 5.0; // EOT
    params.projection_fwd.weights[32 + 1] = 5.0; // EOS
    let mut e_eos = vec![0.0_f32; 16];
    e_eos[1] = 1.0;
    params.embeddings.insert('.', e_eos);
    let gru = GruTokenizer::from_params(params).unwrap();
    let tok_sec = TokenizerSection::Gru {
        version: 2,
        payload: gru.to_payload_bytes().unwrap(),
    };

    let mut full = BTreeMap::new();
    full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
    let splitter = MultiwordSplitter::new(2, full, BTreeMap::new()).unwrap();
    let mwt_sec = MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap();

    UdpipeContainer::new_tokenizer_only(3, Some(tok_sec), Some(mwt_sec))
        .unwrap()
        .to_tokenizer_only_bytes()
        .unwrap()
}

fn make_facade_integrated_bundle(
    embeddings_size: usize,
    tok_bytes: Option<Vec<u8>>,
) -> Udpipe2Bundle {
    let mut manifest = Udpipe2Manifest::new("facade-model-e2e");
    manifest.we_dim = 4;
    manifest.cle_dim = 2; // 2 * 2 == 4 -> WE + CLE sum
    manifest.variant_dim = 0;
    manifest.rnn_cell = "LSTM".to_string();
    manifest.rnn_cell_dim = 4;
    manifest.rnn_layers = 1;
    manifest.rnn_layers_tagger = 0;
    manifest.rnn_layers_parser = 1;
    manifest.tag_layers = 1;
    manifest.parse = true;
    manifest.parser_layers = 1;
    manifest.parser_deprel_dim = 3;
    manifest.single_root = true;

    let mut mappings = DatasetMappings::new(true);
    mappings.embeddings_size = embeddings_size;
    mappings.variants.get_or_insert("");
    for ch in ["d", "e", "l", "s", "o", "r", "i", "a", "."] {
        mappings.char_vocab.get_or_insert(ch);
    }
    for w in ["de", "el", "sol", "rio", "."] {
        mappings
            .factors
            .get_mut(&FactorKind::Forms)
            .unwrap()
            .vocab
            .get_or_insert(w);
    }
    for t in ["ADP", "DET", "NOUN", "PUNCT"] {
        mappings
            .factors
            .get_mut(&FactorKind::Upos)
            .unwrap()
            .vocab
            .get_or_insert(t);
    }
    for t in ["SP", "DA", "NC", "FP"] {
        mappings
            .factors
            .get_mut(&FactorKind::Xpos)
            .unwrap()
            .vocab
            .get_or_insert(t);
    }
    for f in ["_", "Number=Sing"] {
        mappings
            .factors
            .get_mut(&FactorKind::Feats)
            .unwrap()
            .vocab
            .get_or_insert(f);
    }
    for w in ["de", "el", "sol", "rio", "."] {
        let r = generate_lemma_rule(w, w, true);
        mappings
            .factors
            .get_mut(&FactorKind::Lemmas)
            .unwrap()
            .vocab
            .get_or_insert(&r);
    }
    for d in ["root", "case", "det", "punct"] {
        mappings
            .factors
            .get_mut(&FactorKind::Deprel)
            .unwrap()
            .vocab
            .get_or_insert(d);
    }

    let num_words = mappings.factor_vocab(FactorKind::Forms).unwrap().len();
    let num_chars = mappings.char_vocab.len();
    let num_upos = mappings.factor_vocab(FactorKind::Upos).unwrap().len();
    let num_xpos = mappings.factor_vocab(FactorKind::Xpos).unwrap().len();
    let num_feats = mappings.factor_vocab(FactorKind::Feats).unwrap().len();
    let num_lemmas = mappings.factor_vocab(FactorKind::Lemmas).unwrap().len();
    let num_deprels = mappings.factor_vocab(FactorKind::Deprel).unwrap().len();

    let input_dim = 4 + embeddings_size;
    let mut upos_bias = vec![0.0f32; num_upos];
    upos_bias[5] = 4.0; // NOUN
    let mut xpos_bias = vec![0.0f32; num_xpos];
    xpos_bias[5] = 4.0; // NC
    let mut feats_bias = vec![0.0f32; num_feats];
    feats_bias[4] = 4.0; // Number=Sing
    let mut lemma_bias = vec![0.0f32; num_lemmas];
    lemma_bias[3] = 4.0; // identity rule

    let mut deprel_biaffine_w = vec![0.0f32; 3 * num_deprels * 3];
    deprel_biaffine_w[3 * 3] = 4.0; // root

    let weights = Udpipe2Weights::new()
        .with_word_embeddings(Tensor::full(vec![num_words, 4], 0.1).unwrap())
        .with_cle(
            Tensor::full(vec![num_chars, 2], 0.1).unwrap(),
            GruWeights::zeros(2, 2).unwrap(),
            GruWeights::zeros(2, 2).unwrap(),
        )
        .with_shared_rnn(vec![
            RnnLayerWeights::lstm(
                LstmWeights::zeros(input_dim, 4).unwrap(),
                LstmWeights::zeros(input_dim, 4).unwrap(),
            )
            .unwrap(),
        ])
        .with_tag_head(
            FactorKind::Upos,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![4, num_upos]).unwrap(),
                    Tensor::from_vec(vec![num_upos], upos_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_tag_head(
            FactorKind::Xpos,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![4, num_xpos]).unwrap(),
                    Tensor::from_vec(vec![num_xpos], xpos_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_tag_head(
            FactorKind::Feats,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![4, num_feats]).unwrap(),
                    Tensor::from_vec(vec![num_feats], feats_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_tag_head(
            FactorKind::Lemmas,
            TagHeadWeights::new(
                vec![DenseWeights::zeros(4, 4).unwrap()],
                DenseWeights::new(
                    Tensor::zeros(vec![8, num_lemmas]).unwrap(),
                    Tensor::from_vec(vec![num_lemmas], lemma_bias).unwrap(),
                )
                .unwrap(),
            ),
        )
        .with_consistent_feats(
            ConsistentFeatsTable::new(num_upos, num_feats, vec![true; num_upos * num_feats])
                .unwrap(),
        )
        .with_parser(ParserWeights::new(
            None,
            vec![
                RnnLayerWeights::lstm(
                    LstmWeights::zeros(4, 4).unwrap(),
                    LstmWeights::zeros(4, 4).unwrap(),
                )
                .unwrap(),
            ],
            vec![DenseWeights::zeros(4, 4).unwrap()],
            vec![DenseWeights::zeros(4, 4).unwrap()],
            BiaffineArcWeights::zeros(4).unwrap(),
            vec![DenseWeights::zeros(4, 3).unwrap()],
            vec![DenseWeights::zeros(4, 3).unwrap()],
            BiaffineLabelWeights::new(
                num_deprels,
                Tensor::from_vec(vec![3], vec![1.0, 0.0, 0.0]).unwrap(),
                Tensor::from_vec(vec![3], vec![1.0, 0.0, 0.0]).unwrap(),
                Tensor::from_vec(vec![3, num_deprels * 3], deprel_biaffine_w).unwrap(),
            )
            .unwrap(),
        ));

    Udpipe2Bundle::new(manifest, mappings, weights, tok_bytes).unwrap()
}

#[test]
fn facade_model_load_auto_detects_bundle_and_udpipe_through_pipeline_and_evaluator() {
    let tok_bytes = make_facade_gru_mwt_udpipe_bytes();
    let bundle = make_facade_integrated_bundle(0, Some(tok_bytes.clone()));

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir();
    let bundle_path = dir.join(format!(
        "udpipe_facade_model_{}_{}.udpipe2",
        std::process::id(),
        nanos
    ));
    let tok_path = dir.join(format!(
        "udpipe_facade_model_{}_{}.udpipe",
        std::process::id(),
        nanos
    ));
    bundle.save(&bundle_path).unwrap();
    fs::write(&tok_path, &tok_bytes).unwrap();

    // Verify #[non_exhaustive] ModelLimits construction from external crate
    let limits = ModelLimits::new()
        .with_bundle(BundleLimits::new())
        .with_binary(BinaryLimits::default())
        .with_lzma(LzmaLimits::default());

    // 1. Auto-detect UDPipe Native Bundle v1 -> Pipeline -> Evaluator
    let model = Model::load_with_limits(&bundle_path, limits).unwrap();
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
    let conllu = pipeline.process("del sol . del rio .").unwrap();
    assert!(conllu.contains("1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n"));
    assert!(conllu.contains("3\tsol\tsol\tNOUN\tNC\tNumber=Sing\t"));

    let report = Evaluator::evaluate_conllu(&conllu, &conllu).unwrap();
    assert!((report.tokens.f1 - 1.0).abs() < 1e-9);
    assert!((report.words.f1 - 1.0).abs() < 1e-9);
    assert!((report.sentences.f1 - 1.0).abs() < 1e-9);
    assert!((report.all_tags.f1 - 1.0).abs() < 1e-9);
    assert!((report.las.f1 - 1.0).abs() < 1e-9);
    assert!((report.blex.f1 - 1.0).abs() < 1e-9);

    // 2. Auto-detect standalone .udpipe file -> tokenizer-only pipeline & Model error on tag/parse
    let tok_only = Model::load(&tok_path).unwrap();
    assert!(!tok_only.is_udpipe2());
    assert!(tok_only.has_tokenizer());
    let tok_pipe = Pipeline::new(
        &tok_only,
        "tokenize",
        Pipeline::NONE,
        Pipeline::NONE,
        "conllu",
    )
    .unwrap();
    let tok_out = tok_pipe.process("del sol.").unwrap();
    assert!(tok_out.contains("1-2\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n"));
    assert!(matches!(
        Pipeline::new(
            &tok_only,
            "tokenize",
            Pipeline::DEFAULT,
            Pipeline::NONE,
            "conllu"
        ),
        Err(UdpipeError::Model(_))
    ));
    assert!(matches!(
        Pipeline::new(
            &tok_only,
            "tokenize",
            Pipeline::NONE,
            Pipeline::DEFAULT,
            "conllu"
        ),
        Err(UdpipeError::Model(_))
    ));

    fs::remove_file(&bundle_path).unwrap();
    fs::remove_file(&tok_path).unwrap();
}

#[test]
fn facade_joint_batch_runs_wembeddings_once_and_multithreaded_pipeline_is_byte_deterministic() {
    let tok_bytes = make_facade_gru_mwt_udpipe_bytes();
    let bundle = make_facade_integrated_bundle(3, Some(tok_bytes));
    let provider = Arc::new(CountingProvider::new(3));

    let ud2 = Udpipe2Model::from_bundle(bundle)
        .unwrap()
        .with_wembedding_provider(Arc::clone(&provider) as Arc<dyn WEmbeddingProvider>);
    let model = Model::from_udpipe2(ud2);

    let pipeline = Pipeline::new(
        &model,
        "tokenize",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )
    .unwrap();

    // Multi-sentence document with joint tagging + parsing -> exactly 1 WEmbeddingProvider call
    let input = "del sol . del rio . sol del rio .";
    let baseline = pipeline.process(input).unwrap();
    assert_eq!(provider.calls(), 1);

    // 6 concurrent threads sharing &Model and &Pipeline must produce byte-identical outputs
    let thread_count = 6usize;
    let outputs: Vec<String> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(thread_count);
        for _ in 0..thread_count {
            handles.push(scope.spawn(|| pipeline.process(input).unwrap()));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(outputs.len(), thread_count);
    for out in &outputs {
        assert_eq!(out.as_bytes(), baseline.as_bytes());
    }
    assert_eq!(provider.calls(), 1 + thread_count);
}
