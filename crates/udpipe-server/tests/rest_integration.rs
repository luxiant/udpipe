//! End-to-end loopback integration tests for `udpipe-resf-server` (`DQ-74`, `DQ-75`, `DQ-76`, `DQ-77`).
//!
//! Spins up real `127.0.0.1:0` servers backed by synthetic `.udpipe` GRU+MWT
//! tokenizer models and synthetic `UDPipe Native Bundle` v1 models built strictly
//! through the public `udpipe-resf` API.

// DD:DQ-5 — Verify single-batch annotation parity between REST /process and Pipeline::process.
// DD:DQ-74 — Verify ModelRegistry aliases/prefixes, UdpipeServer bounded pool, and graceful shutdown port release.
// DD:DQ-75 — Verify /models, /process, HTTP 400/404/405/413/415/503, OPTIONS/HEAD, CORS, and NFC billing header.
// DD:DQ-76 — Verify UdpipeClient encodings (MultipartFormData, FormUrlEncoded, QueryGet) and process_batched.
// DD:DQ-77 — Verify 8-thread std::thread::scope concurrent load byte-for-byte determinism.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use udpipe_resf::infra::container::{MultiwordSplitterSection, TokenizerSection, UdpipeContainer};
use udpipe_resf::infra::json::Udpipe2Manifest;
use udpipe_resf::neural::{BiaffineArcWeights, BiaffineLabelWeights, GruWeights, LstmWeights};
use udpipe_resf::{
    ConsistentFeatsTable, DatasetMappings, DenseWeights, FactorKind, GruTokenizer,
    GruTokenizerParams, InMemoryMorphoDictionary, Model, MorphoAnalysis, MultiwordSplitter,
    ParserWeights, Pipeline, RnnLayerWeights, TagHeadWeights, Tensor, Udpipe2Bundle,
    Udpipe2Weights, UdpipeError, generate_lemma_rule,
};
use udpipe_resf_server::{
    ClientConfig, DEFAULT_ACKNOWLEDGEMENTS_URL, ModelRegistry, ModelSpec, ProcessRequest,
    RequestEncoding, ServerConfig, ServerLimits, UdpipeClient, UdpipeServer,
};

fn build_synthetic_udpipe_tokenizer_bytes() -> Vec<u8> {
    let mut params = GruTokenizerParams::new(2, 2, 50, false, 16).unwrap();
    for j in 0..16 {
        params.gru_fwd.x_z.bias[j] = -10.0;
        params.gru_fwd.x.weights[j * 16 + j] = 2.0;
    }
    params.projection_fwd.bias = vec![1.0, 0.0, 0.0];
    params.projection_fwd.weights[16] = 5.0; // EOT from dim 0
    params.projection_fwd.weights[32 + 1] = 5.0; // EOS from dim 1
    let mut e_eos = vec![0.0_f32; 16];
    e_eos[1] = 1.0;
    params.embeddings.insert('.', e_eos);
    let gru = GruTokenizer::from_params(params).unwrap();
    let tok_section = TokenizerSection::Gru {
        version: 2,
        payload: gru.to_payload_bytes().unwrap(),
    };

    let mut full = BTreeMap::new();
    full.insert("del".to_string(), vec!["de".to_string(), "el".to_string()]);
    let splitter = MultiwordSplitter::new(2, full, BTreeMap::new()).unwrap();
    let mwt_section =
        MultiwordSplitterSection::new(2, splitter.to_payload_bytes().unwrap()).unwrap();

    let container =
        UdpipeContainer::new_tokenizer_only(3, Some(tok_section), Some(mwt_section)).unwrap();
    container.to_tokenizer_only_bytes().unwrap()
}

fn build_synthetic_bundle_bytes(with_parse: bool, tokenizer_bytes: Option<Vec<u8>>) -> Vec<u8> {
    let mut manifest = Udpipe2Manifest::new("synthetic-rest-model");
    manifest.we_dim = 4;
    manifest.cle_dim = 2; // 2 * 2 == 4 -> WE + CLE sum
    manifest.variant_dim = 0;
    manifest.rnn_cell = "LSTM".to_string();
    manifest.rnn_cell_dim = 4;
    manifest.rnn_layers = 1;
    manifest.rnn_layers_tagger = 0;
    manifest.rnn_layers_parser = usize::from(with_parse);
    manifest.tag_layers = 1;
    manifest.parse = with_parse;
    manifest.parser_layers = usize::from(with_parse);
    manifest.parser_deprel_dim = 3;
    manifest.single_root = true;

    let mut mappings = DatasetMappings::new(true);
    mappings.variants.get_or_insert("");
    for ch in [
        "p", "e", "s", "b", "ě", "ž", "í", "d", "l", "a", "h", "o", "j",
    ] {
        mappings.char_vocab.get_or_insert(ch);
    }
    for w in ["pes", "běží", "de", "el", "ahoj"] {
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

    let mut upos_bias = vec![0.0f32; num_upos];
    upos_bias[3] = 5.0; // NOUN
    let mut xpos_bias = vec![0.0f32; num_xpos];
    xpos_bias[3] = 5.0; // NNMS1
    let mut feats_bias = vec![0.0f32; num_feats];
    feats_bias[3] = 5.0; // Case=Nom
    let mut lemma_bias = vec![0.0f32; num_lemmas];
    lemma_bias[3] = 5.0; // identity rule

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

    if with_parse {
        let mut deprel_biaffine_w = vec![0.0f32; 3 * num_deprels * 3];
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
    }

    let bundle = Udpipe2Bundle::new(manifest, mappings, weights, tokenizer_bytes).unwrap();
    bundle.to_bytes().unwrap()
}

fn build_multi_model_registry() -> (Arc<ModelRegistry>, Model) {
    let tok_bytes = build_synthetic_udpipe_tokenizer_bytes();
    let full_bytes = build_synthetic_bundle_bytes(true, Some(tok_bytes.clone()));
    let tag_only_bytes = build_synthetic_bundle_bytes(false, None);

    let mut morpho = InMemoryMorphoDictionary::new();
    morpho.insert("pes", vec![MorphoAnalysis::new("pes", "NNMS1")]);

    let full_model_direct = Model::from_bytes(&full_bytes).unwrap();
    let full_u2 = full_model_direct
        .as_udpipe2()
        .unwrap()
        .clone()
        .with_morpho_dictionary(Arc::new(morpho.clone()))
        .unwrap();
    let full_model_with_morpho = Model::from_udpipe2(full_u2);

    let registry = ModelRegistry::builder()
        .add_model(
            ModelSpec::from_bytes("full-cs-2.0", full_bytes)
                .with_alias("cs")
                .with_acknowledgement("https://example.org/cs-pdt")
                .with_morpho_dictionary(Arc::new(morpho)),
        )
        .add_model(
            ModelSpec::from_bytes("tok-only-1.0", tok_bytes)
                .with_alias("tok")
                .with_acknowledgement("https://example.org/tok"),
        )
        .add_model(ModelSpec::from_bytes("tag-only-1.0", tag_only_bytes).with_alias("tagonly"))
        .default_model("cs")
        .build()
        .unwrap();

    (Arc::new(registry), full_model_with_morpho)
}

fn send_raw_http(addr: SocketAddr, request_bytes: &[u8]) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream.write_all(request_bytes).unwrap();
    stream.flush().unwrap();
    let _ = stream.shutdown(Shutdown::Write);

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let pos = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8(raw[..pos].to_vec()).unwrap();
    let body = raw[pos + 4..].to_vec();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head, body)
}

#[test]
fn end_to_end_models_process_encodings_batching_and_pipeline_parity() {
    let (registry, direct_full_model) = build_multi_model_registry();
    let server = UdpipeServer::bind(
        ServerConfig::new("127.0.0.1:0").with_worker_threads(4),
        registry,
    )
    .unwrap();
    let handle = server.spawn().unwrap();
    let base_url = handle.base_url();

    // 1. GET /models via UdpipeClient and raw JSON check (no acknowledgements key in /models)
    let client = UdpipeClient::new(ClientConfig::new(&base_url)).unwrap();
    let models_resp = client.list_models().unwrap();
    assert_eq!(models_resp.default_model, "full-cs-2.0");
    let keys: Vec<&str> = models_resp.models.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["full-cs-2.0", "tag-only-1.0", "tok-only-1.0"]);
    assert_eq!(
        models_resp.models["full-cs-2.0"],
        vec!["tokenizer", "tagger", "parser"]
    );
    assert_eq!(models_resp.models["tag-only-1.0"], vec!["tagger"]);
    assert_eq!(models_resp.models["tok-only-1.0"], vec!["tokenizer"]);
    assert_eq!(models_resp.descriptions().len(), 3);

    let (status, _head, body) = send_raw_http(
        handle.local_addr(),
        b"GET /models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(status, 200);
    let raw_models_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert!(raw_models_json.get("acknowledgements").is_none());

    // 2. Direct Pipeline::process baseline vs MultipartFormData, FormUrlEncoded, QueryGet
    let input_text = "pes be\u{030C}z\u{030C}i\u{0301}.\ndel pes."; // NFD combining marks -> NFC
    let nfc_text = udpipe_resf::infra::unicode::normalize_nfc(input_text);
    let pipeline = Pipeline::new(
        &direct_full_model,
        "tokenizer",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )
    .unwrap();
    let expected_conllu = pipeline.process(&nfc_text).unwrap();
    assert!(!expected_conllu.contains("# generator"));

    for encoding in [
        RequestEncoding::MultipartFormData,
        RequestEncoding::FormUrlEncoded,
        RequestEncoding::QueryGet,
    ] {
        let enc_client =
            UdpipeClient::new(ClientConfig::new(&base_url).with_encoding(encoding)).unwrap();

        // Test absent model (default), empty model="" (default), explicit alias ("cs"), and hyphen prefix ("full")
        for model_opt in [None, Some(""), Some("cs"), Some("full")] {
            let mut req = ProcessRequest::new(input_text)
                .with_tokenizer("")
                .with_tagger("")
                .with_parser("")
                .with_input("conllu") // tokenizer="" must take precedence over input!
                .with_output("conllu");
            if let Some(m) = model_opt {
                req = req.with_model(m);
            }
            let resp = enc_client.process(&req).unwrap();
            assert_eq!(resp.model, "full-cs-2.0");
            assert_eq!(
                resp.acknowledgements,
                vec![
                    DEFAULT_ACKNOWLEDGEMENTS_URL.to_string(),
                    "https://example.org/cs-pdt".to_string()
                ]
            );
            assert_eq!(resp.result, expected_conllu);
            assert!(resp.billing_input_nfc_len.unwrap() > 0);
        }
    }

    // 3. input=generic_tokenizer (with options) on tag-only-1.0 (which has no embedded tokenizer)
    let generic_req = ProcessRequest::new("pes běží.")
        .with_model("tagonly")
        .with_input("generic_tokenizer=ranges")
        .with_tagger("")
        .with_output("conllu");
    let generic_resp = client.process(&generic_req).unwrap();
    assert_eq!(generic_resp.model, "tag-only-1.0");
    assert_eq!(
        generic_resp.acknowledgements,
        vec![DEFAULT_ACKNOWLEDGEMENTS_URL.to_string()]
    );
    assert!(generic_resp.result.contains("TokenRange="));
    assert!(generic_resp.result.contains("\tNOUN\t"));

    // 4. process_batched: max_chunk_bytes == 0 rejected, greedy merge + oversized single block preserved
    let batch_text = "pes.\n\nběží.\n\nahoj pes běží velmi rychle.\n";
    let batch_req = ProcessRequest::new(batch_text)
        .with_model("cs")
        .with_tokenizer("")
        .with_tagger("")
        .with_parser("");
    assert!(matches!(
        client.process_batched(&batch_req, 0),
        Err(UdpipeError::InvalidOption(_))
    ));
    let single_resp = client.process(&batch_req).unwrap();
    let batched_resp = client.process_batched(&batch_req, 12).unwrap();
    assert_eq!(batched_resp.model, single_resp.model);
    assert_eq!(batched_resp.acknowledgements, single_resp.acknowledgements);
    assert_eq!(
        batched_resp.billing_input_nfc_len,
        single_resp.billing_input_nfc_len
    );
    // Token/annotation rows match across single vs chunked requests (including the oversized 3rd paragraph).
    fn token_lines(s: &str) -> Vec<&str> {
        s.lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect()
    }
    assert_eq!(
        token_lines(&batched_resp.result),
        token_lines(&single_resp.result)
    );

    // Pre-tokenized CoNLL-U batching is 100% byte-identical to single-shot /process.
    let conllu_batch_req = ProcessRequest::new(&single_resp.result)
        .with_model("cs")
        .with_input("conllu")
        .with_tagger("")
        .with_parser("");
    let conllu_single = client.process(&conllu_batch_req).unwrap();
    let conllu_batched = client.process_batched(&conllu_batch_req, 120).unwrap();
    assert_eq!(conllu_batched.result, conllu_single.result);
    assert_eq!(
        conllu_batched.billing_input_nfc_len,
        conllu_single.billing_input_nfc_len
    );

    // 5. Shutdown and verify port release by immediately rebinding the same local_addr
    let bound_addr = handle.local_addr();
    handle.shutdown().unwrap();
    let rebound = TcpListener::bind(bound_addr).unwrap();
    drop(rebound);
}

#[test]
fn verifies_http_error_statuses_cors_options_head_and_queue_saturation_503() {
    let (registry, _) = build_multi_model_registry();
    let server = UdpipeServer::bind(
        ServerConfig::new("127.0.0.1:0")
            .with_worker_threads(2)
            .with_limits(
                ServerLimits::new()
                    .with_max_header_bytes(512)
                    .with_max_body_bytes(256)
                    .with_max_sentence_words(Some(3)),
            ),
        Arc::clone(&registry),
    )
    .unwrap();
    let handle = server.spawn().unwrap();
    let addr = handle.local_addr();

    let assert_plain_error = |status: u16, head: &str, expected: u16| {
        assert_eq!(status, expected, "headers:\n{head}");
        assert!(head.contains("Content-Type: text/plain; charset=utf-8"));
        assert!(head.contains("Access-Control-Allow-Origin: *"));
        assert!(head.contains("Connection: close"));
    };

    // 404: unknown route and /weblicht/*
    let (st, head, _) = send_raw_http(addr, b"GET /unknown HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_plain_error(st, &head, 404);
    let (st, head, _) = send_raw_http(addr, b"GET /weblicht/tokenize HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_plain_error(st, &head, 404);

    // 405: POST /models and PUT /process with exact Allow headers
    let (st, head, _) = send_raw_http(addr, b"POST /models HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_plain_error(st, &head, 405);
    assert!(head.contains("Allow: GET, HEAD, OPTIONS"));

    let (st, head, _) = send_raw_http(addr, b"PUT /process HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_plain_error(st, &head, 405);
    assert!(head.contains("Allow: GET, POST, HEAD, OPTIONS"));

    // OPTIONS CORS preflight -> 204
    let (st, head, body) = send_raw_http(addr, b"OPTIONS /process HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(st, 204);
    assert!(body.is_empty());
    assert!(head.contains("Access-Control-Allow-Origin: *"));
    assert!(head.contains("Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS"));
    assert!(head.contains("Access-Control-Allow-Headers: Content-Type"));

    // HEAD /models and HEAD /process -> 200 with Content-Length and empty body
    let (st_get, head_get, body_get) =
        send_raw_http(addr, b"GET /models HTTP/1.1\r\nHost: x\r\n\r\n");
    let (st_head, head_head, body_head) =
        send_raw_http(addr, b"HEAD /models HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_eq!(st_get, 200);
    assert_eq!(st_head, 200);
    assert!(body_head.is_empty());
    assert!(head_get.contains(&format!("Content-Length: {}", body_get.len())));
    assert!(head_head.contains(&format!("Content-Length: {}", body_get.len())));

    // 400: missing data, unknown model, unsupported capability, non-empty tagger opt, sentence too long
    for path in [
        "/process?model=cs",
        "/process?model=does-not-exist&data=hi",
        "/process?model=tok&tagger=&tokenizer=&data=pes",
        "/process?model=tagonly&parser=&input=horizontal&data=pes",
        "/process?model=tagonly&tokenizer=&data=pes",
        "/process?model=cs&tagger=badopt=1&input=horizontal&data=pes",
        "/process?model=cs&input=horizontal&data=one+two+three+four",
        "/process?model=cs&input=bogus_format&data=pes",
    ] {
        let req = format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n");
        let (st, head, _) = send_raw_http(addr, req.as_bytes());
        assert_plain_error(st, &head, 400);
    }

    // 413: header limit and body limit
    let huge_hdr = format!("GET /models HTTP/1.1\r\nX-Pad: {}\r\n\r\n", "a".repeat(600));
    let (st, head, _) = send_raw_http(addr, huge_hdr.as_bytes());
    assert_plain_error(st, &head, 413);

    let huge_body = format!(
        "POST /process HTTP/1.1\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: 300\r\n\r\n{}",
        "a".repeat(300)
    );
    let (st, head, _) = send_raw_http(addr, huge_body.as_bytes());
    assert_plain_error(st, &head, 413);

    // 415: Content-Encoding: gzip, unsupported POST Content-Type, unsupported multipart Content-Transfer-Encoding
    let (st, head, _) = send_raw_http(
        addr,
        b"POST /process HTTP/1.1\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\n\r\nhi",
    );
    assert_plain_error(st, &head, 415);

    let (st, head, _) = send_raw_http(
        addr,
        b"POST /process HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert_plain_error(st, &head, 415);

    let mp_bad_cte = "--B\r\nContent-Disposition: form-data; name=\"data\"\r\nContent-Transfer-Encoding: base64\r\n\r\ncGVz\r\n--B--\r\n";
    let mp_req = format!(
        "POST /process HTTP/1.1\r\nContent-Type: multipart/form-data; boundary=B\r\nContent-Length: {}\r\n\r\n{mp_bad_cte}",
        mp_bad_cte.len()
    );
    let (st, head, _) = send_raw_http(addr, mp_req.as_bytes());
    assert_plain_error(st, &head, 415);

    handle.shutdown().unwrap();

    // 503: Bounded queue saturation with 1 worker + max_queued_connections = 1
    let sat_server = UdpipeServer::bind(
        ServerConfig::new("127.0.0.1:0")
            .with_worker_threads(1)
            .with_limits(
                ServerLimits::new()
                    .with_max_queued_connections(1)
                    .with_read_timeout(Some(Duration::from_millis(800))),
            ),
        registry,
    )
    .unwrap();
    let sat_handle = sat_server.spawn().unwrap();
    let sat_addr = sat_handle.local_addr();

    // Hold worker 1 busy with an incomplete request (headers not finished)
    let mut blocker1 = TcpStream::connect_timeout(&sat_addr, Duration::from_secs(2)).unwrap();
    blocker1
        .write_all(b"GET /models HTTP/1.1\r\nHost: x")
        .unwrap();
    thread::sleep(Duration::from_millis(50));

    // Occupy the single queue slot
    let mut blocker2 = TcpStream::connect_timeout(&sat_addr, Duration::from_secs(2)).unwrap();
    blocker2
        .write_all(b"GET /models HTTP/1.1\r\nHost: x")
        .unwrap();
    thread::sleep(Duration::from_millis(50));

    // Third connection must immediately receive 503 Service Unavailable
    let (st_503, head_503, _) = send_raw_http(sat_addr, b"GET /models HTTP/1.1\r\nHost: x\r\n\r\n");
    assert_plain_error(st_503, &head_503, 503);

    drop(blocker1);
    drop(blocker2);
    sat_handle.shutdown().unwrap();
}

#[test]
fn multithreaded_concurrent_load_is_byte_deterministic() {
    let (registry, _) = build_multi_model_registry();
    let server = UdpipeServer::bind(
        ServerConfig::new("127.0.0.1:0").with_worker_threads(4),
        registry,
    )
    .unwrap();
    let handle = server.spawn().unwrap();
    let base_url = handle.base_url();

    // Compute single-threaded baseline outputs across mixed models & requests.
    let baseline_client = UdpipeClient::new(ClientConfig::new(&base_url)).unwrap();
    let workloads = vec![
        (
            RequestEncoding::MultipartFormData,
            ProcessRequest::new("pes běží.\ndel pes.")
                .with_model("cs")
                .with_tokenizer("")
                .with_tagger("")
                .with_parser(""),
        ),
        (
            RequestEncoding::FormUrlEncoded,
            ProcessRequest::new("del pes.")
                .with_model("tok")
                .with_tokenizer(""),
        ),
        (
            RequestEncoding::QueryGet,
            ProcessRequest::new("pes běží.")
                .with_model("tagonly")
                .with_input("generic_tokenizer")
                .with_tagger(""),
        ),
    ];

    let baselines: Vec<_> = workloads
        .iter()
        .map(|(_, req)| baseline_client.process(req).unwrap())
        .collect();

    // Run 8 concurrent client threads x 9 mixed requests each = 72 requests.
    thread::scope(|scope| {
        for tid in 0..8usize {
            let url = &base_url;
            let workloads_ref = &workloads;
            let baselines_ref = &baselines;
            scope.spawn(move || {
                for iter in 0..9usize {
                    let idx = (tid + iter) % workloads_ref.len();
                    let (encoding, ref req) = workloads_ref[idx];
                    let client =
                        UdpipeClient::new(ClientConfig::new(url).with_encoding(encoding)).unwrap();
                    let resp = client.process(req).unwrap();
                    assert_eq!(resp, baselines_ref[idx]);
                }
            });
        }
    });

    handle.shutdown().unwrap();
}
