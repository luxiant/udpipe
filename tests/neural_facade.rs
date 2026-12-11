//! External crate integration tests for the `udpipe` neural facade (`neural-1`).

// DD:DQ-40 — Verify pure safe Rust f32 neural primitives from external crate boundary.
// DD:DQ-41 — Verify tensor, ops, Biaffine, and LSTM/GRU kernels via facade exports.
// DD:DQ-42 — Verify Chu-Liu-Edmonds MST decoding and RootConstraint modes via facade.
// DD:DQ-43 — Verify WEmbeddingProvider trait and all three built-in providers via facade.
// DD:DQ-44 — Verify top-level udpipe::neural re-exports, #[non_exhaustive] ergonomics, and Send + Sync.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use udpipe::neural::{
    BiRnnMerge, BiaffineArcWeights, BiaffineLabelWeights, GruWeights, LstmWeights, bi_gru, bi_lstm,
    biaffine_arc, biaffine_label, log_softmax_last_dim,
};
use udpipe::{
    HttpWEmbeddingConfig, HttpWEmbeddingProvider, MstOptions, MstResult, NoneProvider,
    PrecomputedProvider, RootConstraint, Tensor, UdpipeError, WEmbeddingBatch, WEmbeddingProvider,
    chu_liu_edmonds, chu_liu_edmonds_with_options,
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
        let mut buf = [0u8; 2048];
        let _ = stream.read(&mut buf).unwrap();
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet_stream\r\n\r\n",
            )
            .unwrap();
        stream.write_all(&server_payload).unwrap();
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
