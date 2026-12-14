//! Subprocess integration tests for the unified `udpipe-resf` CLI binary.

// DD:DQ-80 — Verify run, detokenize, evaluate, serve, client, and exit codes (0/1/2) via CARGO_BIN_EXE_udpipe.
// DD:DQ-81 — Verify train (tokenizer, udpipe2, full), convert, and train-disabled rebuild guidance.
// DD:DQ-83 — Run end-to-end CLI subprocess tests across both default and train-enabled builds.
// DD:DQ-85 — Execute subprocess integration tests against CARGO_BIN_EXE_udpipe-resf.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use udpipe_resf::infra::container::{
    MULTIWORD_SPLITTER_VERSION_MAX, MultiwordSplitterSection, TokenizerSection, UDPIPE_VERSION_MAX,
    UdpipeContainer,
};
use udpipe_resf::neural::{BiaffineArcWeights, BiaffineLabelWeights, GruWeights};
use udpipe_resf::{
    Dataset, DatasetOptions, DenseWeights, FactorKind, MultiwordSplitter, ParserWeights,
    RnnLayerWeights, Sentence, TagHeadWeights, Tensor, TokenMisc, Udpipe2Bundle, Udpipe2Manifest,
    Udpipe2Weights,
};

const BIN: &str = env!("CARGO_BIN_EXE_udpipe-resf");

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = env::temp_dir().join(format!(
            "udpipe_cli_integ_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn run_bin(args: &[&str], stdin_data: Option<&str>) -> Output {
    let mut cmd = Command::new(BIN);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn udpipe binary");
    if let Some(data) = stdin_data {
        let mut stdin = child.stdin.take().expect("piped stdin");
        let _ = stdin.write_all(data.as_bytes());
    }
    child.wait_with_output().expect("wait udpipe binary")
}

fn build_generic_udpipe_bytes() -> Vec<u8> {
    let empty_mwt = MultiwordSplitter::new(
        MULTIWORD_SPLITTER_VERSION_MAX,
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .unwrap();
    let container = UdpipeContainer::new_tokenizer_only(
        UDPIPE_VERSION_MAX,
        Some(TokenizerSection::Generic { version: 2 }),
        Some(
            MultiwordSplitterSection::new(
                empty_mwt.version(),
                empty_mwt.to_payload_bytes().unwrap(),
            )
            .unwrap(),
        ),
    )
    .unwrap();
    container.to_tokenizer_only_bytes().unwrap()
}

fn build_synthetic_bundle_bytes() -> Vec<u8> {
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
    s1.set_head(1, Some(2), "nsubj").unwrap();
    s1.set_head(2, Some(0), "root").unwrap();
    s1.set_head(3, Some(2), "punct").unwrap();

    let ds_opts = DatasetOptions::new().with_min_form_frequency(1);
    let ds = Dataset::from_sentences(&[s1], None, &ds_opts).unwrap();
    let mappings = ds.mappings().clone();

    let mut manifest = Udpipe2Manifest::new("synth-cli");
    manifest.we_dim = 4;
    manifest.cle_dim = 0;
    manifest.rnn_cell = "GRU".to_string();
    manifest.rnn_cell_dim = 4;
    manifest.rnn_layers = 1;
    manifest.rnn_layers_tagger = 0;
    manifest.rnn_layers_parser = 0;
    manifest.tag_layers = 0;
    manifest.parser_layers = 0;
    manifest.parser_deprel_dim = 3;
    manifest.tags = "UPOS,XPOS,FEATS,LEMMAS".to_string();
    manifest.parse = true;
    manifest.single_root = true;
    manifest.wembedding_model.clear();

    let num_words = mappings.factor_vocab(FactorKind::Forms).unwrap().len();
    let word_emb = Tensor::zeros(vec![num_words, 4]).unwrap();

    let make_gru = |in_dim: usize, h: usize| -> GruWeights {
        GruWeights::new(
            in_dim,
            h,
            Tensor::zeros(vec![in_dim + h, 2 * h]).unwrap(),
            Tensor::zeros(vec![2 * h]).unwrap(),
            Tensor::zeros(vec![in_dim + h, h]).unwrap(),
            Tensor::zeros(vec![h]).unwrap(),
        )
        .unwrap()
    };
    let shared = vec![RnnLayerWeights::Gru {
        fwd: make_gru(4, 4),
        bwd: make_gru(4, 4),
    }];

    let mut weights = Udpipe2Weights::new()
        .with_word_embeddings(word_emb)
        .with_shared_rnn(shared);

    for kind in [
        FactorKind::Upos,
        FactorKind::Xpos,
        FactorKind::Feats,
        FactorKind::Lemmas,
    ] {
        let vocab_len = mappings.factor_vocab(kind).unwrap().len();
        let mut bias = vec![0.0f32; vocab_len];
        if vocab_len > 3 {
            bias[3] = 2.0;
        }
        let out_dense = DenseWeights::new(
            Tensor::zeros(vec![4, vocab_len]).unwrap(),
            Tensor::from_vec(vec![vocab_len], bias).unwrap(),
        )
        .unwrap();
        weights = weights.with_tag_head(kind, TagHeadWeights::new(Vec::new(), out_dense));
    }

    let num_deprels = mappings.factor_vocab(FactorKind::Deprel).unwrap().len();
    let parser = ParserWeights::new(
        None,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        BiaffineArcWeights::zeros(4).unwrap(),
        vec![
            DenseWeights::new(
                Tensor::zeros(vec![4, 3]).unwrap(),
                Tensor::zeros(vec![3]).unwrap(),
            )
            .unwrap(),
        ],
        vec![
            DenseWeights::new(
                Tensor::zeros(vec![4, 3]).unwrap(),
                Tensor::zeros(vec![3]).unwrap(),
            )
            .unwrap(),
        ],
        BiaffineLabelWeights::new(
            num_deprels,
            Tensor::zeros(vec![3]).unwrap(),
            Tensor::zeros(vec![3]).unwrap(),
            Tensor::zeros(vec![3, num_deprels * 3]).unwrap(),
        )
        .unwrap(),
    );
    weights = weights.with_parser(parser);

    let tok_bytes = build_generic_udpipe_bytes();
    let bundle = Udpipe2Bundle::new(manifest, mappings, weights, Some(tok_bytes)).unwrap();
    bundle.to_bytes().unwrap()
}

#[test]
fn cli_help_version_and_error_exit_codes() {
    let help = run_bin(&["--help"], None);
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("SUBCOMMANDS:"));

    let version = run_bin(&["--version"], None);
    assert_eq!(version.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&version.stdout).starts_with("udpipe-resf "));

    let bad_cmd = run_bin(&["does-not-exist"], None);
    assert_eq!(bad_cmd.status.code(), Some(2));

    let bad_flag = run_bin(&["run", "--bogus-flag", "model.udpipe"], None);
    assert_eq!(bad_flag.status.code(), Some(2));

    // stdin + --outfile {} must fail with exit code 2
    let stdin_tpl = run_bin(
        &["run", "--outfile", "out/{}.conllu", "model.udpipe"],
        Some("hi"),
    );
    assert_eq!(stdin_tpl.status.code(), Some(2));

    // explicit '-' + --outfile {} must fail with exit code 2
    let dash_tpl = run_bin(
        &["run", "--outfile", "out/{}.conllu", "model.udpipe", "-"],
        Some("hi"),
    );
    assert_eq!(dash_tpl.status.code(), Some(2));

    // TokenizerOnly model + UDPipe 2 option must fail with exit code 1 (UdpipeError::Config)
    let tmp = TempDirGuard::new("tok_only_err");
    let tok_path = tmp.path().join("tok.udpipe");
    fs::write(&tok_path, build_generic_udpipe_bytes()).unwrap();
    let tok_str = tok_path.to_string_lossy().into_owned();
    let cfg_err = run_bin(&["run", "--no-single-root", &tok_str], Some("Hello.\n"));
    assert_eq!(cfg_err.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&cfg_err.stderr).contains("tokenizer-only"));
}

#[test]
fn cli_run_detokenize_and_evaluate_end_to_end() {
    let tmp = TempDirGuard::new("run_detok_eval");
    let bundle_path = tmp.path().join("model.udpipe2");
    fs::write(&bundle_path, build_synthetic_bundle_bytes()).unwrap();
    let bundle_str = bundle_path.to_string_lossy().into_owned();

    // 1. Run via stdin with --tokenize --tag --parse
    let stdin_out = run_bin(
        &["run", "--tokenize", "--tag", "--parse", &bundle_str],
        Some("Dogs run.\n"),
    );
    assert_eq!(
        stdin_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&stdin_out.stderr)
    );
    let conllu = String::from_utf8(stdin_out.stdout).unwrap();
    assert!(conllu.contains("1\tDogs\t"));
    assert!(conllu.contains("2\trun\t"));

    // 2. Multi-file + --outfile {} including a leading-dot file (.hidden)
    let in1 = tmp.path().join("alpha.txt");
    let in2 = tmp.path().join(".hidden");
    let out_dir = tmp.path().join("outs");
    fs::create_dir_all(&out_dir).unwrap();
    fs::write(&in1, "Dogs run.\n\nDogs run.\n").unwrap();
    fs::write(&in2, "Dogs run.\n").unwrap();
    let tpl = format!("{}/{{}}.conllu", out_dir.display());
    let multi = run_bin(
        &[
            "run",
            "--input=generic_tokenizer",
            "--tag",
            "--parse",
            "--immediate",
            "--outfile",
            &tpl,
            &bundle_str,
            in1.to_str().unwrap(),
            in2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        multi.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&multi.stderr)
    );
    let alpha_out = fs::read_to_string(out_dir.join("alpha.conllu")).unwrap();
    let hidden_out = fs::read_to_string(out_dir.join(".hidden.conllu")).unwrap();
    assert!(alpha_out.contains("# sent_id = 2"));
    assert!(hidden_out.contains("1\tDogs\t"));

    // 3. All 6 output formats on passthrough (no --tokenize/--tag/--parse)
    for fmt in [
        "conllu",
        "epe",
        "matxin",
        "horizontal",
        "plaintext",
        "vertical",
    ] {
        let fmt_out = run_bin(&["run", "--output", fmt, &bundle_str], Some(&conllu));
        assert_eq!(
            fmt_out.status.code(),
            Some(0),
            "format {fmt} failed: {}",
            String::from_utf8_lossy(&fmt_out.stderr)
        );
        assert!(
            !fmt_out.stdout.is_empty(),
            "format {fmt} produced empty output"
        );
    }

    // 4. Detokenize restores SpaceAfter=No before '.'
    let raw_ref = tmp.path().join("ref.txt");
    fs::write(&raw_ref, "Dogs run. Dogs run. Dogs run.\n").unwrap();
    let spaced_conllu = "\
# sent_id = 1
# text = Dogs run .
1\tDogs\tdog\tNOUN\tNNS\t_\t2\tnsubj\t_\t_
2\trun\trun\tVERB\tVBP\t_\t0\troot\t_\t_
3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_

";
    let detok_out = run_bin(
        &["detokenize", raw_ref.to_str().unwrap()],
        Some(spaced_conllu),
    );
    assert_eq!(
        detok_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&detok_out.stderr)
    );
    let detok_text = String::from_utf8(detok_out.stdout).unwrap();
    assert!(detok_text.contains("2\trun\tdog") || detok_text.contains("SpaceAfter=No"));

    // 5. Evaluate: file vs file, counts mode (-c), and '-' stdin
    let gold_path = tmp.path().join("gold.conllu");
    fs::write(&gold_path, &conllu).unwrap();

    let eval_file = run_bin(
        &[
            "evaluate",
            gold_path.to_str().unwrap(),
            gold_path.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(eval_file.status.code(), Some(0));
    let eval_table = String::from_utf8(eval_file.stdout).unwrap();
    assert!(eval_table.contains("Tokens"));
    assert!(eval_table.contains("BLEX"));
    assert!(eval_table.contains("100.00"));

    let eval_counts = run_bin(
        &["evaluate", "-c", gold_path.to_str().unwrap(), "-"],
        Some(&conllu),
    );
    assert_eq!(
        eval_counts.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&eval_counts.stderr)
    );
    let counts_table = String::from_utf8(eval_counts.stdout).unwrap();
    assert!(counts_table.contains("Correct"));
    assert!(counts_table.contains("Predicted"));
}

#[test]
fn cli_serve_and_client_loopback_end_to_end() {
    let tmp = TempDirGuard::new("serve_client");
    let bundle_path = tmp.path().join("en.udpipe2");
    fs::write(&bundle_path, build_synthetic_bundle_bytes()).unwrap();
    let model_spec = format!(
        "english-ewt:en={}|https://example.org/en",
        bundle_path.display()
    );

    let mut server_cmd = Command::new(BIN);
    server_cmd
        .args([
            "serve",
            "--bind",
            "127.0.0.1:0",
            "--threads",
            "2",
            "--default-model",
            "en",
            "--model",
            &model_spec,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut guard = ChildGuard(server_cmd.spawn().expect("spawn udpipe serve"));
    let stderr = guard.0.stderr.take().expect("piped stderr");
    let mut reader = BufReader::new(stderr);
    let mut banner = String::new();
    reader.read_line(&mut banner).expect("read server banner");

    let start = banner
        .find("http://")
        .unwrap_or_else(|| panic!("expected http:// in banner, got: {banner:?}"));
    let service_url = banner[start..]
        .split_whitespace()
        .next()
        .expect("url token")
        .to_string();

    // 1. --list-models
    let list_out = run_bin(
        &["client", "--service", &service_url, "--list-models"],
        None,
    );
    assert_eq!(
        list_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let list_text = String::from_utf8(list_out.stdout).unwrap();
    assert!(list_text.contains("english-ewt\ttokenizer,tagger,parser"));
    assert!(list_text.contains("Default model: english-ewt"));

    // 2. /process via multipart, urlencoded, get, and chunked batching
    let direct_run = run_bin(
        &[
            "run",
            "--tokenize",
            "--tag",
            "--parse",
            bundle_path.to_str().unwrap(),
        ],
        Some("Dogs run.\n"),
    );
    assert_eq!(direct_run.status.code(), Some(0));
    let expected = String::from_utf8(direct_run.stdout).unwrap();

    for enc in ["multipart", "urlencoded", "get"] {
        let client_out = run_bin(
            &[
                "client",
                "--service",
                &service_url,
                "--model",
                "en",
                "--tokenize",
                "--tag",
                "--parse",
                "--encoding",
                enc,
            ],
            Some("Dogs run.\n"),
        );
        assert_eq!(
            client_out.status.code(),
            Some(0),
            "encoding {enc} stderr: {}",
            String::from_utf8_lossy(&client_out.stderr)
        );
        let got = String::from_utf8(client_out.stdout).unwrap();
        assert_eq!(got, expected, "client output mismatch for encoding {enc}");
    }

    let batched_out = run_bin(
        &[
            "client",
            "--service",
            &service_url,
            "--tokenize",
            "--tag",
            "--parse",
            "--chunk-bytes",
            "64",
        ],
        Some("Dogs run.\n\nDogs run.\n"),
    );
    assert_eq!(batched_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&batched_out.stdout).contains("1\tDogs\t"));
}

#[cfg(not(feature = "train"))]
#[test]
fn cli_train_and_convert_guide_rebuild_when_train_feature_disabled() {
    let train_out = run_bin(&["train"], None);
    assert_eq!(train_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&train_out.stderr).contains("--features train"));

    let conv_out = run_bin(&["convert"], None);
    assert_eq!(conv_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&conv_out.stderr).contains("--features train"));
}

#[cfg(feature = "train")]
#[test]
fn cli_train_all_modes_and_convert_end_to_end() {
    let tmp = TempDirGuard::new("train_convert_e2e");
    let train_conllu = tmp.path().join("train.conllu");
    let dev_conllu = tmp.path().join("dev.conllu");

    let mut corpus = String::new();
    for idx in 1..=6 {
        let (subj, verb) = if idx % 2 == 1 {
            ("Dogs", "run")
        } else {
            ("Cats", "sleep")
        };
        corpus.push_str(&format!(
            "# sent_id = {idx}\n\
             # text = {subj} {verb}.\n\
             1\t{subj}\t{}\tNOUN\tNNS\tNumber=Plur\t2\tnsubj\t_\t_\n\
             2\t{verb}\t{verb}\tVERB\tVBP\tTense=Pres\t0\troot\t_\tSpaceAfter=No\n\
             3\t.\t.\tPUNCT\t.\t_\t2\tpunct\t_\t_\n\n",
            subj.to_ascii_lowercase().trim_end_matches('s')
        ));
    }
    fs::write(&train_conllu, &corpus).unwrap();
    fs::write(&dev_conllu, &corpus).unwrap();

    // 1. udpipe train tokenizer -> udpipe run --tokenize
    let tok_out_path = tmp.path().join("tok.udpipe");
    let train_tok = run_bin(
        &[
            "train",
            "tokenizer",
            "--train",
            train_conllu.to_str().unwrap(),
            "--output",
            tok_out_path.to_str().unwrap(),
            "--dimension",
            "16",
            "--segment-size",
            "12",
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--instances-per-epoch",
            "8",
            "--dropout",
            "0.0",
            "--seed",
            "7",
            "--device",
            "cpu",
            "--no-early-stopping",
        ],
        None,
    );
    assert_eq!(
        train_tok.status.code(),
        Some(0),
        "train tokenizer stderr: {}",
        String::from_utf8_lossy(&train_tok.stderr)
    );
    let tok_run = run_bin(
        &["run", "--tokenize", tok_out_path.to_str().unwrap()],
        Some("Dogs run.\n"),
    );
    assert_eq!(tok_run.status.code(), Some(0));
    assert!(!tok_run.stdout.is_empty());

    // 2. udpipe train udpipe2 -> udpipe run -> udpipe evaluate
    let u2_out_path = tmp.path().join("u2.udpipe2");
    let train_u2 = run_bin(
        &[
            "train",
            "udpipe2",
            "--train",
            train_conllu.to_str().unwrap(),
            "--dev",
            dev_conllu.to_str().unwrap(),
            "--output",
            u2_out_path.to_str().unwrap(),
            "--tokenizer-file",
            tok_out_path.to_str().unwrap(),
            "--we-dim",
            "8",
            "--cle-dim",
            "4",
            "--rnn-cell",
            "GRU",
            "--rnn-cell-dim",
            "8",
            "--rnn-layers",
            "1",
            "--rnn-layers-parser",
            "0",
            "--tag-layers",
            "0",
            "--parser-layers",
            "0",
            "--parser-deprel-dim",
            "4",
            "--epochs",
            "2:1e-2",
            "--batch-size",
            "4",
            "--min-epoch-batches",
            "1",
            "--dropout",
            "0.0",
            "--word-dropout",
            "0.0",
            "--min-form-frequency",
            "1",
            "--consistent-feats",
            "corpus",
            "--device",
            "cpu",
            "--no-early-stopping",
        ],
        None,
    );
    assert_eq!(
        train_u2.status.code(),
        Some(0),
        "train udpipe2 stderr: {}",
        String::from_utf8_lossy(&train_u2.stderr)
    );
    let u2_pred = run_bin(
        &["run", "--tag", "--parse", u2_out_path.to_str().unwrap()],
        Some(&corpus),
    );
    assert_eq!(u2_pred.status.code(), Some(0));
    let u2_pred_str = String::from_utf8(u2_pred.stdout).unwrap();
    let eval_u2 = run_bin(
        &["evaluate", dev_conllu.to_str().unwrap(), "-"],
        Some(&u2_pred_str),
    );
    assert_eq!(eval_u2.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&eval_u2.stdout).contains("LAS"));

    // 3. udpipe train full -> udpipe run
    let full_out_path = tmp.path().join("full.udpipe2");
    let train_full = run_bin(
        &[
            "train",
            "full",
            "--train",
            train_conllu.to_str().unwrap(),
            "--output",
            full_out_path.to_str().unwrap(),
            "--tokenizer-mode",
            "generic",
            "--we-dim",
            "8",
            "--cle-dim",
            "0",
            "--rnn-cell",
            "GRU",
            "--rnn-cell-dim",
            "8",
            "--rnn-layers",
            "1",
            "--rnn-layers-parser",
            "0",
            "--tag-layers",
            "0",
            "--parser-layers",
            "0",
            "--parser-deprel-dim",
            "4",
            "--epochs",
            "2:1e-2",
            "--batch-size",
            "4",
            "--min-epoch-batches",
            "1",
            "--dropout",
            "0.0",
            "--word-dropout",
            "0.0",
            "--min-form-frequency",
            "1",
            "--device",
            "cpu",
            "--no-early-stopping",
        ],
        None,
    );
    assert_eq!(
        train_full.status.code(),
        Some(0),
        "train full stderr: {}",
        String::from_utf8_lossy(&train_full.stderr)
    );
    let full_run = run_bin(
        &[
            "run",
            "--tokenize",
            "--tag",
            "--parse",
            full_out_path.to_str().unwrap(),
        ],
        Some("Dogs run.\n"),
    );
    assert_eq!(full_run.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&full_run.stdout).contains("1\tDogs\t"));

    // 4. udpipe convert (--npz + --mappings-json) -> udpipe run -> udpipe evaluate
    let legacy_dir = tmp.path().join("legacy");
    fs::create_dir_all(&legacy_dir).unwrap();
    let full_bundle = Udpipe2Bundle::load(&full_out_path).unwrap();
    let opt_json = udpipe_resf::infra::json::to_json_pretty(full_bundle.manifest()).unwrap();
    fs::write(legacy_dir.join("options.json"), opt_json).unwrap();
    let map_json_path = legacy_dir.join("mappings.json");
    fs::write(
        &map_json_path,
        full_bundle.mappings().to_json_string().unwrap(),
    )
    .unwrap();
    fs::write(legacy_dir.join("tok.udpipe"), build_generic_udpipe_bytes()).unwrap();

    let npz_path = legacy_dir.join("weights.npz");
    let npz_bytes = build_tf_npz_from_simple_bundle(&full_bundle);
    fs::write(&npz_path, npz_bytes).unwrap();

    let converted_path = tmp.path().join("converted.udpipe2");
    let conv_out = run_bin(
        &[
            "convert",
            "--input-dir",
            legacy_dir.to_str().unwrap(),
            "--npz",
            npz_path.to_str().unwrap(),
            "--mappings-json",
            map_json_path.to_str().unwrap(),
            "--output",
            converted_path.to_str().unwrap(),
            "--strict-vars",
        ],
        None,
    );
    assert_eq!(
        conv_out.status.code(),
        Some(0),
        "convert stderr: {}",
        String::from_utf8_lossy(&conv_out.stderr)
    );
    assert!(String::from_utf8_lossy(&conv_out.stderr).contains("converted UDPipe 2 model"));

    let conv_run = run_bin(
        &[
            "run",
            "--tokenize",
            "--tag",
            "--parse",
            converted_path.to_str().unwrap(),
        ],
        Some("Dogs run.\n"),
    );
    assert_eq!(conv_run.status.code(), Some(0));
    assert_eq!(conv_run.stdout, full_run.stdout);
}

#[cfg(feature = "train")]
fn build_tf_npz_from_simple_bundle(bundle: &Udpipe2Bundle) -> Vec<u8> {
    let w = bundle.weights();
    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();

    if let Some(we) = &w.word_embeddings {
        entries.push(("word_embeddings.npy".to_string(), encode_npy_f32(we)));
    }
    for (i, layer) in w.shared_rnn.iter().enumerate() {
        if let RnnLayerWeights::Gru { fwd, bwd } = layer {
            for (dir, cell) in [("fw", fwd), ("bw", bwd)] {
                let p = format!("word-level-rnn-{i}/{dir}/gru_cell");
                entries.push((
                    format!("{p}/gates/kernel.npy"),
                    encode_npy_f32(cell.gates_kernel()),
                ));
                entries.push((
                    format!("{p}/gates/bias.npy"),
                    encode_npy_f32(cell.gates_bias()),
                ));
                entries.push((
                    format!("{p}/candidate/kernel.npy"),
                    encode_npy_f32(cell.candidate_kernel()),
                ));
                entries.push((
                    format!("{p}/candidate/bias.npy"),
                    encode_npy_f32(cell.candidate_bias()),
                ));
            }
        }
    }

    let mut dense_idx = 0usize;
    let next_dense = |idx: &mut usize| -> String {
        let s = if *idx == 0 {
            "dense".to_string()
        } else {
            format!("dense_{}", *idx)
        };
        *idx += 1;
        s
    };

    for tag_name in bundle.manifest().tag_list() {
        let kind = match tag_name {
            "UPOS" => FactorKind::Upos,
            "XPOS" => FactorKind::Xpos,
            "FEATS" => FactorKind::Feats,
            "LEMMAS" => FactorKind::Lemmas,
            other => panic!("unexpected tag {other}"),
        };
        let head = &w.tag_heads[&kind];
        let scope = next_dense(&mut dense_idx);
        entries.push((
            format!("{scope}/kernel.npy"),
            encode_npy_f32(head.output.kernel()),
        ));
        entries.push((
            format!("{scope}/bias.npy"),
            encode_npy_f32(head.output.bias()),
        ));
    }

    if let Some(parser) = &w.parser {
        entries.push((
            "head_biaffine.npy".to_string(),
            encode_npy_f32(parser.arc_biaffine.biaffine()),
        ));
        entries.push((
            "head_deps_bias.npy".to_string(),
            encode_npy_f32(parser.arc_biaffine.deps_bias()),
        ));
        entries.push((
            "head_roots_bias.npy".to_string(),
            encode_npy_f32(parser.arc_biaffine.roots_bias()),
        ));

        for l in &parser.deprel_dep_layers {
            let scope = next_dense(&mut dense_idx);
            entries.push((format!("{scope}/kernel.npy"), encode_npy_f32(l.kernel())));
            entries.push((format!("{scope}/bias.npy"), encode_npy_f32(l.bias())));
        }
        for l in &parser.deprel_head_layers {
            let scope = next_dense(&mut dense_idx);
            entries.push((format!("{scope}/kernel.npy"), encode_npy_f32(l.kernel())));
            entries.push((format!("{scope}/bias.npy"), encode_npy_f32(l.bias())));
        }
        entries.push((
            "deprel_biaffine.npy".to_string(),
            encode_npy_f32(parser.deprel_biaffine.biaffine()),
        ));
        entries.push((
            "deprel_deps_bias.npy".to_string(),
            encode_npy_f32(parser.deprel_biaffine.deps_bias()),
        ));
        entries.push((
            "deprel_roots_bias.npy".to_string(),
            encode_npy_f32(parser.deprel_biaffine.roots_bias()),
        ));
    }

    encode_zip_stored(&entries)
}

#[cfg(feature = "train")]
fn encode_npy_f32(tensor: &Tensor) -> Vec<u8> {
    let shape_str = match tensor.shape().len() {
        1 => format!("({},)", tensor.shape()[0]),
        _ => {
            let parts: Vec<String> = tensor.shape().iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        }
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    let prefix_len = 10usize;
    let pad = (64 - ((prefix_len + header.len() + 1) % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');

    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in tensor.as_slice() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(feature = "train")]
fn encode_zip_stored(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for (name, data) in entries {
        let offset = out.len() as u32;
        let name_bytes = name.as_bytes();
        let len = data.len() as u32;
        let crc = crc32_ieee(data);

        // Local file header
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // stored
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[cfg(feature = "train")]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
