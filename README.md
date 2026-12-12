# udpipe-rs

Pure safe Rust implementation of **UDPipe** unifying UDPipe 1 (tokenization, sentence segmentation, multiword splitting, detokenization, CoNLL-U & multi-format I/O) and UDPipe 2 (shared BiRNN + additive-bias Biaffine + Chu-Liu-Edmonds MST tagging, lemmatization, dependency parsing, dataset batching, 13-metric UD evaluation, neural training, offline TensorFlow checkpoint conversion, and multithreaded HTTP/1.1 REST serving).

All workspace crates enforce `#![deny(unsafe_code)]`, `edition = "2024"`, deterministic execution, and explicit `Result<T, UdpipeError>` error propagation with zero C++ FFI or Python `pickle` runtime dependencies.

## Workspace Architecture (6 Layers · 9 Members)

The workspace is structured as a strictly unidirectional dependency graph:

| Member | Crate | Layer & Responsibility |
|---|---|---|
| `.` | `udpipe` | Top-level public library facade (`default = []` is pure inference; optional `train`, `train-cuda`, `train-metal` features expose `udpipe::train`) |
| `crates/udpipe-infra` | `udpipe-infra` | Layer 1: `UdpipeError`, Unicode classification/normalization (`unilib`), `NamedValues`, FNV-1a deterministic hashing, `Udpipe2Manifest` JSON, binary codec, pure safe Rust raw LZMA1, `.udpipe` container reader |
| `crates/udpipe-core` | `udpipe-core` | Layer 2: lossless `Sentence` / `Word` / `MultiwordToken` / `EmptyNode` / `TokenMisc`, 3 input & 6 output formats (`conllu`, `epe`, `matxin`, `horizontal`, `plaintext`, `vertical`), `Send + Sync` single-batch `Pipeline`, lemma rules, `Dataset`, official 13-metric UD `Evaluator` |
| `crates/udpipe-tokenizer` | `udpipe-tokenizer` | Layer 3: `GenericTokenizer`, `CzechTokenizer`, pure-Rust `f32` `GruTokenizer`, `MultiwordSplitter`, `.udpipe` Section 1 `TokenizerModel`, suffix-array `Detokenizer` |
| `crates/udpipe-neural` | `udpipe-neural` | Layer 4: pure safe Rust `f32` tensor/RNN/Biaffine kernels, Chu-Liu-Edmonds MST decoder, `WEmbeddingProvider` (`None`, `Precomputed` `.npz`, `Http`), optional Czech PDT-C `MorphoDictionary`, `Udpipe2Network`, `UDPipe Native Bundle` v1, auto-detecting `Model` |
| `crates/udpipe-train` | `udpipe-train` | Layer 5: `candle-core`-isolated autograd training (`GruTokenizerTrainer`, `MultiwordSplitterTrainer`, `Udpipe2Trainer`, `ConsistentFeatsMode`, `BundlePackager`, `train_and_package_bundle`) and pure-Rust offline converter (`convert`) for legacy TF v2 checkpoints / `.npz` / static `mappings.pickle` |
| `crates/udpipe-server` | `udpipe-server` | Layer 6: OS-independent `std::net` multithreaded HTTP/1.1 REST server (`/models`, `/process`), `ModelRegistry`, `UdpipeClient`, and standalone `udpipe-server` binary |
| `crates/udpipe-cli` | `udpipe-cli` | Layer 6: unified `udpipe` CLI binary (`default = []` inference + optional `train`/`train-cuda`/`train-metal` features) |
| `xtask` | `xtask` | 8-stage dual-feature CI runner, decision ledger verifier, and default dependency tree isolation checker |

## Library Quick Start

### Inference & Evaluation (Default Feature)

```rust
use udpipe::{Evaluator, Model, Pipeline, UdpipeResult};

fn run(model_path: &str, text: &str) -> UdpipeResult<String> {
    // Auto-detects UDPipe Native Bundle v1 or legacy .udpipe tokenizer files.
    let model = Model::load(model_path)?;
    let pipeline = Pipeline::new(
        &model,
        "tokenizer",
        Pipeline::DEFAULT,
        Pipeline::DEFAULT,
        "conllu",
    )?;
    let conllu = pipeline.process(text)?;
    let report = Evaluator::evaluate_conllu(&conllu, &conllu)?;
    println!("{}", report.format_table());
    Ok(conllu)
}
```

### Training & Offline Conversion (`--features train`)

Enable the optional `train` feature (or `train-cuda` / `train-metal` for GPU acceleration) to access `udpipe::train`:

- `udpipe::train::GruTokenizerTrainer` & `MultiwordSplitterTrainer` -> `pack_tokenizer_udpipe_file`
- `udpipe::train::Udpipe2Trainer` & `BundlePackager`
- `udpipe::train::train_and_package_bundle` (`FullTrainConfig`)
- `udpipe::train::convert_udpipe2_dir_to_file` & `convert_udpipe2_npz_to_bundle`

## Unified `udpipe` CLI Quick Start

Build the lightweight inference-only binary (zero `candle-core` / training dependencies):

```bash
cargo build --release -p udpipe-cli
```

Or build with training and offline conversion enabled:

```bash
cargo build --release -p udpipe-cli --features train
```

### Common Commands

```bash
# Run inference (tokenize + tag + parse) on stdin or files with --outfile {} templates
udpipe run --tokenize --tag --parse model.udpipe2 input1.txt input2.txt --outfile "out/{}.conllu"

# Use the built-in generic rule tokenizer with immediate block streaming
udpipe run --input=generic_tokenizer --tag --parse --immediate model.udpipe2 input.txt

# Restore SpaceAfter=No annotations from reference plain text
udpipe detokenize reference.txt tokenized.conllu --outfile restored.conllu

# Evaluate predictions using all 13 official Universal Dependencies metrics (supports '-' stdin)
udpipe evaluate gold.conllu system.conllu
udpipe evaluate --counts gold.conllu -

# Launch the cross-platform multithreaded HTTP/1.1 REST server
udpipe serve --bind 127.0.0.1:8080 --threads 4 --default-model en \
    --model english-ewt:en=models/en.udpipe2

# Query a running REST server
udpipe client --service http://127.0.0.1:8080 --list-models
udpipe client --service http://127.0.0.1:8080 --tokenize --tag --parse input.txt

# Train a tokenizer, UDPipe 2 model, or full native bundle (requires --features train)
udpipe train tokenizer --train train.conllu --heldout dev.conllu --output tok.udpipe
udpipe train udpipe2 --train train.conllu --dev dev.conllu --output model.udpipe2
udpipe train full --train train.conllu --dev dev.conllu --output full.udpipe2

# Convert a legacy UDPipe 2 TF BundleV2 directory or .npz into UDPipe Native Bundle v1
udpipe convert --input-dir legacy_model_dir --output model.udpipe2
```

## Runnable Examples

```bash
# Rule tokenization, detokenization, multi-format output, and 13-metric evaluation
cargo run --example basic_pipeline

# End-to-end GRU tokenizer + UDPipe 2 training, Native Bundle v1 reload, and evaluation
cargo run --example train_and_bundle --features train

# Loopback multithreaded REST server + UdpipeClient + graceful shutdown
cargo run -p udpipe-server --example rest_server_client
```

## Quality Verification

Run the complete 8-stage dual-feature CI suite (formatting, clippy `-D warnings`, tests, rustdoc `-D warnings`, decision ledger & forbidden-pattern verification, and default `udpipe`/`udpipe-cli` dependency tree isolation):

```bash
cargo xtask ci
```

## License

Licensed under the **Mozilla Public License 2.0** (`MPL-2.0`).
