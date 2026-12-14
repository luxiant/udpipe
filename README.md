# udpipe-resf

[![Crates.io](https://img.shields.io/crates/v/udpipe-resf.svg?style=flat)](https://crates.io/crates/udpipe-resf)
[![docs.rs](https://img.shields.io/docsrs/udpipe-resf?style=flat)](https://docs.rs/udpipe-resf)
[![MSRV](https://img.shields.io/badge/MSRV-1.95-blue?style=flat)](#installation-and-feature-flags)
[![License](https://img.shields.io/badge/license-MPL--2.0-blue?style=flat)](LICENSE)
[![Unsafe](https://img.shields.io/badge/unsafe-deny-brightgreen?style=flat)](#design-guarantees-and-key-capabilities)

`udpipe-resf` is a pure safe Rust implementation unifying UDPipe 1 (tokenization, sentence segmentation, multiword splitting, detokenization, CoNLL-U and multi-format I/O) and UDPipe 2 (multi-task neural tagging, lemmatization, Chu-Liu-Edmonds dependency parsing, 13-metric Universal Dependencies evaluation, optional neural training, offline TensorFlow checkpoint conversion, and HTTP/1.1 REST serving). Default inference builds require no C++ FFI, no Python runtime, and no external machine-learning framework. This workspace is an independent Rust implementation informed by ÚFAL UDPipe 1 (`1.4.1-dev` / `1.4.0`) and UDPipe 2 (`2.1.1-dev` / `2.1.0`).

## Design Guarantees and Key Capabilities

- **Safe Rust boundary:** Every production crate enforces `#![deny(unsafe_code)]`, with zero C++ FFI and zero runtime Python `pickle` execution.
- **Deterministic execution:** Ordered collections, 64-bit FNV-1a hashing, and explicit PRNG seeds produce reproducible outputs across runs and concurrent threads.
- **Bounded untrusted inputs:** `.udpipe` archives, `UDPipe Native Bundle` v1 files, raw LZMA1 streams, static `mappings.pickle` streams, TensorFlow checkpoints, and HTTP/1.1 requests are validated against explicit byte, count, stack, and timeout limits.
- **Native binary compatibility:** Reads legacy `.udpipe` Section 1 tokenizers directly via a pure-Rust raw LZMA1 decoder and stores UDPipe 2 models in the checksummed `UDPipe Native Bundle` v1 (`.udpipe2`) format.
- **Cross-platform REST serving:** Provides an OS-independent multithreaded HTTP/1.1 server (`/models`, `/process`) and client directly on `std::net`.

## Installation and Feature Flags

Requires Rust `1.95` or later (`edition = "2024"`).

```bash
cargo add udpipe-resf
```

Or add the dependency directly in `Cargo.toml`:

```toml
[dependencies]
udpipe-resf = "1.0"
```

### Feature Flags

Default builds contain inference, I/O formats, tokenization, detokenization, and evaluation only; `udpipe-resf-train` and `candle-core` are excluded unless `train` is enabled.

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Inference, tokenization, detokenization, I/O formats, dataset encoding, 13-metric evaluation | Pure-Rust core crates only (`udpipe-resf-train` and `candle-core` excluded) |
| `train` | No | Exposes `udpipe_resf::train` for GRU tokenizer training, multiword splitter training, UDPipe 2 training, bundle packaging, and offline TF v2 / `.npz` conversion | Adds `udpipe-resf-train` and `candle-core` (CPU) |
| `train-cuda` | No | CUDA GPU acceleration for training | Enables `train` and `udpipe-resf-train/cuda` |
| `train-metal` | No | Apple Metal acceleration for training | Enables `train` and `udpipe-resf-train/metal` |

## Quick Start

The example below loads a `UDPipe Native Bundle` v1 (`.udpipe2`) or legacy `.udpipe` tokenizer from disk, runs tokenization, tagging, and dependency parsing, and evaluates the resulting CoNLL-U text.

```rust
use udpipe_resf::{Evaluator, Model, Pipeline, UdpipeResult};

fn run(model_path: &str, text: &str) -> UdpipeResult<String> {
    // Auto-detects UDPipe Native Bundle v1 (.udpipe2) or legacy .udpipe tokenizer files.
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

## CLI Usage

Install the inference-only `udpipe-resf` binary (excludes `candle-core` and training crates):

```bash
cargo install udpipe-resf-cli
```

Install with neural training and offline legacy model conversion enabled:

```bash
cargo install udpipe-resf-cli --features train
```

Representative commands:

```bash
# Tokenize, tag, lemmatize, and parse files using --outfile {} templates
udpipe-resf run --tokenize --tag --parse model.udpipe2 input.txt --outfile "out/{}.conllu"

# Evaluate system CoNLL-U predictions against gold using all 13 UD metrics
udpipe-resf evaluate gold.conllu system.conllu

# Launch the multithreaded HTTP/1.1 REST server and query it
udpipe-resf serve --bind 127.0.0.1:8080 --threads 4 --default-model en --model en-ewt:en=model.udpipe2
udpipe-resf client --service http://127.0.0.1:8080 --tokenize --tag --parse input.txt

# Convert a legacy UDPipe 2 TF BundleV2 directory into UDPipe Native Bundle v1 (--features train)
udpipe-resf convert --input-dir legacy_model_dir --tokenizer variant.tokenizer --output model.udpipe2
```

| Subcommand | Purpose | Feature Requirement |
| --- | --- | --- |
| `run` | Tokenize, tag, lemmatize, and parse text or CoNLL-U streams | `default` |
| `detokenize` | Restore `SpaceAfter=No` annotations from reference plain text | `default` |
| `evaluate` | Compute official 13-metric Universal Dependencies evaluation tables | `default` |
| `serve` | Run the multithreaded HTTP/1.1 REST server (`/models`, `/process`) | `default` |
| `client` | Query a UDPipe HTTP/1.1 REST server (`--list-models` or processing) | `default` |
| `train` | Train GRU tokenizers, UDPipe 2 models, or full native bundles | `train` |
| `convert` | Convert legacy TF BundleV2 checkpoints or `.npz` weights into `.udpipe2` | `train` |

## Migration from Python UDPipe

| Aspect | `ufal.udpipe` / `udpipe2` (Python) | `udpipe-resf` (Rust) |
| --- | --- | --- |
| Error handling | Mutable `ProcessingError` out-parameter or Python exceptions | Typed `UdpipeResult<T>` (`Result<T, UdpipeError>`) with `?` |
| Naming conventions | `camelCase` methods and mixed script flags | Idiomatic Rust `snake_case` methods and explicit CLI subcommands |
| Model entry point | Separate UDPipe 1 `.udpipe` and Python TF UDPipe 2 loaders | Unified `Model::load` auto-detecting `.udpipe2` and `.udpipe` magic bytes |
| Thread safety | GIL-bound Python / multi-process `SO_REUSEPORT` server | `Send + Sync` immutable `Model` and `Pipeline` shared via `Arc` |
| Batch execution | Separate tagger and parser calls in UDPipe 1 | Single shared BiRNN encoder pass per batch via `AnnotationTasks` |
| Dropped legacy features | C++ SWIG bindings, Parsito `beam_search`, runtime `pickle` | Intentionally omitted |

## Architecture and Workspace Layout

The workspace enforces a six-layer unidirectional acyclic dependency graph across nine crates. See [docs/architecture.md](docs/architecture.md) for invariants, module contracts, and dependency isolation rules.

```text
Layer 6:  udpipe-resf-cli ──► udpipe-resf-server ──► udpipe-resf (root facade)
                                                          │
Layer 5:                                       [optional] udpipe-resf-train
                                                          │
Layer 4:                                            udpipe-resf-neural
                                                          │
Layer 3:                                           udpipe-resf-tokenizer
                                                          │
Layer 2:                                             udpipe-resf-core
                                                          │
Layer 1:                                             udpipe-resf-infra
```

| Crate | Layer / Role | Publishable |
| --- | --- | --- |
| `udpipe-resf` | Top-level public facade (`default = []` inference; optional `train` features) | Yes |
| `udpipe-resf-infra` | Layer 1: errors, Unicode, options, FNV-1a, JSON manifests, binary codec, raw LZMA1, `.udpipe` reader | Yes |
| `udpipe-resf-core` | Layer 2: lossless CoNLL-U `Sentence`, 3 input / 6 output formats, `Pipeline`, lemma rules, `Dataset`, `Evaluator` | Yes |
| `udpipe-resf-tokenizer` | Layer 3: `GenericTokenizer`, `CzechTokenizer`, `GruTokenizer`, `MultiwordSplitter`, `TokenizerModel`, `Detokenizer` | Yes |
| `udpipe-resf-neural` | Layer 4: pure-Rust `f32` tensor/RNN/Biaffine kernels, MST decoder, `WEmbeddingProvider`, `MorphoDictionary`, `Udpipe2Bundle`, `Model` | Yes |
| `udpipe-resf-train` | Layer 5: `candle-core`-isolated trainers (`GruTokenizer`, `MultiwordSplitter`, `Udpipe2`), bundle packager, offline TF v2 / `.npz` converter | Yes |
| `udpipe-resf-server` | Layer 6: multithreaded HTTP/1.1 REST server, `ModelRegistry`, `UdpipeClient`, `udpipe-resf-server` binary | Yes |
| `udpipe-resf-cli` | Layer 6: unified `udpipe-resf` CLI binary and `udpipe_resf_cli` library | Yes |
| `xtask` | Workspace 10-stage CI runner and dependency isolation verifier | No |

## Scope, Limitations, and Local Verification

| Category | Items |
| --- | --- |
| Supported | UDPipe 1 tokenization (rule, GRU, multiword, `.udpipe` Section 1), detokenization, 3 input and 6 output formats; UDPipe 2 multi-task inference (`UPOS`, `XPOS`, `UFeats`, `Lemmas`, `HEAD`, `DEPREL`), Chu-Liu-Edmonds MST, optional Czech PDT-C `MorphoDictionary`, 13-metric UD evaluation, `UDPipe Native Bundle` v1, CPU training and offline TF v2 / `.npz` conversion (`train`), HTTP/1.1 REST server/client, unified CLI |
| Deferred | In-process local Transformer contextual word embedding providers (such as local BERT or RobeCzech execution); planned for a `1.x` release (`1.0.0` provides `NoneProvider`, `PrecomputedProvider` `.npz`, and `HttpWEmbeddingProvider`) |
| Not Supported | Legacy UDPipe 1 neural tagger/parser training, Parsito `beam_search` options, C++ SWIG bindings, runtime Python `pickle` execution |

### Verification Matrix and Community Contributions

| Environment / Scenario | Status | Details |
| --- | --- | --- |
| Linux `x86_64` CPU (`Fedora 42`, Rust `1.95.0`) | Verified locally | Full 10-stage `cargo xtask ci`, debug and `--release` tests (default and `train`), all 3 runnable examples, and loopback HTTP/1.1 REST tests |
| Official LINDAT/CLARIAH-CZ Hičkok Czech UDPipe 2 model | Verified locally | Release `udpipe-resf` (`--features train`): bundled `cs_fictree.tokenizer` direct load, offline `convert` (53/53 tensors mapped), synthetic `[N, 768]` `.npz` inference, and 13-metric `evaluate` self-check |
| Windows `x86_64` (`x86_64-pc-windows-gnu`) | Cross-check only | Workspace `cargo check --workspace --target x86_64-pc-windows-gnu` passed; native runtime execution not yet tested |
| CUDA (`train-cuda`) and Metal (`train-metal`) GPU training | Community verification requested | Local host lacks NVIDIA CUDA and Apple Silicon hardware |
| Native Windows, macOS, and Linux `aarch64` execution | Community verification requested | Native build, CLI, and multithreaded REST tests not yet executed on these hosts |
| Live Transformer `wembedding_service` and large-treebank training | Community verification requested | End-to-end live `wembedding_service` throughput and large-treebank training/memory profiling |
| Direct numerical parity against live TensorFlow / `ufal.udpipe` models | Community verification requested | Parity has been verified against synthetic reference runs and official offline conversion; additional live-model reports are welcome |
| Rust `1.85`–`1.94` toolchain compatibility | Community verification requested | Local CI validates Rust `1.95.0` (declared MSRV is `1.95`) |

Contributors with access to GPU or non-Linux hosts can verify target configurations directly:

```bash
# GPU training verification (requires CUDA Toolkit or Apple Silicon macOS)
cargo test --workspace --features udpipe-resf/train-cuda
cargo test --workspace --features udpipe-resf/train-metal

# Native host verification on Windows, macOS, or Linux aarch64
cargo test --workspace --release
cargo test --workspace --features udpipe-resf/train,udpipe-resf-cli/train --release
```

Run the bundled examples and canonical 10-stage local verification suite:

```bash
cargo run --example basic_pipeline
cargo run --example train_and_bundle --features train
cargo run -p udpipe-resf-server --example rest_server_client
cargo xtask ci
```

## License and Attribution

Licensed under the Mozilla Public License 2.0 ([LICENSE](LICENSE)).

This project is an independent Rust implementation informed by ÚFAL UDPipe 1 (`1.4.1-dev` / `1.4.0`, `MPL-2.0`) and UDPipe 2 (`2.1.1-dev` / `2.1.0`, `MPL-2.0`), copyright Institute of Formal and Applied Linguistics (ÚFAL), Faculty of Mathematics and Physics, Charles University (`Milan Straka`, `Jana Straková`).
