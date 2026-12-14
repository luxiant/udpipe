# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-14

### Added
- Release the `udpipe-resf` workspace (`udpipe-resf`, `udpipe-resf-infra`, `udpipe-resf-core`, `udpipe-resf-tokenizer`, `udpipe-resf-neural`, `udpipe-resf-train`, `udpipe-resf-server`, `udpipe-resf-cli`), a pure safe Rust implementation unifying UDPipe 1 and UDPipe 2 workflows.
- Add Layer 1 infrastructure (`udpipe-resf-infra`): unified `UdpipeError` and `UdpipeResult<T>`, Unicode normalization and character classification, option parsing (`NamedValues`), deterministic FNV-1a hashing, JSON/JSONL and `Udpipe2Manifest` parsing, little-endian binary codec, pure-Rust raw LZMA1 decoder/encoder, and `.udpipe` binary container reader.
- Add Layer 2 core domain APIs (`udpipe-resf-core`): lossless `Sentence`, `Word`, `MultiwordToken`, `EmptyNode`, and `TokenMisc` types; streaming input formats (`conllu`, `horizontal`, `vertical`); streaming output formats (`conllu`, `epe`, `matxin`, `horizontal`, `plaintext`, `vertical`); `Send + Sync` single-batch `Pipeline`; edit-script lemma rules; `Dataset` encoding and length-bucket batching; and the official 13-metric Universal Dependencies `Evaluator`.
- Add Layer 3 tokenization and detokenization (`udpipe-resf-tokenizer`): `GenericTokenizer`, `CzechTokenizer`, pure-Rust `f32` bidirectional `GruTokenizer`, `MultiwordSplitter`, direct `.udpipe` Section 1 `TokenizerModel`, and suffix-array `Detokenizer`.
- Add Layer 4 neural inference (`udpipe-resf-neural`): pure-Rust `f32` tensor, `LSTM`/`GRU`, and additive-bias Biaffine kernels; Chu-Liu-Edmonds maximum spanning arborescence decoder (`MultiRoot`, `ExactSingleRoot`, `Udpipe2SingleRoot`); `WEmbeddingProvider` with `NoneProvider`, `PrecomputedProvider` (`.npz`), and `HttpWEmbeddingProvider`; optional Czech PDT-C `MorphoDictionary` disambiguation; `Udpipe2Network`; `UDPipe Native Bundle` v1 archive reader/writer; and magic-byte auto-detecting `Model`.
- Add Layer 5 optional training and offline conversion (`udpipe-resf-train`, gated behind `udpipe-resf`'s `train`, `train-cuda`, and `train-metal` features): `candle-core`-isolated `GruTokenizerTrainer`, `MultiwordSplitterTrainer`, `.udpipe` v3 Section 1 packager, `Udpipe2Trainer`, `ConsistentFeatsMode` generators, `BundlePackager`, `train_and_package_bundle`, and pure-Rust offline converters for legacy TensorFlow BundleV2 checkpoints, `.npz` weights, gzipped `consistent_feats.table`, and static protocol 3–4 `mappings.pickle` files.
- Add Layer 6 REST service and unified CLI (`udpipe-resf-server`, `udpipe-resf-cli`): OS-independent multithreaded HTTP/1.1 REST server (`/models`, `/process`, CORS, graceful shutdown), `ModelRegistry`, `UdpipeClient`, standalone `udpipe-resf-server` binary, and unified `udpipe-resf` CLI (`run`, `detokenize`, `evaluate`, `serve`, `client`, plus optional `train` and `convert` under `--features train`).

### Changed
- Require Rust `1.95` or later (`edition = "2024"`) across all workspace crates.
- Publish all crates under the `udpipe-resf` namespace with default inference builds isolated from `udpipe-resf-train` and `candle-core`.

### Security
- Enforce `#![deny(unsafe_code)]` across all production crates with zero C++ FFI and zero runtime Python `pickle` execution.
- Validate untrusted `.udpipe` archives, `UDPipe Native Bundle` v1 files, raw LZMA1 streams, `.npz`/TensorFlow checkpoints, static `mappings.pickle` streams, and HTTP/1.1 requests against explicit byte, count, stack, and timeout limits.

### Scope Notes
- In-process local Transformer contextual word embedding providers (such as local BERT or RobeCzech execution) are outside the `1.0.0` scope and deferred to a subsequent `1.x` release; `1.0.0` supplies `NoneProvider`, `PrecomputedProvider` (`.npz`), and `HttpWEmbeddingProvider` against an external `wembedding_service`.
- Legacy UDPipe 1 neural tagger/parser training and `udpipe` C++ SWIG bindings are not supported.
