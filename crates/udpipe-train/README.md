# udpipe-resf-train

Deterministic neural training (`GruTokenizerTrainer`, `MultiwordSplitterTrainer`, `Udpipe2Trainer`, `BundlePackager`) and pure-Rust offline conversion for legacy UDPipe 2 TensorFlow BundleV2 checkpoints and `.npz` artifacts.

This crate is a Layer 5 component of [`udpipe-resf`](https://github.com/luxiant/udpipe). Most users should depend on `udpipe-resf` with `features = ["train"]` unless they want to depend on the training layer directly.

## Usage

```toml
[dependencies]
udpipe-resf-train = "1.0"
```

```rust
use udpipe_resf_core::{MultiwordToken, Sentence};
use udpipe_resf_infra::UdpipeResult;
use udpipe_resf_train::{MultiwordSplitterTrainer, MultiwordSplitterTrainerConfig};

fn main() -> UdpipeResult<()> {
    let mut sentence = Sentence::new();
    sentence.add_word("de");
    sentence.add_word("el");
    sentence.multiword_tokens.push(MultiwordToken::new(1, 2, "del", ""));
    let splitter = MultiwordSplitterTrainer::new(MultiwordSplitterTrainerConfig::new())?
        .train(&[sentence])?;
    assert!(!splitter.to_payload_bytes()?.is_empty());
    Ok(())
}
```

## License

Licensed under `MPL-2.0`. See the root [LICENSE](https://github.com/luxiant/udpipe/blob/main/LICENSE) for details.
