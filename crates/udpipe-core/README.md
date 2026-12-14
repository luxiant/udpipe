# udpipe-resf-core

Lossless CoNLL-U sentence representation, multi-format streaming I/O, pipeline contracts, lemma edit rules, dataset encoding, and the official 13-metric Universal Dependencies evaluator.

This crate is a Layer 2 component of [`udpipe-resf`](https://github.com/luxiant/udpipe). Most users should depend on `udpipe-resf` directly unless they require only the core sentence model, format codecs, or evaluator without tokenizers or neural inference.

## Usage

```toml
[dependencies]
udpipe-resf-core = "1.0"
```

```rust
use udpipe_resf_core::{Evaluator, new_input_format};
use udpipe_resf_infra::UdpipeResult;

fn main() -> UdpipeResult<()> {
    let conllu = "1\tHello\thello\tINTJ\t_\t_\t0\troot\t_\t_\n\n";
    let mut reader = new_input_format("conllu")?;
    let sentences = reader.read_sentences(conllu)?;
    let report = Evaluator::evaluate_sentences(&sentences, &sentences)?;
    assert!((report.tokens.f1 - 1.0).abs() < 1e-12);
    Ok(())
}
```

## License

Licensed under `MPL-2.0`. See the root [LICENSE](https://github.com/luxiant/udpipe/blob/main/LICENSE) for details.
