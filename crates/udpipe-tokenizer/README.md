# udpipe-resf-tokenizer

Pure safe Rust rule tokenizers (`GenericTokenizer`, `CzechTokenizer`), bidirectional `f32` `GruTokenizer`, `MultiwordSplitter`, `.udpipe` Section 1 `TokenizerModel`, and suffix-array `Detokenizer`.

This crate is a Layer 3 component of [`udpipe-resf`](https://github.com/luxiant/udpipe). Most users should depend on `udpipe-resf` directly unless they require only tokenization and detokenization without neural tagging or dependency parsing.

## Usage

```toml
[dependencies]
udpipe-resf-tokenizer = "1.0"
```

```rust
use udpipe_resf_infra::UdpipeResult;
use udpipe_resf_tokenizer::new_input_format;

fn main() -> UdpipeResult<()> {
    let mut reader = new_input_format("generic_tokenizer")?;
    let sentences = reader.read_sentences("Hello, world.")?;
    assert_eq!(sentences.len(), 1);
    assert_eq!(sentences[0].real_words().len(), 4);
    Ok(())
}
```

## License

Licensed under `MPL-2.0`. See the root [LICENSE](https://github.com/luxiant/udpipe/blob/main/LICENSE) for details.
