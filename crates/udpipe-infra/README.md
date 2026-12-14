# udpipe-resf-infra

Foundational error, Unicode, option parsing, deterministic FNV-1a hashing, JSON manifest, little-endian binary codec, raw LZMA1, and `.udpipe` container primitives for UDPipe.

This crate is a Layer 1 component of [`udpipe-resf`](https://github.com/luxiant/udpipe). Most users should depend on `udpipe-resf` directly unless they require only the low-level binary, LZMA1, or Unicode infrastructure.

## Usage

```toml
[dependencies]
udpipe-resf-infra = "1.0"
```

```rust
use udpipe_resf_infra::{NamedValues, UdpipeResult};

fn main() -> UdpipeResult<()> {
    let options = NamedValues::parse("ranges;normalized_spaces=1")?;
    assert_eq!(options.get("normalized_spaces"), Some("1"));
    Ok(())
}
```

## License

Licensed under `MPL-2.0`. See the root [LICENSE](https://github.com/luxiant/udpipe/blob/main/LICENSE) for details.
