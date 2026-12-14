# udpipe-resf-neural

Pure safe Rust `f32` neural inference kernels, Chu-Liu-Edmonds MST decoder, contextual word embedding provider boundary, `UDPipe Native Bundle` v1 archive loader, and auto-detecting `Model`.

This crate is a Layer 4 component of [`udpipe-resf`](https://github.com/luxiant/udpipe). Most users should depend on `udpipe-resf` directly unless they require direct access to lower-level tensor, RNN, Biaffine, or MST primitives.

## Usage

```toml
[dependencies]
udpipe-resf-neural = "1.0"
```

```rust
use udpipe_resf_infra::UdpipeResult;
use udpipe_resf_neural::{Tensor, chu_liu_edmonds};

fn main() -> UdpipeResult<()> {
    // 1 word + virtual root (2x2 score matrix: [head][dependent]).
    let scores = Tensor::from_vec(vec![2, 2], vec![0.0, 2.5, 0.0, 0.0])?;
    let mst = chu_liu_edmonds(&scores, true)?;
    assert_eq!(mst.heads, vec![0]);
    Ok(())
}
```

## License

Licensed under `MPL-2.0`. See the root [LICENSE](https://github.com/luxiant/udpipe/blob/main/LICENSE) for details.
