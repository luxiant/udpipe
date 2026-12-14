# udpipe-resf-server

Cross-platform multithreaded HTTP/1.1 REST server (`/models`, `/process`), immutable `ModelRegistry`, `UdpipeClient`, and standalone `udpipe-resf-server` binary built directly on `std::net`.

This crate is a Layer 6 component of [`udpipe-resf`](https://github.com/luxiant/udpipe). Depend on this crate when embedding the UDPipe HTTP/1.1 server or client in Rust applications or running the standalone `udpipe-resf-server` executable.

## Usage

```toml
[dependencies]
udpipe-resf-server = "1.0"
```

```rust
use udpipe_resf::UdpipeResult;
use udpipe_resf_server::{ClientConfig, UdpipeClient};

fn query_models(service_url: &str) -> UdpipeResult<String> {
    let client = UdpipeClient::new(ClientConfig::new(service_url))?;
    let response = client.list_models()?;
    Ok(response.default_model)
}
```

## License

Licensed under `MPL-2.0`. See the root [LICENSE](https://github.com/luxiant/udpipe/blob/main/LICENSE) for details.
