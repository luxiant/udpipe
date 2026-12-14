//! Loopback REST server (`UdpipeServer`) and client (`UdpipeClient`) example.
//!
//! Run with: `cargo run -p udpipe-resf-server --example rest_server_client`

// DD:DQ-82 — Provide runnable loopback UdpipeServer and UdpipeClient example without changing udpipe-server/src.

use std::collections::BTreeMap;
use std::sync::Arc;

use udpipe_resf::infra::container::{
    MULTIWORD_SPLITTER_VERSION_MAX, MultiwordSplitterSection, TokenizerSection, UDPIPE_VERSION_MAX,
    UdpipeContainer,
};
use udpipe_resf::{Model, MultiwordSplitter, UdpipeResult};
use udpipe_resf_server::{
    ClientConfig, ModelRegistry, ModelSpec, ProcessRequest, RequestEncoding, ServerConfig,
    UdpipeClient, UdpipeServer,
};

fn build_generic_tokenizer_model() -> UdpipeResult<Model> {
    let empty_mwt = MultiwordSplitter::new(
        MULTIWORD_SPLITTER_VERSION_MAX,
        BTreeMap::new(),
        BTreeMap::new(),
    )?;
    let container = UdpipeContainer::new_tokenizer_only(
        UDPIPE_VERSION_MAX,
        Some(TokenizerSection::Generic { version: 2 }),
        Some(MultiwordSplitterSection::new(
            empty_mwt.version(),
            empty_mwt.to_payload_bytes()?,
        )?),
    )?;
    Model::from_bytes(&container.to_tokenizer_only_bytes()?)
}

fn main() -> UdpipeResult<()> {
    // 1. Register a model in an immutable thread-safe ModelRegistry.
    let model = build_generic_tokenizer_model()?;
    let registry = Arc::new(
        ModelRegistry::builder()
            .add_model(
                ModelSpec::from_model("demo-generic", model)
                    .with_alias("demo")
                    .with_acknowledgement("https://example.org/demo-generic"),
            )
            .default_model("demo")
            .build()?,
    );

    // 2. Bind and spawn UdpipeServer on an ephemeral loopback port (127.0.0.1:0).
    let server = UdpipeServer::bind(
        ServerConfig::new("127.0.0.1:0").with_worker_threads(2),
        registry,
    )?;
    let handle = server.spawn()?;
    let base_url = handle.base_url();
    println!("UdpipeServer listening on {base_url}");

    // 3. Query GET /models and POST /process through UdpipeClient.
    let client = UdpipeClient::new(
        ClientConfig::new(&base_url).with_encoding(RequestEncoding::MultipartFormData),
    )?;
    let models = client.list_models()?;
    println!("GET /models -> default_model='{}'", models.default_model);
    for (id, caps) in &models.models {
        println!("  model '{id}': capabilities={caps:?}");
    }

    let request = ProcessRequest::new("Hello from UDPipe REST! Second sentence.")
        .with_model("demo")
        .with_tokenizer("")
        .with_output("conllu");
    let response = client.process(&request)?;
    println!(
        "POST /process -> model='{}', billing_nfc_len={:?}\n{}",
        response.model, response.billing_input_nfc_len, response.result
    );

    // 4. Gracefully drain and join all worker threads.
    handle.shutdown()?;
    println!("UdpipeServer shut down cleanly.");
    Ok(())
}
