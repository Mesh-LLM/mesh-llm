# mesh-llm-embedded-runtime

`mesh-llm-embedded-runtime` exposes the in-process full Mesh LLM node API for
applications that want a local OpenAI-compatible `/v1` endpoint without
spawning the `mesh-llm` CLI as a sidecar.

This crate depends on [the host runtime](../mesh-llm-host-runtime/README.md).
The [Rust SDK](../mesh-llm-sdk/README.md) enables it through the default
`serving` feature. Choosing `client()` at runtime still builds the host, but
the client can run without a native inference runtime.

## ONNX task models

Serving ONNX task models (document OCR, image text similarity, depth
estimation, image classification) in-process needs ONNX Runtime, so it is an
opt-in feature here: an embedded host that enables it carries `ort-sys` and its
native libraries, and one that does not stays out of that graph.

```sh
cargo build -p mesh-llm-embedded-runtime --features onnx-task-runtime
```

A build without the feature still joins meshes that advertise those models and
routes requests to whichever peer serves them; only local execution is
unavailable, and a local `.onnx` reference fails with an error naming the
feature. The `mesh-llm` binary enables it by default.

## Example

```rust,no_run
use mesh_llm_embedded_runtime::{
    EmbeddedMeshNodeConfig, EmbeddedMeshNodeMode, start_embedded_node,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let node = start_embedded_node(
        EmbeddedMeshNodeConfig::builder()
            .mode(EmbeddedMeshNodeMode::Serve)
            .model("unsloth/Qwen3-0.6B-GGUF:Q4_K_M")
            .api_port(9337)
            .console_port(3131)
            .build(),
    )
    .await?;

    println!("OpenAI API: {}", node.api_base_url());
    println!("console: {}", node.console_url());

    node.stop().await?;
    Ok(())
}
```

