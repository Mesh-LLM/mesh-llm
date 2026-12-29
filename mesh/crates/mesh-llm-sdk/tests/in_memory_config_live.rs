//! Runs Max's chat and speech models with the Rust SDK and a local native runtime.
//! Select the runtime with `MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR` and set
//! `MESH_SDK_CONFIG_SMOKE_STATE_DIR` to a fresh directory for the test.

#![cfg(all(feature = "serving", feature = "identity"))]

use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::time::Duration;

use mesh_llm_sdk::MeshNodeConfig;
use mesh_llm_sdk::embedded_node::EmbeddedTrustPolicy;
use mesh_llm_sdk::identity::{OwnerKeypair, save_keystore};

#[tokio::test]
#[ignore = "requires Max's model weights and a compatible local native runtime"]
async fn starts_max_chat_and_speech_models_from_memory() -> anyhow::Result<()> {
    let state_dir = PathBuf::from(std::env::var("MESH_SDK_CONFIG_SMOKE_STATE_DIR")?);
    let keyfile = state_dir.join("owner.json");
    let owner = OwnerKeypair::generate();
    save_keystore(&keyfile, &owner, None, false)?;

    let mut config = MeshNodeConfig::new();
    config.edit_mesh(|mesh| {
        mesh.upsert_model("unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q4_K_M", String::new())?
            .context_size(65_536)
            .cache_types("q8_0", "q8_0")
            .parallel(2);
        mesh.upsert_model(
            "ggerganov/whisper.cpp:ggml-large-v3-turbo-q5_0.bin",
            String::new(),
        )?;
        mesh.disable_plugin("telemetry")?
            .disable_plugin("blobstore")?;
        Ok(())
    })?;
    if let Ok(release) = std::env::var("MESH_SDK_CONFIG_SMOKE_RUNTIME_RELEASE") {
        let native = &mut config.mesh_mut().runtime.native_runtime;
        native.mesh_version = Some(release);
        native.skippy_abi = Some(mesh_llm_sdk::native_runtime::current_skippy_abi_version());
    }

    let api = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let console = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let builder = config
        .into_builder()
        .startup_timeout(Duration::from_secs(120))
        .state_dir(&state_dir)
        .owner_key(keyfile)
        .owner_required(true)
        .trust_policy(EmbeddedTrustPolicy::Allowlist)
        .trust_owner(owner.owner_id())
        .bind_ip(Ipv4Addr::LOCALHOST.into())
        .bind_port(0)
        .api_port(api.local_addr()?.port())
        .console_port(console.local_addr()?.port());
    drop((api, console));
    let node = builder.start().await?;
    let client = node.openai_client()?;
    let models_ready = tokio::time::timeout(Duration::from_secs(330), async {
        loop {
            let models = client.models().await?;
            if let Some(models) = models["data"].as_array() {
                let ids = models
                    .iter()
                    .filter_map(|model| model["id"].as_str())
                    .collect::<Vec<_>>();
                if ids
                    .iter()
                    .any(|id| id.to_ascii_lowercase().contains("qwen3.6"))
                    && ids.iter().any(|id| id.contains("whisper"))
                {
                    return Ok::<_, anyhow::Error>(());
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    })
    .await;
    node.stop().await?;
    models_ready??;
    assert!(!state_dir.join("config.toml").exists());
    Ok(())
}
