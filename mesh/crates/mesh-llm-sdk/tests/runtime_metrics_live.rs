//! Local model integration with a packaged Skippy runtime and a GGUF fixture.

#![cfg(feature = "serving")]

use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::time::Duration;

use mesh_llm_sdk::{MeshNode, MeshNodeConfig};
use serde_json::json;

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires MESH_SDK_METRICS_GGUF, MESH_SDK_METRICS_STATE, and a local patched Skippy runtime bundle"]
async fn reads_shared_kv_and_scheduler_metrics_from_a_live_node() -> anyhow::Result<()> {
    let gguf = std::env::var("MESH_SDK_METRICS_GGUF")?;
    let state = PathBuf::from(std::env::var("MESH_SDK_METRICS_STATE")?);
    let mut config = MeshNodeConfig::new();
    config.edit_mesh(|mesh| {
        mesh.defaults().context_size(Some(2048)).parallel(Some(1));
        mesh.upsert_model(&gguf, String::new())?;
        mesh.disable_plugin("capsules")?
            .disable_plugin("blobstore")?
            .disable_plugin("telemetry")?;
        Ok(())
    })?;
    config.mesh_mut().runtime.native_runtime.download = Some(false);
    let api = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let console = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let builder = config
        .into_builder()
        .startup_timeout(Duration::from_secs(120))
        .state_dir(&state)
        .bind_ip(Ipv4Addr::LOCALHOST.into())
        .bind_port(0)
        .api_port(api.local_addr()?.port())
        .console_port(console.local_addr()?.port());
    drop((api, console));
    let node = builder.start().await?;
    let result = exercise(&node).await;
    node.stop().await?;
    result
}

async fn exercise(node: &MeshNode) -> anyhow::Result<()> {
    let client = node.openai_client()?;
    let (id, idle_pool) = tokio::time::timeout(Duration::from_secs(120), async {
        loop {
            let models = client.models().await?;
            for model in models["data"].as_array().into_iter().flatten() {
                if let Some(id) = model["id"].as_str()
                    && let Some(sample) = node.runtime_metrics(id)?.first()
                    && let Some(pool) = sample.shared_kv_pool
                {
                    assert_eq!(sample.active_requests, Some(0));
                    assert_eq!(sample.waiting_requests, Some(0));
                    assert!(pool.used_cells <= pool.total_cells);
                    assert!(pool.total_cells > 0 && pool.captured_at_unix_ms > 0);
                    return Ok::<_, anyhow::Error>((id.to_owned(), pool));
                }
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await??;
    assert!(node.runtime_metrics("missing-serving-id")?.is_empty());
    assert_eq!(node.runtime_capacity(&id)?.unwrap().execution_lanes, 1);

    let request = json!({
        "model": id,
        "messages": [{"role": "user", "content": "Write a long story about a sailing voyage."}],
        "max_tokens": 256,
        "ignore_eos": true,
        "stream": true
    })
    .to_string();
    let mut requests = tokio::task::JoinSet::new();
    let spawn_stream = |requests: &mut tokio::task::JoinSet<anyhow::Result<()>>| {
        let (client, body) = (client.clone(), request.clone());
        requests.spawn(async move {
            client
                .stream("chat/completions", body)
                .await?
                .bytes()
                .await?;
            Ok(())
        });
    };
    spawn_stream(&mut requests);
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if node
                .runtime_metrics(&id)?
                .iter()
                .any(|sample| sample.active_requests == Some(1))
            {
                return Ok::<_, anyhow::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await??;
    spawn_stream(&mut requests);
    let observed = tokio::time::timeout(Duration::from_secs(90), async {
        let (mut active, mut waiting, mut occupied, mut decoding) = (false, false, false, false);
        while !(active && waiting && occupied && decoding) {
            let samples = node.runtime_metrics(&id)?;
            if let Some(sample) = samples.first() {
                active |= sample.active_requests == Some(1);
                waiting |= sample.waiting_requests == Some(1);
                occupied |= sample.shared_kv_pool.is_some_and(|pool| {
                    pool.used_cells > idle_pool.used_cells && pool.total_cells == idle_pool.total_cells
                });
                if sample.decode_tokens_per_second.is_some_and(|rate| rate > 0.0) {
                    assert!(sample.decode_captured_at_unix_ms.is_some_and(|at| {
                        at > 0 && at <= sample.captured_at_unix_ms
                    }));
                    decoding = true;
                }
            }
            if let Some(result) = requests.try_join_next() {
                result??;
                anyhow::ensure!(!requests.is_empty(), "observed active={active}, waiting={waiting}, occupied={occupied}, decoding={decoding}");
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        Ok::<_, anyhow::Error>(())
    }).await;
    observed??;
    while let Some(result) = requests.join_next().await {
        result??;
    }
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(sample) = node.runtime_metrics(&id)?.first()
                && sample.active_requests == Some(0)
                && sample.waiting_requests == Some(0)
                && sample.decode_tokens_per_second == Some(0.0)
                && sample.decode_captured_at_unix_ms.is_some()
                && let Some(pool) = sample.shared_kv_pool
                && pool.captured_at_unix_ms > idle_pool.captured_at_unix_ms
            {
                assert_eq!(pool.total_cells, idle_pool.total_cells);
                assert!(pool.used_cells <= pool.total_cells);
                break Ok::<_, anyhow::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await??;
    Ok(())
}
