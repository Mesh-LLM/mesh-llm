//! A backend can return its handle before its HTTP listener binds.
use super::{LocalOpenAiModelStartSpec, LocalRuntimeModelHandle, start_local_native_model};
use crate::runtime::{local_onnx, local_synthetic};
use anyhow::Result;
use skippy_serving::EmbeddedState;
use std::net::SocketAddr;
use std::time::Duration;

const OPENAI_STARTUP_TIMEOUT: Duration = Duration::from_secs(10);
const OPENAI_STATUS_POLL_INTERVAL: Duration = Duration::from_millis(25);

pub(in crate::runtime) async fn start_local_openai_model(
    spec: LocalOpenAiModelStartSpec<'_>,
    runtime_model_name: &str,
    progress_ingress: Option<crate::runtime_events::engine::ScopedIngress>,
) -> Result<(
    String,
    LocalRuntimeModelHandle,
    tokio::sync::oneshot::Receiver<()>,
)> {
    let bind_addr = spec.http_bind_addr;
    let (name, handle, death_rx) = if local_synthetic::is_synthetic_path(spec.model_path) {
        local_synthetic::start(spec, runtime_model_name.to_string()).await
    } else if let Some(bundle) = local_onnx::bundle(spec.model_path)? {
        local_onnx::start(spec, runtime_model_name.to_string(), bundle).await
    } else {
        start_local_native_model(spec, runtime_model_name, progress_ingress).await
    }?;
    if let Err(error) = wait_for_openai_ready(&handle, bind_addr).await {
        handle.shutdown().await;
        return Err(error);
    }
    Ok((name, handle, death_rx))
}

async fn wait_for_openai_ready(
    model: &LocalRuntimeModelHandle,
    bind_addr: SocketAddr,
) -> Result<()> {
    let deadline = tokio::time::Instant::now() + OPENAI_STARTUP_TIMEOUT;
    loop {
        let status = model.openai_server_status();
        if status.state == EmbeddedState::Failed {
            anyhow::bail!(
                "local OpenAI API failed during startup: {}",
                status.last_error.as_deref().unwrap_or("unknown error")
            );
        }
        if status.state == EmbeddedState::Ready && status.bind_addr == bind_addr {
            return Ok(());
        }
        anyhow::ensure!(
            tokio::time::Instant::now() < deadline,
            "local OpenAI API did not bind {bind_addr}"
        );
        tokio::time::sleep(OPENAI_STATUS_POLL_INTERVAL).await;
    }
}
