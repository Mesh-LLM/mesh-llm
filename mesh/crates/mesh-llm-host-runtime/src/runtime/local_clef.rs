use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use mesh_llm_events::{OutputEvent, emit_event};
use skippy_api::serving::{check_decision_context_tokens, default_decision_context_tokens};

use super::capacity::runtime_model_required_bytes;
use super::local::{
    DedicatedModel, LocalOpenAiModelStartSpec, LocalRuntimeBackendHandle, LocalRuntimeModelHandle,
    ModelLoadSource, report_model_loaded_analytics,
};
use super::split_planning::format_gb;
use crate::{inference::skippy, mesh, models};

pub(super) const CLEF_ARCHITECTURE: &str = "clef";

pub(super) fn is_clef(meta: Option<&models::gguf::GgufCompactMeta>) -> bool {
    meta.is_some_and(|meta| meta.architecture == CLEF_ARCHITECTURE)
}

pub(super) fn uses_cpu(meta: Option<&models::gguf::GgufCompactMeta>, device: Option<&str>) -> bool {
    is_clef(meta) && device.is_some_and(|device| device.eq_ignore_ascii_case("cpu"))
}

fn context_tokens(
    meta: &models::gguf::GgufCompactMeta,
    override_tokens: Option<u32>,
) -> Result<u32> {
    let tokens = override_tokens
        .or_else(|| default_decision_context_tokens(meta))
        .context("missing Clef decision context")?;
    ensure!(tokens > 0, "Clef requires a positive context size");
    check_decision_context_tokens(meta, tokens)?;
    Ok(tokens)
}

pub(super) fn clef_resident_bytes(
    weights: u64,
    meta: &models::gguf::GgufCompactMeta,
    override_tokens: Option<u32>,
) -> Result<u64> {
    let tokens = u64::from(context_tokens(meta, override_tokens)?);
    let heads = u64::from(meta.head_count.max(32));
    let width = u64::from(meta.embedding_size.max(4096));
    // A joint read can hold the dense mask, attention scores and softmax
    // together with the token activations, even though it has no decode cache.
    let reserve = 8 * (heads + 1) * tokens * tokens + 64 * tokens * width;
    Ok(weights.saturating_add(reserve))
}

fn placement(spec: &LocalOpenAiModelStartSpec<'_>) -> Result<Option<usize>> {
    match spec.device_override.as_deref() {
        Some(device) if device.eq_ignore_ascii_case("cpu") => Ok(Some(0)),
        None | Some("auto") if spec.pinned_gpu.is_none() => Ok(None),
        _ => anyhow::bail!("Clef supports the runtime's default accelerator placement or CPU"),
    }
}

pub(super) async fn start_local_clef_model(
    spec: LocalOpenAiModelStartSpec<'_>,
    model_name: String,
    weights: u64,
    meta: &models::gguf::GgufCompactMeta,
) -> Result<(
    String,
    LocalRuntimeModelHandle,
    tokio::sync::oneshot::Receiver<()>,
)> {
    let tokens = context_tokens(meta, spec.ctx_size_override)?;
    let required = runtime_model_required_bytes(clef_resident_bytes(weights, meta, Some(tokens))?);
    ensure!(
        spec.capacity_budget_bytes >= required,
        "Clef requires {} for weights and its joint read, local capacity is {}",
        format_gb(required),
        format_gb(spec.capacity_budget_bytes)
    );
    let gpu_layers = placement(&spec)?;
    let path = spec.model_path.to_path_buf();
    let _ = emit_event(OutputEvent::ModelLoading {
        model: model_name.clone(),
        source: None,
    });
    let model = tokio::task::spawn_blocking(move || {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        skippy_runtime::ClefModel::open(path, tokens as usize, threads, gpu_layers).map(Arc::new)
    })
    .await
    .context("join load Clef model task")??;
    let mut capabilities = models::runtime_verified_model_capabilities(
        &model_name,
        spec.model_path,
        models::runtime_media_capability_evidence(None).await,
    );
    capabilities.upgrade_system_one(models::CapabilityLevel::Supported);
    let backend = Arc::new(skippy_serving::DecisionModelBackend::new(
        &model_name,
        model.clone(),
    ));
    let http = skippy::start_dedicated_http_on(&model_name, backend, spec.http_bind_addr);
    let _ = emit_event(OutputEvent::Info {
        message: "Clef validates decisions against the System One schema. OpenAI guardrails apply to chat and completion requests.".into(),
        context: Some(format!("model={model_name}")),
    });
    let _ = emit_event(OutputEvent::ModelLoaded {
        model: model_name.clone(),
        bytes: None,
    });
    report_model_loaded_analytics(&model_name, ModelLoadSource::DirectGguf, Some(meta));
    let (death_tx, death_rx) = tokio::sync::oneshot::channel();
    Ok((
        model_name,
        LocalRuntimeModelHandle {
            port: http.port(),
            backend: "skippy".into(),
            context_length: u32::try_from(model.info().context_tokens).unwrap_or(tokens),
            slots: 1,
            capabilities,
            workload_class: mesh::ModelWorkloadClass::Decision,
            discovery_metadata: None,
            thinking: None,
            receipts: false,
            inner: LocalRuntimeBackendHandle::Dedicated {
                model: DedicatedModel::Clef(model),
                http,
                _death_tx: death_tx,
            },
        },
        death_rx,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_tracks_the_joint_context_and_rejects_oversized_reads() {
        let meta = models::gguf::GgufCompactMeta {
            architecture: CLEF_ARCHITECTURE.into(),
            ..Default::default()
        };
        let weights = 5_000_000_000;
        let default = clef_resident_bytes(weights, &meta, None).unwrap();
        assert_eq!(
            default,
            clef_resident_bytes(weights, &meta, Some(2048)).unwrap()
        );
        assert!(default > weights);
        assert!(clef_resident_bytes(weights, &meta, Some(4096)).unwrap() > default);
        assert!(clef_resident_bytes(weights, &meta, Some(8193)).is_err());
    }
}
