//! Run a Skippy ONNX bundle as a dedicated Mesh serving instance.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use mesh_llm_events::{OutputEvent, emit_event};
use skippy_api::serving::{managed::ManagedModels, onnx};

use super::local::{
    DedicatedModel, LocalOpenAiModelStartSpec, LocalRuntimeBackendHandle, LocalRuntimeModelHandle,
};
use crate::inference::skippy;
use crate::mesh::ModelWorkloadClass;
use crate::models::{CapabilityLevel, ModelCapabilities};

pub(super) fn bundle(path: &Path) -> Result<Option<onnx::ModelBundle>> {
    let bundle = onnx::ModelBundle::from_path(path);
    ensure!(
        bundle.is_some() || path.extension().is_none_or(|ext| ext != "onnx"),
        "incomplete or unsupported ONNX model bundle at {}",
        path.display()
    );
    Ok(bundle)
}

pub(super) async fn start(
    spec: LocalOpenAiModelStartSpec<'_>,
    model: String,
    bundle: onnx::ModelBundle,
) -> Result<(
    String,
    LocalRuntimeModelHandle,
    tokio::sync::oneshot::Receiver<()>,
)> {
    ensure!(
        spec.mmproj_override.is_none(),
        "ONNX bundles supply their own model assets"
    );
    let bytes = bundle.asset_bytes()?;
    let required = super::capacity::runtime_model_required_bytes(bytes);
    ensure!(
        spec.capacity_budget_bytes >= required,
        "ONNX bundle requires {} of local capacity",
        super::split_planning::format_gb(required)
    );
    let device = match spec.device_override.as_deref() {
        Some(value) if value.eq_ignore_ascii_case("cpu") => onnx::DeviceSelection::Cpu,
        _ => onnx::DeviceSelection::Auto,
    }
    .resolve()?;
    let models = ManagedModels::new(None);
    let _ = emit_event(OutputEvent::ModelLoading {
        model: model.clone(),
        source: None,
    });
    models
        .load(
            model.clone(),
            onnx::loader(onnx::ModelConfig {
                model: model.clone(),
                bundle,
                options: onnx::SessionOptions {
                    device,
                    ..onnx::SessionOptions::cpu(4)
                },
                math: false,
                idle_timeout: None,
                request_defaults: Default::default(),
            }),
        )
        .await?;
    let discovery = models
        .backend()
        .models()
        .await?
        .into_iter()
        .find(|entry| entry.id == model)
        .context("Skippy ONNX model is missing from served-model discovery")?;
    let discovery_metadata = discovery
        .metadata
        .context("Skippy ONNX discovery did not include task metadata")?;
    let workload_class = discovery_metadata
        .workload_class
        .as_ref()
        .map(|value| serde_json::Value::String(value.clone()))
        .map(serde_json::from_value::<ModelWorkloadClass>)
        .transpose()
        .context("Skippy ONNX discovery included an invalid workload class")?
        .context("Skippy ONNX discovery did not include a workload class")?;
    ensure!(
        workload_class != ModelWorkloadClass::Unknown,
        "Skippy ONNX discovery included an unknown workload class"
    );
    let capabilities = capabilities_from_metadata(&discovery_metadata);
    let http = skippy::start_onnx_http_on(&models, spec.http_bind_addr);
    let (death_tx, death_rx) = tokio::sync::oneshot::channel();
    let _ = emit_event(OutputEvent::ModelLoaded {
        model: model.clone(),
        bytes: Some(bytes),
    });
    Ok((
        model.clone(),
        LocalRuntimeModelHandle {
            port: http.port(),
            backend: format!("skippy-onnx-{device:?}").to_ascii_lowercase(),
            context_length: 0,
            slots: 1,
            capabilities,
            workload_class,
            discovery_metadata: Some(discovery_metadata),
            thinking: None,
            receipts: false,
            inner: LocalRuntimeBackendHandle::Dedicated {
                model: DedicatedModel::Onnx { models, id: model },
                http,
                _death_tx: death_tx,
            },
        },
        death_rx,
    ))
}

fn capabilities_from_metadata(metadata: &skippy_inference_api::ModelMetadata) -> ModelCapabilities {
    let mut caps = ModelCapabilities::default();
    if metadata.input_modalities.iter().any(|item| item == "image") {
        caps.upgrade_vision(CapabilityLevel::Supported);
    }
    if metadata.input_modalities.iter().any(|item| item == "audio") {
        caps.upgrade_audio(CapabilityLevel::Supported);
    }
    caps.normalize()
}
