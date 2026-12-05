//! Run a Skippy ONNX bundle as a dedicated Mesh serving instance.

use std::path::Path;

use anyhow::{Result, ensure};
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
    let task = bundle.task();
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
    let http = skippy::start_onnx_http_on(&models, spec.http_bind_addr);
    let (death_tx, death_rx) = tokio::sync::oneshot::channel();
    let (workload_class, capabilities) = workload(task);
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

fn workload(task: onnx::OnnxTask) -> (ModelWorkloadClass, ModelCapabilities) {
    use onnx::OnnxTask;

    let mut caps = ModelCapabilities::default();
    let class = match task {
        OnnxTask::Transcription => {
            caps.audio = CapabilityLevel::Supported;
            ModelWorkloadClass::Transcription
        }
        OnnxTask::TextEmbedding => ModelWorkloadClass::Embedding,
        OnnxTask::DocumentOcr => ModelWorkloadClass::DocumentOcr,
        OnnxTask::ImageTextSimilarity => ModelWorkloadClass::ImageTextSimilarity,
        OnnxTask::DepthEstimation => ModelWorkloadClass::DepthEstimation,
        OnnxTask::ImageClassification => ModelWorkloadClass::ImageClassification,
    };
    (class, caps.normalize())
}
