//! ONNX task serving backed by the Skippy ONNX runtime.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use mesh_llm_events::{OutputEvent, emit_event};
use skippy_api::serving::{managed::ManagedModels, onnx};

use crate::inference::skippy;
use crate::mesh::ModelWorkloadClass;
use crate::models::{CapabilityLevel, ModelCapabilities};
use crate::runtime::local::{
    DedicatedModel, LocalOpenAiModelStartSpec, LocalRuntimeBackendHandle, LocalRuntimeModelHandle,
};
use crate::runtime::{StartupPinnedGpuTarget, capacity, split_planning};

pub(crate) fn bundle(path: &Path) -> Result<Option<onnx::ModelBundle>> {
    let bundle = onnx::ModelBundle::from_path(path);
    ensure!(
        bundle.is_some() || path.extension().is_none_or(|ext| ext != "onnx"),
        "incomplete or unsupported ONNX model bundle at {}",
        path.display()
    );
    Ok(bundle)
}

/// Whether a resolved model path is a complete ONNX bundle this build can serve.
pub(crate) fn is_bundle_path(path: &Path) -> bool {
    onnx::ModelBundle::from_path(path).is_some()
}

/// The on-disk size of the ONNX bundle at `path`, when `path` is one.
pub(crate) fn bundle_bytes(path: &Path) -> Result<Option<u64>> {
    bundle(path)?.map(|bundle| bundle.asset_bytes()).transpose()
}

pub(crate) async fn start(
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
    let required = capacity::runtime_model_required_bytes(bytes);
    ensure!(
        spec.capacity_budget_bytes >= required,
        "ONNX bundle requires {} of local capacity",
        split_planning::format_gb(required)
    );
    let device = device_selection(spec.device_override.as_deref(), spec.pinned_gpu)?.resolve()?;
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

pub(crate) fn device_selection(
    device_override: Option<&str>,
    pinned_gpu: Option<&StartupPinnedGpuTarget>,
) -> Result<onnx::DeviceSelection> {
    match device_override.map(str::trim) {
        Some(value) if value.eq_ignore_ascii_case("cpu") => Ok(onnx::DeviceSelection::Cpu),
        Some(value) if value.eq_ignore_ascii_case("ane") => Ok(onnx::DeviceSelection::Ane),
        Some(value) if value.eq_ignore_ascii_case("auto") => Ok(onnx::DeviceSelection::Auto),
        Some(value) => {
            let Some(gpu) = pinned_gpu.filter(|gpu| gpu.backend_device.eq_ignore_ascii_case(value))
            else {
                anyhow::bail!("unsupported ONNX device selection {value}; use CPU, ANE, or auto");
            };
            pinned_device_selection(gpu)
        }
        None => pinned_gpu.map_or(Ok(onnx::DeviceSelection::Auto), pinned_device_selection),
    }
}

pub(crate) fn is_cpu_execution(selection: onnx::DeviceSelection) -> Result<bool> {
    match selection {
        onnx::DeviceSelection::Cpu => {
            selection.resolve()?;
            Ok(true)
        }
        onnx::DeviceSelection::Ane => {
            selection.resolve()?;
            Ok(false)
        }
        onnx::DeviceSelection::Auto => {
            selection.resolve()?;
            Ok(onnx::DeviceSelection::Ane.resolve().is_err())
        }
    }
}

fn pinned_device_selection(gpu: &StartupPinnedGpuTarget) -> Result<onnx::DeviceSelection> {
    anyhow::ensure!(
        gpu.unified_memory && gpu.backend_device.to_ascii_uppercase().starts_with("MTL"),
        "Skippy ONNX does not support pinned device {}; supported accelerated placement is ANE",
        gpu.backend_device
    );
    Ok(onnx::DeviceSelection::Ane)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pinned_gpu(backend_device: &str, unified_memory: bool) -> StartupPinnedGpuTarget {
        StartupPinnedGpuTarget {
            unified_memory,
            index: 0,
            stable_id: "test-gpu".to_string(),
            backend_device: backend_device.to_string(),
            vram_bytes: 1024,
            reserved_bytes: None,
        }
    }

    #[test]
    fn onnx_defaults_to_automatic_device_selection() {
        assert_eq!(
            device_selection(None, None).unwrap(),
            onnx::DeviceSelection::Auto
        );
    }

    #[test]
    fn explicit_cpu_selection_overrides_a_pinned_gpu() {
        let gpu = pinned_gpu("CUDA0", false);
        assert_eq!(
            device_selection(Some("CPU"), Some(&gpu)).unwrap(),
            onnx::DeviceSelection::Cpu
        );
    }

    #[test]
    fn apple_silicon_metal_pin_maps_to_ane() {
        let gpu = pinned_gpu("MTL0", true);
        assert_eq!(
            device_selection(None, Some(&gpu)).unwrap(),
            onnx::DeviceSelection::Ane
        );
        assert_eq!(
            device_selection(Some("MTL0"), Some(&gpu)).unwrap(),
            onnx::DeviceSelection::Ane
        );
    }

    #[test]
    fn unsupported_pinned_gpu_is_rejected_instead_of_becoming_auto() {
        let gpu = pinned_gpu("CUDA0", false);
        let error = device_selection(None, Some(&gpu)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not support pinned device CUDA0")
        );
    }
}
