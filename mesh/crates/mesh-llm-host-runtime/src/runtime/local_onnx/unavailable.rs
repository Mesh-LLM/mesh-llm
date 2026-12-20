//! Placeholder for ONNX task serving in builds without the ONNX runtime.
//!
//! A host built without the `onnx-task-runtime` feature cannot serve ONNX task
//! models locally. It still recognises an `.onnx` model reference so the user
//! gets a clear explanation instead of a "model not found" error, and it never
//! reports a bundle, so every sizing and launch path treats the model as
//! non-ONNX and the request routes to a peer that can serve it.

use std::path::Path;

use anyhow::Result;

use crate::runtime::StartupPinnedGpuTarget;
use crate::runtime::local::{LocalOpenAiModelStartSpec, LocalRuntimeModelHandle};

/// Uninhabited: a build without the ONNX runtime never produces a bundle, so a
/// launch can only be reached by a bundle this build cannot have made.
pub(crate) enum ModelBundle {}

pub(crate) fn bundle(path: &Path) -> Result<Option<ModelBundle>> {
    anyhow::ensure!(
        path.extension().is_none_or(|ext| ext != "onnx"),
        "this build has no ONNX task runtime, so it cannot serve the ONNX model at {}; \
         use a mesh-llm build with the onnx-task-runtime feature, or join a mesh that \
         advertises this model",
        path.display()
    );
    Ok(None)
}

pub(crate) async fn start(
    spec: LocalOpenAiModelStartSpec<'_>,
    model: String,
    bundle: ModelBundle,
) -> Result<(
    String,
    LocalRuntimeModelHandle,
    tokio::sync::oneshot::Receiver<()>,
)> {
    let _ = (spec, model);
    match bundle {}
}

/// CPU-only: this build has no accelerated ONNX placement to fall back to.
pub(crate) struct DeviceSelection;

pub(crate) fn device_selection(
    device_override: Option<&str>,
    pinned_gpu: Option<&StartupPinnedGpuTarget>,
) -> Result<DeviceSelection> {
    match device_override.map(str::trim) {
        None => Ok(DeviceSelection),
        Some(value)
            if value.eq_ignore_ascii_case("cpu")
                || value.eq_ignore_ascii_case("auto")
                || pinned_gpu.is_some_and(|gpu| gpu.backend_device.eq_ignore_ascii_case(value)) =>
        {
            Ok(DeviceSelection)
        }
        Some(value) => anyhow::bail!(
            "unsupported ONNX device selection {value}; this build has no ONNX task runtime"
        ),
    }
}

pub(crate) fn is_cpu_execution(_selection: DeviceSelection) -> Result<bool> {
    Ok(true)
}

/// Whether a resolved model path is a complete ONNX bundle this build can serve.
pub(crate) fn is_bundle_path(_path: &Path) -> bool {
    false
}

/// The on-disk size of the ONNX bundle at `path`, when `path` is one.
pub(crate) fn bundle_bytes(path: &Path) -> Result<Option<u64>> {
    let _ = bundle(path)?;
    Ok(None)
}
