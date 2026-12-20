use anyhow::Result;
use std::path::{Path, PathBuf};

use crate::plugin;
use crate::runtime::RuntimeOptions;
use crate::runtime::local::{LocalOpenAiModelStartSpec, LocalRuntimeModelHandle};

pub(crate) fn is_active() -> bool {
    false
}

pub(crate) fn options_or_config_use_synthetic(
    _options: &RuntimeOptions,
    _config: &plugin::MeshConfig,
) -> bool {
    false
}

pub(crate) fn skips_native_runtime_init(
    _options: &RuntimeOptions,
    _config: &plugin::MeshConfig,
) -> bool {
    false
}

pub(crate) fn is_synthetic_path(_path: &Path) -> bool {
    false
}

pub(crate) fn display_name(_path: &Path) -> Option<String> {
    None
}

pub(crate) fn model_bytes(_path: &Path) -> Option<u64> {
    None
}

pub(crate) fn resolve_synthetic_spec(_raw: &str) -> Option<PathBuf> {
    None
}

pub(crate) fn validate_safety_constraints(_options: &RuntimeOptions) -> Result<()> {
    Ok(())
}

pub(crate) fn validate_configured_safety_constraints(
    _options: &RuntimeOptions,
    _config: &plugin::MeshConfig,
) -> Result<()> {
    Ok(())
}

pub(in crate::runtime) async fn start(
    _spec: LocalOpenAiModelStartSpec<'_>,
    _runtime_model_name: String,
) -> Result<(
    String,
    LocalRuntimeModelHandle,
    tokio::sync::oneshot::Receiver<()>,
)> {
    anyhow::bail!("synthetic runtime is not compiled into this binary")
}
