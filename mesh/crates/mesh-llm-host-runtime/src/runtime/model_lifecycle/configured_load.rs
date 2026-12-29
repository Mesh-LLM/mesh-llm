//! Cold configured loads use the same source and device planning as eager startup.
use super::*;
use crate::inference::skippy;
use crate::runtime::startup_models;
use std::path::Path;

pub(super) struct ConfiguredLoadPlan {
    pub(super) plan: startup_models::StartupModelPlan,
    pub(super) capacity_bytes: u64,
}

/// Resolve projector and native sources before capacity admission, preserving CLI device precedence.
pub(super) async fn prepare(
    ctx: &RunAutoRuntimeLoopContext<'_>,
    config: &plugin::MeshConfig,
    model: &plugin::ModelConfigEntry,
    profile: &str,
) -> Result<ConfiguredLoadPlan> {
    let spec =
        crate::runtime::native_model_lifecycle::sources::startup_spec(config, ctx.options, model)?;
    let source_policy_id = local_onnx_policy_id(model, config.defaults.as_ref(), &spec.model_ref);
    if let Some(model_id) = source_policy_id.as_deref() {
        // Cold retries must restore the pre-accept guard before awaiting
        // resolution, even if the last instance retired the public policy.
        skippy::register_local_source_policy(model_id, profile, spec.local_source_required);
    }
    let mut plans = async {
        let specs = std::slice::from_ref(&spec);
        let mut plans = startup_models::resolve_startup_models(specs, false).await?;
        startup_models::preflight_pinned_startup_models(
            config,
            specs,
            &mut plans,
            ctx.options.llama_flavor,
            None,
        )?;
        Ok::<_, anyhow::Error>(plans)
    }
    .await
    .inspect_err(|_| {
        // A known local bundle received its public policy before stage accept.
        // Retire it here if resolution or preflight failed before admission.
        if let Some(model_id) = source_policy_id.as_deref() {
            super::unload::unregister_local_source_policy_if_unused(ctx, model_id, profile);
        }
    })?;
    let mut plan = plans.remove(0);
    plan.declared_ref = configured_model_id(model, config.defaults.as_ref(), &plan.resolved_path);
    Ok(ConfiguredLoadPlan {
        capacity_bytes: capacity_bytes(ctx, &plan),
        plan,
    })
}

/// Resolve the projector and device of a configured model whose load has already found `source`.
/// The plan holds nothing else: the load keeps its own source and name.
pub(super) async fn prepare_hardware(
    ctx: &RunAutoRuntimeLoopContext<'_>,
    config: &plugin::MeshConfig,
    model: &plugin::ModelConfigEntry,
    source: &Path,
    name: &str,
    local_only: bool,
) -> Result<ConfiguredLoadPlan> {
    // The spec checks the source it is given, and the config may name one this load doesn't open.
    // Such a path must be a regular file, while a source can also be a link or a package.
    let mut opened = model.clone();
    opened.model = source.display().to_string();
    if let Some(hardware) = opened.hardware.as_mut() {
        hardware.model_path = None;
    }
    let mut opened_config = config.clone();
    let defaults = opened_config.defaults.as_mut();
    if let Some(hardware) = defaults.and_then(|defaults| defaults.hardware.as_mut()) {
        hardware.model_path = None;
    }
    let spec = crate::runtime::native_model_lifecycle::sources::startup_spec(
        &opened_config,
        ctx.options,
        &opened,
    )?;
    let mmproj_path = match spec.mmproj_ref.as_deref() {
        Some(projector) if spec.local_source_required => {
            let projector_id = format!("{name} multimodal projector");
            startup_models::validate_local_required_source(projector, &projector_id)?;
            Some(projector.canonicalize()?)
        }
        Some(projector) if local_only => {
            anyhow::ensure!(
                projector.is_file(),
                "reconciliation requires a local projector for {name}"
            );
            Some(projector.to_owned())
        }
        Some(projector) => Some(
            super::configured_row::with_download_sources_of(Some(model), resolve_model(projector))
                .await?,
        ),
        None => None,
    };
    let mut plan = startup_models::StartupModelPlan {
        declared_ref: name.to_string(),
        mmproj_path,
        gpu_id: spec.gpu_id.clone(),
        ..Default::default()
    };
    startup_models::preflight_pinned_startup_models(
        config,
        std::slice::from_ref(&spec),
        std::slice::from_mut(&mut plan),
        ctx.options.llama_flavor,
        None,
    )?;
    Ok(ConfiguredLoadPlan {
        capacity_bytes: capacity_bytes(ctx, &plan),
        plan,
    })
}

fn capacity_bytes(
    ctx: &RunAutoRuntimeLoopContext<'_>,
    plan: &startup_models::StartupModelPlan,
) -> u64 {
    plan.pinned_gpu
        .as_ref()
        .map(|gpu| gpu.allocatable_vram_bytes())
        .unwrap_or_else(|| ctx.node.local_runtime_capacity_bytes())
}

fn local_onnx_policy_id(
    model: &plugin::ModelConfigEntry,
    defaults: Option<&plugin::ModelConfigDefaults>,
    path: &Path,
) -> Option<String> {
    if !path.is_absolute() {
        return None;
    }
    let path = path.canonicalize().ok()?;
    super::super::local_onnx::bundle(&path).ok().flatten()?;
    Some(configured_model_id(model, defaults, &path))
}

pub(super) fn configured_model_id(
    model: &plugin::ModelConfigEntry,
    defaults: Option<&plugin::ModelConfigDefaults>,
    resolved_path: &Path,
) -> String {
    // Preserve the configured logical ID for models with the same local filename.
    let alias = startup_models::configured_server_alias(model, defaults)
        .or_else(|| crate::runtime::local_synthetic::display_name(resolved_path));
    super::super::model_presentation::onnx_model_id(
        alias.as_deref().unwrap_or(&model.model),
        resolved_path,
    )
}

/// Include explicitly resolved projector storage in the same device admission pool.
pub(super) fn model_and_projector_bytes(weights: u64, projector: Option<&Path>) -> Result<u64> {
    let projector = projector
        .map(std::fs::metadata)
        .transpose()?
        .map(|file| file.len())
        .unwrap_or(0);
    Ok(weights.saturating_add(projector))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_onnx_id_uses_the_resolved_artifact() {
        let model = plugin::ModelConfigEntry {
            model: "https://huggingface.co/example/encoder/resolve/main/onnx/model.onnx?download=1#graph"
                .into(),
            ..Default::default()
        };
        let path = Path::new("models--example--encoder/snapshots/01234567/onnx/model.onnx");

        assert_eq!(
            configured_model_id(&model, None, path),
            "example/encoder@01234567:onnx/model.onnx"
        );
    }

    #[test]
    fn configured_projector_is_included_in_device_admission() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), [0u8; 123]).unwrap();
        assert_eq!(
            model_and_projector_bytes(1000, Some(file.path())).unwrap(),
            1123
        );
        assert_eq!(model_and_projector_bytes(1000, None).unwrap(), 1000);
        assert!(
            model_and_projector_bytes(1000, Some(Path::new("/missing/native-projector"))).is_err()
        );
    }
}
