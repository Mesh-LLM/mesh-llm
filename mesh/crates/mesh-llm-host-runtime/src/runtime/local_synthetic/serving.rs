//! Lifecycle integration between the synthetic backend and MeshLLM's local serving loop.

use anyhow::Result;
use mesh_llm_events::{OutputEvent, emit_event};
use skippy_inference_api::InferenceBackend;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use super::backend::SyntheticInferenceBackend;
use super::faults::{check_load_gate, register_loaded_model, unregister_loaded_model};
use super::spec::{
    SyntheticModelSpec, SyntheticWorkload, is_synthetic_model_ref, parse_synthetic_model_ref,
    runtime_env_enabled,
};
use crate::inference::skippy;
use crate::plugin;
use crate::runtime::RuntimeOptions;
use crate::runtime::capacity::runtime_model_required_bytes;
use crate::runtime::context_planning::{
    CostAuthority, RuntimeResourcePlanBreakdown, direct_load_fit,
};
use crate::runtime::local::{
    DedicatedModel, LocalOpenAiModelStartSpec, LocalRuntimeBackendHandle, LocalRuntimeModelHandle,
};
use crate::runtime::local_memory_plan::{MemoryPlanStartPath, emit_memory_plan_resolved};
use crate::runtime::split_planning::format_gb;

/// RAII handle keeping a synthetic model registered while loaded.
pub(crate) struct SyntheticModelGuard {
    model_id: String,
}

impl Drop for SyntheticModelGuard {
    fn drop(&mut self) {
        unregister_loaded_model(&self.model_id);
    }
}

/// Returns whether synthetic runtime or virtual hardware simulation is active.
pub(crate) fn is_active() -> bool {
    runtime_env_enabled() || crate::system::hardware::simulated::is_active()
}

fn configured_model_refs(config: &plugin::MeshConfig) -> Vec<String> {
    let default_model_path = config
        .defaults
        .as_ref()
        .and_then(|defaults| defaults.hardware.as_ref())
        .and_then(|hardware| hardware.model_path.as_ref());
    config
        .models
        .iter()
        .filter(|entry| entry.provider.as_deref().is_none_or(str::is_empty))
        .map(|entry| {
            entry
                .hardware
                .as_ref()
                .and_then(|hardware| hardware.model_path.as_ref())
                .or(default_model_path)
                .cloned()
                .unwrap_or_else(|| entry.model.clone())
        })
        .collect()
}

fn effective_model_refs(options: &RuntimeOptions, config: &plugin::MeshConfig) -> Vec<String> {
    if !options.model.is_empty() || !options.gguf.is_empty() {
        return options
            .model
            .iter()
            .chain(options.gguf.iter())
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
    }
    configured_model_refs(config)
}

pub(crate) fn options_or_config_use_synthetic(
    options: &RuntimeOptions,
    config: &plugin::MeshConfig,
) -> bool {
    is_active()
        || effective_model_refs(options, config)
            .iter()
            .chain(configured_model_refs(config).iter())
            .any(|model| is_synthetic_model_ref(model))
}

/// Returns true only when every effective workload avoids the native Skippy
/// runtime (all effective models are `sim://`, or synthetic mode is active with
/// no real model workloads). Mixed real + synthetic workloads keep native init.
pub(crate) fn skips_native_runtime_init(
    options: &RuntimeOptions,
    config: &plugin::MeshConfig,
) -> bool {
    if (config.receipts.audit || config.receipts.require) && !config.receipts.offline {
        return false;
    }
    if configured_model_refs(config)
        .iter()
        .any(|model| !is_synthetic_model_ref(model))
    {
        return false;
    }
    let models = effective_model_refs(options, config);
    if !models.is_empty() {
        return models.iter().all(|model| is_synthetic_model_ref(model));
    }
    is_active()
}

pub(crate) fn is_synthetic_path(path: &Path) -> bool {
    is_synthetic_model_ref(&path.to_string_lossy())
}

pub(crate) fn resolve_synthetic_spec(raw: &str) -> Option<PathBuf> {
    if is_synthetic_model_ref(raw) {
        Some(PathBuf::from(raw.trim()))
    } else {
        None
    }
}

pub(crate) fn display_name(path: &Path) -> Option<String> {
    let raw = path.to_string_lossy();
    let spec = parse_synthetic_model_ref(&raw).ok().flatten()?;
    Some(spec.id)
}

pub(crate) fn model_bytes(path: &Path) -> Option<u64> {
    let raw = path.to_string_lossy();
    let spec = parse_synthetic_model_ref(&raw).ok().flatten()?;
    Some(spec.size_bytes)
}

/// Hard safety gate: simulated nodes can never publish to or join public Nostr meshes.
pub(crate) fn validate_safety_constraints(options: &RuntimeOptions) -> Result<()> {
    let uses_synthetic_model = options.model.iter().any(|p| is_synthetic_path(p))
        || options.gguf.iter().any(|p| is_synthetic_path(p));
    if !is_active() && !uses_synthetic_model {
        return Ok(());
    }
    // Fail fast on malformed scenario files or unknown hardware personas.
    let _ = super::spec::load_runtime_config()?;
    let active_profile = crate::system::hardware::simulated::load_active_profile()?;
    ensure_no_public_mesh_options(options)?;
    if let Some(profile) = active_profile {
        let _ = emit_event(OutputEvent::Warning {
            message: format!(
                "Synthetic hardware persona active: '{}' (private/local verification mode only)",
                profile.name
            ),
            context: None,
        });
    }
    if runtime_env_enabled() || uses_synthetic_model {
        let _ = emit_event(OutputEvent::Warning {
            message: "Synthetic inference runtime active (no native Skippy weights loaded; private/local verification mode only)".to_string(),
            context: None,
        });
    }
    Ok(())
}

/// Re-run the safety gate once `config.toml` has been loaded so configured
/// `[[models]]` synthetic entries cannot bypass `--publish`/`--auto`/`--discover`
/// restrictions.
pub(crate) fn validate_configured_safety_constraints(
    options: &RuntimeOptions,
    config: &plugin::MeshConfig,
) -> Result<()> {
    if !options_or_config_use_synthetic(options, config) {
        return Ok(());
    }
    let _ = super::spec::load_runtime_config()?;
    let _ = crate::system::hardware::simulated::load_active_profile()?;
    ensure_no_public_mesh_options(options)
}

fn ensure_no_public_mesh_options(options: &RuntimeOptions) -> Result<()> {
    anyhow::ensure!(
        !options.publish,
        "synthetic runtime / simulated hardware nodes cannot use --publish; run on a private or loopback mesh only"
    );
    anyhow::ensure!(
        !options.auto && options.discover.is_none(),
        "synthetic runtime / simulated hardware nodes cannot use --auto or --discover against public meshes; use --join <token> or local serve"
    );
    Ok(())
}

fn synthetic_memory_plan(
    budget_bytes: u64,
    model_bytes: u64,
    slots: usize,
    context_length: u32,
    slots_auto: bool,
    context_auto: bool,
) -> RuntimeResourcePlanBreakdown {
    let post_weight_budget = budget_bytes.saturating_sub(model_bytes);
    RuntimeResourcePlanBreakdown {
        vram_bytes: budget_bytes,
        model_bytes,
        projector_bytes: 0,
        speculative_bytes: 0,
        usable_post_weight_budget_bytes: post_weight_budget,
        kv_budget_bytes: post_weight_budget,
        planned_kv_bytes: 0,
        kv_bytes_per_token: 0,
        recurrent_bytes: 0,
        compute_charge_bytes: 0,
        cost_authority: CostAuthority::StaticEstimate,
        fit: direct_load_fit(
            budget_bytes,
            model_bytes,
            model_bytes,
            slots,
            context_length,
        ),
        slots,
        context_length,
        slots_auto,
        context_auto,
    }
}

/// Start a synthetic model on the real OpenAI/lifecycle/guardrail/QUIC serving surface.
pub(in crate::runtime) async fn start(
    spec: LocalOpenAiModelStartSpec<'_>,
    runtime_model_name: String,
) -> Result<(
    String,
    LocalRuntimeModelHandle,
    tokio::sync::oneshot::Receiver<()>,
)> {
    let raw = spec.model_path.to_string_lossy();
    let mut synthetic = parse_synthetic_model_ref(&raw)?
        .ok_or_else(|| anyhow::anyhow!("not a synthetic model ref: {raw}"))?;

    let load_delay_ms = check_load_gate(&synthetic.id)?;

    let required_bytes = runtime_model_required_bytes(synthetic.size_bytes);
    anyhow::ensure!(
        spec.capacity_budget_bytes >= required_bytes,
        "synthetic model '{}' requires {}, local capacity is {}",
        synthetic.id,
        format_gb(required_bytes),
        format_gb(spec.capacity_budget_bytes)
    );

    let effective_ctx = spec.ctx_size_override.unwrap_or(synthetic.context_length);
    synthetic.context_length = effective_ctx;
    let effective_slots = spec.parallel_override.unwrap_or(synthetic.slots).max(1);
    let model_name = if runtime_model_name.is_empty() {
        synthetic.id.clone()
    } else {
        runtime_model_name
    };

    emit_memory_plan_resolved(
        &model_name,
        Some(&synthetic_memory_plan(
            spec.capacity_budget_bytes,
            synthetic.size_bytes,
            effective_slots,
            effective_ctx,
            spec.parallel_override.is_none(),
            spec.ctx_size_override.is_none(),
        )),
        MemoryPlanStartPath::Direct,
    );

    let _ = emit_event(OutputEvent::ModelLoading {
        model: model_name.clone(),
        source: None,
    });
    if load_delay_ms > 0 {
        tokio::time::sleep(Duration::from_millis(load_delay_ms)).await;
    }

    let backend = wrap_synthetic_backend(model_name.clone(), &synthetic, &spec);
    let http = skippy::start_dedicated_http_on(&model_name, backend, spec.http_bind_addr);
    register_loaded_model(&model_name);

    let _ = emit_event(OutputEvent::ModelLoaded {
        model: model_name.clone(),
        bytes: Some(synthetic.size_bytes),
    });

    let (death_tx, death_rx) = tokio::sync::oneshot::channel();
    let capabilities = synthetic.capabilities();
    let workload_class = synthetic.workload_class();
    Ok((
        model_name.clone(),
        LocalRuntimeModelHandle {
            port: http.port(),
            backend: "synthetic".to_string(),
            context_length: effective_ctx,
            slots: effective_slots,
            capabilities,
            workload_class,
            discovery_metadata: None,
            thinking: None,
            receipts: false,
            inner: LocalRuntimeBackendHandle::Dedicated {
                model: DedicatedModel::Synthetic(SyntheticModelGuard {
                    model_id: model_name,
                }),
                http,
                _death_tx: death_tx,
            },
        },
        death_rx,
    ))
}

fn wrap_synthetic_backend(
    model_name: String,
    synthetic: &SyntheticModelSpec,
    spec: &LocalOpenAiModelStartSpec<'_>,
) -> Arc<dyn InferenceBackend> {
    let mut backend: Arc<dyn InferenceBackend> = Arc::new(SyntheticInferenceBackend::new(
        model_name,
        synthetic.clone(),
    ));
    if synthetic.workload == SyntheticWorkload::Causal {
        let guardrails = skippy::skippy_openai_guardrails_for_policy_handle(
            spec.openai_guardrail_policy.clone(),
        );
        backend = guardrails.wrap_backend_with_telemetry(
            backend,
            Some(synthetic.context_length as usize),
            spec.survey_telemetry.guardrail_sink(),
        );
        if let Some(policy) = spec.hook_policy.clone() {
            backend = Arc::new(skippy_inference_api::HookedInferenceBackend::new(
                backend, policy,
            ));
        }
    }
    backend
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::local_synthetic::spec::SimRuntimeEnvGuard;
    use serial_test::serial;

    #[test]
    fn synthetic_memory_plan_reports_static_weights_without_native_buffers() {
        let plan = synthetic_memory_plan(10_000, 2_000, 4, 1_000, true, false);
        assert_eq!(plan.cost_authority, CostAuthority::StaticEstimate);
        assert!(!plan.fit.is_rejected());
        assert_eq!(plan.usable_post_weight_budget_bytes, 8_000);
        assert_eq!(plan.kv_budget_bytes, 8_000);
        assert_eq!(plan.planned_kv_bytes, 0);
        assert_eq!(plan.recurrent_bytes, 0);
        assert_eq!(plan.compute_charge_bytes, 0);
        assert_eq!((plan.slots, plan.context_length), (4, 1_000));
        assert!(plan.slots_auto);
        assert!(!plan.context_auto);
    }

    struct SimHardwareEnvGuard {
        prev: Option<std::ffi::OsString>,
    }

    impl SimHardwareEnvGuard {
        fn set(value: Option<&str>) -> Self {
            let key = crate::system::hardware::simulated::SIM_HARDWARE_ENV;
            let prev = std::env::var_os(key);
            match value {
                // SAFETY: tests using SimHardwareEnvGuard are serialized under sim_runtime_env.
                Some(v) => unsafe { std::env::set_var(key, v) },
                // SAFETY: tests using SimHardwareEnvGuard are serialized under sim_runtime_env.
                None => unsafe { std::env::remove_var(key) },
            }
            Self { prev }
        }
    }

    impl Drop for SimHardwareEnvGuard {
        fn drop(&mut self) {
            let key = crate::system::hardware::simulated::SIM_HARDWARE_ENV;
            match self.prev.take() {
                // SAFETY: tests using SimHardwareEnvGuard are serialized under sim_runtime_env.
                Some(v) => unsafe { std::env::set_var(key, v) },
                // SAFETY: tests using SimHardwareEnvGuard are serialized under sim_runtime_env.
                None => unsafe { std::env::remove_var(key) },
            }
        }
    }

    fn config_with_models(models: &[&str]) -> plugin::MeshConfig {
        plugin::MeshConfig {
            models: models
                .iter()
                .map(|model| plugin::ModelConfigEntry {
                    model: (*model).to_string(),
                    ..plugin::ModelConfigEntry::default()
                })
                .collect(),
            ..plugin::MeshConfig::default()
        }
    }

    #[test]
    #[serial(sim_runtime_env)]
    fn configured_synthetic_model_rejects_publish_and_skips_native_init() {
        let _rt = SimRuntimeEnvGuard::set(None);
        let _hw = SimHardwareEnvGuard::set(None);
        let config = config_with_models(&["sim://small-1b"]);

        let publish_opts = RuntimeOptions {
            publish: true,
            ..RuntimeOptions::default()
        };
        assert!(
            validate_configured_safety_constraints(&publish_opts, &config).is_err(),
            "configured synthetic model must refuse --publish"
        );

        let explicit_real_publish_opts = RuntimeOptions {
            publish: true,
            model: vec![PathBuf::from("/tmp/real-model.gguf")],
            ..RuntimeOptions::default()
        };
        assert!(
            validate_configured_safety_constraints(&explicit_real_publish_opts, &config).is_err(),
            "configured synthetic model must still refuse --publish when CLI models are explicit"
        );

        let opts = RuntimeOptions::default();
        assert!(skips_native_runtime_init(&opts, &config));
        assert!(options_or_config_use_synthetic(&opts, &config));
    }

    #[test]
    #[serial(sim_runtime_env)]
    fn mixed_real_and_synthetic_workloads_keep_native_runtime_init() {
        let _rt = SimRuntimeEnvGuard::set(Some("1"));
        let _hw = SimHardwareEnvGuard::set(Some("8gb-rtx4060"));

        let mixed_cli = RuntimeOptions {
            model: vec![
                PathBuf::from("sim://small-1b"),
                PathBuf::from("/tmp/real-model.gguf"),
            ],
            ..RuntimeOptions::default()
        };
        assert!(
            !skips_native_runtime_init(&mixed_cli, &plugin::MeshConfig::default()),
            "mixed CLI workload with a real model must keep native runtime initialization"
        );

        let real_config = config_with_models(&["Qwen3-8B-Q4_K_M"]);
        assert!(
            !skips_native_runtime_init(&RuntimeOptions::default(), &real_config),
            "configured real model under simulated hardware must keep native runtime initialization"
        );

        let mut overridden_selector = config_with_models(&["sim://small-1b"]);
        overridden_selector.models[0].hardware = Some(mesh_llm_config::HardwareConfig {
            model_path: Some("/tmp/real-model.gguf".to_string()),
            ..Default::default()
        });
        assert!(
            !skips_native_runtime_init(&RuntimeOptions::default(), &overridden_selector),
            "configured hardware.model_path pointing to a real file must keep native runtime init"
        );

        let cli_synthetic_only = RuntimeOptions {
            model: vec![PathBuf::from("sim://small-1b")],
            ..RuntimeOptions::default()
        };
        assert!(
            !skips_native_runtime_init(&cli_synthetic_only, &real_config),
            "CLI sim:// model alongside a configured on-demand real model must keep native runtime init"
        );
        assert!(
            !skips_native_runtime_init(&cli_synthetic_only, &overridden_selector),
            "CLI sim:// model alongside a configured hardware.model_path real override must keep native runtime init"
        );

        assert!(
            skips_native_runtime_init(&RuntimeOptions::default(), &plugin::MeshConfig::default()),
            "empty on-demand node with synthetic env active should skip native runtime init"
        );
    }

    #[test]
    #[serial(sim_runtime_env)]
    fn duplicate_model_registrations_stay_listed_until_last_instance_unloads() {
        let _rt = SimRuntimeEnvGuard::set(None);
        let _hw = SimHardwareEnvGuard::set(None);
        crate::runtime::local_synthetic::faults::reset_for_test();

        register_loaded_model("shared-sim");
        let guard_a = SyntheticModelGuard {
            model_id: "shared-sim".to_string(),
        };
        register_loaded_model("shared-sim");
        let guard_b = SyntheticModelGuard {
            model_id: "shared-sim".to_string(),
        };

        assert_eq!(
            crate::runtime::local_synthetic::faults::snapshot().loaded_models,
            vec!["shared-sim".to_string()]
        );

        drop(guard_a);
        assert_eq!(
            crate::runtime::local_synthetic::faults::snapshot().loaded_models,
            vec!["shared-sim".to_string()],
            "first unload must not hide remaining live instance with the same served name"
        );

        drop(guard_b);
        assert!(
            crate::runtime::local_synthetic::faults::snapshot()
                .loaded_models
                .is_empty(),
            "last unload must remove the served name from loaded_models"
        );
        crate::runtime::local_synthetic::faults::reset_for_test();
    }
}
