//! Startup diagnostics for `[[plugin]] exclusive_gpu = true` configurations
//! that leave resident native models outside `NativeModelLifecycle`.
use mesh_llm_config::RuntimeMode;

use super::is_on_demand_managed;
use crate::plugin::MeshConfig;

/// Reason why `[[plugin]] exclusive_gpu = true` will not evict one or more
/// resident native models at runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExclusiveGpuHandoffWarning {
    /// Explicit CLI `--model` / `--gguf` flags (or auto-selected CLI models)
    /// skip installing `NativeModelLifecycle` altogether.
    CliModelsDisableLifecycle { plugins: Vec<String> },
    /// One or more configured native `[[models]]` entries remain outside
    /// `NativeModelLifecycle` (for example default `lifecycle.load = "startup"`
    /// or duplicate native model names) and stay resident during handoff.
    UnmanagedNativeModels {
        plugins: Vec<String>,
        unmanaged_native_models: Vec<String>,
    },
}

impl ExclusiveGpuHandoffWarning {
    fn message(&self) -> String {
        match self {
            Self::CliModelsDisableLifecycle { plugins } => format!(
                "exclusive_gpu is enabled on plugin(s) ({}), but explicit CLI --model/--gguf \
                 options (or an auto-selected startup model) disable on-demand native model \
                 lifecycle; native models will stay resident during plugin requests. Move native \
                 models into [[models]] with [models.lifecycle] load = \"on_demand\" to enable \
                 automatic VRAM handoff",
                plugins.join(", ")
            ),
            Self::UnmanagedNativeModels {
                plugins,
                unmanaged_native_models,
            } => format!(
                "exclusive_gpu is enabled on plugin(s) ({}), but native model(s) ({}) are not \
                 managed by on-demand lifecycle and will stay resident during plugin requests; \
                 set [models.lifecycle] load = \"on_demand\" (with unique model names) to enable \
                 automatic VRAM handoff",
                plugins.join(", "),
                unmanaged_native_models.join(", ")
            ),
        }
    }

    fn emit(&self) {
        let _ = mesh_llm_events::emit_event(mesh_llm_events::OutputEvent::Warning {
            message: self.message(),
            context: Some("plugins".to_string()),
        });
    }
}

/// Emit a startup warning when enabled `exclusive_gpu = true` plugins have
/// resident native models that `NativeModelLifecycle` will not evict.
pub(in crate::runtime) fn warn_exclusive_gpu_handoff(
    config: &MeshConfig,
    effective_mode: RuntimeMode,
    cli_has_explicit_models: bool,
) {
    if let Some(warning) =
        exclusive_gpu_handoff_warning(config, effective_mode, cli_has_explicit_models)
    {
        warning.emit();
    }
}

/// Evaluate whether enabled `exclusive_gpu = true` plugins have resident native
/// models that `NativeModelLifecycle` will not evict.
fn exclusive_gpu_handoff_warning(
    config: &MeshConfig,
    effective_mode: RuntimeMode,
    cli_has_explicit_models: bool,
) -> Option<ExclusiveGpuHandoffWarning> {
    if effective_mode == RuntimeMode::Client {
        return None;
    }

    let plugins: Vec<String> = config
        .plugins
        .iter()
        .filter(|plugin| plugin.enabled != Some(false) && plugin.exclusive_gpu_enabled())
        .map(|plugin| plugin.name.clone())
        .collect();
    if plugins.is_empty() {
        return None;
    }

    if cli_has_explicit_models {
        return Some(ExclusiveGpuHandoffWarning::CliModelsDisableLifecycle { plugins });
    }

    if effective_mode == RuntimeMode::OnDemand {
        return None;
    }

    let mut unmanaged_native_models = Vec::new();
    for model in &config.models {
        if model.provider.is_none()
            && !is_on_demand_managed(config, model)
            && !unmanaged_native_models.contains(&model.model)
        {
            unmanaged_native_models.push(model.model.clone());
        }
    }
    if unmanaged_native_models.is_empty() {
        return None;
    }

    Some(ExclusiveGpuHandoffWarning::UnmanagedNativeModels {
        plugins,
        unmanaged_native_models,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_config(toml_source: &str) -> MeshConfig {
        toml::from_str(toml_source).expect("test config should parse")
    }

    #[test]
    fn no_warning_when_no_plugin_enables_exclusive_gpu() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"

[[models]]
model = "Qwen3-4B-Q4_K_M"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::Serve, false),
            None
        );
    }

    #[test]
    fn no_warning_when_exclusive_gpu_plugin_is_disabled() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
enabled = false
exclusive_gpu = true

[[models]]
model = "Qwen3-4B-Q4_K_M"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::Serve, false),
            None
        );
    }

    #[test]
    fn no_warning_in_client_mode() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "Qwen3-4B-Q4_K_M"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::Client, true),
            None
        );
    }

    #[test]
    fn warns_when_cli_explicit_models_disable_lifecycle() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "Qwen3-4B-Q4_K_M"
[models.lifecycle]
load = "on_demand"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::Serve, true),
            Some(ExclusiveGpuHandoffWarning::CliModelsDisableLifecycle {
                plugins: vec!["gpu-worker".to_owned()],
            })
        );
    }

    #[test]
    fn warns_when_native_model_uses_default_startup_load() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "Qwen3-4B-Q4_K_M"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::Serve, false),
            Some(ExclusiveGpuHandoffWarning::UnmanagedNativeModels {
                plugins: vec!["gpu-worker".to_owned()],
                unmanaged_native_models: vec!["Qwen3-4B-Q4_K_M".to_owned()],
            })
        );
    }

    #[test]
    fn warns_on_mixed_startup_and_on_demand_native_models() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "Qwen3-0.6B-Q4_K_M"
[models.lifecycle]
load = "on_demand"

[[models]]
model = "Qwen3-4B-Q4_K_M"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::Serve, false),
            Some(ExclusiveGpuHandoffWarning::UnmanagedNativeModels {
                plugins: vec!["gpu-worker".to_owned()],
                unmanaged_native_models: vec!["Qwen3-4B-Q4_K_M".to_owned()],
            })
        );
    }

    #[test]
    fn warns_when_duplicate_native_model_names_bypass_on_demand_lifecycle() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "Qwen3-4B-Q4_K_M"
[models.lifecycle]
load = "on_demand"

[[models]]
model = "Qwen3-4B-Q4_K_M"
[models.lifecycle]
load = "on_demand"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::Serve, false),
            Some(ExclusiveGpuHandoffWarning::UnmanagedNativeModels {
                plugins: vec!["gpu-worker".to_owned()],
                unmanaged_native_models: vec!["Qwen3-4B-Q4_K_M".to_owned()],
            })
        );
    }

    #[test]
    fn no_warning_when_all_native_models_are_on_demand_or_plugin_only() {
        let on_demand_config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "Qwen3-4B-Q4_K_M"
[models.lifecycle]
load = "on_demand"

[[models]]
model = "unsloth/Qwen3-30B-A3B-GGUF"
provider = "gpu-worker"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&on_demand_config, RuntimeMode::Serve, false),
            None
        );

        let plugin_only_config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "unsloth/Qwen3-30B-A3B-GGUF"
provider = "gpu-worker"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&plugin_only_config, RuntimeMode::Serve, false),
            None
        );
    }

    #[test]
    fn no_warning_in_runtime_on_demand_mode_without_cli_models() {
        let config = parse_config(
            r#"
[[plugin]]
name = "gpu-worker"
exclusive_gpu = true

[[models]]
model = "Qwen3-4B-Q4_K_M"
"#,
        );
        assert_eq!(
            exclusive_gpu_handoff_warning(&config, RuntimeMode::OnDemand, false),
            None
        );
    }

    #[test]
    fn warning_messages_include_plugin_and_model_names() {
        let cli_warning = ExclusiveGpuHandoffWarning::CliModelsDisableLifecycle {
            plugins: vec!["gpu-worker".to_owned()],
        };
        let cli_msg = cli_warning.message();
        assert!(cli_msg.contains("gpu-worker"));
        assert!(cli_msg.contains("load = \"on_demand\""));

        let unmanaged_warning = ExclusiveGpuHandoffWarning::UnmanagedNativeModels {
            plugins: vec!["gpu-worker".to_owned()],
            unmanaged_native_models: vec!["Qwen3-4B-Q4_K_M".to_owned()],
        };
        let unmanaged_msg = unmanaged_warning.message();
        assert!(unmanaged_msg.contains("gpu-worker"));
        assert!(unmanaged_msg.contains("Qwen3-4B-Q4_K_M"));
        assert!(unmanaged_msg.contains("load = \"on_demand\""));
    }
}
