use std::collections::BTreeSet;

use crate::{OpenAiExchangeGrant, built_in_config_schema, managed_models::ModelLifecycle};

#[test]
fn built_in_schema_exhaustiveness() {
    let schema = built_in_config_schema();
    let canonical_paths: BTreeSet<_> = schema
        .settings
        .iter()
        .map(|setting| setting.path.render())
        .collect();
    assert_eq!(
        canonical_paths.len(),
        schema.settings.len(),
        "duplicate canonical paths in built-in schema"
    );

    assert_eq!(
        schema.settings.len(),
        canonical_public_field_count(),
        "built-in schema count drifted from model-owned config leaf inventory"
    );

    for required in [
        "version",
        "gpu.assignment",
        "owner_control.bind",
        "runtime.debug",
        "runtime.listen_all",
        "telemetry.prompt_shape_metrics",
        "defaults.model_fit.ctx_size",
        "defaults.hardware.rpc_backend",
        "models.<model-ref>.hardware.device",
        "models.<model-ref>.throughput.sleep_idle_seconds",
        "models.<model-ref>.request_defaults.json_schema",
        "plugin.<plugin-name>.startup.connect_timeout_secs",
    ] {
        assert!(
            canonical_paths.contains(required),
            "missing built-in schema descriptor for {required}"
        );
    }
}

fn canonical_public_field_count() -> usize {
    let source_model = include_str!("model.rs");
    let source_multimodal = include_str!("model/multimodal.rs");
    let source_runtime = include_str!("model/runtime.rs");
    let sources = [
        source_model,
        source_multimodal,
        include_str!("model/native_runtime.rs"),
        source_runtime,
        include_str!("model/receipts.rs"),
        include_str!("model/downloads.rs"),
        include_str!("model/request_tiers.rs"),
        include_str!("model/network.rs"),
    ];
    let occurrences = [
        ("MeshConfig", 1usize),
        ("OwnerControlConfig", 1),
        ("ReceiptsConfig", 1),
        ("DownloadsConfig", 1),
        ("GpuConfig", 1),
        ("RuntimeConfig", 1),
        ("NativeRuntimeConfig", 1),
        ("RuntimeKvCacheConfig", 1),
        ("KvDiskTierConfig", 1),
        ("MeshRequirementsConfig", 1),
        ("ModelConfigEntry", 1),
        ("ModelFitConfig", 2),
        ("PrefixCacheConfig", 2),
        ("HardwareConfig", 2),
        ("ThroughputConfig", 2),
        ("ModelTopologyConfig", 2),
        ("SkippyConfig", 2),
        ("SpeculativeConfig", 2),
        ("RequestDefaultsConfig", 2),
        ("MultimodalConfig", 2),
        ("AdvancedServerConfig", 2),
        ("TelemetryConfig", 1),
        ("TelemetryMetricsConfig", 1),
        ("AuditConfig", 1),
        ("PluginConfigEntry", 1),
        ("PluginStartupConfig", 1),
        ("RuntimeActivityConfig", 1),
        ("LoggingConfig", 1),
        ("LoggingArtifactConfig", 1),
        ("LoggingWebhookConfig", 1),
        ("RequestTiersConfig", 1),
        ("NetworkConfig", 1),
    ];
    let nested = [
        "RequestTiersConfig",
        "GpuConfig",
        "MeshRequirementsConfig",
        "OwnerControlConfig",
        "ReceiptsConfig",
        "DownloadsConfig",
        "RuntimeConfig",
        "NativeRuntimeConfig",
        "RuntimeKvCacheConfig",
        "KvDiskTierConfig",
        "TelemetryConfig",
        "TelemetryMetricsConfig",
        "AuditConfig",
        "ModelConfigDefaults",
        "ModelConfigEntry",
        "ModelLifecycle",
        "ModelFitConfig",
        "PrefixCacheConfig",
        "HardwareConfig",
        "ThroughputConfig",
        "ModelTopologyConfig",
        "SkippyConfig",
        "SpeculativeConfig",
        "RequestDefaultsConfig",
        "MultimodalConfig",
        "AdvancedConfig",
        "AdvancedServerConfig",
        "PluginConfigEntry",
        "PluginStartupConfig",
        "OpenAiExchangeGrant",
        "RuntimeActivityConfig",
        "LoggingConfig",
        "LoggingArtifactConfig",
        "LoggingWebhookConfig",
        "NetworkConfig",
    ];
    let ignored = [
        "extra",
        "gpu_id_from_legacy_shim",
        "lifecycle_log_parser_source",
        "source_directory", // runtime origin, skipped by config serialization
        "lifecycle_log_parser_override",
        "download_override",
        "dns_fallback_override", // set from the environment, never saved
        "port_mapping_override", // set from the environment, never saved
        "settings",
    ];
    // The `[[models]]` and `[[plugin]]` lists hold entries, not leaves; a
    // field of the same name elsewhere is an ordinary leaf.
    let ignored_lists = [("MeshConfig", "models"), ("MeshConfig", "plugins")];

    // Both shared contracts serialize all their fields, including defaults.
    let mut total = [
        serde_json::to_value(ModelLifecycle::default()).unwrap(),
        serde_json::to_value(OpenAiExchangeGrant::default()).unwrap(),
    ]
    .iter()
    .map(|contract| contract.as_object().unwrap().len())
    .sum::<usize>();
    for (name, multiplier) in occurrences.iter() {
        let leafs = extract_struct_fields(&sources, name)
            .into_iter()
            .filter(|(field, ty)| {
                !ignored.contains(&field.as_str())
                    && !ignored_lists.contains(&(*name, field.as_str()))
                    && !is_legacy_flat_model_field(name, field)
                    && !nested
                        .iter()
                        .any(|nested_ty| contains_nested_type(ty, nested_ty))
            })
            .count();
        let contribution = leafs * multiplier;
        total += contribution;
    }
    total
}

fn extract_struct_fields(sources: &[&str], struct_name: &str) -> Vec<(String, String)> {
    let marker = format!("pub struct {struct_name} {{");
    let source = sources
        .iter()
        .find(|s| s.contains(&marker))
        .unwrap_or_else(|| panic!("struct {} not found in config model sources", struct_name));
    let start = source
        .find(&marker)
        .expect("marker was just confirmed present");
    let body = &source[start + marker.len()..];
    let end = body.find("\n}").expect("struct body terminator");

    body[..end]
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            line.strip_prefix("pub ")
                .and_then(|line| line.split_once(':'))
                .map(|(field, ty)| {
                    (
                        field.trim().to_string(),
                        ty.trim().trim_end_matches(',').to_string(),
                    )
                })
        })
        .collect()
}

fn contains_nested_type(type_name: &str, nested: &str) -> bool {
    if type_name == nested {
        return true;
    }
    let option = format!("Option<{nested}>");
    let vec = format!("Vec<{nested}>");
    if type_name == option || type_name == vec {
        return true;
    }
    if type_name.ends_with(&format!("::{nested}")) {
        return true;
    }
    if (type_name.starts_with("Option<") || type_name.starts_with("Vec<"))
        && type_name.ends_with(&format!("::{nested}>"))
    {
        return true;
    }
    false
}

fn is_legacy_flat_model_field(struct_name: &str, field: &str) -> bool {
    struct_name == "ModelConfigEntry"
        && matches!(
            field,
            "mmproj"
                | "ctx_size"
                | "gpu_id"
                | "parallel"
                | "cache_type_k"
                | "cache_type_v"
                | "batch"
                | "ubatch"
                | "flash_attention"
        )
}
