use super::super::{local_required_runtime_model_name, local_required_runtime_model_path};
use super::{
    normalize_runtime_model_request, normalize_runtime_model_request_for_config,
    resolve_runtime_model_config,
};
use mesh_llm_config::{
    HardwareConfig, MeshConfig, ModelConfigDefaults, ModelConfigEntry, ModelFitConfig, SkippyConfig,
};

fn strict_model(model: &str) -> ModelConfigEntry {
    ModelConfigEntry {
        model: model.to_string(),
        skippy: Some(SkippyConfig {
            source_policy: Some("local-required".to_string()),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn config_with(models: Vec<ModelConfigEntry>) -> MeshConfig {
    MeshConfig {
        models,
        ..Default::default()
    }
}

#[test]
fn unconfigured_strict_absolute_path_ignores_default_model_path() {
    let config = MeshConfig {
        defaults: Some(ModelConfigDefaults {
            hardware: Some(HardwareConfig {
                model_path: Some("/models/default.gguf".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };

    // A spec that is an absolute path is used as-is. Built from the temp
    // dir so the path is absolute on every platform: a leading slash is
    // rooted but not absolute on Windows, and the helper rejects it there.
    let requested = std::env::temp_dir().join("requested.gguf");
    assert_eq!(
        local_required_runtime_model_path(&config, None, &requested.to_string_lossy()),
        Some(requested)
    );
}

#[test]
fn configured_strict_model_inherits_default_model_path() {
    let config = MeshConfig {
        defaults: Some(ModelConfigDefaults {
            hardware: Some(HardwareConfig {
                model_path: Some("/models/default.gguf".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let configured = ModelConfigEntry {
        model: "org/model".to_string(),
        ..Default::default()
    };

    assert_eq!(
        local_required_runtime_model_path(&config, Some(&configured), "/models/requested.gguf",),
        Some("/models/default.gguf".into())
    );
}

#[test]
fn configured_model_rejects_unknown_profile_before_source_resolution() {
    let config = config_with(vec![strict_model("org/model")]);

    let error = resolve_runtime_model_config(&config, None, "org/model", "attacker")
        .expect_err("an unknown profile must not discard configured source policy");

    assert!(
        error
            .to_string()
            .contains("does not define runtime profile")
    );
}

#[test]
fn config_selector_applies_policy_to_a_concrete_runtime_path() {
    let configured = strict_model("org/model");
    let expected_profile = configured.derived_profile();
    let config = config_with(vec![configured]);

    let (resolved, profile) =
        resolve_runtime_model_config(&config, Some("org/model"), "/models/node-local.gguf", "")
            .expect("the logical selector should resolve independently of the local path");

    assert_eq!(
        resolved.map(|model| model.model.as_str()),
        Some("org/model")
    );
    assert_eq!(profile, expected_profile);
    assert_eq!(
        resolved
            .and_then(|model| model.skippy.as_ref())
            .and_then(|skippy| skippy.source_policy.as_deref()),
        Some("local-required")
    );
}

#[test]
fn missing_config_selector_fails_closed() {
    let config = config_with(vec![strict_model("org/model")]);

    let error = resolve_runtime_model_config(
        &config,
        Some("removed/model"),
        "/models/node-local.gguf",
        "",
    )
    .expect_err("a stale config selector must not enter unconfigured resolution");

    assert!(error.to_string().contains("is no longer present"));
}

#[test]
fn provider_entry_does_not_ambiguate_a_native_runtime_profile() {
    let native = strict_model("org/model");
    let profile = native.derived_profile();
    let provider = ModelConfigEntry {
        model: "org/model".into(),
        provider: Some("onnx".into()),
        ..Default::default()
    };
    let config = config_with(vec![provider, native]);
    let (model, actual) =
        resolve_runtime_model_config(&config, Some("org/model"), "org/model", "").unwrap();
    assert!(model.unwrap().provider.is_none());
    assert_eq!(actual, profile);
}

#[test]
fn unique_configured_model_canonicalizes_empty_profile() {
    let configured = strict_model("org/model");
    let expected_profile = configured.derived_profile();
    let config = config_with(vec![configured]);

    let (resolved, profile) = resolve_runtime_model_config(&config, None, "org/model", "")
        .expect("a unique configured model should accept an omitted profile");

    assert!(resolved.is_some());
    assert_eq!(profile, expected_profile);
}

#[test]
fn configured_model_rejects_ambiguous_omitted_profile() {
    let first = ModelConfigEntry {
        model: "org/model".to_string(),
        model_fit: Some(ModelFitConfig {
            ctx_size: Some(4096),
            ..Default::default()
        }),
        ..Default::default()
    };
    let second = ModelConfigEntry {
        model: "org/model".to_string(),
        model_fit: Some(ModelFitConfig {
            ctx_size: Some(8192),
            ..Default::default()
        }),
        ..Default::default()
    };
    let config = config_with(vec![first, second]);

    let error = resolve_runtime_model_config(&config, None, "org/model", "")
        .expect_err("an omitted profile is ambiguous across configured variants");

    assert!(
        error
            .to_string()
            .contains("an explicit profile is required")
    );
}

#[test]
fn configured_model_rejects_empty_profile_fallback_when_selector_is_ambiguous() {
    let fallback = ModelConfigEntry {
        model: "org/model".to_string(),
        ..Default::default()
    };
    assert!(fallback.derived_profile().is_empty());
    let config = config_with(vec![fallback, strict_model("org/model")]);

    let error = resolve_runtime_model_config(&config, None, "org/model", "")
        .expect_err("an empty-profile fallback must not bypass a strict sibling profile");

    assert!(
        error
            .to_string()
            .contains("an explicit profile is required")
    );
}

#[test]
fn embedded_profile_is_normalized_before_config_lookup() {
    let config = config_with(vec![strict_model("org/model")]);
    let (spec, profile) =
        normalize_runtime_model_request("org/model#attacker".to_string(), String::new())
            .expect("combined model profile should normalize");

    let error = resolve_runtime_model_config(&config, None, &spec, &profile)
        .expect_err("an embedded forged profile must not bypass configured policy");

    assert_eq!(spec, "org/model");
    assert_eq!(profile, "attacker");
    assert!(
        error
            .to_string()
            .contains("does not define runtime profile")
    );
}

#[test]
fn whitespace_alias_is_rejected_before_config_lookup() {
    let error = normalize_runtime_model_request(" org/model ".to_string(), "strict".to_string())
        .expect_err("resolver-trimmed aliases must not bypass exact config matching");

    assert!(error.to_string().contains("whitespace"));
}

#[test]
fn profile_delimiter_aliases_are_rejected_before_config_lookup() {
    for spec in [
        "org/model #attacker",
        "org/model# attacker",
        "https://huggingface.co/org/model#x#attacker",
    ] {
        let error = normalize_runtime_model_request(spec.to_string(), String::new())
            .expect_err("non-canonical profile spelling must not bypass configured policy");

        assert!(
            error.to_string().contains("whitespace")
                || error.to_string().contains("profile delimiter"),
            "unexpected error for {spec:?}: {error}"
        );
    }
}

#[test]
fn matching_embedded_and_explicit_profiles_normalize_once() {
    let (spec, profile) =
        normalize_runtime_model_request("org/model#strict".to_string(), "strict".to_string())
            .expect("matching profile spellings should normalize");

    assert_eq!(spec, "org/model");
    assert_eq!(profile, "strict");
}

#[test]
fn equivalent_profile_spellings_share_one_reconciliation_key() {
    let config = MeshConfig::default();
    let embedded = normalize_runtime_model_request_for_config(
        &config,
        None,
        "org/model#strict".to_string(),
        String::new(),
    )
    .unwrap();
    let separate = normalize_runtime_model_request_for_config(
        &config,
        None,
        "org/model".to_string(),
        "strict".to_string(),
    )
    .unwrap();

    assert_eq!(embedded, separate);
}

#[test]
fn a_configured_load_continues_under_the_name_its_row_has() {
    let config = config_with(vec![strict_model("org/model:Q4_K_M")]);
    let (_, config_model_id, _) = normalize_runtime_model_request_for_config(
        &config,
        Some("org/model@main:Q4_K_M".to_string()),
        "/models/node-local.gguf".to_string(),
        String::new(),
    )
    .unwrap();

    assert_eq!(config_model_id.as_deref(), Some("org/model:Q4_K_M"));
}

#[test]
fn omitted_and_explicit_derived_profiles_share_one_reconciliation_key() {
    let configured = strict_model("org/model");
    let derived_profile = configured.derived_profile();
    let config = config_with(vec![configured]);

    let omitted = normalize_runtime_model_request_for_config(
        &config,
        None,
        "org/model".to_string(),
        String::new(),
    )
    .unwrap();
    let explicit = normalize_runtime_model_request_for_config(
        &config,
        None,
        "org/model".to_string(),
        derived_profile,
    )
    .unwrap();

    assert_eq!(omitted, explicit);
}

#[test]
fn unconfigured_model_preserves_requested_profile() {
    let config = MeshConfig::default();
    let (resolved, profile) = resolve_runtime_model_config(&config, None, "org/model", "custom")
        .expect("unconfigured models keep legacy resolution behavior");

    assert!(resolved.is_none());
    assert_eq!(profile, "custom");
}

#[test]
fn unconfigured_strict_path_registers_policy_under_derived_runtime_identity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dynamic.gguf");
    std::fs::write(&path, b"gguf").unwrap();
    let canonical = path.canonicalize().unwrap();
    let runtime_model_name = local_required_runtime_model_name(None, &canonical);

    crate::inference::skippy::register_local_source_policy(
        &runtime_model_name,
        "strict-dynamic",
        true,
    );

    assert_ne!(runtime_model_name, path.to_string_lossy());
    assert!(crate::inference::skippy::local_source_required_for_model(
        &runtime_model_name,
        Some("strict-dynamic")
    ));
}
