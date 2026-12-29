use super::test_support::*;
use super::*;
use crate::SkippyTelemetryOptions;
use skippy_protocol::LoadMode;
use skippy_runtime::{
    MtpSource,
    package::{
        PackageExtensionPolicyInfo, PackageGenerationInfo, PackageSpeculativeDecodingInfo,
        PackageSpeculativeProposerInfo, PackageSpeculativeStrategyInfo, PackageWindowPolicyInfo,
    },
};
use std::collections::BTreeMap;
fn native_mtp_generation() -> PackageGenerationInfo {
    let mut proposers = BTreeMap::new();
    proposers.insert(
        "mtp".to_string(),
        PackageSpeculativeProposerInfo {
            proposer_type: "native-mtp".to_string(),
            prediction_depth: Some(1),
            layer_indices: vec![46],
            ngram_min: None,
            ngram_max: None,
            max_proposal_tokens: None,
            history_scope: None,
            dflash: None,
        },
    );
    let mut strategies = BTreeMap::new();
    strategies.insert(
        "mtp".to_string(),
        PackageSpeculativeStrategyInfo {
            strategy_type: "native-mtp".to_string(),
            prediction_depth: None,
            layer_indices: Vec::new(),
            window_policy: Some(PackageWindowPolicyInfo {
                default: "fixed".to_string(),
                initial_window: 1,
                min_window: 1,
                max_window: 1,
                pipeline_depth: None,
            }),
            proposer: Some("mtp".to_string()),
            primary: None,
            extender: None,
            extension_policy: None,
            proposers: Vec::new(),
        },
    );

    PackageGenerationInfo {
        request_defaults: None,
        speculative_decoding: Some(PackageSpeculativeDecodingInfo {
            default: "mtp".to_string(),
            proposers,
            strategies,
        }),
    }
}

fn native_mtp_cache_generation() -> PackageGenerationInfo {
    let mut proposers = BTreeMap::new();
    proposers.insert(
        "mtp".to_string(),
        PackageSpeculativeProposerInfo {
            proposer_type: "native-mtp".to_string(),
            prediction_depth: Some(1),
            layer_indices: vec![46],
            ngram_min: None,
            ngram_max: None,
            max_proposal_tokens: None,
            history_scope: None,
            dflash: None,
        },
    );
    proposers.insert(
        "cache".to_string(),
        PackageSpeculativeProposerInfo {
            proposer_type: "ngram-cache".to_string(),
            prediction_depth: None,
            layer_indices: Vec::new(),
            ngram_min: Some(2),
            ngram_max: Some(4),
            max_proposal_tokens: Some(10),
            history_scope: Some("request".to_string()),
            dflash: None,
        },
    );
    let mut strategies = BTreeMap::new();
    strategies.insert(
        "mtp-cache".to_string(),
        PackageSpeculativeStrategyInfo {
            strategy_type: "composite".to_string(),
            prediction_depth: None,
            layer_indices: Vec::new(),
            window_policy: Some(PackageWindowPolicyInfo {
                default: "adaptive".to_string(),
                initial_window: 2,
                min_window: 1,
                max_window: 6,
                pipeline_depth: None,
            }),
            proposer: None,
            primary: Some("mtp".to_string()),
            extender: Some("cache".to_string()),
            extension_policy: Some(PackageExtensionPolicyInfo { max_tokens: 8 }),
            proposers: Vec::new(),
        },
    );
    PackageGenerationInfo {
        request_defaults: None,
        speculative_decoding: Some(PackageSpeculativeDecodingInfo {
            default: "mtp-cache".to_string(),
            proposers,
            strategies,
        }),
    }
}

fn ngram_cache_generation() -> PackageGenerationInfo {
    let mut proposers = BTreeMap::new();
    proposers.insert(
        "cache".to_string(),
        PackageSpeculativeProposerInfo {
            proposer_type: "ngram-cache".to_string(),
            prediction_depth: None,
            layer_indices: Vec::new(),
            ngram_min: Some(2),
            ngram_max: Some(4),
            max_proposal_tokens: Some(6),
            history_scope: Some("request".to_string()),
            dflash: None,
        },
    );
    let mut strategies = BTreeMap::new();
    strategies.insert(
        "ngram-cache".to_string(),
        PackageSpeculativeStrategyInfo {
            strategy_type: "ngram-cache".to_string(),
            prediction_depth: None,
            layer_indices: Vec::new(),
            window_policy: Some(PackageWindowPolicyInfo {
                default: "fixed".to_string(),
                initial_window: 6,
                min_window: 1,
                max_window: 6,
                pipeline_depth: None,
            }),
            proposer: Some("cache".to_string()),
            primary: None,
            extender: None,
            extension_policy: None,
            proposers: Vec::new(),
        },
    );
    PackageGenerationInfo {
        request_defaults: None,
        speculative_decoding: Some(PackageSpeculativeDecodingInfo {
            default: "ngram-cache".to_string(),
            proposers,
            strategies,
        }),
    }
}

fn ngram_suffix_generation() -> PackageGenerationInfo {
    let mut proposers = BTreeMap::new();
    proposers.insert(
        "suffix".to_string(),
        PackageSpeculativeProposerInfo {
            proposer_type: "ngram-suffix".to_string(),
            prediction_depth: None,
            layer_indices: Vec::new(),
            ngram_min: Some(5),
            ngram_max: Some(32),
            max_proposal_tokens: Some(48),
            history_scope: Some("request".to_string()),
            dflash: None,
        },
    );
    let mut strategies = BTreeMap::new();
    strategies.insert(
        "ngram-suffix".to_string(),
        PackageSpeculativeStrategyInfo {
            strategy_type: "ngram-suffix".to_string(),
            prediction_depth: None,
            layer_indices: Vec::new(),
            window_policy: Some(PackageWindowPolicyInfo {
                default: "fixed".to_string(),
                initial_window: 32,
                min_window: 1,
                max_window: 32,
                pipeline_depth: Some(2),
            }),
            proposer: Some("suffix".to_string()),
            primary: None,
            extender: None,
            extension_policy: None,
            proposers: Vec::new(),
        },
    );
    PackageGenerationInfo {
        request_defaults: None,
        speculative_decoding: Some(PackageSpeculativeDecodingInfo {
            default: "ngram-suffix".to_string(),
            proposers,
            strategies,
        }),
    }
}

#[test]
fn speculative_strategy_auto_without_package_generation_disables_native_mtp() {
    let mesh_config = parse_config("");
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "Qwen/Qwen3-0.6B:Q4_K_M",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("default speculative strategy should resolve");

    assert_eq!(resolved.speculative.strategy, "auto");
    assert!(!resolved.speculative.native_mtp_enabled);
    let load_options = resolved
        .to_model_load_options(SkippyTelemetryOptions::off())
        .expect("model load options should build");
    assert!(!load_options.native_mtp_enabled);
    let stage = resolved
        .to_stage_config(Some(fake_package_identity(24)), LoadMode::LayerPackage)
        .expect("stage config should build");
    assert!(!stage.native_mtp_enabled);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("openai args should build");
    assert!(!openai.native_mtp_enabled);
}

#[test]
fn speculative_strategy_auto_detects_direct_gguf_native_mtp_tensors() {
    let mesh_config = parse_config("");
    let model_file = temp_model_file_with_tensor_names(&["blk.23.nextn.eh_proj.weight"], None);

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "unsloth/Qwen3.6-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("direct GGUF native MTP tensors should enable auto native MTP");

    assert_eq!(resolved.speculative.strategy, "auto");
    assert!(resolved.speculative.native_mtp_enabled);
    assert_eq!(resolved.speculative.decode.verify_window.pipeline_depth, 1);
    let load_options = resolved
        .to_model_load_options(SkippyTelemetryOptions::off())
        .expect("model load options should build");
    assert!(load_options.native_mtp_enabled);
    let stage = resolved
        .to_stage_config(Some(fake_package_identity(24)), LoadMode::LayerPackage)
        .expect("stage config should build");
    assert!(stage.native_mtp_enabled);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("openai args should build");
    assert!(openai.native_mtp_enabled);
    let runtime_options = resolved
        .to_embedded_runtime_options(
            &SkippyTelemetryOptions::off(),
            Some(fake_package_identity(24)),
            LoadMode::LayerPackage,
        )
        .expect("embedded runtime options should build");
    assert_eq!(runtime_options.mtp_source, MtpSource::Integrated);
}

#[test]
fn speculative_strategy_auto_detects_direct_gguf_native_mtp_metadata() {
    let mesh_config = parse_config("");
    let model_file = temp_model_file_with_tensor_names(&[], Some(1));

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "unsloth/Qwen3.6-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("direct GGUF native MTP metadata should enable auto native MTP");

    assert!(resolved.speculative.native_mtp_enabled);
}

#[test]
fn speculative_strategy_auto_uses_hardware_model_path_for_direct_gguf_detection() {
    let requested_model_file = temp_model_file();
    let resolved_model_file =
        temp_model_file_with_tensor_names(&["blk.40.nextn.eh_proj.weight"], None);
    let mesh_config = parse_config(&format!(
        r#"
[[models]]
model = "unsloth/Qwen3.6-MTP-GGUF"

[models.hardware]
model_path = {}
"#,
        toml_path(resolved_model_file.path())
    ));

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "unsloth/Qwen3.6-MTP-GGUF",
        model_path: requested_model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("hardware model_path native MTP tensors should enable auto native MTP");

    assert_eq!(
        resolved.hardware.resolved_model_path,
        resolved_model_file.path()
    );
    assert!(resolved.speculative.native_mtp_enabled);
}

#[test]
fn speculative_strategy_auto_uses_package_native_mtp_default() {
    let mesh_config = parse_config("");
    let model_file = temp_model_file();
    let generation = native_mtp_generation();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: Some(&generation),
        compact_meta: None,
    })
    .expect("package native MTP default should resolve");

    assert_eq!(resolved.speculative.strategy, "auto");
    assert!(resolved.speculative.native_mtp_enabled);
    let load_options = resolved
        .to_model_load_options(SkippyTelemetryOptions::off())
        .expect("model load options should build");
    assert!(load_options.native_mtp_enabled);
    let stage = resolved
        .to_stage_config(Some(fake_package_identity(24)), LoadMode::LayerPackage)
        .expect("stage config should build");
    assert!(stage.native_mtp_enabled);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("openai args should build");
    assert!(openai.native_mtp_enabled);
    // Native MTP defaults to a single draft token: depth 1 is the only measured win.
    assert_eq!(openai.native_mtp_max_tokens, 1);
    assert_eq!(openai.native_mtp_min_tokens, 0);
}

/// A single NextN block declared to chain three drafts with an adaptive window.
fn chained_native_mtp_generation(layer_indices: Vec<u32>) -> PackageGenerationInfo {
    let mut generation = native_mtp_generation();
    let speculative = generation.speculative_decoding.as_mut().unwrap();
    let proposer = speculative.proposers.get_mut("mtp").unwrap();
    proposer.prediction_depth = Some(3);
    proposer.layer_indices = layer_indices;
    speculative.strategies.get_mut("mtp").unwrap().window_policy = Some(PackageWindowPolicyInfo {
        default: "adaptive".to_string(),
        initial_window: 2,
        min_window: 1,
        max_window: 3,
        pipeline_depth: None,
    });
    generation
}

fn resolve_with_generation(
    config: &str,
    generation: &PackageGenerationInfo,
) -> anyhow::Result<ResolvedSkippyConfig> {
    let mesh_config = parse_config(config);
    let model_file = temp_model_file();
    resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/Qwen3-Coder-30B-A3B-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: Some(generation),
        compact_meta: None,
    })
}

#[test]
fn package_native_mtp_depth_sets_the_default_draft_depth() {
    let generation = chained_native_mtp_generation(vec![48]);
    let resolved =
        resolve_with_generation("", &generation).expect("chained native MTP should resolve");

    assert!(resolved.speculative.native_mtp_enabled);
    assert_eq!(resolved.speculative.draft_max_tokens, 3);
    assert_eq!(resolved.speculative.decode.verify_window.max_tokens, 3);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("openai args should build");
    assert_eq!(openai.native_mtp_max_tokens, 3);
}

#[test]
fn explicit_draft_max_tokens_overrides_the_package_depth() {
    let generation = chained_native_mtp_generation(vec![48]);
    let resolved = resolve_with_generation(
        r#"
[defaults.speculative]
draft_max_tokens = 2
"#,
        &generation,
    )
    .expect("chained native MTP should resolve");

    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("openai args should build");
    assert_eq!(openai.native_mtp_max_tokens, 2);
}

#[test]
fn multi_block_native_mtp_cannot_draft_past_its_block_count() {
    let generation = chained_native_mtp_generation(vec![47, 48]);
    let error = resolve_with_generation("", &generation)
        .expect_err("three drafts from two NextN blocks must be rejected");

    assert!(
        format!("{error:#}").contains("package native MTP proposer is not valid"),
        "{error:#}"
    );
}

#[test]
fn package_composite_strategy_resolves_native_mtp_with_cache_extension() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "mtp-cache"
ngram_max_proposal_tokens = 4
extension_max_tokens = 8
verify_window_pipeline_depth = 1

[[models]]
model = "meshllm/GLM-4.7-Flash-MTP-GGUF"

[models.speculative]
ngram_max_proposal_tokens = 9
extension_max_tokens = 7
verify_window_pipeline_depth = 2
"#,
    );
    assert_eq!(
        mesh_config
            .defaults
            .as_ref()
            .and_then(|defaults| defaults.speculative.as_ref())
            .and_then(|speculative| speculative.ngram_max_proposal_tokens),
        Some(4)
    );
    assert_eq!(
        mesh_config
            .models
            .first()
            .and_then(|model| model.speculative.as_ref())
            .and_then(|speculative| speculative.ngram_max_proposal_tokens),
        Some(9)
    );
    let model_file = temp_model_file();
    let generation = native_mtp_cache_generation();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: Some(&generation),
        compact_meta: None,
    })
    .expect("package composite strategy should resolve");

    assert!(resolved.speculative.native_mtp_enabled);
    assert_eq!(
        resolved.speculative.decode.effective_strategy,
        "native-mtp+ngram-cache"
    );
    let ngram = resolved
        .speculative
        .decode
        .ngram
        .as_ref()
        .expect("cache proposer should resolve");
    assert_eq!(ngram.min_ngram, 2);
    assert_eq!(ngram.max_ngram, 4);
    assert_eq!(ngram.max_proposal_tokens, 9);
    let extension = resolved
        .speculative
        .decode
        .extension
        .as_ref()
        .expect("extension policy should resolve");
    assert_eq!(extension.max_tokens, 7);
    assert_eq!(resolved.speculative.decode.verify_window.min_tokens, 1);
    assert_eq!(resolved.speculative.decode.verify_window.max_tokens, 6);
    assert_eq!(resolved.speculative.decode.verify_window.pipeline_depth, 2);
}

#[test]
fn speculative_default_false_keeps_a_package_ngram_default_off() {
    let model_file = temp_model_file();
    let generation = ngram_cache_generation();
    let resolve = |config: &str| {
        let mesh_config = parse_config(config);
        resolve_skippy_config(SkippyConfigResolveRequest {
            mesh_config: &mesh_config,
            model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
            model_path: model_file.path(),
            model_bytes: 4 * 1024 * 1024 * 1024,
            allocatable_memory_bytes: None,
            request_defaults: None,
            package_generation: Some(&generation),
            compact_meta: None,
        })
        .expect("package generation should resolve")
    };

    // The package default is `ngram-cache`; `auto` takes it while automatic
    // defaults are on.
    let automatic = resolve(
        "[defaults.speculative]
",
    );
    assert!(automatic.speculative.decode.ngram.is_some());

    // `spec_default = false` (what `--no-draft` sets) keeps it off.
    let off = resolve(
        "[defaults.speculative]
spec_default = false
",
    );
    assert!(off.speculative.decode.ngram.is_none());
    assert!(!off.speculative.native_mtp_enabled);
    let openai = off
        .to_embedded_openai_args(4096, true)
        .expect("disabled defaults should build OpenAI args");
    assert!(openai.speculative.ngram.is_none());

    // An explicitly named strategy still applies.
    let explicit = resolve(
        "[defaults.speculative]
spec_default = false
strategy = \"ngram-cache\"
",
    );
    assert!(explicit.speculative.decode.ngram.is_some());
}

#[test]
fn package_cache_strategy_uses_the_declared_verify_window() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "ngram-cache"
"#,
    );
    let model_file = temp_model_file();
    let generation = ngram_cache_generation();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: Some(&generation),
        compact_meta: None,
    })
    .expect("package cache strategy should resolve");

    assert!(!resolved.speculative.native_mtp_enabled);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("package cache strategy should build OpenAI args");
    assert_eq!(openai.speculative_window, 6);
    assert_eq!(
        openai.speculative.ngram.as_ref().map(|ngram| ngram.kind),
        Some(skippy_serving::NgramProposerKind::Cache)
    );
}

#[test]
fn package_suffix_strategy_resolves_as_a_standalone_proposer() {
    let mesh_config = parse_config("");
    let model_file = temp_model_file();
    let generation = ngram_suffix_generation();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/coding-model",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: Some(&generation),
        compact_meta: None,
    })
    .expect("package suffix strategy should resolve without native MTP");

    assert!(!resolved.speculative.native_mtp_enabled);
    assert_eq!(
        resolved.speculative.decode.effective_strategy,
        "ngram-suffix"
    );
    assert_eq!(resolved.speculative.decode.verify_window.pipeline_depth, 2);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("package suffix strategy should build OpenAI args");
    assert_eq!(openai.speculative_window, 48);
    assert_eq!(openai.speculative.verify_window.pipeline_depth, 2);
    assert_eq!(
        openai.speculative.ngram.as_ref().map(|ngram| ngram.kind),
        Some(skippy_serving::NgramProposerKind::Suffix)
    );
}

#[test]
fn direct_native_mtp_can_use_a_request_local_cache_extension() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "mtp"
ngram_min = 2
ngram_max = 4
ngram_max_proposal_tokens = 6
"#,
    );
    let model_file = temp_model_file_with_tensor_names(&["blk.23.nextn.eh_proj.weight"], None);

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("direct native MTP with cache extension should resolve");

    assert!(resolved.speculative.native_mtp_enabled);
    assert_eq!(
        resolved.speculative.decode.effective_strategy,
        "native-mtp+ngram-cache"
    );
    let extension = resolved
        .speculative
        .decode
        .extension
        .as_ref()
        .expect("direct cache strategy should synthesize an extension plan");
    assert_eq!(extension.max_tokens, 6);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("direct cache strategy should build OpenAI args");
    assert!(openai.native_mtp_enabled);
    assert_eq!(
        openai.speculative.ngram.as_ref().map(|ngram| ngram.kind),
        Some(skippy_serving::NgramProposerKind::Cache)
    );
}

#[test]
fn direct_native_mtp_can_use_a_request_local_suffix_extension() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "mtp"
ngram_proposer = "suffix"
ngram_min = 5
ngram_max = 32
ngram_max_proposal_tokens = 48
extension_max_tokens = 48
verify_window_min_tokens = 1
verify_window_max_tokens = 32
verify_window_pipeline_depth = 2
"#,
    );
    let model_file = temp_model_file_with_tensor_names(&["blk.23.nextn.eh_proj.weight"], None);

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("direct native MTP with suffix extension should resolve");

    assert!(resolved.speculative.native_mtp_enabled);
    assert_eq!(
        resolved.speculative.decode.effective_strategy,
        "native-mtp+ngram-suffix"
    );
    let ngram = resolved
        .speculative
        .decode
        .ngram
        .as_ref()
        .expect("suffix proposer should resolve");
    assert_eq!(ngram.kind, skippy_serving::NgramProposerKind::Suffix);
    assert_eq!(ngram.min_ngram, 5);
    assert_eq!(ngram.max_ngram, 32);
    assert_eq!(ngram.max_proposal_tokens, 48);
    let extension = resolved
        .speculative
        .decode
        .extension
        .as_ref()
        .expect("suffix strategy should synthesize an extension plan");
    assert_eq!(extension.max_tokens, 48);
    assert_eq!(resolved.speculative.decode.verify_window.max_tokens, 32);
    assert_eq!(resolved.speculative.decode.verify_window.pipeline_depth, 2);
}

#[test]
fn direct_cache_strategy_rejects_an_unsupported_cache_window() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "ngram-cache"
ngram_proposer = "cache"
ngram_min = 2
ngram_max = 5
ngram_max_proposal_tokens = 6
"#,
    );
    let model_file = temp_model_file();

    let error = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect_err("cache windows above the llama.cpp limit must be rejected");

    assert!(
        error
            .to_string()
            .contains("must not exceed llama.cpp limit 4")
    );
}

#[test]
fn direct_cache_strategy_resolves_a_request_local_cache_proposer() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "ngram-cache"
ngram_min = 2
ngram_max = 4
ngram_max_proposal_tokens = 6
"#,
    );
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/GLM-4.7-Flash-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("direct cache strategy should resolve");

    assert!(!resolved.speculative.native_mtp_enabled);
    assert_eq!(
        resolved.speculative.decode.effective_strategy,
        "ngram-cache"
    );
    let ngram = resolved
        .speculative
        .decode
        .ngram
        .as_ref()
        .expect("direct cache strategy should select an N-gram proposer");
    assert_eq!(ngram.kind, skippy_serving::NgramProposerKind::Cache);
    assert_eq!(ngram.min_ngram, 2);
    assert_eq!(ngram.max_ngram, 4);
    assert_eq!(ngram.max_proposal_tokens, 6);
}

#[test]
fn direct_suffix_strategy_resolves_without_native_mtp() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "ngram-suffix"
ngram_min = 5
ngram_max = 32
ngram_max_proposal_tokens = 48
"#,
    );
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/coding-model",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("direct suffix strategy should resolve without native MTP");

    assert!(!resolved.speculative.native_mtp_enabled);
    assert_eq!(resolved.speculative.mode, "ngram");
    assert_eq!(
        resolved.speculative.decode.effective_strategy,
        "ngram-suffix"
    );
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("direct suffix strategy should build OpenAI args");
    assert_eq!(openai.speculative_window, 48);
    assert_eq!(
        openai.speculative.ngram.as_ref().map(|ngram| ngram.kind),
        Some(skippy_serving::NgramProposerKind::Suffix)
    );
}

#[test]
fn strategy_disabled_ignores_inherited_ngram_bounds() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "disabled"
ngram_proposer = "suffix"
ngram_min = 5
ngram_max = 32
ngram_max_proposal_tokens = 48
"#,
    );
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/coding-model",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("disabled strategy should resolve");

    assert!(!resolved.speculative.native_mtp_enabled);
    assert_eq!(resolved.speculative.mode, "disabled");
    assert!(resolved.speculative.decode.ngram.is_none());
    assert_eq!(resolved.speculative.decode.effective_strategy, "disabled");
}

#[test]
fn explicit_standalone_strategy_without_usable_bounds_fails() {
    for settings in [
        "strategy = \"ngram-cache\"",
        "strategy = \"ngram-suffix\"\nngram_proposer = \"cache\"",
        "strategy = \"ngram-suffix\"\nngram_min = 5",
        "strategy = \"ngram-suffix\"\nngram_max = 32",
        // The command line lets zeros through. They are not "unset".
        "strategy = \"ngram-suffix\"\nngram_min = 0\nngram_max = 0",
    ] {
        let mesh_config = parse_config(&format!("[defaults.speculative]\n{settings}\n"));
        let model_file = temp_model_file();

        let error = resolve_skippy_config(SkippyConfigResolveRequest {
            mesh_config: &mesh_config,
            model_id: "meshllm/coding-model",
            model_path: model_file.path(),
            model_bytes: 4 * 1024 * 1024 * 1024,
            allocatable_memory_bytes: None,
            request_defaults: None,
            package_generation: None,
            compact_meta: None,
        })
        .expect_err(settings);

        assert!(
            error.to_string().contains("both ngram_min and ngram_max"),
            "{settings}: {error}"
        );
    }
}

/// `--strategy interactive` names the strategy and nothing else.
#[test]
fn a_suffix_strategy_without_bounds_uses_the_documented_ones() {
    let model_file = temp_model_file();
    let ngram = |settings: &str, generation: Option<&PackageGenerationInfo>| {
        let mesh_config = parse_config(settings);
        let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
            mesh_config: &mesh_config,
            model_id: "meshllm/coding-model",
            model_path: model_file.path(),
            model_bytes: 4 * 1024 * 1024 * 1024,
            allocatable_memory_bytes: None,
            request_defaults: None,
            package_generation: generation,
            compact_meta: None,
        })
        .expect(settings);
        let ngram = resolved.speculative.decode.ngram.as_ref().expect(settings);
        assert_eq!(ngram.kind, skippy_serving::NgramProposerKind::Suffix);
        (ngram.min_ngram, ngram.max_ngram, ngram.max_proposal_tokens)
    };

    let interactive = "[defaults.speculative]\nstrategy = \"ngram-suffix\"\n";
    assert_eq!(ngram(interactive, None), (5, 32, 48));
    let capped = format!("{interactive}ngram_max_proposal_tokens = 16\n");
    assert_eq!(ngram(&capped, None), (5, 32, 16));

    // A package that declares the proposer keeps its own bounds.
    let mut generation = ngram_suffix_generation();
    let proposers = &mut generation.speculative_decoding.as_mut().unwrap().proposers;
    proposers.get_mut("suffix").unwrap().ngram_max = Some(24);
    assert_eq!(ngram(interactive, Some(&generation)).1, 24);
}

#[test]
fn standalone_ngram_uses_native_plugin_verify_path_for_single_stage_serving() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "ngram-suffix"
ngram_min = 5
ngram_max = 32
ngram_max_proposal_tokens = 48
"#,
    );
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/coding-model",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("standalone suffix strategy should resolve");

    // Multi-stage (staged) serving has a verify path and builds fine.
    resolved
        .to_embedded_openai_args(4096, true)
        .expect("staged serving should build OpenAI args");

    // Single-stage/direct serving uses the native plugin ingress, whose
    // proposal is verified and repaired by the local target runtime.
    let openai = resolved
        .to_embedded_openai_args(0, false)
        .expect("single-stage standalone N-gram should use the native plugin verify path");
    assert_eq!(openai.speculative_window, 48);
    assert_eq!(
        openai.speculative.ngram.as_ref().map(|ngram| ngram.kind),
        Some(skippy_serving::NgramProposerKind::Suffix)
    );
}

#[test]
fn speculative_strategy_native_mtp_rejects_direct_gguf_without_proven_support() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "mtp"
"#,
    );
    let model_file = temp_model_file();

    let error = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "Qwen/Qwen3-0.6B:Q4_K_M",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .unwrap_err()
    .to_string();

    assert!(error.contains("requires proven native MTP support"));
}

#[test]
fn speculative_strategy_native_mtp_accepts_external_mtp_sidecar() {
    let draft_file = temp_model_file_with_tensor_names(&["blk.10.nextn.eh_proj.weight"], None);
    let draft_path = toml_path(draft_file.path());
    let mesh_config = parse_config(&format!(
        r#"
[defaults.speculative]
strategy = "mtp"
draft_model_path = {draft_path}
draft_max_tokens = 3
draft_min_tokens = 0
"#
    ));
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "google/gemma-4-31b-it:Q4_K_M",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("external MTP sidecar should prove native MTP support");

    assert!(resolved.speculative.native_mtp_enabled);
    assert_eq!(resolved.speculative.mode, "disabled");
    let openai = resolved
        .to_embedded_openai_args(4096, false)
        .expect("openai args should build");
    assert_eq!(
        openai.native_mtp_draft_model_path.as_deref(),
        Some(draft_file.path())
    );
    assert!(openai.draft_model_path.is_none());
    assert_eq!(openai.native_mtp_max_tokens, 3);
    assert_eq!(openai.native_mtp_min_tokens, 0);
    let runtime_options = resolved
        .to_embedded_runtime_options(
            &SkippyTelemetryOptions::off(),
            Some(fake_package_identity(24)),
            LoadMode::LayerPackage,
        )
        .expect("embedded runtime options should build");
    assert_eq!(runtime_options.mtp_source, MtpSource::External);
}

#[test]
fn incompatible_native_mtp_sidecar_warn_disable_turns_native_mtp_off() {
    let draft_file = temp_model_file_with_architecture_and_tensor_names(
        "qwen2",
        &["blk.10.nextn.eh_proj.weight"],
        None,
    );
    let mesh_config = parse_config(&format!(
        r#"
[defaults.speculative]
strategy = "mtp"
draft_model_path = {}
pairing_fault = "warn_disable"
"#,
        toml_path(draft_file.path())
    ));
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "model",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("warn_disable should reject only the incompatible sidecar");

    assert!(!resolved.speculative.native_mtp_enabled);
    assert!(resolved.speculative.draft_model_path.is_none());
    assert!(!resolved.speculative.decode.native_mtp.enabled);
    assert_eq!(resolved.speculative.decode.effective_strategy, "disabled");
}

#[test]
fn incompatible_native_mtp_sidecar_fail_closed_rejects_before_launch() {
    let draft_file = temp_model_file_with_architecture_and_tensor_names(
        "qwen2",
        &["blk.10.nextn.eh_proj.weight"],
        None,
    );
    let mesh_config = parse_config(&format!(
        r#"
[defaults.speculative]
strategy = "mtp"
draft_model_path = {}
pairing_fault = "fail_closed"
"#,
        toml_path(draft_file.path())
    ));
    let model_file = temp_model_file();

    let error = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "model",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect_err("fail_closed must reject an incompatible native MTP sidecar")
    .to_string();

    assert!(error.contains("incompatible native MTP sidecar pairing"));
}

#[test]
fn native_mtp_sidecar_does_not_satisfy_ngram_draft_fallback() {
    let sidecar = temp_model_file_with_tensor_names(&["blk.10.nextn.eh_proj.weight"], None);
    let mesh_config = parse_config(&format!(
        r#"
[defaults.speculative]
strategy = "mtp"
draft_model_path = {}
ngram_min = 2
ngram_max = 4
ngram_fallback = "draft"
verify_window_pipeline_depth = 2
"#,
        toml_path(sidecar.path())
    ));
    let model_file = temp_model_file();

    let error = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "model",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect_err("native MTP sidecars must not enable draft fallback")
    .to_string();

    assert!(error.contains("requires speculative.draft_model"));
}

#[test]
fn speculative_default_false_disables_auto_native_mtp_for_direct_gguf() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
spec_default = false
"#,
    );
    let model_file = temp_model_file_with_tensor_names(&["blk.23.nextn.eh_proj.weight"], None);

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "unsloth/Qwen3.6-MTP-GGUF",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("spec_default=false should resolve");

    assert_eq!(resolved.speculative.strategy, "auto");
    assert!(!resolved.speculative.native_mtp_enabled);
}

#[test]
fn speculative_strategy_native_mtp_rejects_package_without_native_mtp_metadata() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "mtp"
"#,
    );
    let model_file = temp_model_file();
    let generation = PackageGenerationInfo {
        request_defaults: None,
        speculative_decoding: None,
    };

    let error = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "meshllm/package-without-mtp",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: Some(&generation),
        compact_meta: None,
    })
    .unwrap_err()
    .to_string();

    assert!(error.contains("requires proven native MTP support"));
}

#[test]
fn speculative_strategy_disabled_reaches_stage_and_openai_args() {
    let mesh_config = parse_config(
        r#"
[defaults.speculative]
strategy = "disabled"
"#,
    );
    let model_file = temp_model_file();

    let resolved = resolve_skippy_config(SkippyConfigResolveRequest {
        mesh_config: &mesh_config,
        model_id: "Qwen/Qwen3-0.6B:Q4_K_M",
        model_path: model_file.path(),
        model_bytes: 4 * 1024 * 1024 * 1024,
        allocatable_memory_bytes: None,
        request_defaults: None,
        package_generation: None,
        compact_meta: None,
    })
    .expect("disabled speculative strategy should resolve");

    assert_eq!(resolved.speculative.strategy, "disabled");
    assert!(!resolved.speculative.native_mtp_enabled);
    let load_options = resolved
        .to_model_load_options(SkippyTelemetryOptions::off())
        .expect("model load options should build");
    assert!(!load_options.native_mtp_enabled);
    let stage = resolved
        .to_stage_config(Some(fake_package_identity(24)), LoadMode::LayerPackage)
        .expect("stage config should build");
    assert!(!stage.native_mtp_enabled);
    let openai = resolved
        .to_embedded_openai_args(4096, true)
        .expect("openai args should build");
    assert!(!openai.native_mtp_enabled);
}
