// Benchmark tests — extracted from the original benchmark.rs test module.

use super::*;
use crate::gpus::tune::{
    TuneApplyMode, TuneBoolOrAutoValue, TuneConfigEdit, TuneField, TuneFieldStatus,
    TuneGpuLayersValue, TuneKvCacheType, TunePlan, TuneRecommendation, TuneRecommendedValue,
    TuneTarget,
};
use crate::gpus::tune_apply::PreparedTunePlan;
use crate::gpus::tune_resolver::{
    ConfigModelMatch, LocalTargetSource, ResolvedTuneTarget, TuneTargetSelection,
};

mod base_config;

#[test]
fn trial_config_renders_string_paths_and_hardware_edits() {
    let prepared = prepared_plan_fixture(
        "/tmp/model with spaces.gguf",
        Vec::new(),
        vec![
            TuneFieldStatus::Applied {
                recommendation: TuneRecommendation {
                    field: TuneField::GpuLayers,
                    value: TuneRecommendedValue::GpuLayers(TuneGpuLayersValue::All),
                    rationale: "test".to_string(),
                },
                edit: TuneConfigEdit::SetHardwareGpuLayers(TuneGpuLayersValue::All),
            },
            TuneFieldStatus::Applied {
                recommendation: TuneRecommendation {
                    field: TuneField::FitTargetMib,
                    value: TuneRecommendedValue::FitTargetMib(60_000),
                    rationale: "test".to_string(),
                },
                edit: TuneConfigEdit::SetHardwareFitTargetMib(60_000),
            },
        ],
    );
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: true,
        speculative: TuneBenchmarkSpeculativeCandidate::Mtp {
            draft_model: None,
            draft_max_tokens: 3,
            draft_min_tokens: 0,
            draft_acceptance_threshold: None,
            draft_split_probability: None,
        },
        flash_attention: None,
    };

    let rendered = trial_config(
        &mesh_llm_config::MeshConfig::default(),
        &prepared,
        &candidate,
    )
    .expect("trial config renders");
    let parsed = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");
    let model = parsed.models.first().expect("model row exists");

    assert_eq!(model.model, "/tmp/model with spaces.gguf");
    assert_eq!(
        model
            .model_fit
            .as_ref()
            .and_then(|model_fit| model_fit.ctx_size),
        Some(4096)
    );
    assert!(matches!(
        model
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.gpu_layers.as_ref()),
        Some(mesh_llm_config::IntegerOrString::Integer(-1))
    ));
    assert_eq!(
        model
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.fit_target_mib),
        Some(60_000)
    );
    assert_eq!(
        model
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.model_path.as_deref()),
        Some("/tmp/model with spaces.gguf")
    );
    assert_eq!(
        model
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.mmap.as_ref()),
        Some(&mesh_llm_config::BoolOrAuto::Bool(false))
    );
    assert_eq!(
        model.hardware.as_ref().and_then(|hardware| hardware.mlock),
        Some(true)
    );
    assert_eq!(
        model
            .speculative
            .as_ref()
            .and_then(|speculative| speculative.strategy.as_deref()),
        Some("mtp")
    );
    let speculative = model.speculative.as_ref().expect("speculative config");
    assert_eq!(speculative.draft_max_tokens, Some(3));
    assert_eq!(speculative.draft_min_tokens, Some(0));
    assert_eq!(
        model
            .speculative
            .as_ref()
            .and_then(|speculative| speculative.mode.as_deref()),
        Some("auto")
    );
}

/// #2193: a tune trial child reads the trial config as its *entire* config, so
/// the base config's parallel setting must be carried into it. Before the fix
/// the model table was rebuilt from scratch and `parallel` was never carried,
/// so the trial child fell through to the skippy coordinator's
/// llama-server-compatible 4-lane auto default and the total tuned context
/// ballooned to 4x the requested `ctx_size`.
#[test]
fn trial_config_honors_the_one_lane_base_parallel() {
    for (label, base_toml) in [
        (
            "model-level parallel",
            "version = 1\n\n[[models]]\nmodel = \"model.gguf\"\nparallel = 1\n",
        ),
        (
            "global defaults parallel",
            "version = 1\n\n[defaults.throughput]\nparallel = 1\n\n[[models]]\nmodel = \"model.gguf\"\n",
        ),
    ] {
        let base = mesh_llm_config::parse_config_toml(base_toml)
            .unwrap_or_else(|error| panic!("base config parses ({label}): {error}"));
        assert_eq!(
            trial_effective_parallel(&base),
            Some(1),
            "base config must resolve to one lane ({label})"
        );
        let prepared = prepared_plan_fixture(
            "/tmp/model.gguf",
            vec![ConfigModelMatch {
                row_index: 0,
                configured_model: "model.gguf".to_string(),
            }],
            Vec::new(),
        );
        let candidate = TuneBenchmarkCandidate {
            ctx_size: 196_608,
            batch: 2048,
            ubatch: 1024,
            cache_type_k: TuneKvCacheType::Q8_0,
            cache_type_v: TuneKvCacheType::Q8_0,
            mmap: TuneBoolOrAutoValue::Disabled,
            mlock: false,
            speculative: TuneBenchmarkSpeculativeCandidate::Disabled,
            flash_attention: None,
        };
        let rendered = trial_config(&base, &prepared, &candidate).expect("trial config renders");
        let plan = planned_trial_launch(&rendered, 196_608);
        assert_eq!(
            plan.slots, 1,
            "one-lane base config ({label}) must launch 1 serving lane, not the {}-lane auto default",
            plan.slots
        );
        let total = plan.context_length * u32::try_from(plan.slots).unwrap();
        assert_eq!(
            total, 196_608,
            "total tuned context must stay 196608 ({label}), not {} (4x the requested context)",
            total
        );
    }
}

/// A per-model parallel must beat the global default in the trial config,
/// matching the child host's own model-before-global precedence.
#[test]
fn trial_config_prefers_model_parallel_over_defaults() {
    let base =
        mesh_llm_config::parse_config_toml(
            "version = 1\n\n[defaults.throughput]\nparallel = 1\n\n[[models]]\nmodel = \"model.gguf\"\nparallel = 2\n",
        )
        .expect("base config parses");
    let prepared = prepared_plan_fixture(
        "/tmp/model.gguf",
        vec![ConfigModelMatch {
            row_index: 0,
            configured_model: "model.gguf".to_string(),
        }],
        Vec::new(),
    );
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::Disabled,
        flash_attention: None,
    };
    let rendered = trial_config(&base, &prepared, &candidate).expect("trial config renders");
    let trial = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");
    assert_eq!(trial_effective_parallel(&trial), Some(2));
}

/// A base config without any parallel setting keeps the trial child's
/// auto-planned lane behavior; the fix must not invent a lane count.
#[test]
fn trial_config_keeps_auto_lanes_when_base_config_has_no_parallel() {
    let base =
        mesh_llm_config::parse_config_toml("version = 1\n\n[[models]]\nmodel = \"model.gguf\"\n")
            .expect("base config parses");
    let prepared = prepared_plan_fixture(
        "/tmp/model.gguf",
        vec![ConfigModelMatch {
            row_index: 0,
            configured_model: "model.gguf".to_string(),
        }],
        Vec::new(),
    );
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::Disabled,
        flash_attention: None,
    };
    let rendered = trial_config(&base, &prepared, &candidate).expect("trial config renders");
    let plan = planned_trial_launch(&rendered, 4096);
    assert_eq!(plan.slots, 4, "auto default lane count must be unchanged");
}

/// A speculative (MTP) candidate must not disturb the inherited lane count;
/// the one-lane base setting survives an MTP-head sweep candidate.
#[test]
fn trial_config_honors_base_parallel_with_mtp_candidate() {
    let base = mesh_llm_config::parse_config_toml(
        "version = 1\n\n[[models]]\nmodel = \"model.gguf\"\nparallel = 1\n",
    )
    .expect("base config parses");
    let prepared = prepared_plan_fixture(
        "/tmp/model.gguf",
        vec![ConfigModelMatch {
            row_index: 0,
            configured_model: "model.gguf".to_string(),
        }],
        Vec::new(),
    );
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 196_608,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::Mtp {
            draft_model: None,
            draft_max_tokens: 3,
            draft_min_tokens: 0,
            draft_acceptance_threshold: None,
            draft_split_probability: None,
        },
        flash_attention: None,
    };
    let rendered = trial_config(&base, &prepared, &candidate).expect("trial config renders");
    let plan = planned_trial_launch(&rendered, 196_608);
    assert_eq!(
        plan.slots, 1,
        "MTP candidate must not change the lane count"
    );
    let total = plan.context_length * u32::try_from(plan.slots).unwrap();
    assert_eq!(total, 196_608);
}

/// Resolves the effective serving-lane parallel from a mesh config using the
/// same precedence the trial child host applies at startup: the per-model
/// setting (table form or the flat legacy alias) before the global
/// `defaults.throughput` / `[gpu]` settings; `None` means auto-planned lanes.
fn trial_effective_parallel(config: &mesh_llm_config::MeshConfig) -> Option<usize> {
    config
        .models
        .first()
        .and_then(|entry| {
            entry
                .throughput
                .as_ref()
                .and_then(|throughput| throughput.parallel)
                .or(entry.parallel)
        })
        .or_else(|| {
            config.defaults.as_ref().and_then(|defaults| {
                defaults
                    .throughput
                    .as_ref()
                    .and_then(|throughput| throughput.parallel)
            })
        })
        .or(config.gpu.parallel)
}

/// Mirrors the trial child's launch decision: resolve the effective parallel
/// from the standalone trial config, then run the skippy coordinator's
/// resource planner — the same planner that picks the lane count on the real
/// host — at the candidate's explicit `ctx_size`.
fn planned_trial_launch(
    rendered: &str,
    ctx_size: u32,
) -> skippy_coordinator::resource_planning::RuntimeResourcePlan {
    let trial = mesh_llm_config::parse_config_toml(rendered).expect("trial config parses");
    skippy_coordinator::resource_planning::plan_runtime_resources(
        skippy_coordinator::resource_planning::RuntimeResourcePlanInput {
            ctx_size_override: Some(ctx_size),
            parallel_override: trial_effective_parallel(&trial),
            model_bytes: 4_000_000_000,
            projector_bytes: 0,
            vram_bytes: 32_000_000_000,
            metadata: None,
            kv_cache_quant: skippy_model_artifact::gguf::GgufKvCacheQuant::F16,
            local_layer_fraction: None,
            planning_profile:
                skippy_coordinator::resource_planning::RuntimeResourcePlanningProfile::SharedMesh,
            measured_buffers: None,
        },
    )
}

#[test]
fn trial_config_includes_runtime_native_runtime() {
    let prepared = prepared_plan_fixture("/tmp/model.gguf", Vec::new(), Vec::new());
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::Disabled,
        flash_attention: None,
    };

    let mut config = mesh_llm_config::MeshConfig::default();
    config.runtime.native_runtime.mesh_version = Some("0.68.0".to_string());
    config.runtime.native_runtime.skippy_abi = Some("0.1.25".to_string());
    config.runtime.native_runtime.selection =
        Some("exact:meshllm-native-runtime-linux-x86_64-cuda12".to_string());
    config.runtime.native_runtime.download = Some(false);

    let rendered = trial_config(&config, &prepared, &candidate).expect("trial config renders");
    let parsed = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");

    assert_eq!(
        parsed.runtime.native_runtime.mesh_version.as_deref(),
        Some("0.68.0")
    );
    assert_eq!(
        parsed.runtime.native_runtime.skippy_abi.as_deref(),
        Some("0.1.25")
    );
    assert_eq!(
        parsed.runtime.native_runtime.selection.as_deref(),
        Some("exact:meshllm-native-runtime-linux-x86_64-cuda12")
    );
    assert_eq!(parsed.runtime.native_runtime.download, Some(false));
}

#[test]
fn trial_config_renders_draft_speculative_candidate() {
    let prepared = prepared_plan_fixture("/tmp/model.gguf", Vec::new(), Vec::new());
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::Draft {
            draft_model: "/tmp/model-draft.gguf".to_string(),
            draft_max_tokens: 8,
            draft_min_tokens: Some(2),
            draft_acceptance_threshold: Some(0.75),
            draft_split_probability: Some(0.25),
        },
        flash_attention: None,
    };

    let rendered = trial_config(
        &mesh_llm_config::MeshConfig::default(),
        &prepared,
        &candidate,
    )
    .expect("trial config renders");
    let parsed = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");
    let speculative = parsed
        .models
        .first()
        .and_then(|model| model.speculative.as_ref())
        .expect("speculative config exists");

    assert_eq!(speculative.strategy.as_deref(), Some("disabled"));
    assert_eq!(speculative.mode.as_deref(), Some("draft"));
    assert_eq!(
        speculative.draft_model.as_deref(),
        Some("/tmp/model-draft.gguf")
    );
    assert_eq!(speculative.pairing_fault.as_deref(), Some("fail_closed"));
    assert_eq!(speculative.draft_max_tokens, Some(8));
    assert_eq!(speculative.draft_min_tokens, Some(2));
    assert_eq!(speculative.draft_acceptance_threshold, Some(0.75));
    assert_eq!(speculative.draft_split_probability, Some(0.25));
}

#[test]
fn trial_config_renders_mtp_speculative_sidecar_candidate() {
    let prepared = prepared_plan_fixture("/tmp/model.gguf", Vec::new(), Vec::new());
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Enabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::Mtp {
            draft_model: Some("/tmp/mtp-gemma.gguf".to_string()),
            draft_max_tokens: 3,
            draft_min_tokens: 0,
            draft_acceptance_threshold: None,
            draft_split_probability: None,
        },
        flash_attention: None,
    };

    let rendered = trial_config(
        &mesh_llm_config::MeshConfig::default(),
        &prepared,
        &candidate,
    )
    .expect("trial config renders");
    let parsed = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");
    let speculative = parsed
        .models
        .first()
        .and_then(|model| model.speculative.as_ref())
        .expect("speculative config exists");

    assert_eq!(speculative.strategy.as_deref(), Some("mtp"));
    assert_eq!(speculative.mode.as_deref(), Some("auto"));
    assert_eq!(
        speculative.draft_model.as_deref(),
        Some("/tmp/mtp-gemma.gguf")
    );
    assert_eq!(speculative.pairing_fault.as_deref(), Some("fail_closed"));
    assert_eq!(speculative.draft_max_tokens, Some(3));
    assert_eq!(speculative.draft_min_tokens, Some(0));
}

#[test]
fn trial_config_pins_resolved_model_path_for_huggingface_cache_targets() {
    let prepared = PreparedTunePlan::new(
        ResolvedTuneTarget {
            requested_input: "/cache/snapshot/model.gguf".to_string(),
            canonical_model_ref: "unsloth/example-GGUF:Q4_K_M".to_string(),
            resolved_path: std::path::PathBuf::from("/cache/blobs/model"),
            local_source: LocalTargetSource::HuggingFaceCache {
                canonical_ref: "unsloth/example-GGUF@sha/model.gguf".to_string(),
            },
            config_matches: Vec::new(),
            selection: TuneTargetSelection::Explicit { configured: false },
        },
        TunePlan {
            target: TuneTarget {
                requested: "/cache/snapshot/model.gguf".to_string(),
                resolved: Some("/cache/blobs/model".to_string()),
                config_model_ref: None,
                derived_profile: None,
            },
            apply_mode: TuneApplyMode::Review,
            field_statuses: Vec::new(),
            diagnostics: Vec::new(),
        },
    );
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Enabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::Disabled,
        flash_attention: None,
    };

    let rendered = trial_config(
        &mesh_llm_config::MeshConfig::default(),
        &prepared,
        &candidate,
    )
    .expect("trial config renders");
    let parsed = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");
    let model = parsed.models.first().expect("model row exists");

    assert_eq!(model.model, "unsloth/example-GGUF@sha/model.gguf");
    assert_eq!(
        model
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.model_path.as_deref()),
        Some("/cache/blobs/model")
    );
}

#[test]
fn trial_config_renders_mtp_ngram_speculative_candidate() {
    let prepared = prepared_plan_fixture("/tmp/model.gguf", Vec::new(), Vec::new());
    let candidate = TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 2048,
        ubatch: 1024,
        cache_type_k: TuneKvCacheType::Q8_0,
        cache_type_v: TuneKvCacheType::Q8_0,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: false,
        speculative: TuneBenchmarkSpeculativeCandidate::MtpNgram {
            ngram_min: 2,
            ngram_max: 4,
        },
        flash_attention: None,
    };

    let rendered = trial_config(
        &mesh_llm_config::MeshConfig::default(),
        &prepared,
        &candidate,
    )
    .expect("trial config renders");
    let parsed = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");
    let speculative = parsed
        .models
        .first()
        .and_then(|model| model.speculative.as_ref())
        .expect("speculative config exists");

    assert_eq!(speculative.strategy.as_deref(), Some("mtp"));
    assert_eq!(speculative.mode.as_deref(), Some("auto"));
    assert_eq!(speculative.ngram_min, Some(2));
    assert_eq!(speculative.ngram_max, Some(4));
}

#[test]
fn benchmark_candidates_sweep_mmap_and_available_mlock_independently() {
    let prepared = prepared_plan_fixture(
        "/tmp/model.gguf",
        Vec::new(),
        vec![TuneFieldStatus::Applied {
            recommendation: TuneRecommendation {
                field: TuneField::Mlock,
                value: TuneRecommendedValue::Bool(true),
                rationale: "test".to_string(),
            },
            edit: TuneConfigEdit::SetHardwareMlock(true),
        }],
    );
    let prepared = [prepared];
    let config = mesh_llm_config::MeshConfig::default();
    let request = TuneBenchmarkRunRequest {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        no_speculative_tune: true,
        ..benchmark_request_fixture(&config, &prepared)
    };

    let candidates = benchmark_candidates(&request, &prepared[0]);

    assert_eq!(candidates.len(), 6);
    assert!(
        candidates
            .iter()
            .any(|candidate| { candidate.mmap == TuneBoolOrAutoValue::Auto && !candidate.mlock })
    );
    assert!(
        candidates
            .iter()
            .any(|candidate| { candidate.mmap == TuneBoolOrAutoValue::Enabled && candidate.mlock })
    );
    assert!(
        candidates.iter().any(|candidate| {
            candidate.mmap == TuneBoolOrAutoValue::Disabled && candidate.mlock
        })
    );
}

#[test]
fn benchmark_candidates_default_to_preserved_config_model_fit() {
    let config = mesh_llm_config::MeshConfig {
        models: vec![mesh_llm_config::ModelConfigEntry {
            model: "model".to_string(),
            model_fit: Some(mesh_llm_config::ModelFitConfig {
                ctx_size: Some(131_072),
                batch: Some(2048),
                ubatch: Some(1024),
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let prepared = prepared_plan_fixture(
        "/tmp/model.gguf",
        vec![ConfigModelMatch {
            row_index: 0,
            configured_model: "model".to_string(),
        }],
        Vec::new(),
    );
    let prepared = [prepared];
    let request = TuneBenchmarkRunRequest {
        mmap_values: &[mesh_llm_cli::benchmark::BenchmarkBoolOrAuto::Disabled],
        mlock_values: &[mesh_llm_cli::benchmark::BenchmarkBool::Disabled],
        throughput_tolerance_pct: 10.0,
        no_speculative_tune: true,
        ..benchmark_request_fixture(&config, &prepared)
    };

    let candidates = benchmark_candidates(&request, &prepared[0]);

    assert_eq!(candidates.len(), 6);
    assert!(
        candidates.iter().all(|candidate| candidate.batch == 2048),
        "configured batch should be used when --batch-sizes is omitted"
    );
    assert!(
        candidates.iter().all(|candidate| candidate.ubatch == 1024),
        "configured ubatch should be used when --ubatch-sizes is omitted"
    );
    assert!(
        candidates
            .iter()
            .any(|candidate| candidate.ctx_size == 131_072),
        "configured context should anchor the default context ladder"
    );
}

/// The batch pairs tried with these requested sizes next to `model_fit`.
fn batch_pairs(
    apply_mode: TuneApplyMode,
    model_fit: &str,
    batch_sizes: &[u32],
    ubatch_sizes: &[u32],
) -> Vec<(u32, u32)> {
    let mut prepared = prepared_plan_fixture("/tmp/model.gguf", Vec::new(), Vec::new());
    prepared.plan.apply_mode = apply_mode;
    let prepared = [prepared];
    let config = mesh_llm_config::parse_config_toml(&format!(
        "version = 1\n\n[defaults.model_fit]\n{model_fit}\n"
    ))
    .expect("fixture config should parse");
    let request = TuneBenchmarkRunRequest {
        ctx_sizes: &[4096],
        batch_sizes,
        ubatch_sizes,
        mmap_values: &[mesh_llm_cli::benchmark::BenchmarkBoolOrAuto::Disabled],
        mlock_values: &[mesh_llm_cli::benchmark::BenchmarkBool::Disabled],
        no_speculative_tune: true,
        ..benchmark_request_fixture(&config, &prepared)
    };
    benchmark_candidates(&request, &prepared[0])
        .iter()
        .map(|candidate| (candidate.batch, candidate.ubatch))
        .collect()
}

#[test]
fn benchmark_candidates_fit_the_batch_sizes_apply_keeps() {
    use TuneApplyMode::{ApplyMissing, ReplaceExisting, Review};

    // `--apply` would leave the configured batch next to the measured micro-batch.
    let pairs = batch_pairs(ApplyMissing, "batch = 128", &[1024], &[64, 256]);
    assert_eq!(pairs, [(1024, 64)]);
    assert!(batch_pairs(ApplyMissing, "batch = 128", &[1024], &[256]).is_empty());
    assert_eq!(
        batch_pairs(ApplyMissing, "batch = 64", &[1024], &[]),
        [(1024, 64)]
    );

    // The same goes for a configured micro-batch next to the measured batch.
    let pairs = batch_pairs(ApplyMissing, "ubatch = 512", &[256, 1024], &[128]);
    assert_eq!(pairs, [(1024, 128)]);
    assert_eq!(
        batch_pairs(ApplyMissing, "ubatch = 1024", &[], &[256]),
        [(1024, 256)]
    );

    // Nothing is kept when the config is replaced or left alone.
    for apply_mode in [ReplaceExisting, Review] {
        let pairs = batch_pairs(apply_mode, "batch = 128", &[1024], &[256, 2048]);
        assert_eq!(pairs, [(1024, 256)]);
    }
}

#[test]
fn an_empty_benchmark_names_the_option_to_change() {
    let target_dir = tempfile::tempdir().expect("target tempdir");
    let target_path = target_dir.path().join("qwen-target.gguf");
    let prepared =
        prepared_plan_fixture(&target_path.display().to_string(), Vec::new(), Vec::new());
    let prepared = [prepared];
    let config = mesh_llm_config::MeshConfig::default();
    let error = |request: TuneBenchmarkRunRequest<'_>| {
        run_target_benchmarks(&request, &prepared[0])
            .unwrap_err()
            .to_string()
    };

    let no_draft_model = error(TuneBenchmarkRunRequest {
        speculative_types: &[mesh_llm_cli::benchmark::BenchmarkSpeculativeType::Draft],
        ..benchmark_request_fixture(&config, &prepared)
    });
    assert!(
        no_draft_model.contains("--spec-draft-models"),
        "{no_draft_model}"
    );

    let no_batch_pair = error(TuneBenchmarkRunRequest {
        batch_sizes: &[128],
        ubatch_sizes: &[256],
        ..benchmark_request_fixture(&config, &prepared)
    });
    assert!(no_batch_pair.contains("micro-batch"), "{no_batch_pair}");
}

#[test]
fn benchmark_candidates_auto_prioritizes_native_mtp_for_mtp_targets() {
    let prepared = prepared_plan_fixture("/tmp/Qwen3.6-27B-MTP-GGUF.gguf", Vec::new(), Vec::new());
    let prepared = [prepared];
    let config = mesh_llm_config::MeshConfig::default();
    let request = TuneBenchmarkRunRequest {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[mesh_llm_cli::benchmark::BenchmarkBoolOrAuto::Disabled],
        mlock_values: &[mesh_llm_cli::benchmark::BenchmarkBool::Disabled],
        ..benchmark_request_fixture(&config, &prepared)
    };

    let candidates = benchmark_candidates(&request, &prepared[0]);
    let speculation = candidates
        .iter()
        .map(|candidate| candidate.speculative.clone())
        .collect::<Vec<_>>();

    assert_eq!(
        speculation,
        vec![
            TuneBenchmarkSpeculativeCandidate::Mtp {
                draft_model: None,
                draft_max_tokens: 2,
                draft_min_tokens: 0,
                draft_acceptance_threshold: None,
                draft_split_probability: None,
            },
            TuneBenchmarkSpeculativeCandidate::Mtp {
                draft_model: None,
                draft_max_tokens: 3,
                draft_min_tokens: 0,
                draft_acceptance_threshold: None,
                draft_split_probability: None,
            },
            TuneBenchmarkSpeculativeCandidate::Mtp {
                draft_model: None,
                draft_max_tokens: 4,
                draft_min_tokens: 0,
                draft_acceptance_threshold: None,
                draft_split_probability: None,
            },
            TuneBenchmarkSpeculativeCandidate::MtpNgram {
                ngram_min: 2,
                ngram_max: 4,
            },
            TuneBenchmarkSpeculativeCandidate::Disabled,
        ]
    );
}

#[test]
fn benchmark_candidates_no_speculative_tune_uses_disabled_baseline_only() {
    let prepared = prepared_plan_fixture("/tmp/Qwen3.6-27B-MTP-GGUF.gguf", Vec::new(), Vec::new());
    let prepared = [prepared];
    let config = mesh_llm_config::MeshConfig::default();
    let request = TuneBenchmarkRunRequest {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[mesh_llm_cli::benchmark::BenchmarkBoolOrAuto::Disabled],
        mlock_values: &[mesh_llm_cli::benchmark::BenchmarkBool::Disabled],
        no_speculative_tune: true,
        ..benchmark_request_fixture(&config, &prepared)
    };

    let candidates = benchmark_candidates(&request, &prepared[0]);
    let speculation = candidates
        .iter()
        .map(|candidate| candidate.speculative.clone())
        .collect::<Vec<_>>();

    assert_eq!(
        speculation,
        vec![TuneBenchmarkSpeculativeCandidate::Disabled]
    );
}

#[test]
fn benchmark_candidates_auto_skips_mtp_ngram_for_plain_targets() {
    let target_dir = tempfile::tempdir().expect("target tempdir");
    let target_path = target_dir.path().join("qwen-target.gguf");
    let prepared =
        prepared_plan_fixture(&target_path.display().to_string(), Vec::new(), Vec::new());
    let prepared = [prepared];
    let config = mesh_llm_config::MeshConfig::default();
    let request = TuneBenchmarkRunRequest {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[mesh_llm_cli::benchmark::BenchmarkBoolOrAuto::Disabled],
        mlock_values: &[mesh_llm_cli::benchmark::BenchmarkBool::Disabled],
        spec_ngram_min: &[2],
        spec_ngram_max: &[4],
        ..benchmark_request_fixture(&config, &prepared)
    };

    let candidates = benchmark_candidates(&request, &prepared[0]);
    let speculation = candidates
        .iter()
        .map(|candidate| candidate.speculative.clone())
        .collect::<Vec<_>>();

    assert_eq!(
        speculation,
        vec![TuneBenchmarkSpeculativeCandidate::Disabled]
    );
}

#[test]
fn benchmark_candidates_auto_skips_mtp_ngram_for_plain_draft_target() {
    let target_dir = tempfile::tempdir().expect("target tempdir");
    let target_path = target_dir.path().join("qwen-target.gguf");
    let prepared =
        prepared_plan_fixture(&target_path.display().to_string(), Vec::new(), Vec::new());
    let prepared = [prepared];
    let config = mesh_llm_config::MeshConfig::default();
    let draft_model = target_dir.path().join("qwen-draft.gguf");
    let request = TuneBenchmarkRunRequest {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[mesh_llm_cli::benchmark::BenchmarkBoolOrAuto::Disabled],
        mlock_values: &[mesh_llm_cli::benchmark::BenchmarkBool::Disabled],
        spec_draft_models: std::slice::from_ref(&draft_model),
        spec_draft_max_tokens: &[4],
        spec_ngram_min: &[2],
        spec_ngram_max: &[4],
        ..benchmark_request_fixture(&config, &prepared)
    };

    let candidates = benchmark_candidates(&request, &prepared[0]);
    let speculation = candidates
        .iter()
        .map(|candidate| candidate.speculative.clone())
        .collect::<Vec<_>>();

    assert_eq!(
        speculation,
        vec![
            TuneBenchmarkSpeculativeCandidate::Draft {
                draft_model: draft_model.display().to_string(),
                draft_max_tokens: 4,
                draft_min_tokens: None,
                draft_acceptance_threshold: None,
                draft_split_probability: None,
            },
            TuneBenchmarkSpeculativeCandidate::Disabled,
        ]
    );
}

#[test]
fn benchmark_candidates_explicit_speculative_sweeps_draft_and_ngram_settings() {
    let target_dir = tempfile::tempdir().expect("target tempdir");
    let target_path = target_dir.path().join("qwen-mtp-target.gguf");
    let prepared =
        prepared_plan_fixture(&target_path.display().to_string(), Vec::new(), Vec::new());
    let prepared = [prepared];
    let config = mesh_llm_config::MeshConfig::default();
    let draft_model = target_dir.path().join("qwen-draft.gguf");
    let request = TuneBenchmarkRunRequest {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[mesh_llm_cli::benchmark::BenchmarkBoolOrAuto::Disabled],
        mlock_values: &[mesh_llm_cli::benchmark::BenchmarkBool::Disabled],
        speculative_types: &[
            mesh_llm_cli::benchmark::BenchmarkSpeculativeType::Draft,
            mesh_llm_cli::benchmark::BenchmarkSpeculativeType::MtpNgram,
        ],
        spec_draft_models: std::slice::from_ref(&draft_model),
        spec_draft_max_tokens: &[4],
        spec_draft_min_tokens: &[2],
        spec_ngram_min: &[2],
        spec_ngram_max: &[4],
        ..benchmark_request_fixture(&config, &prepared)
    };

    let candidates = benchmark_candidates(&request, &prepared[0]);
    let speculation = candidates
        .iter()
        .map(|candidate| candidate.speculative.clone())
        .collect::<Vec<_>>();

    assert_eq!(
        speculation,
        vec![
            TuneBenchmarkSpeculativeCandidate::Draft {
                draft_model: draft_model.display().to_string(),
                draft_max_tokens: 4,
                draft_min_tokens: Some(2),
                draft_acceptance_threshold: None,
                draft_split_probability: None,
            },
            TuneBenchmarkSpeculativeCandidate::MtpNgram {
                ngram_min: 2,
                ngram_max: 4,
            },
        ]
    );
}

#[test]
fn selection_prefers_larger_context_within_throughput_tolerance() {
    let trials = vec![
        succeeded_trial(8192, 18.65, 2000.0),
        succeeded_trial(262_144, 18.23, 2100.0),
        succeeded_trial(65_536, 16.0, 2200.0),
    ];

    let selection = select_benchmark_trials(&trials, 3.0);

    assert_eq!(
        selection
            .raw_best
            .as_ref()
            .expect("raw best")
            .candidate
            .ctx_size,
        8192
    );
    assert_eq!(
        selection
            .recommended
            .as_ref()
            .expect("recommended")
            .candidate
            .ctx_size,
        262_144
    );
    assert!(
        selection
            .reason
            .as_deref()
            .expect("selection reason")
            .contains("within 3.00%")
    );
}

#[test]
fn selection_keeps_pareto_frontier_tradeoffs() {
    let trials = vec![
        succeeded_trial(4096, 20.0, 2000.0),
        succeeded_trial(8192, 19.0, 2000.0),
        succeeded_trial(4096, 18.0, 1900.0),
        succeeded_trial(16_384, 16.0, 2000.0),
    ];

    let selection = select_benchmark_trials(&trials, 1.0);
    let frontier_contexts = selection
        .pareto_frontier
        .iter()
        .map(|trial| trial.candidate.ctx_size)
        .collect::<Vec<_>>();

    assert_eq!(frontier_contexts, vec![16_384, 8192, 4096]);
    assert!(
        !selection
            .pareto_frontier
            .iter()
            .any(|trial| trial.decode_tok_s == Some(18.0)),
        "dominated lower-throughput 4096 ctx trial should be excluded"
    );
}

#[test]
fn selection_tie_breaks_toward_unlocked_auto_mmap() {
    let trials = vec![
        succeeded_trial_with_memory(8192, 20.0, 2000.0, TuneBoolOrAutoValue::Enabled, true),
        succeeded_trial_with_memory(8192, 20.0, 2000.0, TuneBoolOrAutoValue::Disabled, false),
        succeeded_trial_with_memory(8192, 20.0, 2000.0, TuneBoolOrAutoValue::Auto, false),
    ];

    let selection = select_benchmark_trials(&trials, 0.0);
    let recommended = selection.recommended.expect("recommended trial");

    assert_eq!(recommended.candidate.mmap, TuneBoolOrAutoValue::Auto);
    assert!(!recommended.candidate.mlock);
}

fn prepared_plan_fixture(
    resolved_path: &str,
    config_matches: Vec<ConfigModelMatch>,
    field_statuses: Vec<TuneFieldStatus>,
) -> PreparedTunePlan {
    let config_model_ref = config_matches
        .first()
        .map(|config_match| config_match.configured_model.clone());
    let selection = if config_matches.is_empty() {
        TuneTargetSelection::Explicit { configured: false }
    } else {
        TuneTargetSelection::Configured
    };
    PreparedTunePlan::new(
        ResolvedTuneTarget {
            requested_input: "model".to_string(),
            canonical_model_ref: "model".to_string(),
            resolved_path: std::path::PathBuf::from(resolved_path),
            local_source: LocalTargetSource::FilesystemPath {
                synthetic_model_ref: "model".to_string(),
            },
            config_matches,
            selection,
        },
        TunePlan {
            target: TuneTarget {
                requested: "model".to_string(),
                resolved: Some(resolved_path.to_string()),
                config_model_ref,
                derived_profile: None,
            },
            apply_mode: TuneApplyMode::Review,
            field_statuses,
            diagnostics: Vec::new(),
        },
    )
}

fn benchmark_request_fixture<'a>(
    config: &'a mesh_llm_config::MeshConfig,
    prepared: &'a [PreparedTunePlan],
) -> TuneBenchmarkRunRequest<'a> {
    TuneBenchmarkRunRequest {
        config,
        prepared,
        ctx_sizes: &[],
        batch_sizes: &[],
        ubatch_sizes: &[],
        mmap_values: &[],
        mlock_values: &[],
        flash_attention_values: &[],
        speculative_types: &[],
        no_speculative_tune: false,
        spec_draft_models: &[],
        spec_draft_max_tokens: &[],
        spec_draft_min_tokens: &[],
        spec_draft_acceptance_threshold: &[],
        spec_draft_split_probability: &[],
        spec_ngram_min: &[],
        spec_ngram_max: &[],
        throughput_tolerance_pct: 3.0,
        max_tokens: 32,
        startup_timeout_secs: 5,
        request_timeout_secs: 5,
        debug_telemetry: false,
        prompt: "hello",
    }
}

#[test]
fn debug_telemetry_enables_child_debug_and_stderr_spans() {
    let command = build_trial_child_command(
        std::path::Path::new("/bin/mesh-llm"),
        std::path::Path::new("/tmp/config.toml"),
        9337,
        3131,
        true,
    );
    let args = command
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect::<Vec<_>>();

    assert!(args.contains(&"--debug".to_string()));
    assert_eq!(args.last().map(String::as_str), Some("serve"));
    assert_eq!(
        command
            .get_envs()
            .find(|(key, _)| *key == "SKIPPY_TELEMETRY_STDERR")
            .and_then(|(_, value)| value)
            .map(|value| value.to_string_lossy()),
        Some(std::borrow::Cow::Borrowed("1"))
    );
}

#[test]
fn benchmark_trials_do_not_report_as_started_nodes() {
    // Each trial is a full `serve` child. A sweep can run up to
    // MAX_BENCHMARK_TRIALS_PER_TARGET of them on one machine, and every one
    // would otherwise emit serve_started / hardware_profile / model_loaded /
    // serve_stopped as if someone had started that many nodes.
    for debug_telemetry in [false, true] {
        let command = build_trial_child_command(
            std::path::Path::new("/bin/mesh-llm"),
            std::path::Path::new("/tmp/config.toml"),
            9337,
            3131,
            debug_telemetry,
        );
        assert_eq!(
            command
                .get_envs()
                .find(|(key, _)| *key == "MESH_LLM_ANALYTICS")
                .and_then(|(_, value)| value)
                .map(|value| value.to_string_lossy()),
            Some(std::borrow::Cow::Borrowed("0")),
            "debug_telemetry={debug_telemetry}"
        );
    }
}

#[test]
fn benchmark_trials_leave_the_saved_node_identity_alone() {
    let command = build_trial_child_command(
        std::path::Path::new("/bin/mesh-llm"),
        std::path::Path::new("/tmp/config.toml"),
        9337,
        3131,
        false,
    );
    assert_eq!(
        command
            .get_envs()
            .find(|(key, _)| *key == "MESH_LLM_EPHEMERAL_KEY")
            .and_then(|(_, value)| value),
        Some(std::ffi::OsStr::new("1"))
    );
}

#[test]
fn benchmark_trials_do_not_restore_prompts_from_disk() {
    let command = build_trial_child_command(
        std::path::Path::new("/bin/mesh-llm"),
        std::path::Path::new("/tmp/config.toml"),
        9337,
        3131,
        false,
    );
    assert!(
        command
            .get_envs()
            .any(|(key, value)| key == "MESH_LLM_KV_CACHE_DISK"
                && value.is_some_and(|value| value == "off"))
    );
}

#[test]
fn child_debug_telemetry_is_opt_in() {
    let command = build_trial_child_command(
        std::path::Path::new("/bin/mesh-llm"),
        std::path::Path::new("/tmp/config.toml"),
        9337,
        3131,
        false,
    );
    let args = command
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect::<Vec<_>>();

    assert!(!args.contains(&"--debug".to_string()));
    assert!(
        command
            .get_envs()
            .all(|(key, _)| key != "SKIPPY_TELEMETRY_STDERR")
    );
}

fn succeeded_trial(ctx_size: u32, decode_tok_s: f64, request_ms: f64) -> TuneBenchmarkTrial {
    succeeded_trial_with_memory(
        ctx_size,
        decode_tok_s,
        request_ms,
        TuneBoolOrAutoValue::Disabled,
        false,
    )
}

fn succeeded_trial_with_memory(
    ctx_size: u32,
    decode_tok_s: f64,
    request_ms: f64,
    mmap: TuneBoolOrAutoValue,
    mlock: bool,
) -> TuneBenchmarkTrial {
    TuneBenchmarkTrial {
        candidate: TuneBenchmarkCandidate {
            ctx_size,
            batch: 2048,
            ubatch: 1024,
            cache_type_k: TuneKvCacheType::Q8_0,
            cache_type_v: TuneKvCacheType::Q8_0,
            mmap,
            mlock,
            speculative: TuneBenchmarkSpeculativeCandidate::Disabled,
            flash_attention: None,
        },
        status: TuneBenchmarkTrialStatus::Succeeded,
        completion_tokens: Some(128),
        elapsed_ms: Some(request_ms),
        decode_tok_s: Some(decode_tok_s),
        ttft_ms: None,
        decode_only_tok_s: None,
        prefill: None,
        timings: Some(TuneBenchmarkTimingStats {
            total_ms: request_ms + 1000.0,
            setup_ms: 10.0,
            readiness_ms: 900.0,
            request_ms: Some(request_ms),
            shutdown_ms: Some(90.0),
            readiness_attempts: 3,
        }),
        log_path: None,
        error: None,
    }
}

#[test]
fn trial_startup_failure_scans_json_serve_logs() {
    let log = tempfile::NamedTempFile::new().expect("temp log");
    std::fs::write(
        log.path(),
        r#"{"level":"INFO","message":"API ready"}
{"level":"ERROR","message":"Failed to start model unsloth/Qwen3.6-MTP-GGUF: skippy speculative.strategy = \"mtp\" requires proven native MTP support"}
"#,
    )
    .expect("write log");

    let error = trial_startup_failure_from_log(log.path()).expect("startup error");
    assert!(error.contains("requires proven native MTP support"));
}

#[test]
fn trial_startup_failure_scans_plain_serve_logs() {
    let line = "2026-07-02 Failed to start model qwen: bad draft pair";

    let error = trial_startup_failure_from_log_line(line).expect("startup error");
    assert_eq!(error, line);
}

#[test]
fn a_trial_waiting_for_a_split_peer_is_a_startup_failure() {
    let line = format!(
        r#"{{"level":"WARN","message":"Model big needs 20.2 GB but this node plans on 12.9 GB: {}."}}"#,
        mesh_llm_events::WAITING_FOR_SPLIT_PEER
    );

    let error = trial_startup_failure_from_log_line(&line).expect("startup error");
    assert!(error.starts_with("Model big needs 20.2 GB"), "{error}");
}

#[test]
fn metrics_schema_default_is_non_streaming_historical() {
    assert_eq!(
        TuneBenchmarkMetricsSchema::default(),
        TuneBenchmarkMetricsSchema::NonStreamingHistorical
    );
}

#[test]
fn benchmark_trial_unit_definition_describes_trial_and_pair() {
    let definition = benchmark_trial_unit_definition();
    assert!(
        definition
            .trial
            .contains("warmup request excluded from metrics")
    );
    assert!(definition.pair.contains("randomized per pair"));
}

#[test]
fn null_streaming_metrics_are_omitted_from_json_not_serialized_as_null_or_zero() {
    let trial = succeeded_trial(4096, 18.65, 2000.0);
    assert_eq!(trial.ttft_ms, None);
    assert_eq!(trial.decode_only_tok_s, None);

    let value = serde_json::to_value(&trial).expect("trial serializes");
    let object = value.as_object().expect("trial serializes as an object");
    assert!(
        !object.contains_key("ttft_ms"),
        "a null ttft_ms must be omitted, not written as `null`"
    );
    assert!(
        !object.contains_key("decode_only_tok_s"),
        "a null decode_only_tok_s must be omitted, not written as `null` or `0`"
    );
}

#[test]
fn old_schema_json_without_streaming_fields_deserializes_as_non_streaming_historical() {
    let old_style = serde_json::json!({
        "requested": "model",
        "throughput_tolerance_pct": 10.0,
        "best": {
            "candidate": {
                "ctx_size": 4096,
                "batch": 2048,
                "ubatch": 1024,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "mmap": "disabled",
                "mlock": false,
                "speculative": {"type": "disabled"}
            },
            "status": "succeeded",
            "completion_tokens": 128,
            "elapsed_ms": 2000.0,
            "decode_tok_s": 18.65,
            "timings": {
                "total_ms": 2100.0,
                "setup_ms": 10.0,
                "readiness_ms": 90.0,
                "request_ms": 2000.0,
                "shutdown_ms": 10.0,
                "readiness_attempts": 3
            },
            "log_path": "/tmp/log"
        },
        "trials": []
    });

    let report: TuneBenchmarkTargetReport = serde_json::from_value(old_style)
        .expect("a pre-streaming report (missing every task-18 field) must still deserialize");

    assert_eq!(
        report.metrics_schema,
        TuneBenchmarkMetricsSchema::NonStreamingHistorical,
        "a report with no metrics_schema key must be marked non-comparable, not treated as streaming"
    );
    assert!(report.trial_unit.is_none());
    let best = report.best.expect("best trial present");
    assert_eq!(
        best.decode_tok_s,
        Some(18.65),
        "historical decode_tok_s must round-trip unchanged"
    );
    assert_eq!(best.ttft_ms, None);
    assert_eq!(best.decode_only_tok_s, None);
}

#[test]
fn new_streaming_report_marks_streaming_v2_and_records_trial_unit() {
    let report = TuneBenchmarkTargetReport {
        requested: "model".to_string(),
        throughput_tolerance_pct: 10.0,
        best: None,
        raw_best: None,
        pareto_frontier: Vec::new(),
        selection_reason: None,
        trials: Vec::new(),
        metrics_schema: TuneBenchmarkMetricsSchema::StreamingV2,
        trial_unit: Some(benchmark_trial_unit_definition()),
    };

    let value = serde_json::to_value(&report).expect("report serializes");
    assert_eq!(value["metrics_schema"], "streaming_v2");
    assert!(
        value["trial_unit"]["trial"]
            .as_str()
            .unwrap()
            .contains("warmup")
    );
}

/// In-process reproduction of issue #2192: what MTP verify path does a tune
/// trial request select, versus the manual-request form?
///
/// The batched native-MTP "accept-and-skip" verify path is admitted by
/// skippy-serving only while generation hooks are inactive
/// (`native_mtp_span_admitted = native_mtp_enabled && !generation_hooks_active
/// && ...`, tuned to greedy sampling with no logprobs — the tune request's
/// shape). The mesh host force-enables generation hooks for auto-routed chat
/// requests: `build_mesh_request_plan` injects `mesh_hooks: true` whenever the
/// model is the auto directive (`if is_auto_request { inject_skippy_hooks_flag
/// (raw, true) }`, where `is_auto_request` is true for a model-less request or
/// the `mesh`/`auto` directive). So a tune request addressed as `model:auto`
/// is routed through hooks and falls back to the serial MTP verify path, while
/// the manual-request form (concrete model id, `mesh_hooks: false`) takes the
/// batched path. The helpers below mirror those two host/skippy decisions
/// in-process so the routing selection is observable without a GPU or a real
/// model.
fn mesh_host_forces_generation_hooks(model: &str) -> bool {
    // mesh-llm-host-runtime `automatic::is_directive`: the `mesh` directive or
    // the deprecated `auto` alias; a model-less chat request also auto-routes.
    model.is_empty() || model == "mesh" || model == "auto"
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TuneMtpVerifyPath {
    Batched,
    Serial,
}

fn mtp_verify_path(native_mtp_enabled: bool, generation_hooks_active: bool) -> TuneMtpVerifyPath {
    // skippy-serving `native_mtp_span_admitted = native_mtp_enabled &&
    // !generation_hooks_active && ...` (MTP head present, greedy, no logprobs).
    if native_mtp_enabled && !generation_hooks_active {
        TuneMtpVerifyPath::Batched
    } else {
        TuneMtpVerifyPath::Serial
    }
}

#[test]
fn tune_trial_request_routes_to_batched_mtp_verify_not_serial_fallback() {
    // A trial child serves exactly one model; `prepared_plan_fixture` names it
    // by its filesystem path, which is exactly the concrete ref the trial
    // config registers under `appended_model_ref`.
    let prepared = prepared_plan_fixture("/tmp/model.gguf", Vec::new(), Vec::new());
    let expected_model = "/tmp/model.gguf";

    // The model the tune trial request is actually sent with (issue #2192 seam).
    let request_model = trial_chat_request_model(&prepared);
    let generation_hooks_active = mesh_host_forces_generation_hooks(&request_model);
    let path = mtp_verify_path(
        /* native_mtp_enabled: trial config sets speculative.strategy = "mtp" */ true,
        generation_hooks_active,
    );

    // The tune trial request must select the batched native-MTP verify path (the
    // intended MTP implementation), not the serial fallback. On the buggy
    // `model:auto` form the host force-injects mesh hooks, enabling generation
    // hooks and standing down the batched MTP span.
    assert_eq!(
        path,
        TuneMtpVerifyPath::Batched,
        "tune trial request (model `{request_model}`) routed to the serial MTP fallback: \
         auto-routed requests are force-injected with mesh_hooks, enabling generation \
         hooks and standing down the batched native-MTP verify path"
    );
    // The request must name the concrete served model to stay off the
    // auto-routing path that injects the hooks.
    assert_eq!(
        request_model, expected_model,
        "tune trial request must name the concrete served model, \
         not the auto directive (auto-routing force-injects mesh_hooks)"
    );

    // Contrast: the manual-request form (concrete model id, mesh_hooks: false)
    // takes the batched path; the legacy `model:auto` form is what forced the
    // serial fallback the issue measured.
    assert_eq!(
        mtp_verify_path(true, mesh_host_forces_generation_hooks(expected_model)),
        TuneMtpVerifyPath::Batched,
        "manual-request form (concrete model id) takes the batched MTP verify path"
    );
    assert_eq!(
        mtp_verify_path(true, mesh_host_forces_generation_hooks("auto")),
        TuneMtpVerifyPath::Serial,
        "legacy model:auto form is force-routed through hooks to the serial fallback"
    );
}

#[test]
fn trial_http_client_builds() {
    trial::trial_http_client(std::time::Duration::from_secs(1)).unwrap();
}

// SSL_CERT_FILE and SSL_CERT_DIR point the system root loading at an empty
// file and directory, as on a Linux host without a CA bundle.
#[test]
fn trial_http_client_builds_without_a_ca_bundle() {
    let temp = tempfile::tempdir().unwrap();
    let empty_file = temp.path().join("empty.pem");
    std::fs::write(&empty_file, "").unwrap();
    let empty_dir = temp.path().join("certs");
    std::fs::create_dir(&empty_dir).unwrap();
    let test = "gpus::tune::benchmark::tests::trial_http_client_builds";
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env("SSL_CERT_FILE", &empty_file)
        .env("SSL_CERT_DIR", &empty_dir)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{test} failed without a CA bundle:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("1 passed"), "{test} did not run:\n{stdout}");
}
