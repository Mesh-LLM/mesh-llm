//! How the user's existing config shapes the trials.

use super::*;

fn configured_row() -> Vec<ConfigModelMatch> {
    vec![ConfigModelMatch {
        row_index: 0,
        configured_model: "model.gguf".to_string(),
    }]
}

#[test]
fn benchmark_candidates_fit_the_planned_ubatch_in_a_small_configured_batch() {
    let config = mesh_llm_config::parse_config_toml(
        "version = 1\n\n[[models]]\nmodel = \"model.gguf\"\nbatch = 256\n",
    )
    .expect("base config parses");
    let prepared = [prepared_plan_fixture(
        "/tmp/model.gguf",
        configured_row(),
        vec![TuneFieldStatus::Applied {
            recommendation: TuneRecommendation {
                field: TuneField::Ubatch,
                value: TuneRecommendedValue::Ubatch(512),
                rationale: "test".to_string(),
            },
            edit: TuneConfigEdit::SetModelFitUbatch(512),
        }],
    )];
    let request = benchmark_request_fixture(&config, &prepared);

    let candidates = benchmark_candidates(&request, &prepared[0]);

    assert!(
        !candidates.is_empty(),
        "the target should still be measured"
    );
    assert!(
        candidates
            .iter()
            .all(|candidate| candidate.batch == 256 && candidate.ubatch == 256)
    );
}

fn candidate(speculative: TuneBenchmarkSpeculativeCandidate) -> TuneBenchmarkCandidate {
    TuneBenchmarkCandidate {
        ctx_size: 4096,
        batch: 1024,
        ubatch: 512,
        cache_type_k: TuneKvCacheType::F16,
        cache_type_v: TuneKvCacheType::F16,
        mmap: TuneBoolOrAutoValue::Disabled,
        mlock: false,
        speculative,
        flash_attention: None,
    }
}

fn rendered_trial(
    base_toml: &str,
    config_matches: Vec<ConfigModelMatch>,
    candidate: &TuneBenchmarkCandidate,
) -> String {
    let base = mesh_llm_config::parse_config_toml(base_toml).expect("base config parses");
    let prepared = prepared_plan_fixture("/tmp/model.gguf", config_matches, Vec::new());
    trial_config(&base, &prepared, candidate).expect("trial config renders")
}

#[test]
fn trial_config_keeps_the_hardware_settings_of_the_model() {
    let rendered = rendered_trial(
        r#"
version = 1

[gpu]
assignment = "pinned"

[defaults.hardware]
fit_target_mib = 20000

[defaults.throughput]
threads = 6

[[models]]
model = "other.gguf"
hardware = { device = "CUDA0", gpu_layers = 1 }

[[models]]
model = "model.gguf"
batch = 256
hardware = { device = "CUDA1", gpu_layers = 20, cpu_moe = true, n_cpu_moe = 12, mlock = true }
"#,
        vec![ConfigModelMatch {
            row_index: 1,
            configured_model: "model.gguf".to_string(),
        }],
        &candidate(TuneBenchmarkSpeculativeCandidate::Disabled),
    );
    let trial = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");

    assert_eq!(trial.gpu.assignment, mesh_llm_config::GpuAssignment::Pinned);
    assert_eq!(trial.models.len(), 1, "only the target is served");
    let model = &trial.models[0];
    let hardware = model.hardware.as_ref().expect("model hardware");
    assert_eq!(hardware.device.as_deref(), Some("CUDA1"));
    assert!(matches!(
        hardware.gpu_layers,
        Some(mesh_llm_config::IntegerOrString::Integer(20))
    ));
    assert_eq!(
        hardware.cpu_moe,
        Some(mesh_llm_config::BoolOrAuto::Bool(true))
    );
    assert_eq!(hardware.n_cpu_moe, Some(12));
    let defaults = trial.defaults.as_ref().expect("defaults");
    assert_eq!(
        defaults
            .hardware
            .as_ref()
            .and_then(|hardware| hardware.fit_target_mib),
        Some(20_000)
    );
    assert_eq!(
        defaults
            .throughput
            .as_ref()
            .and_then(|throughput| throughput.threads),
        Some(6)
    );

    // What the trial measures still comes from the candidate.
    let model_fit = model.model_fit.as_ref().expect("model fit");
    assert_eq!(model_fit.ctx_size, Some(4096));
    assert_eq!(model_fit.batch, Some(1024));
    assert_eq!(hardware.mlock, Some(false));
}

#[test]
fn trial_config_leaves_out_what_a_trial_cannot_run_with() {
    let rendered = rendered_trial(
        r#"
version = 1

[defaults.speculative]
draft_model_path = "/tmp/draft.gguf"
draft_max_tokens = 8

[defaults.advanced.server]
alias = "everyone"

[[models]]
model = "model.gguf"
hardware = { stage_layer_start = 0, stage_layer_end = 12 }
skippy = { prefill_chunk_size = 256 }
advanced = { server = { alias = "mine" } }
"#,
        configured_row(),
        &candidate(TuneBenchmarkSpeculativeCandidate::Disabled),
    );
    let trial = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");

    let model = &trial.models[0];
    assert!(model.advanced.is_none());
    assert!(model.skippy.is_none());
    let hardware = model.hardware.as_ref().expect("model hardware");
    assert_eq!(hardware.stage_layer_start, None);
    assert_eq!(hardware.stage_layer_end, None);
    let speculative = model.speculative.as_ref().expect("model speculation");
    assert_eq!(speculative.mode.as_deref(), Some("disabled"));
    assert_eq!(
        speculative.draft_selection_policy.as_deref(),
        Some("manual")
    );
    let defaults = trial.defaults.as_ref().expect("defaults");
    assert!(defaults.advanced.is_none());
    assert!(
        defaults
            .speculative
            .as_ref()
            .is_none_or(|speculative| speculative.draft_model.is_none()
                && speculative.draft_max_tokens.is_none())
    );
}

#[test]
fn trial_config_does_not_mix_the_ngram_settings_of_the_model_with_the_candidate() {
    let rendered = rendered_trial(
        r#"
version = 1

[[models]]
model = "model.gguf"
speculative = { ngram_proposer = "suffix", ngram_min = 3, ngram_max = 8 }
"#,
        configured_row(),
        &candidate(TuneBenchmarkSpeculativeCandidate::MtpNgram {
            ngram_min: 2,
            ngram_max: 4,
        }),
    );
    let trial = mesh_llm_config::parse_config_toml(&rendered)
        .expect("the suffix proposer, which needs 3 or more, is gone");

    let speculative = trial.models[0]
        .speculative
        .as_ref()
        .expect("model speculation");
    assert_eq!(speculative.ngram_proposer.as_deref(), Some("cache"));
    assert_eq!(speculative.ngram_min, Some(2));
}

#[test]
fn trial_config_runs_an_unconfigured_model_next_to_pinned_ones() {
    let rendered = rendered_trial(
        r#"
version = 1

[gpu]
assignment = "pinned"
parallel = 2

[[models]]
model = "other.gguf"
hardware = { device = "CUDA0" }
"#,
        Vec::new(),
        &candidate(TuneBenchmarkSpeculativeCandidate::Disabled),
    );
    let trial = mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");

    assert_eq!(trial.gpu.assignment, mesh_llm_config::GpuAssignment::Auto);
    assert_eq!(trial.gpu.parallel, Some(2));
}

#[test]
fn trial_config_writes_a_windows_draft_path_as_a_path() {
    let draft_model = r"C:\models\qwen-draft.gguf";
    for speculative in [
        TuneBenchmarkSpeculativeCandidate::Draft {
            draft_model: draft_model.to_string(),
            draft_max_tokens: 8,
            draft_min_tokens: None,
            draft_acceptance_threshold: None,
            draft_split_probability: None,
        },
        TuneBenchmarkSpeculativeCandidate::Mtp {
            draft_model: Some(draft_model.to_string()),
            draft_max_tokens: 3,
            draft_min_tokens: 0,
            draft_acceptance_threshold: None,
            draft_split_probability: None,
        },
    ] {
        let rendered = rendered_trial("version = 1\n", Vec::new(), &candidate(speculative));

        mesh_llm_config::parse_config_toml(&rendered).expect("trial config parses");
        let doc = rendered
            .parse::<toml_edit::DocumentMut>()
            .expect("trial config is TOML");
        let speculative = &doc["models"][0]["speculative"];
        assert_eq!(speculative["draft_model_path"].as_str(), Some(draft_model));
        assert!(speculative.get("draft_model").is_none());
    }
}

#[test]
fn benchmark_candidates_use_the_cache_types_the_config_sets() {
    let config = mesh_llm_config::parse_config_toml(
        r#"
version = 1

[defaults.model_fit]
cache_type_v = "f16"

[[models]]
model = "model.gguf"
cache_type_k = "f16"
"#,
    )
    .expect("base config parses");
    let prepared = [prepared_plan_fixture(
        "/tmp/model.gguf",
        configured_row(),
        Vec::new(),
    )];
    let request = benchmark_request_fixture(&config, &prepared);

    let candidates = benchmark_candidates(&request, &prepared[0]);

    assert!(
        !candidates.is_empty(),
        "the target should still be measured"
    );
    assert!(candidates.iter().all(|candidate| {
        candidate.cache_type_k == TuneKvCacheType::F16
            && candidate.cache_type_v == TuneKvCacheType::F16
    }));
}
