use super::*;
use mesh_llm_cli::benchmark::{BenchmarkCommand, BenchmarkTuneCommand};
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tempfile::tempdir;

const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_STRING: u32 = 8;

fn push_gguf_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn push_u32_kv(bytes: &mut Vec<u8>, key: &str, value: u32) {
    push_gguf_string(bytes, key);
    bytes.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_string_kv(bytes: &mut Vec<u8>, key: &str, value: &str) {
    push_gguf_string(bytes, key);
    bytes.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
    push_gguf_string(bytes, value);
}

pub(crate) fn write_valid_tune_fixture(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&0i64.to_le_bytes());
    bytes.extend_from_slice(&8i64.to_le_bytes());
    push_string_kv(&mut bytes, "general.architecture", "llama");
    push_u32_kv(&mut bytes, "llama.context_length", 8192);
    push_u32_kv(&mut bytes, "llama.embedding_length", 4096);
    push_u32_kv(&mut bytes, "llama.attention.head_count", 32);
    push_u32_kv(&mut bytes, "llama.attention.head_count_kv", 8);
    push_u32_kv(&mut bytes, "llama.block_count", 24);
    push_u32_kv(&mut bytes, "llama.attention.key_length", 128);
    push_u32_kv(&mut bytes, "llama.attention.value_length", 128);
    let mut file = fs::File::create(&path).expect("test fixture should create GGUF file");
    file.write_all(&bytes)
        .expect("test fixture should write GGUF file");
    file.flush().expect("test fixture should flush GGUF file");
    path
}

#[test]
fn benchmark_tune_json_uses_benchmark_command_context() {
    let temp = tempdir().expect("tempdir should be created");
    let missing = temp.path().join("missing.gguf");
    let command = BenchmarkCommand::Tune(Box::new(BenchmarkTuneCommand {
        model: Some(missing.display().to_string()),
        models: Vec::new(),
        json: true,
        ctx_sizes: vec![4096],
        batch_sizes: vec![1024],
        ubatch_sizes: vec![256],
        apply: false,
        replace_existing: false,
        launch_args: false,
        mmap_values: Vec::new(),
        mlock_values: Vec::new(),
        flash_attention: Vec::new(),
        speculative_types: Vec::new(),
        no_speculative_tune: false,
        spec_draft_models: Vec::new(),
        spec_draft_max_tokens: Vec::new(),
        spec_draft_min_tokens: Vec::new(),
        spec_ngram_min: Vec::new(),
        spec_ngram_max: Vec::new(),
        spec_draft_acceptance_threshold: Vec::new(),
        spec_draft_split_probability: Vec::new(),
        throughput_tolerance_pct: 3.0,
        max_tokens: 32,
        startup_timeout_secs: 5,
        request_timeout_secs: 5,
        debug_telemetry: false,
        prompt: "hello".to_string(),
    }));
    let mut output = Vec::new();

    let result = run_benchmark_tune_command_with_writer(None, &command, &mut output);

    let error = result.expect_err("missing target should fail after emitting json");
    assert!(
        error
            .to_string()
            .contains("benchmark tune could not prepare any local targets"),
        "expected benchmark preparation failure, got: {error:#}"
    );
    let value: Value = serde_json::from_slice(&output).expect("json output should deserialize");
    assert_eq!(value["command"], Value::from("benchmark_tune"));
    assert_eq!(value["summary"]["failed_targets"], Value::from(1));
    assert!(
        value["benchmarks"]
            .as_array()
            .is_none_or(std::vec::Vec::is_empty),
        "missing target should not launch benchmark trials"
    );
}

#[test]
fn benchmark_tune_rejects_zero_only_candidate_values_before_running_trials() {
    let temp = tempdir().expect("tempdir should be created");
    let model = write_valid_tune_fixture(temp.path(), "zero-candidates.gguf");
    let command = BenchmarkCommand::Tune(Box::new(BenchmarkTuneCommand {
        model: Some(model.display().to_string()),
        models: Vec::new(),
        json: true,
        ctx_sizes: vec![0],
        batch_sizes: vec![1024],
        ubatch_sizes: vec![256],
        apply: false,
        replace_existing: false,
        launch_args: false,
        mmap_values: Vec::new(),
        mlock_values: Vec::new(),
        flash_attention: Vec::new(),
        speculative_types: Vec::new(),
        no_speculative_tune: false,
        spec_draft_models: Vec::new(),
        spec_draft_max_tokens: Vec::new(),
        spec_draft_min_tokens: Vec::new(),
        spec_ngram_min: Vec::new(),
        spec_ngram_max: Vec::new(),
        spec_draft_acceptance_threshold: Vec::new(),
        spec_draft_split_probability: Vec::new(),
        throughput_tolerance_pct: 10.0,
        max_tokens: 32,
        startup_timeout_secs: 5,
        request_timeout_secs: 5,
        debug_telemetry: false,
        prompt: "hello".to_string(),
    }));
    let mut output = Vec::new();

    let result = run_benchmark_tune_command_with_writer(None, &command, &mut output);

    let error = result.expect_err("zero-only ctx sizes should be rejected");
    assert!(
        error
            .to_string()
            .contains("--ctx-sizes must include at least one positive value"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn benchmark_tune_allows_zero_speculative_draft_min_tokens() {
    let args = BenchmarkTuneArgs {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[],
        mlock_values: &[],
        flash_attention_values: &[],
        speculative_types: &[],
        no_speculative_tune: false,
        spec_draft_models: &[],
        spec_draft_max_tokens: &[3],
        spec_draft_min_tokens: &[0],
        spec_ngram_min: &[],
        spec_ngram_max: &[],
        spec_draft_acceptance_threshold: &[],
        spec_draft_split_probability: &[],
        throughput_tolerance_pct: 10.0,
        max_tokens: 32,
        startup_timeout_secs: 5,
        request_timeout_secs: 5,
        debug_telemetry: false,
        prompt: "hello",
    };

    validate_benchmark_args(Some(&args)).expect("MTP min draft tokens may be zero");
}

#[test]
fn benchmark_tune_rejects_candidate_matrix_without_valid_batch_ubatch_pair() {
    let temp = tempdir().expect("tempdir should be created");
    let model = write_valid_tune_fixture(temp.path(), "invalid-batch-pair.gguf");
    let command = BenchmarkCommand::Tune(Box::new(BenchmarkTuneCommand {
        model: Some(model.display().to_string()),
        models: Vec::new(),
        json: true,
        ctx_sizes: vec![4096],
        batch_sizes: vec![512],
        ubatch_sizes: vec![1024],
        apply: false,
        replace_existing: false,
        launch_args: false,
        mmap_values: Vec::new(),
        mlock_values: Vec::new(),
        flash_attention: Vec::new(),
        speculative_types: Vec::new(),
        no_speculative_tune: false,
        spec_draft_models: Vec::new(),
        spec_draft_max_tokens: Vec::new(),
        spec_draft_min_tokens: Vec::new(),
        spec_ngram_min: Vec::new(),
        spec_ngram_max: Vec::new(),
        spec_draft_acceptance_threshold: Vec::new(),
        spec_draft_split_probability: Vec::new(),
        throughput_tolerance_pct: 10.0,
        max_tokens: 32,
        startup_timeout_secs: 5,
        request_timeout_secs: 5,
        debug_telemetry: false,
        prompt: "hello".to_string(),
    }));
    let mut output = Vec::new();

    let result = run_benchmark_tune_command_with_writer(None, &command, &mut output);

    let error = result.expect_err("ubatch larger than every batch should be rejected");
    assert!(
        error
            .to_string()
            .contains("benchmark candidate matrix has no valid batch/ubatch pairs"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn benchmark_tune_rejects_out_of_range_probability_values() {
    let args = BenchmarkTuneArgs {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[],
        mlock_values: &[],
        flash_attention_values: &[],
        speculative_types: &[],
        no_speculative_tune: false,
        spec_draft_models: &[],
        spec_draft_max_tokens: &[],
        spec_draft_min_tokens: &[],
        spec_draft_acceptance_threshold: &[1.5],
        spec_draft_split_probability: &[],
        spec_ngram_min: &[],
        spec_ngram_max: &[],
        throughput_tolerance_pct: 10.0,
        max_tokens: 32,
        startup_timeout_secs: 5,
        request_timeout_secs: 5,
        debug_telemetry: false,
        prompt: "hello",
    };

    let error = validate_benchmark_args(Some(&args))
        .expect_err("acceptance threshold > 1.0 should be rejected");
    assert!(
        error
            .to_string()
            .contains("values must be finite probabilities in [0.0, 1.0]"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn benchmark_tune_rejects_negative_probability_values() {
    let args = BenchmarkTuneArgs {
        ctx_sizes: &[4096],
        batch_sizes: &[1024],
        ubatch_sizes: &[256],
        mmap_values: &[],
        mlock_values: &[],
        flash_attention_values: &[],
        speculative_types: &[],
        no_speculative_tune: false,
        spec_draft_models: &[],
        spec_draft_max_tokens: &[],
        spec_draft_min_tokens: &[],
        spec_draft_acceptance_threshold: &[],
        spec_draft_split_probability: &[-0.1],
        spec_ngram_min: &[],
        spec_ngram_max: &[],
        throughput_tolerance_pct: 10.0,
        max_tokens: 32,
        startup_timeout_secs: 5,
        request_timeout_secs: 5,
        debug_telemetry: false,
        prompt: "hello",
    };

    let error = validate_benchmark_args(Some(&args))
        .expect_err("negative split probability should be rejected");
    assert!(
        error
            .to_string()
            .contains("values must be finite probabilities in [0.0, 1.0]"),
        "unexpected error: {error:#}"
    );
}

struct MeasuredTune {
    config_path: PathBuf,
    config: mesh_llm_config::MeshConfig,
    prepared: tune_apply::PreparedTunePlan,
    _temp: tempfile::TempDir,
}

/// A tune request whose plan is ready and whose trials are done. `settings` is
/// the TOML under the target's `[[models]]` row.
fn measured_tune(apply_mode: TuneApplyMode, settings: &str) -> MeasuredTune {
    let temp = tempdir().expect("tempdir should be created");
    // Tune resolves its targets to canonical paths.
    let model_path = tune::write_local_gguf_file(temp.path(), "measured.gguf")
        .canonicalize()
        .expect("fixture model should exist");
    let config_path = temp.path().join("config.toml");
    let raw_config = format!(
        "version = 1\n\n[[models]]\nmodel = {}\n{settings}",
        toml_edit::value(model_path.display().to_string())
    );
    fs::write(&config_path, &raw_config).expect("fixture config should be written");
    let config = mesh_llm_config::parse_config_toml(&raw_config).expect("fixture should parse");
    let target = tune::configured_target(&model_path, 0);
    let plan = tune::build_tune_plan(tune::TuneRecommendationInput {
        apply_mode,
        config: &config,
        target: &target,
        metadata: &tune::sample_metadata(8 * tune::gib(), 32, 65_536, 0),
        hardware: &tune::gpu_hardware(24 * tune::gib()),
        survey: &tune::survey_with_gpu(24 * tune::gib(), 64 * tune::gib()),
    });
    MeasuredTune {
        config_path,
        config,
        prepared: tune_apply::PreparedTunePlan::new(target, plan),
        _temp: temp,
    }
}

impl MeasuredTune {
    fn finish(
        &self,
        render_json: bool,
        report: &tune::TuneBenchmarkTargetReport,
    ) -> (Result<()>, String) {
        let mut output = Vec::new();
        let apply_mode = self.prepared.plan.apply_mode;
        let result = finish_tune_request(
            &mut output,
            RunnerOutputContext {
                command: "benchmark_tune",
                render_json,
                launch_args: apply_mode == TuneApplyMode::LaunchArgs,
                config: &self.config,
                apply_mode,
                prepared: std::slice::from_ref(&self.prepared),
                target_failures: &[],
                global_blockers: &[],
                benchmark_reports: std::slice::from_ref(report),
            },
            Some(&self.config_path),
        );
        (
            result,
            String::from_utf8(output).expect("output should be UTF-8"),
        )
    }

    fn report(&self, trials: Vec<tune::TuneBenchmarkTrial>) -> tune::TuneBenchmarkTargetReport {
        let selection = tune::select_benchmark_trials(&trials, 0.0);
        tune::TuneBenchmarkTargetReport {
            requested: self.prepared.target.requested_input.clone(),
            throughput_tolerance_pct: 0.0,
            best: selection.recommended,
            raw_best: selection.raw_best,
            pareto_frontier: selection.pareto_frontier,
            selection_reason: selection.reason,
            trials,
            metrics_schema: tune::TuneBenchmarkMetricsSchema::StreamingV2,
            trial_unit: None,
        }
    }

    fn raw_config(&self) -> String {
        fs::read_to_string(&self.config_path).expect("config should be readable")
    }

    fn written_model(&self) -> mesh_llm_config::ModelConfigEntry {
        mesh_llm_config::parse_config_toml(&self.raw_config())
            .expect("written config should parse")
            .models
            .remove(0)
    }
}

/// A trial whose settings all differ from the plan of `measured_tune`.
fn measured_trial(
    decode_tok_s: Option<f64>,
    speculative: tune::TuneBenchmarkSpeculativeCandidate,
) -> tune::TuneBenchmarkTrial {
    tune::TuneBenchmarkTrial {
        candidate: tune::TuneBenchmarkCandidate {
            ctx_size: 4096,
            batch: 1024,
            ubatch: 256,
            cache_type_k: tune::TuneKvCacheType::F16,
            cache_type_v: tune::TuneKvCacheType::F16,
            mmap: tune::TuneBoolOrAutoValue::Enabled,
            mlock: true,
            speculative,
            flash_attention: Some(tune::TuneFlashAttentionValue::Disabled),
        },
        status: if decode_tok_s.is_some() {
            tune::TuneBenchmarkTrialStatus::Succeeded
        } else {
            tune::TuneBenchmarkTrialStatus::Failed
        },
        completion_tokens: None,
        elapsed_ms: None,
        decode_tok_s,
        ttft_ms: None,
        decode_only_tok_s: None,
        prefill: None,
        timings: None,
        log_path: None,
        error: decode_tok_s
            .is_none()
            .then(|| "child exited before readiness".to_string()),
    }
}

fn mtp_candidate() -> tune::TuneBenchmarkSpeculativeCandidate {
    tune::TuneBenchmarkSpeculativeCandidate::Mtp {
        draft_model: None,
        draft_max_tokens: 3,
        draft_min_tokens: 0,
        draft_acceptance_threshold: None,
        draft_split_probability: None,
    }
}

const NO_SPECULATION: tune::TuneBenchmarkSpeculativeCandidate =
    tune::TuneBenchmarkSpeculativeCandidate::Disabled;

#[test]
fn benchmark_tune_apply_writes_the_recommended_trial_instead_of_the_estimate() {
    let run = measured_tune(TuneApplyMode::ApplyMissing, "");

    let (result, _) = run.finish(
        false,
        &run.report(vec![measured_trial(Some(40.0), NO_SPECULATION)]),
    );

    result.expect("a successful trial should be written");
    let model = run.written_model();
    let model_fit = model.model_fit.expect("model_fit should be written");
    assert_eq!(model_fit.ctx_size, Some(4096));
    assert_eq!(model_fit.batch, Some(1024));
    assert_eq!(model_fit.ubatch, Some(256));
    assert_eq!(model_fit.cache_type_k.as_deref(), Some("f16"));
    assert_eq!(model_fit.cache_type_v.as_deref(), Some("f16"));
    assert_eq!(
        model_fit.flash_attention,
        Some(mesh_llm_config::FlashAttentionType::Disabled)
    );
    let hardware = model.hardware.expect("hardware should be written");
    assert_eq!(hardware.mmap, Some(mesh_llm_config::BoolOrAuto::Bool(true)));
    assert_eq!(hardware.mlock, Some(true));
    assert_eq!(
        hardware.gpu_layers,
        Some(mesh_llm_config::IntegerOrString::Integer(-1)),
        "a setting the trials do not sweep keeps its planned value"
    );
    assert_eq!(
        model.speculative, None,
        "speculation that was never compared should not be written"
    );
}

#[test]
fn benchmark_tune_apply_keeps_the_values_the_config_already_sets() {
    let run = measured_tune(
        TuneApplyMode::ApplyMissing,
        "\n[models.model_fit]\nctx_size = 8192\n\n[models.speculative]\nmode = \"auto\"\n",
    );

    let (result, _) = run.finish(
        false,
        &run.report(vec![measured_trial(Some(40.0), mtp_candidate())]),
    );

    result.expect("the other settings should be written");
    let model = run.written_model();
    let model_fit = model.model_fit.expect("model_fit should be written");
    assert_eq!(model_fit.ctx_size, Some(8192));
    assert_eq!(model_fit.batch, Some(1024));
    let speculative = model.speculative.expect("speculation should be kept");
    assert_eq!(speculative.strategy, None);
    assert_eq!(speculative.mode.as_deref(), Some("auto"));
}

#[test]
fn benchmark_tune_replace_existing_writes_the_recommended_speculation() {
    let run = measured_tune(
        TuneApplyMode::ReplaceExisting,
        "\n[models.speculative]\nmode = \"draft\"\ndraft_model_path = \"/models/old-draft.gguf\"\ndraft_max_tokens = 16\ndraft_threads = 4\n",
    );

    let (result, _) = run.finish(
        false,
        &run.report(vec![
            measured_trial(Some(20.0), NO_SPECULATION),
            measured_trial(Some(40.0), mtp_candidate()),
        ]),
    );

    result.expect("a successful trial should be written");
    let speculative = run
        .written_model()
        .speculative
        .expect("speculation should be written");
    assert_eq!(speculative.strategy.as_deref(), Some("mtp"));
    assert_eq!(speculative.mode.as_deref(), Some("auto"));
    assert_eq!(speculative.draft_max_tokens, Some(3));
    assert_eq!(
        speculative.draft_model, None,
        "the replaced draft model should not stay next to the measured strategy"
    );
    assert_eq!(speculative.draft_threads, Some(4));
}

#[test]
fn benchmark_tune_replace_existing_drops_the_ngram_proposer_of_the_old_strategy() {
    for table in ["models", "defaults"] {
        let run = measured_tune(
            TuneApplyMode::ReplaceExisting,
            &format!(
                "\n[{table}.speculative]\nngram_proposer = \"suffix\"\nngram_min = 3\nngram_max = 8\n"
            ),
        );

        let (result, _) = run.finish(
            false,
            &run.report(vec![
                measured_trial(Some(20.0), NO_SPECULATION),
                measured_trial(
                    Some(40.0),
                    tune::TuneBenchmarkSpeculativeCandidate::MtpNgram {
                        ngram_min: 2,
                        ngram_max: 4,
                    },
                ),
            ]),
        );

        result.expect("the suffix proposer, which needs 3 or more, should be gone");
        let speculative = run
            .written_model()
            .speculative
            .expect("speculation should be written");
        assert_eq!(speculative.ngram_proposer.as_deref(), Some("cache"));
        assert_eq!(speculative.ngram_min, Some(2));
    }
}

#[test]
fn benchmark_tune_does_not_write_speculation_next_to_an_unmeasured_default() {
    let run = measured_tune(
        TuneApplyMode::ReplaceExisting,
        "\n[defaults.speculative]\ndraft_acceptance_threshold = 0.5\n",
    );

    let (result, output) = run.finish(
        false,
        &run.report(vec![
            measured_trial(Some(20.0), NO_SPECULATION),
            measured_trial(Some(40.0), mtp_candidate()),
        ]),
    );

    result.expect("the other settings should be written");
    assert_eq!(run.written_model().speculative, None);
    assert!(output.contains("draft_acceptance_threshold"), "{output}");
}

#[test]
fn benchmark_tune_replace_existing_edits_inline_tables() {
    let run = measured_tune(
        TuneApplyMode::ReplaceExisting,
        "model_fit = { batch = 512 }\nspeculative = { mode = \"draft\", draft_model_path = \"/models/old-draft.gguf\", draft_threads = 4 }\n",
    );

    let (result, _) = run.finish(
        false,
        &run.report(vec![
            measured_trial(Some(20.0), NO_SPECULATION),
            measured_trial(Some(40.0), mtp_candidate()),
        ]),
    );

    result.expect("an inline table should be written like any other");
    let model = run.written_model();
    let model_fit = model.model_fit.expect("model_fit should be written");
    assert_eq!(model_fit.batch, Some(1024));
    assert_eq!(model_fit.ctx_size, Some(4096));
    let speculative = model.speculative.expect("speculation should be written");
    assert_eq!(speculative.strategy.as_deref(), Some("mtp"));
    assert_eq!(speculative.draft_max_tokens, Some(3));
    assert_eq!(speculative.draft_model, None);
    assert_eq!(speculative.draft_threads, Some(4));
    let raw = run.raw_config();
    assert!(
        raw.contains("speculative = {"),
        "the table should stay inline: {raw}"
    );
    assert!(!raw.contains(" ,"), "{raw}");
}

#[test]
fn benchmark_tune_does_not_disable_speculation_next_to_an_inherited_draft_model() {
    let run = measured_tune(
        TuneApplyMode::ReplaceExisting,
        "\n[defaults.speculative]\ndraft_model_path = \"/models/draft.gguf\"\n",
    );

    let (result, _) = run.finish(
        false,
        &run.report(vec![
            measured_trial(Some(40.0), NO_SPECULATION),
            measured_trial(Some(20.0), mtp_candidate()),
        ]),
    );

    result.expect("the other settings should be written");
    let model = run.written_model();
    assert_eq!(model.speculative, None);
    assert_eq!(
        model.model_fit.and_then(|model_fit| model_fit.ctx_size),
        Some(4096)
    );
}

#[test]
fn benchmark_tune_apply_json_prints_one_document() {
    let run = measured_tune(TuneApplyMode::ApplyMissing, "");

    let (result, output) = run.finish(
        true,
        &run.report(vec![measured_trial(Some(40.0), NO_SPECULATION)]),
    );

    result.expect("a successful trial should be written");
    let value: Value = serde_json::from_str(&output).expect("output should be one document");
    assert_eq!(value["summary"]["written_targets"], Value::from(1));
}

#[test]
fn benchmark_tune_apply_writes_nothing_when_every_trial_fails() {
    let run = measured_tune(TuneApplyMode::ApplyMissing, "");
    let before = run.raw_config();

    let (result, output) = run.finish(
        true,
        &run.report(vec![measured_trial(None, NO_SPECULATION)]),
    );

    let error = result.expect_err("a run without a successful trial should fail");
    assert!(
        error
            .to_string()
            .contains("none of the 1 benchmark trials succeeded"),
        "unexpected error: {error:#}"
    );
    assert_eq!(run.raw_config(), before);
    let value: Value = serde_json::from_str(&output).expect("output should be one document");
    assert_eq!(value["summary"]["written_targets"], Value::from(0));
    assert_eq!(value["summary"]["failed_targets"], Value::from(1));
    assert_eq!(
        value["benchmarks"][0]["trials"][0]["error"],
        Value::from("child exited before readiness")
    );
}

#[test]
fn benchmark_tune_apply_reports_the_trials_when_the_config_is_rejected() {
    let run = measured_tune(
        TuneApplyMode::ApplyMissing,
        "\n[models.model_fit]\nbatch = 128\n",
    );
    let before = run.raw_config();

    let (result, output) = run.finish(
        true,
        &run.report(vec![measured_trial(Some(40.0), NO_SPECULATION)]),
    );

    result.expect_err("a micro-batch above the kept batch should be rejected");
    assert_eq!(run.raw_config(), before);
    let value: Value = serde_json::from_str(&output).expect("output should be one document");
    assert_eq!(value["summary"]["written_targets"], Value::from(0));
    assert_eq!(value["global_blockers"].as_array().map(Vec::len), Some(1));
    assert_eq!(
        value["benchmarks"][0]["best"]["candidate"]["ubatch"],
        Value::from(256)
    );
}

#[test]
fn benchmark_tune_launch_args_use_the_recommended_trial() {
    let run = measured_tune(
        TuneApplyMode::LaunchArgs,
        "\n[models.model_fit]\nctx_size = 8192\n",
    );

    let (result, output) = run.finish(
        false,
        &run.report(vec![measured_trial(Some(40.0), mtp_candidate())]),
    );

    result.expect("a successful trial should give launch args");
    assert!(output.contains("--ctx-size 4096"), "{output}");
    assert!(output.contains("model_fit.batch = 1024"), "{output}");
    assert!(
        output.contains(
            "speculative = { strategy = \"mtp\", mode = \"auto\", draft_max_tokens = 3, draft_min_tokens = 0 }"
        ),
        "{output}"
    );

    let (result, output) = run.finish(
        false,
        &run.report(vec![measured_trial(None, mtp_candidate())]),
    );

    result.expect_err("a run without a successful trial should fail");
    assert!(!output.contains("mesh-llm serve"), "{output}");
}
