// Trial configuration generation.

use super::{TuneBenchmarkCandidate, TuneBenchmarkSpeculativeCandidate, benchmark_model_entry};
use crate::gpus::tune_apply::PreparedTunePlan;
use crate::gpus::tune_hardware::device_request::effective_tune_hardware;
use anyhow::Context as _;
use mesh_llm_config::{
    GpuAssignment, GpuConfig, HardwareConfig, MeshConfig, ModelConfigDefaults, ModelConfigEntry,
};

/// The settings of the user's config that decide how the target runs.
#[derive(serde::Serialize)]
struct TrialBaseConfig {
    version: u32,
    gpu: GpuConfig,
    defaults: Option<ModelConfigDefaults>,
    models: Vec<ModelConfigEntry>,
}

pub(crate) fn trial_config(
    config: &MeshConfig,
    prepared: &PreparedTunePlan,
    candidate: &TuneBenchmarkCandidate,
) -> anyhow::Result<String> {
    let base = toml::to_string(&trial_base_config(config, prepared))
        .context("failed to render the benchmark trial config")?;
    let mut doc = base
        .parse::<toml_edit::DocumentMut>()
        .context("failed to edit the benchmark trial config")?;
    apply_trial_runtime_config(&mut doc, config)?;
    // The candidate picks its own speculation; an inherited draft model would
    // change it, or stop a trial without speculation from starting.
    if let Some(speculative) = doc
        .get_mut("defaults")
        .and_then(|defaults| defaults.get_mut("speculative"))
        .and_then(toml_edit::Item::as_table_mut)
    {
        clear_candidate_speculative_keys(speculative);
    }

    let table = doc["models"]
        .as_array_of_tables_mut()
        .and_then(|models| models.get_mut(0))
        .context("the benchmark trial config has no model row")?;
    crate::gpus::tune_apply::apply_config_edits(table, &prepared.plan.config_edits())?;
    apply_resolved_model_path(table, prepared)?;
    apply_candidate_overrides(table, candidate)?;
    Ok(doc.to_string())
}

/// Start from what the user already set for this model (#2193).
///
/// A trial child reads the trial config as its *entire* config, so a setting
/// left out here is measured with a default the user does not have. Left out on
/// purpose: `topology`, `skippy` and the stage layers describe a split and stop
/// a model served alone from starting, `advanced.server` can rename the model
/// the trial asks for, and an on-demand `lifecycle` never loads it.
fn trial_base_config(config: &MeshConfig, prepared: &PreparedTunePlan) -> TrialBaseConfig {
    let mut gpu = config.gpu.clone();
    // A model the config does not know yet has no pinned device to require.
    if effective_tune_hardware(config, &prepared.target)
        .device_request
        .is_none()
    {
        gpu.assignment = GpuAssignment::Auto;
    }
    let configured = benchmark_model_entry(config, prepared)
        .cloned()
        .unwrap_or_default();
    TrialBaseConfig {
        version: 1,
        gpu,
        defaults: config.defaults.clone().map(|defaults| ModelConfigDefaults {
            hardware: defaults.hardware.map(without_stage_layers),
            topology: None,
            skippy: None,
            advanced: None,
            ..defaults
        }),
        models: vec![ModelConfigEntry {
            model: crate::gpus::tune_apply::appended_model_ref(&prepared.target),
            model_fit: configured.model_fit,
            hardware: configured.hardware.map(without_stage_layers),
            throughput: configured.throughput,
            speculative: configured.speculative,
            request_defaults: configured.request_defaults,
            multimodal: configured.multimodal,
            ..ModelConfigEntry::default()
        }],
    }
}

fn without_stage_layers(hardware: HardwareConfig) -> HardwareConfig {
    HardwareConfig {
        stage_layer_start: None,
        stage_layer_end: None,
        ..hardware
    }
}

pub(crate) fn apply_trial_runtime_config(
    doc: &mut toml_edit::DocumentMut,
    config: &MeshConfig,
) -> anyhow::Result<()> {
    let runtime = ensure_trial_subtable(doc.as_table_mut(), "runtime")?;

    runtime["debug"] = toml_edit::value(config.runtime.debug);
    runtime["listen_all"] = toml_edit::value(config.runtime.listen_all);
    runtime["reconcile_model_targets"] = toml_edit::value(config.runtime.reconcile_model_targets);
    runtime["reconcile_model_target_demand_upgrades"] =
        toml_edit::value(config.runtime.reconcile_model_target_demand_upgrades);

    if config.runtime.native_runtime.mesh_version.is_some()
        || config.runtime.native_runtime.skippy_abi.is_some()
        || config.runtime.native_runtime.selection.is_some()
        || config.runtime.native_runtime.download.is_some()
    {
        let native_runtime = ensure_trial_subtable(runtime, "native_runtime")?;

        if let Some(mesh_version) = config.runtime.native_runtime.mesh_version.as_deref() {
            native_runtime["mesh_version"] = toml_edit::value(mesh_version);
        }
        if let Some(skippy_abi) = config.runtime.native_runtime.skippy_abi.as_deref() {
            native_runtime["skippy_abi"] = toml_edit::value(skippy_abi);
        }
        if let Some(selection) = config.runtime.native_runtime.selection.as_deref() {
            native_runtime["selection"] = toml_edit::value(selection);
        }
        if let Some(download) = config.runtime.native_runtime.download {
            native_runtime["download"] = toml_edit::value(download);
        }
    }

    Ok(())
}

pub(crate) fn apply_resolved_model_path(
    table: &mut toml_edit::Table,
    prepared: &PreparedTunePlan,
) -> anyhow::Result<()> {
    let hardware = ensure_trial_subtable(table, "hardware")?;
    hardware["model_path"] = toml_edit::value(prepared.target.resolved_path.display().to_string());
    Ok(())
}

pub(crate) fn apply_candidate_overrides(
    table: &mut toml_edit::Table,
    candidate: &TuneBenchmarkCandidate,
) -> anyhow::Result<()> {
    let model_fit = ensure_trial_subtable(table, "model_fit")?;
    model_fit["ctx_size"] = toml_edit::value(i64::from(candidate.ctx_size));
    model_fit["batch"] = toml_edit::value(i64::from(candidate.batch));
    model_fit["ubatch"] = toml_edit::value(i64::from(candidate.ubatch));
    model_fit["cache_type_k"] = toml_edit::value(render_cache_type(candidate.cache_type_k));
    model_fit["cache_type_v"] = toml_edit::value(render_cache_type(candidate.cache_type_v));
    if let Some(fa) = candidate.flash_attention {
        model_fit["flash_attention"] =
            toml_edit::value(crate::gpus::tune_apply::render_flash_attention(fa));
    }
    let hardware = ensure_trial_subtable(table, "hardware")?;
    hardware["mmap"] =
        toml_edit::value(crate::gpus::tune_apply::render_bool_or_auto(candidate.mmap));
    hardware["mlock"] = toml_edit::value(candidate.mlock);
    apply_speculative_overrides(table, &candidate.speculative)?;
    Ok(())
}

/// The speculative settings that only make sense together with a strategy.
/// A candidate replaces all of them, so none is left over from another one.
pub(crate) const CANDIDATE_SPECULATIVE_KEYS: &[&str] = &[
    "strategy",
    "mode",
    "draft_model",
    "draft_model_path",
    "draft_hf_repo",
    "draft_hf_file",
    "draft_selection_policy",
    "pairing_fault",
    "draft_max_tokens",
    "draft_min_tokens",
    "draft_acceptance_threshold",
    "draft_split_probability",
    "ngram_min",
    "ngram_max",
    "ngram_proposer",
    "ngram_fallback",
    "extension_max_tokens",
];

fn clear_candidate_speculative_keys(speculative: &mut dyn toml_edit::TableLike) {
    for key in CANDIDATE_SPECULATIVE_KEYS {
        speculative.remove(key);
    }
}

/// `draft_model` only takes a model reference such as `Org/Name:Q4_K_M`. A
/// Windows path has a colon too, after the drive letter.
fn draft_model_key(draft_model: &str) -> &'static str {
    if mesh_llm_config::looks_like_model_identifier(draft_model) {
        "draft_model"
    } else {
        "draft_model_path"
    }
}

pub(crate) fn apply_speculative_overrides(
    table: &mut toml_edit::Table,
    speculative: &TuneBenchmarkSpeculativeCandidate,
) -> anyhow::Result<()> {
    let spec_table = crate::gpus::tune_apply::ensure_subtable(table, "speculative")?;
    if let Some(settings) = spec_table.as_table_like_mut() {
        clear_candidate_speculative_keys(settings);
    }
    write_speculative_candidate(spec_table, speculative);
    Ok(())
}

/// Write a candidate into a `speculative` table, inline or not.
pub(crate) fn write_speculative_candidate(
    spec_table: &mut toml_edit::Item,
    speculative: &TuneBenchmarkSpeculativeCandidate,
) {
    match speculative {
        TuneBenchmarkSpeculativeCandidate::Disabled => {
            spec_table["strategy"] = toml_edit::value("disabled");
            spec_table["mode"] = toml_edit::value("disabled");
            // `auto` would pick up any draft model stored next to this one,
            // which `serve` rejects when speculation is disabled.
            spec_table["draft_selection_policy"] = toml_edit::value("manual");
        }
        TuneBenchmarkSpeculativeCandidate::Mtp {
            draft_model,
            draft_max_tokens,
            draft_min_tokens,
            draft_acceptance_threshold,
            draft_split_probability,
        } => {
            spec_table["strategy"] = toml_edit::value("mtp");
            spec_table["mode"] = toml_edit::value("auto");
            if let Some(draft_model) = draft_model {
                spec_table[draft_model_key(draft_model)] = toml_edit::value(draft_model.as_str());
                spec_table["draft_selection_policy"] = toml_edit::value("manual");
                spec_table["pairing_fault"] = toml_edit::value("fail_closed");
            }
            spec_table["draft_max_tokens"] = toml_edit::value(i64::from(*draft_max_tokens));
            spec_table["draft_min_tokens"] = toml_edit::value(i64::from(*draft_min_tokens));
            if let Some(threshold) = draft_acceptance_threshold {
                spec_table["draft_acceptance_threshold"] = toml_edit::value(*threshold);
            }
            if let Some(probability) = draft_split_probability {
                spec_table["draft_split_probability"] = toml_edit::value(*probability);
            }
        }
        TuneBenchmarkSpeculativeCandidate::Draft {
            draft_model,
            draft_max_tokens,
            draft_min_tokens,
            draft_acceptance_threshold,
            draft_split_probability,
        } => {
            spec_table["strategy"] = toml_edit::value("disabled");
            spec_table["mode"] = toml_edit::value("draft");
            spec_table[draft_model_key(draft_model)] = toml_edit::value(draft_model.as_str());
            spec_table["draft_selection_policy"] = toml_edit::value("manual");
            spec_table["pairing_fault"] = toml_edit::value("fail_closed");
            spec_table["draft_max_tokens"] = toml_edit::value(i64::from(*draft_max_tokens));
            if let Some(draft_min_tokens) = draft_min_tokens {
                spec_table["draft_min_tokens"] = toml_edit::value(i64::from(*draft_min_tokens));
            }
            if let Some(threshold) = draft_acceptance_threshold {
                spec_table["draft_acceptance_threshold"] = toml_edit::value(*threshold);
            }
            if let Some(probability) = draft_split_probability {
                spec_table["draft_split_probability"] = toml_edit::value(*probability);
            }
        }
        TuneBenchmarkSpeculativeCandidate::MtpNgram {
            ngram_min,
            ngram_max,
        } => {
            spec_table["strategy"] = toml_edit::value("mtp");
            spec_table["mode"] = toml_edit::value("auto");
            spec_table["ngram_min"] = toml_edit::value(i64::from(*ngram_min));
            spec_table["ngram_max"] = toml_edit::value(i64::from(*ngram_max));
            // Without it, the written row would take the proposer of the defaults.
            spec_table["ngram_proposer"] = toml_edit::value("cache");
        }
    }
}

/// The effective parallel of the tune target in the base config, resolved the
/// way the trial child host resolves it at startup.
pub(crate) fn base_config_parallel(
    config: &mesh_llm_config::MeshConfig,
    prepared: &PreparedTunePlan,
) -> Option<usize> {
    let entry = prepared
        .target
        .config_matches
        .first()
        .and_then(|config_match| config.models.get(config_match.row_index));
    entry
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

pub(crate) fn ensure_trial_subtable<'a>(
    table: &'a mut toml_edit::Table,
    key: &str,
) -> anyhow::Result<&'a mut toml_edit::Table> {
    if !table.contains_key(key) {
        table[key] = toml_edit::Item::Table(toml_edit::Table::new());
    }
    table[key]
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("config key `models[].{key}` is not a TOML table"))
}

pub(crate) fn render_cache_type(cache_type: crate::gpus::tune::TuneKvCacheType) -> String {
    match cache_type {
        crate::gpus::tune::TuneKvCacheType::F16 => "f16",
        crate::gpus::tune::TuneKvCacheType::Q8_0 => "q8_0",
        crate::gpus::tune::TuneKvCacheType::Q4_0 => "q4_0",
    }
    .to_string()
}
