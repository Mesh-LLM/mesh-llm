use mesh_llm_config::{ModelConfigDefaults, ModelConfigEntry, SpeculativeConfig};

use super::*;

/// Replace the planned values that a benchmark sweeps with those of its
/// recommended trial. Every trial ran with the other planned values.
pub(crate) fn use_measured_settings(
    plan: &mut TunePlan,
    model_entry: Option<&ModelConfigEntry>,
    defaults: Option<&ModelConfigDefaults>,
    report: &TuneBenchmarkTargetReport,
    best: &TuneBenchmarkCandidate,
) {
    // Launch args write nothing, so there is no existing value to protect.
    let replace_preserved = plan.apply_mode == TuneApplyMode::LaunchArgs;
    for (field, value, edit) in measured_settings(best) {
        let planned = plan.field_statuses.iter_mut().find(|status| match status {
            TuneFieldStatus::Applied { recommendation, .. } => recommendation.field == field,
            TuneFieldStatus::Preserved {
                field: preserved, ..
            } => replace_preserved && *preserved == field,
            TuneFieldStatus::ReportOnly { .. }
            | TuneFieldStatus::Unsupported { .. }
            | TuneFieldStatus::Error { .. } => false,
        });
        if let Some(status) = planned {
            *status = measured_status(field, value, edit);
        }
    }

    let speculation_was_measured = report
        .trials
        .iter()
        .any(|trial| trial.candidate.speculative != TuneBenchmarkSpeculativeCandidate::Disabled);
    if !speculation_was_measured {
        return;
    }
    let status = match preserved_speculative_reason(plan.apply_mode, model_entry, defaults, best) {
        Some(reason) => TuneFieldStatus::Preserved {
            field: TuneField::Speculative,
            reason,
        },
        None => measured_status(
            TuneField::Speculative,
            TuneRecommendedValue::Speculative(best.speculative.clone()),
            TuneConfigEdit::SetSpeculative(best.speculative.clone()),
        ),
    };
    plan.field_statuses.push(status);
}

fn measured_settings(
    best: &TuneBenchmarkCandidate,
) -> Vec<(TuneField, TuneRecommendedValue, TuneConfigEdit)> {
    let mut settings = vec![
        (
            TuneField::CacheTypeK,
            TuneRecommendedValue::KvCacheType(best.cache_type_k),
            TuneConfigEdit::SetModelFitCacheTypeK(best.cache_type_k),
        ),
        (
            TuneField::CacheTypeV,
            TuneRecommendedValue::KvCacheType(best.cache_type_v),
            TuneConfigEdit::SetModelFitCacheTypeV(best.cache_type_v),
        ),
        (
            TuneField::CtxSize,
            TuneRecommendedValue::ContextSize(best.ctx_size),
            TuneConfigEdit::SetModelFitCtxSize(best.ctx_size),
        ),
        (
            TuneField::Batch,
            TuneRecommendedValue::Batch(best.batch),
            TuneConfigEdit::SetModelFitBatch(best.batch),
        ),
        (
            TuneField::Ubatch,
            TuneRecommendedValue::Ubatch(best.ubatch),
            TuneConfigEdit::SetModelFitUbatch(best.ubatch),
        ),
        (
            TuneField::Mmap,
            TuneRecommendedValue::BoolOrAuto(best.mmap),
            TuneConfigEdit::SetHardwareMmap(best.mmap),
        ),
        (
            TuneField::Mlock,
            TuneRecommendedValue::Bool(best.mlock),
            TuneConfigEdit::SetHardwareMlock(best.mlock),
        ),
    ];
    // Without a sweep, every trial kept the planned flash attention.
    if let Some(flash_attention) = best.flash_attention {
        settings.push((
            TuneField::FlashAttention,
            TuneRecommendedValue::FlashAttention(flash_attention),
            TuneConfigEdit::SetModelFitFlashAttention(flash_attention),
        ));
    }
    settings
}

fn measured_status(
    field: TuneField,
    value: TuneRecommendedValue,
    edit: TuneConfigEdit,
) -> TuneFieldStatus {
    TuneFieldStatus::Applied {
        recommendation: TuneRecommendation {
            field,
            value,
            rationale: "measured by the recommended benchmark trial".to_string(),
        },
        edit,
    }
}

fn preserved_speculative_reason(
    apply_mode: TuneApplyMode,
    model_entry: Option<&ModelConfigEntry>,
    defaults: Option<&ModelConfigDefaults>,
    best: &TuneBenchmarkCandidate,
) -> Option<String> {
    let defaults = defaults.and_then(|defaults| defaults.speculative.as_ref());
    if let Some(key) = defaults.and_then(|defaults| inherited_setting(defaults, &best.speculative))
    {
        return Some(format!(
            "defaults.speculative sets `{key}`, which the trial ran without and a model row cannot turn off"
        ));
    }
    if matches!(
        apply_mode,
        TuneApplyMode::ReplaceExisting | TuneApplyMode::LaunchArgs
    ) {
        return None;
    }
    let source = if model_entry.is_some_and(|entry| entry.speculative.is_some()) {
        ExistingValueSource::ModelNested
    } else {
        defaults.map(|_| ExistingValueSource::Defaults)?
    };
    Some(preserve_reason(source, TuneField::Speculative))
}

const DRAFT_MODEL_KEYS: &[&str] = &[
    "draft_model",
    "draft_model_path",
    "draft_hf_repo",
    "draft_hf_file",
];

/// A setting the model row would still inherit from the defaults next to this
/// candidate. The trials ran without it.
fn inherited_setting(
    defaults: &SpeculativeConfig,
    speculative: &TuneBenchmarkSpeculativeCandidate,
) -> Option<&'static str> {
    let configured = serde_json::to_value(defaults).ok()?;
    let mut written = toml_edit::table();
    write_speculative_candidate(&mut written, speculative);
    let names_draft_model = DRAFT_MODEL_KEYS
        .iter()
        .any(|key| written.get(key).is_some());
    let disabled = *speculative == TuneBenchmarkSpeculativeCandidate::Disabled;
    CANDIDATE_SPECULATIVE_KEYS.iter().copied().find(|key| {
        let matters = if DRAFT_MODEL_KEYS.contains(key) {
            !names_draft_model
        } else {
            // Only a draft model still counts once speculation is disabled:
            // `serve` rejects the two together.
            !disabled
        };
        matters
            && written.get(key).is_none()
            && configured.get(key).is_some_and(|value| !value.is_null())
    })
}
