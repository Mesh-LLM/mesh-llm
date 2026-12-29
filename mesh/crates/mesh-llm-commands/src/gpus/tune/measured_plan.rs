use mesh_llm_config::{ModelConfigDefaults, ModelConfigEntry};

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
    let names_draft_model = matches!(
        best.speculative,
        TuneBenchmarkSpeculativeCandidate::Draft { .. }
            | TuneBenchmarkSpeculativeCandidate::Mtp {
                draft_model: Some(_),
                ..
            }
    );
    // The model row would still inherit this draft model, and `serve` rejects
    // one next to `mode = "disabled"`.
    if !names_draft_model
        && defaults.is_some_and(|speculative| {
            speculative.draft_model.is_some() || speculative.draft_hf_repo.is_some()
        })
    {
        return Some(
            "defaults.speculative names a draft model, which a model row cannot turn off"
                .to_string(),
        );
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
