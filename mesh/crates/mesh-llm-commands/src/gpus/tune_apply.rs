use super::tune::{
    TuneApplyMode, TuneBoolOrAutoValue, TuneConfigEdit, TuneField, TuneFieldStatus,
    TuneFlashAttentionValue, TuneGpuLayersValue, TuneKvCacheType, TuneModelVersion, TunePlan,
    apply_speculative_overrides, base_config_parallel, effective_tuning_profile,
    existing_cache_type_k, existing_cache_type_v, matched_model_entry, placement_constraints,
    preserved_value, recommended_u32, tune_model_version,
};
use super::tune_hardware::device_request::effective_tune_hardware;
use super::tune_resolver::{
    LocalTargetSource, ResolvedTuneTarget, TuneTargetSelection, resolve_explicit_tune_targets,
};
use anyhow::{Context, Result, anyhow, bail};
use mesh_llm_config::{ConfigStore, MeshConfig, ModelConfigEntry, parse_config_toml};
use std::collections::BTreeMap;
use toml_edit::{ArrayOfTables, DocumentMut, Item, Table, value};

#[derive(Clone, Debug)]
pub(crate) struct PreparedTunePlan {
    pub(crate) target: ResolvedTuneTarget,
    pub(crate) plan: TunePlan,
    pub(crate) model_version: Option<TuneModelVersion>,
}

#[cfg(test)]
impl PreparedTunePlan {
    pub(crate) fn new(target: ResolvedTuneTarget, plan: TunePlan) -> Self {
        let model_version = tune_model_version(&target.requested_input, &target.resolved_path);
        Self {
            target,
            plan,
            model_version,
        }
    }
}

pub(crate) fn apply_prepared_tune_plans(
    store: &ConfigStore,
    planned: &MeshConfig,
    prepared: &[PreparedTunePlan],
) -> Result<usize> {
    let writable_targets = collect_writable_targets(prepared)?;
    if writable_targets.is_empty() {
        return Ok(0);
    }

    store.edit_preserving(|doc| {
        let current = parse_config_toml(&doc.to_string())
            .context("tune apply aborted. Check the config and rerun tuning to replan")?;
        validate_tune_targets(planned, &current, &writable_targets)?;
        let models = ensure_models_array(doc)?;
        for prepared in &writable_targets {
            let model_table = resolve_model_table(models, prepared)?;
            apply_config_edits(model_table, &prepared.plan.config_edits())?;
        }
        Ok(())
    })?;

    Ok(writable_targets.len())
}

fn validate_tune_targets(
    planned: &MeshConfig,
    current: &MeshConfig,
    targets: &[&PreparedTunePlan],
) -> Result<()> {
    let inputs = targets
        .iter()
        .map(|p| p.target.requested_input.clone())
        .collect::<Vec<_>>();
    let resolved = resolve_explicit_tune_targets(current, &inputs);
    if resolved.resolved.len() != targets.len() {
        bail!("tune targets disappeared or became ambiguous. Rerun tuning to replan");
    }

    for (prepared, now) in targets.iter().zip(resolved.resolved) {
        let target = &prepared.target;
        let previous = matched_model_entry(planned, target);
        let row = matched_model_entry(current, &now);
        if now.canonical_model_ref != target.canonical_model_ref
            || now.resolved_path != target.resolved_path
            || now.config_matches != target.config_matches
            || prepared.model_version.is_none()
            || prepared.model_version
                != tune_model_version(&now.requested_input, &now.resolved_path)
            || row.map(ModelConfigEntry::derived_profile) != prepared.plan.target.derived_profile
            || row.map(|r| &r.model) != prepared.plan.target.config_model_ref.as_ref()
            || previous.map(|r| {
                (
                    &r.provider,
                    &r.variant,
                    &r.model_fit,
                    &r.hardware,
                    &r.speculative,
                )
            }) != row.map(|r| {
                (
                    &r.provider,
                    &r.variant,
                    &r.model_fit,
                    &r.hardware,
                    &r.speculative,
                )
            })
            || tuning_inputs_changed(planned, current, prepared)
        {
            bail!(
                "tune target `{}` or its settings changed. Rerun tuning to replan",
                target.requested_input
            );
        }
    }
    Ok(())
}

fn tuning_inputs_changed(
    planned: &MeshConfig,
    current: &MeshConfig,
    prepared: &PreparedTunePlan,
) -> bool {
    let inputs = |config: &MeshConfig| {
        let row = matched_model_entry(config, &prepared.target);
        let defaults = config.defaults.as_ref();
        let fields = [
            TuneField::FlashAttention,
            TuneField::CtxSize,
            TuneField::Batch,
            TuneField::Ubatch,
            TuneField::GpuLayers,
            TuneField::FitTargetMib,
            TuneField::Mmap,
            TuneField::Mlock,
            TuneField::CpuMoe,
            TuneField::NCpuMoe,
        ];
        (
            fields.map(|field| {
                // Replacement trials use recommended batch sizes before defaults.
                // ApplyMissing must still notice a newly filled default.
                if prepared.plan.apply_mode == TuneApplyMode::ReplaceExisting
                    && matches!(field, TuneField::Batch | TuneField::Ubatch)
                    && recommended_u32(&prepared.plan, field).is_some()
                {
                    None
                } else {
                    preserved_value(field, row, defaults)
                }
            }),
            existing_cache_type_k(row, defaults).map(|(value, _)| value),
            existing_cache_type_v(row, defaults).map(|(value, _)| value),
            effective_tuning_profile(row, defaults).map(str::to_owned),
            base_config_parallel(config, prepared),
            effective_tune_hardware(config, &prepared.target),
            placement_constraints(prepared.plan.apply_mode, row, defaults),
            defaults.and_then(|defaults| defaults.speculative.clone()),
        )
    };
    inputs(planned) != inputs(current)
}

fn collect_writable_targets(prepared: &[PreparedTunePlan]) -> Result<Vec<&PreparedTunePlan>> {
    let mut writable_targets = Vec::new();
    let mut touched_rows = BTreeMap::new();

    for prepared in prepared {
        if prepared.target.config_matches.len() > 1 {
            let configured_models = prepared
                .target
                .config_matches
                .iter()
                .map(|matched| matched.configured_model.clone())
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "tune apply aborted: requested target `{}` collides with multiple config rows for `{}` ({configured_models}). Resolve the ambiguity and rerun tuning to replan",
                prepared.target.requested_input,
                prepared.target.canonical_model_ref,
            );
        }

        if matches!(
            prepared.plan.apply_mode,
            TuneApplyMode::Review | TuneApplyMode::LaunchArgs
        ) {
            continue;
        }
        if plan_has_error(&prepared.plan) || prepared.plan.config_edits().is_empty() {
            continue;
        }

        if let Some(config_match) = prepared.target.config_matches.first()
            && let Some(first_target) = touched_rows.insert(
                config_match.row_index,
                prepared.target.requested_input.clone(),
            )
        {
            bail!(
                "tune apply aborted: requested targets `{first_target}` and `{}` both map to config row {}",
                prepared.target.requested_input,
                config_match.row_index + 1,
            );
        }

        if matches!(prepared.target.selection, TuneTargetSelection::Configured)
            && prepared.target.config_matches.is_empty()
        {
            bail!(
                "tune apply aborted: configured target `{}` no longer maps to a config row",
                prepared.target.requested_input,
            );
        }

        writable_targets.push(prepared);
    }

    Ok(writable_targets)
}

fn plan_has_error(plan: &TunePlan) -> bool {
    plan.field_statuses
        .iter()
        .any(|status| matches!(status, TuneFieldStatus::Error { .. }))
}

fn resolve_model_table<'a>(
    models: &'a mut ArrayOfTables,
    prepared: &PreparedTunePlan,
) -> Result<&'a mut Table> {
    if let Some(config_match) = prepared.target.config_matches.first() {
        return models.get_mut(config_match.row_index).ok_or_else(|| {
            anyhow!(
                "config row {} disappeared while applying tune edits",
                config_match.row_index + 1,
            )
        });
    }

    let mut table = Table::new();
    table["model"] = value(appended_model_ref(&prepared.target));
    models.push(table);
    let appended_index = models.len().saturating_sub(1);
    models.get_mut(appended_index).ok_or_else(|| {
        anyhow!(
            "failed to append config row for requested target `{}`",
            prepared.target.requested_input,
        )
    })
}

pub(crate) fn appended_model_ref(target: &ResolvedTuneTarget) -> String {
    match &target.local_source {
        LocalTargetSource::HuggingFaceCache { canonical_ref } => canonical_ref.clone(),
        LocalTargetSource::FilesystemPath { .. } => target.resolved_path.display().to_string(),
    }
}

pub(crate) fn apply_config_edits(table: &mut Table, edits: &[TuneConfigEdit]) -> Result<()> {
    for edit in edits {
        match edit {
            TuneConfigEdit::SetModelFitCacheTypeK(value_kind) => {
                ensure_subtable(table, "model_fit")?["cache_type_k"] =
                    value(render_kv_cache_type(*value_kind));
            }
            TuneConfigEdit::SetModelFitCacheTypeV(value_kind) => {
                ensure_subtable(table, "model_fit")?["cache_type_v"] =
                    value(render_kv_cache_type(*value_kind));
            }
            TuneConfigEdit::SetModelFitFlashAttention(value_kind) => {
                ensure_subtable(table, "model_fit")?["flash_attention"] =
                    value(render_flash_attention(*value_kind));
            }
            TuneConfigEdit::SetModelFitCtxSize(ctx_size) => {
                ensure_subtable(table, "model_fit")?["ctx_size"] = value(i64::from(*ctx_size));
            }
            TuneConfigEdit::SetModelFitBatch(batch) => {
                ensure_subtable(table, "model_fit")?["batch"] = value(i64::from(*batch));
            }
            TuneConfigEdit::SetModelFitUbatch(ubatch) => {
                ensure_subtable(table, "model_fit")?["ubatch"] = value(i64::from(*ubatch));
            }
            TuneConfigEdit::SetHardwareGpuLayers(gpu_layers) => {
                ensure_subtable(table, "hardware")?["gpu_layers"] =
                    value(render_gpu_layers(*gpu_layers));
            }
            TuneConfigEdit::SetHardwareFitTargetMib(fit_target_mib) => {
                ensure_subtable(table, "hardware")?["fit_target_mib"] = value(
                    i64::try_from(*fit_target_mib)
                        .context("fit_target_mib exceeded TOML integer range")?,
                );
            }
            TuneConfigEdit::SetHardwareMmap(mmap) => {
                ensure_subtable(table, "hardware")?["mmap"] = value(render_bool_or_auto(*mmap));
            }
            TuneConfigEdit::SetHardwareMlock(mlock) => {
                ensure_subtable(table, "hardware")?["mlock"] = value(*mlock);
            }
            TuneConfigEdit::SetHardwareNCpuMoe(blocks) => {
                ensure_subtable(table, "hardware")?["n_cpu_moe"] = value(i64::from(*blocks));
            }
            TuneConfigEdit::SetSpeculative(speculative) => {
                apply_speculative_overrides(table, speculative)?;
            }
        }
    }
    Ok(())
}

fn render_kv_cache_type(value_kind: TuneKvCacheType) -> &'static str {
    match value_kind {
        TuneKvCacheType::F16 => "f16",
        TuneKvCacheType::Q8_0 => "q8_0",
        TuneKvCacheType::Q4_0 => "q4_0",
    }
}

pub(crate) fn render_flash_attention(value_kind: TuneFlashAttentionValue) -> &'static str {
    match value_kind {
        TuneFlashAttentionValue::Enabled => "enabled",
        TuneFlashAttentionValue::Disabled => "disabled",
    }
}

fn render_gpu_layers(value_kind: TuneGpuLayersValue) -> i64 {
    match value_kind {
        TuneGpuLayersValue::All => -1,
        TuneGpuLayersValue::Count(value) => i64::from(value),
    }
}

pub(crate) fn render_bool_or_auto(value_kind: TuneBoolOrAutoValue) -> toml_edit::Value {
    match value_kind {
        TuneBoolOrAutoValue::Enabled => toml_edit::Value::from(true),
        TuneBoolOrAutoValue::Disabled => toml_edit::Value::from(false),
        TuneBoolOrAutoValue::Auto => toml_edit::Value::from("auto"),
    }
}

fn ensure_models_array(doc: &mut DocumentMut) -> Result<&mut ArrayOfTables> {
    if !doc.as_table().contains_key("models") {
        doc["models"] = Item::ArrayOfTables(ArrayOfTables::new());
    }
    doc["models"]
        .as_array_of_tables_mut()
        .ok_or_else(|| anyhow!("config key `models` is not a TOML array of tables"))
}

/// The table under `key`, which the operator may also have written inline, as
/// in `speculative = { mode = "auto" }`.
pub(crate) fn ensure_subtable<'a>(table: &'a mut Table, key: &str) -> Result<&'a mut Item> {
    if !table.contains_key(key) {
        table[key] = Item::Table(Table::new());
    }
    let subtable = &mut table[key];
    if !subtable.is_table_like() {
        bail!("config key `models[].{key}` is not a TOML table");
    }
    // The space before a closing brace belongs to the last value. Without this
    // it would stay in front of the comma of the next setting.
    if let Some((_, last)) = subtable
        .as_inline_table_mut()
        .and_then(|settings| settings.iter_mut().last())
        && last.decor().suffix().and_then(|suffix| suffix.as_str()) == Some(" ")
    {
        last.decor_mut().clear();
    }
    Ok(subtable)
}
