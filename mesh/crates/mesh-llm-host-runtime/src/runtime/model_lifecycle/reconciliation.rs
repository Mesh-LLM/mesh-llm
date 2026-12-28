use super::{
    ManagedModelController, ModelTargetReconciliationAction, ModelTargetReconciliationCandidate,
    ModelTargetReconciliationCapacityState, ModelTargetReconciliationInput,
    ModelTargetReconciliationPolicy, RunAutoRuntimeLoopContext, RuntimeLoadOptions,
    RuntimeModelHandleEntry, effective_model_load_config, plan_model_target_reconciliation,
    resolve_runtime_unload_target, run_auto_load_runtime_model, run_auto_unload_runtime_model,
    runtime_unload_candidates,
};
use crate::api;
use crate::models;
use crate::plugin;
use anyhow::{Context, Result, ensure};
use mesh_llm_events::{OutputEvent, emit_event};
use mesh_llm_node::serving::{UnloadOptions, UnloadTarget};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) fn model_target_reconciliation_policy(
    config: &plugin::MeshConfig,
) -> ModelTargetReconciliationPolicy {
    ModelTargetReconciliationPolicy {
        enabled: config.runtime.reconcile_model_targets,
        demand_upgrades_enabled: config.runtime.reconcile_model_target_demand_upgrades,
        demand_upgrade_min_request_count: config.runtime.model_target_demand_upgrade_min_requests,
        demand_upgrade_max_age_secs: config.runtime.model_target_demand_upgrade_max_age_secs,
        ..ModelTargetReconciliationPolicy::default()
    }
}

pub(crate) async fn run_auto_reconcile_model_targets(ctx: &mut RunAutoRuntimeLoopContext<'_>) {
    let policy = &ctx.model_target_reconciliation_policy;
    let state = &mut ctx.model_target_reconciliation_state;
    let node = ctx.node;
    if !policy.enabled {
        return;
    }
    let Some(console_state) = ctx.console_state else {
        return;
    };
    let local_interest_model_refs = node
        .explicit_model_interests()
        .await
        .into_iter()
        .collect::<BTreeSet<_>>();
    let loaded_model_refs = runtime_loaded_model_refs(ctx.runtime_models, ctx.managed_models);
    if local_interest_model_refs.is_empty() && loaded_model_refs.is_empty() {
        state.prune_expired(runtime_unix_secs());
        return;
    }

    let target_lookup = console_state.model_target_lookup().await;
    let local_vram_bytes = node.local_runtime_capacity_bytes();
    let targets = target_lookup
        .targets
        .into_iter()
        .map(|target| {
            let demand_upgrade_target = model_target_reconciliation_demand_upgrade_candidate(
                policy,
                &loaded_model_refs,
                &target,
            );
            let local_path = if target.wanted
                && target.serving_node_count == 0
                && (local_interest_model_refs.contains(&target.model_ref) || demand_upgrade_target)
                && target.capacity_advice.state
                    == api::status::ModelTargetCapacityAdviceState::SingleNodeFit
                && model_target_reconciliation_local_fit(&target, local_vram_bytes)
            {
                local_model_path_for_reconciliation_target(&target)
            } else {
                None
            };
            ModelTargetReconciliationCandidate {
                rank: target.rank,
                model_ref: target.model_ref,
                profile: target.profile,
                model_name: target.model_name,
                wanted: target.wanted,
                wanted_reason: target.wanted_reason,
                request_count: target.request_count,
                last_active_secs_ago: target.last_active_secs_ago,
                serving_node_count: target.serving_node_count,
                capacity_state: ModelTargetReconciliationCapacityState::from(
                    target.capacity_advice.state,
                ),
                local_path,
            }
        })
        .collect::<Vec<_>>();

    let now_secs = runtime_unix_secs();
    let actions = plan_model_target_reconciliation(
        policy,
        state,
        ModelTargetReconciliationInput {
            now_secs,
            local_role: node.role().await,
            local_interest_model_refs: &local_interest_model_refs,
            loaded_model_refs: &loaded_model_refs,
            targets: &targets,
        },
    );

    for action in actions {
        emit_model_target_reconciliation_queued(&action);
        ctx.model_target_reconciliation_state
            .mark_load_started(&action.model_ref, &action.profile);
        let config = effective_model_load_config(ctx.node, ctx.options, ctx.config).await;
        // Keep eviction, launch and recovery together so owner commands cannot interleave.
        let result = run_model_target_reconciliation_action(ctx, &config, &action).await;
        super::run_auto_handle_model_target_reconciliation_result(
            ctx,
            action.model_ref,
            action.profile,
            result.map_err(|error| format!("{error:#}")),
        );
    }
}

fn target_selector(config: &plugin::MeshConfig, model_ref: &str) -> Result<Option<String>> {
    Ok(super::configured_row::rows_for_model(config, model_ref)?
        .first()
        .map(|model| model.model.clone()))
}

pub(super) fn check_local_source(
    options: &super::RuntimeOptions,
    config: &plugin::MeshConfig,
    row: Option<&plugin::ModelConfigEntry>,
    path: &Path,
) -> Result<()> {
    if crate::runtime::local_synthetic::is_synthetic_path(path) {
        ensure!(
            crate::runtime::local_synthetic::model_bytes(path).is_some(),
            "invalid synthetic model"
        );
    } else {
        ensure!(
            path.is_file(),
            "reconciliation requires a local file: {}",
            path.display()
        );
    }
    if let Some(row) = row {
        let spec =
            crate::runtime::native_model_lifecycle::sources::startup_spec(config, options, row)?;
        if let Some(projector) = spec.mmproj_ref {
            ensure!(
                projector.is_file(),
                "reconciliation requires a local projector for {}",
                row.model
            );
        }
        if spec.model_ref.is_absolute() || spec.model_ref.is_file() {
            ensure!(
                spec.model_ref.canonicalize()? == path.canonicalize()?,
                "local file does not match configured model {}",
                row.model
            );
        }
    }
    Ok(())
}

pub(super) fn check_local_metadata(path: &Path, sizing: &super::RuntimeModelSizing) -> Result<()> {
    ensure!(
        sizing.compact_meta.is_some() || crate::runtime::local_synthetic::is_synthetic_path(path),
        "missing or invalid GGUF metadata: {}",
        path.display()
    );
    Ok(())
}

pub(super) async fn run_model_target_reconciliation_action(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    config: &plugin::MeshConfig,
    action: &ModelTargetReconciliationAction,
) -> Result<api::RuntimeLoadResponse> {
    ensure!(
        !ctx.options.client,
        "client mode does not allow local model loading"
    );
    let spec = action
        .load_spec
        .to_str()
        .context("invalid local model path")?;
    let selector = target_selector(config, &action.model_ref)?;
    let identities = super::super::control_loop::configured_model_identities(
        ctx.config,
        config,
        &action.model_ref,
        spec,
    );
    let identities: Vec<_> = identities.iter().map(String::as_str).collect();
    ensure!(
        !ctx.model_target_reconciliation_state
            .blocks_configured_native_load(&identities),
        "model load suppressed by owner"
    );
    let previous = action
        .replace_model_ref
        .as_deref()
        .map(|model| {
            resolve_runtime_unload_target(
                model,
                runtime_unload_candidates(ctx.runtime_models, ctx.managed_models),
            )
        })
        .transpose()?;
    let mut replacement = previous.map(|previous| Replacement {
        previous,
        recovery: None,
    });
    let result = run_auto_load_runtime_model(
        ctx,
        config,
        spec.to_owned(),
        selector,
        action.profile.clone(),
        RuntimeLoadOptions {
            local_only: true,
            replacement: replacement.as_mut(),
            ..Default::default()
        },
    )
    .await;
    if let Some(replacement) = replacement {
        replacement.finish(ctx, config, &result).await?;
    }
    result
}

pub(in crate::runtime) struct Replacement {
    previous: super::RuntimeUnloadCandidate,
    recovery: Option<Recovery>,
}

struct Recovery {
    path: String,
    native_residency: bool,
    sizing: api::RuntimeLoadSizing,
}

impl Replacement {
    async fn unload(&self, ctx: &mut RunAutoRuntimeLoopContext<'_>) -> Result<()> {
        let target = UnloadTarget::Instance(self.previous.instance_id.clone());
        run_auto_unload_runtime_model(ctx, target, UnloadOptions::default()).await?;
        Ok(())
    }

    pub(super) async fn make_room(
        &mut self,
        ctx: &mut RunAutoRuntimeLoopContext<'_>,
        config: &plugin::MeshConfig,
        error: crate::runtime::capacity::RuntimeCapacityError,
    ) -> Result<()> {
        // A startup controller owns a restart loop that a runtime load can't recreate.
        let Some(entry) = ctx.runtime_models.get(&self.previous.instance_id) else {
            return Err(error.into());
        };
        if !entry.capacity_reservation.covers_shortfall(&error) {
            return Err(error.into());
        }
        let path = entry
            .model_path
            .to_str()
            .context("invalid recovery path")?
            .to_owned();
        ensure!(
            !path.contains('#'),
            "cannot restore a path with a profile delimiter"
        );
        let (row, _) = super::load::resolve_runtime_model_config(
            config,
            entry.config_model_id.as_deref(),
            &path,
            &entry.profile,
        )?;
        check_local_source(ctx.options, config, row, &entry.model_path)?;
        let source = entry.model_path.clone();
        let sizing =
            tokio::task::spawn_blocking(move || super::runtime_model_sizing(&source)).await??;
        check_local_metadata(&entry.model_path, &sizing)?;
        let recovery = Recovery {
            path,
            native_residency: entry.native_residency,
            sizing: api::RuntimeLoadSizing {
                ctx_size: Some(entry.handle.context_length),
                parallel: Some(entry.handle.slots),
            },
        };
        self.unload(ctx).await?;
        self.recovery = Some(recovery);
        Ok(())
    }

    async fn finish(
        self,
        ctx: &mut RunAutoRuntimeLoopContext<'_>,
        config: &plugin::MeshConfig,
        result: &Result<api::RuntimeLoadResponse>,
    ) -> Result<()> {
        if result.is_ok() {
            if self.recovery.is_none() {
                self.unload(ctx).await?;
            }
            let now = runtime_unix_secs();
            for identity in std::iter::once(&self.previous.model_name)
                .chain(self.previous.config_model_id.as_ref())
            {
                ctx.model_target_reconciliation_state.record_manual_unload(
                    identity,
                    &self.previous.profile,
                    now,
                    &ctx.model_target_reconciliation_policy,
                );
            }
            return Ok(());
        }
        let (Err(error), Some(recovery)) = (result, self.recovery) else {
            return Ok(());
        };
        let previous = self.previous;
        let options = RuntimeLoadOptions {
            native_residency: recovery.native_residency,
            sizing: recovery.sizing,
            local_only: true,
            restore_name: Some(&previous.model_name),
            replacement: None,
        };
        let restored = run_auto_load_runtime_model(
            ctx,
            config,
            recovery.path.clone(),
            previous.config_model_id.clone(),
            previous.profile.clone(),
            options,
        )
        .await;
        if let Err(failure) = &restored {
            // A serving alias alone cannot identify an unconfigured file outside the catalog.
            let model = previous
                .config_model_id
                .as_deref()
                .unwrap_or(&recovery.path);
            let state = &mut ctx.model_target_reconciliation_state;
            if !state.is_desired(model, &previous.profile) {
                state.add_desired(model, &previous.profile, super::IntentSource::MeshDemand);
            }
            state.set_effective_intent_error(model, &previous.profile, failure.to_string());
        }
        restored.with_context(|| {
            format!(
                "replacement failed ({error:#}) and could not restore {}",
                previous.model_name
            )
        })?;
        Ok(())
    }
}

pub(crate) fn emit_model_target_reconciliation_queued(action: &ModelTargetReconciliationAction) {
    let context = match action.replace_model_ref.as_deref() {
        Some(replace_model_ref) => Some(format!("replace={replace_model_ref}")),
        None => Some(format!("path={}", action.load_spec.display())),
    };
    let verb = if action.replace_model_ref.is_some() {
        "upgrading to"
    } else {
        "loading"
    };
    let _ = emit_event(OutputEvent::Info {
        message: format!("Model target reconciliation {verb} '{}'", action.model_ref),
        context,
    });
}

pub(crate) fn runtime_loaded_model_refs(
    runtime_models: &HashMap<String, RuntimeModelHandleEntry>,
    managed_models: &HashMap<String, ManagedModelController>,
) -> BTreeSet<String> {
    runtime_models
        .values()
        .map(|entry| entry.model_name.clone())
        .chain(
            managed_models
                .values()
                .map(|controller| controller.model_name.clone()),
        )
        .collect()
}

pub(crate) fn local_model_path_for_reconciliation_target(
    target: &api::status::ModelTargetPayload,
) -> Option<PathBuf> {
    [
        Some(target.model_ref.as_str()),
        target.model_name.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(models::find_model_path)
    .find(|path| path.is_file())
}

pub(crate) fn model_target_reconciliation_local_fit(
    target: &api::status::ModelTargetPayload,
    local_vram_bytes: u64,
) -> bool {
    target
        .capacity_advice
        .required_bytes
        .is_some_and(|required| local_vram_bytes >= required)
}

pub(crate) fn model_target_reconciliation_demand_upgrade_candidate(
    policy: &ModelTargetReconciliationPolicy,
    loaded_model_refs: &BTreeSet<String>,
    target: &api::status::ModelTargetPayload,
) -> bool {
    policy.demand_upgrades_enabled
        && !loaded_model_refs.is_empty()
        && target.wanted_reason == Some("active_demand")
        && target.request_count >= policy.demand_upgrade_min_request_count
        && target
            .last_active_secs_ago
            .is_some_and(|age| age <= policy.demand_upgrade_max_age_secs)
}

pub(crate) fn runtime_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests;
