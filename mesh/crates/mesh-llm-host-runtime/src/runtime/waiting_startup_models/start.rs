//! What the control loop does with a startup model that had to wait: start it next
//! to whatever runs by then, or leave it once the user decided otherwise.

use super::super::model_presentation::{advertise_startup_sources, relist_available_models};
use super::super::run_auto::RuntimeUnloadCandidate;
use super::super::serving_surface::{RunAutoAdditionalModelsContext, spawn_additional_model_task};
use super::super::{
    RunAutoRuntimeLoopContext, add_serving_assignment, skippy_telemetry_options, survey,
};
use super::{SettledStartupModel, StartupModelPlan};
use crate::mesh::{self, model_identity::canonical_demand_model_ref};
use mesh_llm_events::{OutputEvent, emit_event};

/// Give up on `model` once the user has loaded it, or unloads it. An empty `profile`
/// stands for all of its profiles.
pub(in crate::runtime) async fn stop_waiting_for_startup_model(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    model: &str,
    profile: &str,
) {
    if ctx.waiting_startup_models.cancel(model, profile) {
        let still_waiting = ctx.waiting_startup_models.resolution();
        ctx.node.set_startup_resolution(still_waiting).await;
    }
}

/// The names under which a model being unloaded may still wait: the one in the request, and the
/// one of its config entry when the loaded model goes by another.
pub(in crate::runtime) fn unloaded_model_names<'a>(
    requested: &'a str,
    loaded: Option<&'a RuntimeUnloadCandidate>,
) -> impl Iterator<Item = &'a str> {
    let configured = loaded.and_then(|loaded| loaded.config_model_id.as_deref());
    std::iter::once(requested).chain(configured)
}

/// Load the model if it is still wanted, or report why it never will be.
pub(in crate::runtime) async fn start_settled_startup_model(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    settled: SettledStartupModel,
) {
    match &settled.result {
        Ok(models) => {
            for model in models {
                start(ctx, &settled, model).await;
            }
        }
        Err(error) => {
            let detail = format!("{error:#}");
            ctx.model_target_reconciliation_state
                .set_intent_error(&settled.intent_id, detail.clone());
            let _ = emit_event(OutputEvent::Warning {
                message: format!("Startup model '{}' cannot be loaded", settled.name),
                context: Some(detail),
            });
        }
    }
    let still_waiting = ctx.waiting_startup_models.resolution();
    ctx.node.set_startup_resolution(still_waiting).await;
}

async fn start(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    settled: &SettledStartupModel,
    model: &StartupModelPlan,
) {
    let desired = &mut ctx.model_target_reconciliation_state;
    desired.retarget_intent_model_ref(&settled.intent_id, &model.declared_ref);
    if !desired.is_desired(&model.declared_ref, &model.profile) {
        return;
    }
    desired.mark_load_started(&model.declared_ref, &model.profile);

    let waiting = &mut ctx.waiting_startup_models;
    let readiness_index = waiting.started;
    waiting.started += 1;
    let is_primary = waiting.primary.is_none();
    let primary = waiting
        .primary
        .get_or_insert_with(|| model.declared_ref.clone())
        .clone();
    advertise(ctx.node, &settled.name, model, &primary, is_primary).await;
    spawn_additional_model_task(
        &mut RunAutoAdditionalModelsContext {
            options: ctx.options,
            config: ctx.config,
            node: ctx.node,
            startup_models: std::slice::from_ref(model),
            primary_model_name: &primary,
            target_tx: ctx.target_tx,
            managed_models: ctx.managed_models,
            next_runtime_instance_sequence: ctx.next_runtime_instance_sequence,
            dashboard_processes: ctx.dashboard_processes,
            dashboard_context_usage: ctx.dashboard_context_usage,
            runtime_instance_registry: ctx.runtime_instance_registry,
            runtime_capacity_ledger: ctx.runtime_capacity_ledger,
            console_state: ctx.console_state,
            startup_ready_reporter: ctx.startup_ready_reporter,
            startup_load_gate: &ctx.waiting_startup_models.load_gate,
            control_tx: ctx.control_tx,
            runtime_event_tx: ctx.runtime_event_tx,
            survey_telemetry: ctx.survey_telemetry,
            skippy_telemetry: &skippy_telemetry_options(ctx.options),
            openai_guardrail_policy: ctx.openai_guardrail_policy,
        },
        readiness_index,
        model,
        if is_primary {
            survey::SurveyLaunchKind::Startup
        } else {
            survey::SurveyLaunchKind::MultiModel
        },
    );
}

/// Add the model to what this node tells the mesh, and keep what is there, except
/// for the name it was `asked` by, which may not be the one it is served under.
async fn advertise(
    node: &mesh::Node,
    asked: &str,
    model: &StartupModelPlan,
    primary: &str,
    is_primary: bool,
) {
    relist_available_models(node).await;
    if is_primary {
        node.set_model_source(model.model_source.clone()).await;
    }
    let with_model = |mut models: Vec<String>| {
        if !models.contains(&model.declared_ref) {
            models.push(model.declared_ref.clone());
        }
        models
    };
    let asked = canonical_demand_model_ref(asked);
    let mut requested = node.requested_models().await;
    requested.retain(|name| canonical_demand_model_ref(name) != asked);
    node.set_requested_models(with_model(requested)).await;
    node.set_models(with_model(node.models().await)).await;
    add_serving_assignment(node, primary, &model.declared_ref).await;
    advertise_startup_sources(node, std::slice::from_ref(model), is_primary).await;
    node.regossip().await;
}
