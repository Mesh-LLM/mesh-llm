use super::shutdown_steps::shutdown_step;
use super::waiting_startup_models::{
    is_network_failure, start_settled_startup_model, stop_waiting_for_startup_model,
    unloaded_model_names,
};
use super::{
    DASHBOARD_CONTEXT_USAGE_REFRESH_INTERVAL, IntentSource, MODEL_TARGET_RECONCILIATION_INTERVAL,
    ModelIntent, ModelTargetReconciliationState, OpenAiGuardrailPolicyHandle,
    RunAutoRuntimeLifecycleContext, RunAutoRuntimeLoopContext, RunAutoShutdownContext,
    RunAutoStartupTasksContext, RuntimeEvent, RuntimeOperationalEvent,
    ShutdownRuntimeLoadedModelsContext, UnloadTarget, advertise_run_auto_models,
    apply_startup_model_load_finished, cleanup_run_auto_runtime_dir, current_time_secs,
    dashboard_context_usage_source, effective_model_load_config, emit_shutdown,
    model_target_reconciliation_policy, normalize_runtime_model_request_for_config,
    publish_runtime_llama_slots, record_runtime_operational_event_with_context,
    refresh_dashboard_context_usage_batch, resolve_eager_startup_models,
    resolve_runtime_unload_target, run_auto_handle_model_target_reconciliation_result,
    run_auto_handle_runtime_exit, run_auto_load_runtime_model, run_auto_model_identity,
    run_auto_reconcile_model_targets, run_auto_record_model_target_manual_unload,
    run_auto_unload_runtime_model, runtime_unload_candidates, set_openai_guardrail_policy_mode,
    shutdown_run_auto_services, shutdown_runtime_loaded_models, shutdown_runtime_managed_models,
    spawn_run_auto_startup_model_tasks, startup_default_backend_device, startup_launch_plan,
    suppress_desired_for_resolved_unload_candidate, unpublish_run_auto_nostr_listing,
    wait_for_shutdown_signal,
};
use crate::api;
use crate::inference::skippy;
use anyhow::Result;
use mesh_llm_events::{OutputEvent, emit_event, flush_output};
use std::time::Instant;

async fn drain_pending_startup_commands(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    control_rx: &mut tokio::sync::mpsc::UnboundedReceiver<api::RuntimeControlRequest>,
    model_intent_rx: &mut tokio::sync::mpsc::Receiver<ModelIntent>,
) -> bool {
    while let Ok(intent) = model_intent_rx.try_recv() {
        run_auto_handle_model_intent(ctx, intent).await;
    }
    while let Ok(command) = control_rx.try_recv() {
        if run_auto_handle_control_request(ctx, command).await {
            return true;
        }
    }
    false
}

#[expect(
    clippy::cognitive_complexity,
    reason = "startup reconciliation intentionally keeps surface readiness, intent precedence, resolution, and launch ordering visible"
)]
#[expect(
    clippy::too_many_lines,
    reason = "startup reconciliation keeps the daemon-before-model ordering and shutdown ownership in one auditable orchestration boundary"
)]
pub(super) async fn run_auto_runtime_loop_and_shutdown(ctx: RunAutoRuntimeLifecycleContext<'_>) {
    let RunAutoRuntimeLifecycleContext {
        options,
        config,
        node,
        primary_model_name,
        target_tx,
        control_rx,
        control_tx,
        runtime_event_rx,
        model_intent_rx,
        runtime_state,
        console_state,
        runtime_data_producer,
        runtime_event_tx,
        survey_telemetry,
        startup_ready_reporter,
        plugin_manager,
        api_proxy_handle,
        console_server_handle,
        discovery_publisher,
        presentation_subscriber,
        runtime_event_driver,
        startup_specs,
        skippy_telemetry,
        api_port,
        console_port,
        interactive_started,
        lan_bootstrap_tasks,
        runtime,
    } = ctx;
    let input_handler_enabled = runtime_state.input_handler_enabled;
    let mut loop_ctx = RunAutoRuntimeLoopContext {
        options,
        config,
        node,
        primary_model_name,
        target_tx,
        control_tx,
        runtime_models: &mut runtime_state.runtime_models,
        runtime_survey_models: &mut runtime_state.runtime_survey_models,
        managed_models: &mut runtime_state.managed_models,
        runtime_capacity_ledger: &runtime_state.runtime_capacity_ledger,
        next_runtime_instance_sequence: &mut runtime_state.next_runtime_instance_sequence,
        runtime_instance_registry: &runtime_state.runtime_instance_registry,
        dashboard_processes: &runtime_state.dashboard_processes,
        dashboard_context_usage: &runtime_state.dashboard_context_usage,
        console_state,
        runtime_data_producer,
        runtime_event_tx,
        survey_telemetry,
        startup_ready_reporter,
        openai_guardrail_policy: &runtime_state.openai_guardrail_policy,
        model_target_reconciliation_policy: model_target_reconciliation_policy(config),
        model_target_reconciliation_state: ModelTargetReconciliationState::with_shared_history(
            node.runtime_intents.clone(),
        ),
        waiting_startup_models: Default::default(),
    };

    // Seed startup config as desired state before any resolution I/O.
    let mut startup_intent_ids = Vec::with_capacity(startup_specs.len());
    for spec in startup_specs {
        let model_ref = spec.model_ref.to_string_lossy().into_owned();
        let intent_id = loop_ctx.model_target_reconciliation_state.add_desired(
            &model_ref,
            &spec.profile,
            IntentSource::StartupConfig,
        );
        startup_intent_ids.push((intent_id, model_ref.clone(), spec.profile.clone()));
        tracing::debug!(
            model = %model_ref,
            profile = %spec.profile,
            "seeded startup config model as desired intent"
        );
    }

    // Commands may arrive while eager models are resolving. Apply those
    // higher-priority session intents before launching startup work so an
    // unload/drain accepted during resolution can suppress the startup load.
    let mut shutdown_requested =
        drain_pending_startup_commands(&mut loop_ctx, control_rx, model_intent_rx).await;

    let eligible_startup_specs = startup_specs
        .iter()
        .filter(|spec| {
            let model_ref = spec.model_ref.to_string_lossy();
            loop_ctx
                .model_target_reconciliation_state
                .is_desired(&model_ref, &spec.profile)
        })
        .cloned()
        .collect::<Vec<_>>();
    let mut eligible_startup_models = Vec::new();
    if !shutdown_requested {
        for spec in &eligible_startup_specs {
            let resolved = tokio::select! {
                biased;
                _ = crate::sdk::embedded_shutdown::cancelled() => {
                    shutdown_requested = true;
                    break;
                }
                result = resolve_eager_startup_models(options, config, std::slice::from_ref(spec)) => result,
            };
            match resolved {
                Ok(mut models) => {
                    let model_ref = spec.model_ref.to_string_lossy();
                    if let Some((intent_id, _, _)) =
                        startup_intent_ids.iter().find(|(_, candidate, profile)| {
                            candidate == &model_ref && profile == &spec.profile
                        })
                    {
                        for model in &models {
                            loop_ctx
                                .model_target_reconciliation_state
                                .retarget_intent_model_ref(intent_id, &model.declared_ref);
                        }
                    }
                    eligible_startup_models.append(&mut models);
                }
                Err(error) => {
                    let detail = format!("{error:#}");
                    let model_ref = spec.model_ref.to_string_lossy().into_owned();
                    let intent_id = startup_intent_ids
                        .iter()
                        .find(|(_, candidate, profile)| {
                            candidate == &model_ref && profile == &spec.profile
                        })
                        .map(|(intent_id, _, _)| intent_id);
                    if let Some(intent_id) = intent_id {
                        loop_ctx
                            .model_target_reconciliation_state
                            .set_intent_error(intent_id, detail.clone());
                    }
                    if startup_ready_reporter.record_terminal_failure(&model_ref, &detail) {
                        shutdown_requested = true;
                    } else if let Some(intent_id) = intent_id
                        && is_network_failure(&error)
                    {
                        loop_ctx
                            .waiting_startup_models
                            .add(intent_id, spec, &detail, options, config);
                        continue;
                    }
                    let _ = emit_event(OutputEvent::Warning {
                        message: format!(
                            "Eager startup model '{model_ref}' failed to resolve after daemon surfaces became ready"
                        ),
                        context: Some(detail),
                    });
                }
            }
        }
    }

    // Re-check accepted commands after resolution and immediately before task
    // creation. This closes the launch-boundary race for unload/drain intents
    // that arrived while catalog or filesystem resolution was in progress.
    shutdown_requested |=
        drain_pending_startup_commands(&mut loop_ctx, control_rx, model_intent_rx).await;
    eligible_startup_models.retain(|model| {
        loop_ctx
            .model_target_reconciliation_state
            .is_desired(&model.declared_ref, &model.profile)
    });

    if !shutdown_requested && let Some(primary) = eligible_startup_models.first() {
        for model in &eligible_startup_models {
            loop_ctx
                .model_target_reconciliation_state
                .mark_load_started(&model.declared_ref, &model.profile);
        }
        loop_ctx
            .waiting_startup_models
            .record_started(&eligible_startup_models);
        let (eligible_primary_name, model_source) =
            run_auto_model_identity(Some(primary), &primary.resolved_path);
        advertise_run_auto_models(
            node,
            &eligible_startup_models,
            &eligible_primary_name,
            model_source,
        )
        .await;
        let _ = emit_event(OutputEvent::LaunchPlan {
            plan: startup_launch_plan(
                &eligible_startup_models,
                &eligible_primary_name,
                api_port,
                console_port,
                options.headless,
                config.gpu.parallel,
                startup_default_backend_device(options.llama_flavor),
            ),
        });
        spawn_run_auto_startup_model_tasks(RunAutoStartupTasksContext {
            options,
            config,
            node,
            startup_models: &eligible_startup_models,
            primary_startup_model: Some(primary),
            model_name: &eligible_primary_name,
            model_path: &primary.resolved_path,
            startup_ready_reporter,
            target_tx,
            managed_models: loop_ctx.managed_models,
            next_runtime_instance_sequence: loop_ctx.next_runtime_instance_sequence,
            runtime_capacity_ledger: loop_ctx.runtime_capacity_ledger,
            runtime_instance_registry: loop_ctx.runtime_instance_registry,
            dashboard_processes: loop_ctx.dashboard_processes,
            dashboard_context_usage: loop_ctx.dashboard_context_usage,
            input_handler_enabled,
            openai_guardrail_policy: loop_ctx.openai_guardrail_policy,
            console_state,
            control_tx,
            runtime_event_tx,
            survey_telemetry,
            skippy_telemetry,
            api_port,
            interactive_started,
            startup_load_gate: &loop_ctx.waiting_startup_models.load_gate,
        })
        .await;
    }
    // Only a model that waits for the network may still be assigned: any other
    // name that is still unknown gets its 404 again.
    node.set_startup_resolution(loop_ctx.waiting_startup_models.resolution())
        .await;

    if !shutdown_requested {
        run_auto_runtime_event_loop(&mut loop_ctx, control_rx, runtime_event_rx, model_intent_rx)
            .await;
    }
    loop_ctx.waiting_startup_models.cancel_all();

    // This audit must precede the cleanup-worker stop and service drain below,
    // so normal shutdown retains the same durable boundary as other lifecycle
    // records without delaying teardown.
    let shutdown_started = Instant::now();
    record_runtime_operational_event_with_context(
        RuntimeOperationalEvent::ShutdownStarted,
        crate::logging::OperationalAuditContext::new()
            .subject(crate::logging::OperationalAuditSubjectKind::Runtime, "host")
            .outcome("started"),
    );

    // Stop scheduled cleanup before draining persistence so the scheduler
    // cannot enqueue a late audit after the durable delivery boundary closes.
    if let Some(logging_runtime) = crate::logging_runtime_state() {
        logging_runtime.shutdown_cleanup_worker().await;
    }

    // Stop terminal webhook dispatch before closing the persistence hand-off.
    // Its bounded scheduler leaves unfinished durable rows restart-reclaimable.
    if let Some(logging_runtime) = crate::logging_runtime_state() {
        logging_runtime.shutdown_webhook_delivery_worker().await;
    }

    shutdown_run_auto_runtime(RunAutoShutdownContext {
        options,
        node,
        plugin_manager,
        api_proxy_handle,
        console_server_handle,
        discovery_publisher,
        presentation_subscriber,
        runtime_event_driver,
        lan_bootstrap_tasks,
        runtime_models: &mut runtime_state.runtime_models,
        runtime_survey_models: &mut runtime_state.runtime_survey_models,
        managed_models: &mut runtime_state.managed_models,
        survey_telemetry,
        dashboard_processes: &runtime_state.dashboard_processes,
        console_state,
        target_tx,
        runtime_instance_registry: &runtime_state.runtime_instance_registry,
        runtime_data_producer,
        dashboard_context_usage: &runtime_state.dashboard_context_usage,
        runtime,
    })
    .await;

    // The Rust control loop now owns an authoritative completed boundary: all
    // runtime services and model processes above have finished their shutdown
    // work. Emit it before draining the logging worker so both start and
    // completion survive normal process exit.
    record_runtime_operational_event_with_context(
        RuntimeOperationalEvent::ShutdownCompleted,
        crate::logging::OperationalAuditContext::new()
            .subject(crate::logging::OperationalAuditSubjectKind::Runtime, "host")
            .outcome("completed")
            .duration_ms(u64::try_from(shutdown_started.elapsed().as_millis()).unwrap_or(u64::MAX)),
    );

    // Drain and join only after the final authoritative runtime boundary.
    if let Some(logging_service) = runtime_state.logging_service.take() {
        let _ = logging_service.shutdown().await;
    }
}

pub(super) async fn shutdown_run_auto_runtime(ctx: RunAutoShutdownContext<'_>) {
    let RunAutoShutdownContext {
        options,
        node,
        plugin_manager,
        api_proxy_handle,
        console_server_handle,
        discovery_publisher,
        presentation_subscriber,
        runtime_event_driver,
        lan_bootstrap_tasks,
        runtime_models,
        runtime_survey_models,
        managed_models,
        survey_telemetry,
        dashboard_processes,
        console_state,
        target_tx,
        runtime_instance_registry,
        runtime_data_producer,
        dashboard_context_usage,
        runtime,
    } = ctx;
    super::node_lifecycle_events::emit_node_draining();
    // Each step says so once it runs long, so a stop that hangs names the
    // step it is in even if a supervisor kills it before the step ends.
    shutdown_step("broadcast_leaving", node.broadcast_leaving()).await;
    // Memberships serve this node's models, so they leave their meshes first.
    shutdown_step("close_memberships", node.close_memberships()).await;

    shutdown_step(
        "unpublish_nostr_listing",
        unpublish_run_auto_nostr_listing(options, node),
    )
    .await;
    if let Some(handle) = discovery_publisher {
        handle.abort();
    }
    // Stop the relay-less LAN bootstrap loops (mDNS publisher, reverse-dial,
    // and beacon) so they release their sockets and stop dialing on shutdown.
    lan_bootstrap_tasks.abort();
    if let Some(handle) = presentation_subscriber {
        handle.abort();
        let _ = shutdown_step("presentation_subscriber", handle).await;
    }

    shutdown_step(
        "shutdown_run_auto_services",
        shutdown_run_auto_services(
            node,
            plugin_manager,
            api_proxy_handle,
            console_server_handle,
        ),
    )
    .await;

    shutdown_step(
        "shutdown_runtime_loaded_models",
        shutdown_runtime_loaded_models(
            runtime_models,
            runtime_survey_models,
            ShutdownRuntimeLoadedModelsContext {
                survey_telemetry,
                dashboard_processes,
                console_state,
                target_tx,
                runtime_instance_registry,
                node,
                runtime_data_producer,
                dashboard_context_usage,
            },
        ),
    )
    .await;
    shutdown_step(
        "shutdown_runtime_managed_models",
        shutdown_runtime_managed_models(managed_models),
    )
    .await;
    skippy_serving::telemetry::finish_process_telemetry();

    shutdown_step("clear_serving_models", node.set_serving_models(Vec::new())).await;
    shutdown_step("clear_hosted_models", node.set_hosted_models(Vec::new())).await;

    // Last mesh-facing step: every subsystem that speaks over the mesh endpoint
    // has now stopped, so close it explicitly. Dropping it instead makes iroh
    // log `Endpoint dropped without calling `Endpoint::close`. Aborting
    // ungracefully.` and abandon the connection-close frames, leaving peers to
    // time this node out rather than seeing it depart.
    // The receipt audits challenge peers over it, so they end first.
    shutdown_step("receipt_audits", node.receipt_audits.shut_down()).await;
    shutdown_step("close_endpoint", node.close_endpoint()).await;

    cleanup_run_auto_runtime_dir(runtime);
    super::node_lifecycle_events::emit_node_stopped();
    // Task 3: finalize AFTER node_stopped so the driver's own final drain
    // is what applies and publishes both node_draining and node_stopped to
    // any attached v1 stream -- aborting the driver any earlier would leave
    // node_stopped sitting in the wake list with nothing left to drain it.
    shutdown_step(
        "finalize_engine_driver",
        crate::runtime_events::driver::finalize_engine_driver(runtime_event_driver),
    )
    .await;
}

pub(super) async fn run_auto_handle_control_request(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    cmd: api::RuntimeControlRequest,
) -> bool {
    use super::{IntentSource, ModelIntent};

    match cmd {
        api::RuntimeControlRequest::NativeNode { resp } => {
            let _ = resp.send(ctx.node.clone());
            false
        }
        api::RuntimeControlRequest::DiscoverModels { resp } => {
            crate::models::discovery::respond(ctx.node.clone(), resp);
            false
        }
        api::RuntimeControlRequest::Join { invite_token, resp } => {
            let result = tokio::select! {
                biased;
                _ = crate::sdk::embedded_shutdown::cancelled() => {
                    let _ = resp.send(Err(anyhow::anyhow!("embedded runtime is shutting down")));
                    return true;
                }
                result = ctx.node.join_with_retry(&invite_token) => result,
            };
            let _ = resp.send(result);
            false
        }
        api::RuntimeControlRequest::Load {
            spec,
            config_model_id,
            profile,
            sizing,
            resp,
        } => {
            let intent = ModelIntent::Load {
                intent_id: None,
                spec,
                config_model_id,
                profile,
                sizing,
                source: IntentSource::ApiLoad,
                completion: Some(resp),
            };
            run_auto_handle_model_intent(ctx, intent).await;
            false
        }
        api::RuntimeControlRequest::Unload {
            target,
            options,
            resp,
        } => {
            let intent = ModelIntent::Unload {
                intent_id: None,
                canonical_model_ref: None,
                target,
                options,
                source: IntentSource::ApiUnload,
                completion: Some(resp),
            };
            run_auto_handle_model_intent(ctx, intent).await;
            false
        }
        // Membership changes take seconds (relay, endpoint close) and apply
        // one at a time among themselves, so they run beside the control loop.
        // One still under way at shutdown closes itself.
        api::RuntimeControlRequest::AddMembership { config, resp } => {
            let membership = super::memberships::MembershipContext {
                options: std::sync::Arc::new(ctx.options.clone()),
                node: ctx.node.clone(),
                targets: ctx.target_tx.subscribe(),
            };
            tokio::spawn(async move {
                let _ = resp.send(super::memberships::add_membership(&membership, config).await);
            });
            false
        }
        api::RuntimeControlRequest::RemoveMembership { name, resp } => {
            let node = ctx.node.clone();
            tokio::spawn(async move {
                let _ = resp.send(super::memberships::remove_membership(&node, &name).await);
            });
            false
        }
        api::RuntimeControlRequest::Memberships { resp } => {
            let _ = resp.send(super::memberships::membership_statuses(ctx.node).await);
            false
        }
        api::RuntimeControlRequest::SetOpenAiGuardrailMode { mode, resp } => {
            let result = run_auto_set_openai_guardrail_mode(ctx, mode).await;
            let _ = resp.send(result);
            false
        }
        api::RuntimeControlRequest::Shutdown { source } => {
            let _ = emit_event(OutputEvent::ShutdownRequested { signal: source });
            ctx.startup_ready_reporter.mark_shutdown_requested();
            let _ = flush_output().await;
            emit_shutdown(None).await;
            true
        }
    }
}

pub(super) async fn run_auto_handle_model_intent(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    intent: ModelIntent,
) {
    use super::ModelIntent;

    match intent {
        ModelIntent::Load {
            intent_id,
            spec,
            config_model_id,
            profile,
            sizing,
            source,
            completion,
        } => {
            if ctx.options.client {
                if let Some(tx) = completion {
                    let _ = tx.send(Err(anyhow::anyhow!(
                        "runtime mode client does not allow local model loading"
                    )));
                }
                return;
            }
            // A load reads the configuration applied to the node right now, not
            // the process-startup snapshot: `apply-config` replaces it, and a
            // setting whose schema restart scope is `model reload` must take
            // effect on the next load without a process restart (#3420). A
            // setting whose scope is `process restart` keeps its startup value.
            let config = effective_model_load_config(ctx.node, ctx.options, ctx.config).await;
            let (spec, config_model_id, profile) = match normalize_runtime_model_request_for_config(
                &config,
                config_model_id,
                spec,
                profile,
            ) {
                Ok(normalized) => normalized,
                Err(error) => {
                    if let Some(tx) = completion {
                        let _ = tx.send(Err(error));
                    }
                    return;
                }
            };
            if source == IntentSource::NativeLifecycle
                && let Some(model) = config_model_id.as_deref()
                && native_load_is_suppressed(ctx, &config, model, &spec)
            {
                if let Some(tx) = completion {
                    let _ = tx.send(Err(anyhow::anyhow!(
                        "model load intent is suppressed by a higher-priority desired state"
                    )));
                }
                return;
            }
            if ctx
                .model_target_reconciliation_state
                .is_load_pending(&spec, &profile)
            {
                if let Some(tx) = completion {
                    ctx.model_target_reconciliation_state
                        .stack_pending_load_completion(&spec, &profile, sizing, tx);
                }
                return;
            }

            let intent_id = ctx
                .model_target_reconciliation_state
                .add_desired_with_id(&spec, &profile, source, intent_id);
            if !ctx
                .model_target_reconciliation_state
                .is_effective_intent(&intent_id, &spec, &profile)
            {
                ctx.model_target_reconciliation_state
                    .retire_one_shot_present(&intent_id);
                if let Some(tx) = completion {
                    let _ = tx.send(Err(anyhow::anyhow!(
                        "model load intent is suppressed by a higher-priority desired state"
                    )));
                }
                return;
            }
            if let Some(tx) = completion {
                ctx.model_target_reconciliation_state
                    .stack_load_completion(&spec, &profile, tx);
            }

            // The request string, the configured identity it resolved to, the
            // alias the row serves under and the name the load reports all
            // address the same model, and an unload may have been recorded
            // under any of them. The alias matters on its own: an unload sent
            // to it while the model was not loaded had no instance to be
            // resolved through, so it was stored as typed.
            let load_identities = configured_model_identities(
                ctx.config,
                &config,
                config_model_id.as_deref().unwrap_or(spec.as_str()),
                &spec,
            );
            let result = run_auto_load_runtime_model(
                ctx,
                &config,
                spec.clone(),
                config_model_id,
                profile.clone(),
                source == IntentSource::NativeLifecycle,
                sizing,
            )
            .await;
            run_auto_finish_load_intent(ctx, &intent_id, &spec, &profile, &load_identities, result)
                .await;
        }
        intent @ ModelIntent::Unload { .. } => {
            run_auto_handle_unload_intent(ctx, intent).await;
        }
    }
}

/// Every name that addresses the configured row a runtime intent resolved to.
///
/// The request string, the row's configured identity and the alias it serves
/// under all address the same model, and an unload may have been recorded under
/// any of them. A model that is not loaded has no instance for an unload to be
/// resolved through, so an unload sent to the alias is stored as typed: the
/// alias has to be in this list for a later intent, such as an explicit load, to
/// be recognised as superseding that unload.
///
/// The row is found the way a load finds it — by identity rather than by the
/// exact text that was typed — so a load that names a configured model another
/// way, such as the canonical `org/model@main:Q4_K_M` for the row
/// `org/model:Q4_K_M`, still lists that row's alias. A reference no row resolves
/// to, or one two rows could supply, names no single row and contributes only
/// the spellings it was typed with.
///
/// Both configurations are read because a load sees the applied one while the
/// native-lifecycle residency registry still holds the startup one, so a row
/// renamed by `apply-config` is addressed under either alias until a restart.
pub(super) fn configured_model_identities(
    startup_config: &crate::plugin::MeshConfig,
    applied_config: &crate::plugin::MeshConfig,
    model: &str,
    spec: &str,
) -> Vec<String> {
    let resolved_row =
        super::model_lifecycle::configured_row::rows_for_model(applied_config, model)
            .ok()
            .and_then(|rows| rows.into_iter().next())
            .map(|row| row.model.as_str());
    let alias = |config: &crate::plugin::MeshConfig| {
        config
            .models
            .iter()
            .find(|entry| entry.provider.is_none() && entry.model == resolved_row.unwrap_or(model))
            .and_then(|entry| {
                super::startup_models::configured_server_alias(entry, config.defaults.as_ref())
            })
    };
    let startup_alias = alias(startup_config);
    let applied_alias = alias(applied_config);
    [
        Some(model),
        resolved_row,
        Some(spec),
        startup_alias.as_deref(),
        applied_alias.as_deref(),
    ]
    .into_iter()
    .flatten()
    .map(str::to_owned)
    .collect()
}

fn native_load_is_suppressed(
    ctx: &RunAutoRuntimeLoopContext<'_>,
    config: &crate::plugin::MeshConfig,
    model: &str,
    spec: &str,
) -> bool {
    let identities = configured_model_identities(ctx.config, config, model, spec);
    let identities: Vec<&str> = identities.iter().map(String::as_str).collect();
    ctx.model_target_reconciliation_state
        .blocks_configured_native_load(&identities)
}

/// Record how a load ended and answer those who asked for it.
pub(super) async fn run_auto_finish_load_intent(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    intent_id: &str,
    spec: &str,
    profile: &str,
    load_identities: &[String],
    result: Result<api::RuntimeLoadResponse>,
) {
    match result {
        Ok(response) => {
            let identities: Vec<&str> = load_identities
                .iter()
                .map(String::as_str)
                .chain([response.model.as_str(), response.model_ref.as_str()])
                .collect();
            // The model runs now, so a startup model that waits under one of its
            // names would only load it again. After a failed load the wait goes on.
            for name in &identities {
                stop_waiting_for_startup_model(ctx, name, profile).await;
            }
            let state = &mut ctx.model_target_reconciliation_state;
            state.record_load_success(spec, profile);
            state.notify_load_success(spec, profile, response.clone());
            state.lift_superseded_unloads(intent_id, &identities);
            state.retire_one_shot_present(intent_id);
        }
        Err(error) => {
            let state = &mut ctx.model_target_reconciliation_state;
            state.set_intent_error(intent_id, error.to_string());
            state.retire_one_shot_present(intent_id);
            state.notify_load_failure(spec, profile, &error);
        }
    }
}

async fn run_auto_handle_unload_intent(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    intent: ModelIntent,
) {
    let ModelIntent::Unload {
        intent_id,
        canonical_model_ref,
        target,
        options,
        source,
        completion,
    } = intent
    else {
        return;
    };
    let unload_key = match &target {
        UnloadTarget::Model(m) => m.clone(),
        UnloadTarget::Instance(i) => i.clone(),
    };

    if ctx
        .model_target_reconciliation_state
        .is_unload_pending(&unload_key)
    {
        if let Some(tx) = completion {
            ctx.model_target_reconciliation_state
                .stack_unload_completion(&unload_key, tx);
        }
        return;
    }

    let resolved_unload = resolve_runtime_unload_target(
        target.as_runtime_target(),
        runtime_unload_candidates(ctx.runtime_models, ctx.managed_models),
    )
    .ok();
    if source == IntentSource::NativeLifecycle
        && !super::native_model_lifecycle::idle_unload_allowed(
            &ctx.model_target_reconciliation_state,
            resolved_unload.as_ref(),
            canonical_model_ref.as_deref(),
        )
    {
        if let Some(tx) = completion {
            let _ = tx.send(Err(anyhow::anyhow!(
                "idle eviction requires an unsplit instance without a maintained owner intent"
            )));
        }
        return;
    }
    // The model may be loaded under one profile and still wait under another.
    if let UnloadTarget::Model(model) = &target {
        let model = canonical_model_ref.as_deref().unwrap_or(model);
        for name in unloaded_model_names(model, resolved_unload.as_ref()) {
            stop_waiting_for_startup_model(ctx, name, "").await;
        }
    }
    let intent_id = if let Some(candidate) = &resolved_unload {
        suppress_desired_for_resolved_unload_candidate(
            &mut ctx.model_target_reconciliation_state,
            candidate,
            source,
            matches!(source, IntentSource::OwnerDrain),
            intent_id,
        )
    } else {
        let (intent_model, instance_target) = match &target {
            UnloadTarget::Model(model) => {
                (canonical_model_ref.unwrap_or_else(|| model.clone()), None)
            }
            UnloadTarget::Instance(instance) => (
                canonical_model_ref.unwrap_or_else(|| instance.clone()),
                Some(instance.clone()),
            ),
        };
        let profile = ctx
            .model_target_reconciliation_state
            .desired_profile(&intent_model)
            .unwrap_or_default()
            .to_string();
        ctx.model_target_reconciliation_state
            .suppress_desired_with_id(
                &intent_model,
                &profile,
                instance_target,
                source,
                matches!(source, IntentSource::OwnerDrain),
                intent_id,
            )
    };

    if let Some(tx) = completion {
        ctx.model_target_reconciliation_state
            .stack_unload_completion(&unload_key, tx);
    }

    let result = run_auto_unload_runtime_model(ctx, target.clone(), options).await;
    run_auto_record_model_target_manual_unload(
        ctx,
        resolved_unload.as_ref(),
        target.as_runtime_target(),
        &result,
    );
    match &result {
        Ok(response) => {
            if matches!(source, IntentSource::OwnerDrain) {
                ctx.model_target_reconciliation_state
                    .transition_drain_to_absent(
                        &intent_id,
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_secs(),
                    );
            }
            ctx.model_target_reconciliation_state
                .notify_unload_success(&unload_key, response.clone());
        }
        Err(e) => {
            ctx.model_target_reconciliation_state
                .set_intent_error(&intent_id, e.to_string());
            ctx.model_target_reconciliation_state
                .notify_unload_failure(&unload_key, e);
        }
    }
}

pub(super) async fn run_auto_set_openai_guardrail_mode(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    mode: skippy_inference_api::GuardrailMode,
) -> Result<api::OpenAiGuardrailModeUpdateResponse> {
    set_openai_guardrail_policy_mode(ctx.openai_guardrail_policy, mode);
    let mut updated_models = 0_usize;
    let mut latest_status = None;
    for entry in ctx.runtime_models.values() {
        if let Some(status) = entry.handle.set_openai_guardrail_mode(mode) {
            updated_models += 1;
            latest_status = Some(status);
        }
    }

    let status_payload = Some(
        latest_status
            .map(api::status::OpenAiGuardrailsPayload::from)
            .unwrap_or_else(|| openai_guardrails_payload_from_policy(ctx.openai_guardrail_policy)),
    );
    if let Some(console_state) = ctx.console_state {
        console_state
            .set_openai_guardrails(status_payload.clone())
            .await;
    }

    Ok(api::OpenAiGuardrailModeUpdateResponse {
        mode: guardrail_mode_status_label(mode),
        updated_models,
        status: status_payload,
    })
}

pub(super) fn guardrail_mode_status_label(
    mode: skippy_inference_api::GuardrailMode,
) -> &'static str {
    match mode {
        skippy_inference_api::GuardrailMode::Disabled => "disabled",
        skippy_inference_api::GuardrailMode::MetricsOnly => "metrics",
        skippy_inference_api::GuardrailMode::Enforce => "enforce",
    }
}

pub(super) fn openai_guardrails_payload_from_policy(
    policy: &OpenAiGuardrailPolicyHandle,
) -> api::status::OpenAiGuardrailsPayload {
    api::status::OpenAiGuardrailsPayload::from(
        skippy::skippy_openai_guardrails_for_policy_handle(policy.clone()).status(),
    )
}

pub(super) async fn publish_initial_openai_guardrails_status(
    console_state: Option<&api::MeshApi>,
    policy: &OpenAiGuardrailPolicyHandle,
) {
    let Some(console_state) = console_state else {
        return;
    };
    console_state
        .set_openai_guardrails(Some(openai_guardrails_payload_from_policy(policy)))
        .await;
}

async fn run_auto_handle_runtime_event(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    event: RuntimeEvent,
) {
    match event {
        RuntimeEvent::ModelTargetReconciliationLoadFinished {
            model_ref,
            profile,
            result,
        } => {
            run_auto_handle_model_target_reconciliation_result(ctx, model_ref, profile, result);
        }
        RuntimeEvent::StartupModelLoadFinished {
            model_ref,
            profile,
            result,
        } => {
            apply_startup_model_load_finished(
                &mut ctx.model_target_reconciliation_state,
                &ctx.model_target_reconciliation_policy,
                &model_ref,
                &profile,
                result,
                current_time_secs(),
            );
        }
        RuntimeEvent::Exited {
            instance_id,
            model,
            port,
        } => {
            run_auto_handle_runtime_exit(ctx, instance_id, model, port).await;
        }
    }
}

async fn run_auto_handle_shutdown_signal(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    signal: &'static str,
) {
    let _ = emit_event(OutputEvent::ShutdownRequested { signal });
    ctx.startup_ready_reporter.mark_shutdown_requested();
    let _ = flush_output().await;
    emit_shutdown(None).await;
}

pub(super) async fn run_auto_runtime_event_loop(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    control_rx: &mut tokio::sync::mpsc::UnboundedReceiver<api::RuntimeControlRequest>,
    runtime_event_rx: &mut tokio::sync::mpsc::UnboundedReceiver<RuntimeEvent>,
    model_intent_rx: &mut tokio::sync::mpsc::Receiver<ModelIntent>,
) {
    let mut dashboard_context_usage_tick =
        tokio::time::interval(DASHBOARD_CONTEXT_USAGE_REFRESH_INTERVAL);
    dashboard_context_usage_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut model_target_reconciliation_tick =
        tokio::time::interval(MODEL_TARGET_RECONCILIATION_INTERVAL);
    model_target_reconciliation_tick
        .set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            biased;
            _ = crate::sdk::embedded_shutdown::cancelled() => {
                ctx.startup_ready_reporter.mark_shutdown_requested();
                emit_shutdown(None).await;
                break;
            }
            _ = dashboard_context_usage_tick.tick() => {
                let updates = ctx.runtime_models
                    .iter()
                    .map(|(instance_id, entry)| {
                        publish_runtime_llama_slots(
                            ctx.runtime_data_producer,
                            &entry.model_name,
                            Some(instance_id.as_str()),
                            &entry.handle,
                        );
                        (
                            entry.model_name.clone(),
                            dashboard_context_usage_source(&entry.handle),
                            entry.handle.ctx_used_tokens(),
                        )
                    })
                    .collect();
                refresh_dashboard_context_usage_batch(ctx.dashboard_context_usage, updates).await;
            }
            _ = model_target_reconciliation_tick.tick() => {
                run_auto_reconcile_model_targets(ctx).await;
            }
            signal = wait_for_shutdown_signal() => {
                run_auto_handle_shutdown_signal(ctx, signal).await;
                break;
            }
            Some(cmd) = control_rx.recv() => {
                if run_auto_handle_control_request(ctx, cmd).await {
                    break;
                }
            }
            Some(event) = runtime_event_rx.recv() => {
                run_auto_handle_runtime_event(ctx, event).await;
            }
            Some(intent) = model_intent_rx.recv() => {
                run_auto_handle_model_intent(ctx, intent).await;
            }
            Some(settled) = ctx.waiting_startup_models.next() => {
                start_settled_startup_model(ctx, settled).await;
            }
        }
    }
}

pub(super) fn spawn_embedded_runtime_control_forwarder(
    embedded_control_rx: Option<tokio::sync::mpsc::UnboundedReceiver<api::RuntimeControlRequest>>,
    control_tx: tokio::sync::mpsc::UnboundedSender<api::RuntimeControlRequest>,
) {
    let Some(mut embedded_control_rx) = embedded_control_rx else {
        return;
    };
    tokio::spawn(async move {
        while let Some(command) = embedded_control_rx.recv().await {
            if control_tx.send(command).is_err() {
                break;
            }
        }
    });
}
