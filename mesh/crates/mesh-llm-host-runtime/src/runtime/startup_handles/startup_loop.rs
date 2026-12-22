use super::*;
use crate::runtime::RuntimeEvent;
use crate::runtime::model_lifecycle::LoadOperation;

pub(in crate::runtime) struct StartupLoopContext<'a> {
    pub(super) node: &'a mesh::Node,
    pub(super) config: &'a plugin::MeshConfig,
    pub(super) target_tx: &'a Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    pub(super) model_path: &'a PathBuf,
    pub(super) model_ref: &'a str,
    pub(super) preindexed_split_package: Option<&'a skippy::SkippyPackageIdentity>,
    pub(super) config_model_id: Option<&'a str>,
    pub(super) runtime_profile: &'a str,
    pub(super) readiness_index: usize,
    pub(super) instance_id: &'a str,
    pub(super) primary_model_name: &'a str,
    pub(super) mmproj_path: Option<&'a PathBuf>,
    pub(super) ctx_size: Option<u32>,
    pub(super) pinned_gpu: Option<&'a StartupPinnedGpuTarget>,
    pub(super) device_override: Option<&'a str>,
    pub(super) compact_meta: Option<&'a crate::models::gguf::GgufCompactMeta>,
    pub(super) cpu_onnx: bool,
    pub(super) runtime_capacity_ledger: &'a RuntimeCapacityLedger,
    pub(super) cache_type_k: Option<&'a str>,
    pub(super) cache_type_v: Option<&'a str>,
    pub(super) n_batch: Option<u32>,
    pub(super) n_ubatch: Option<u32>,
    pub(super) flash_attention: FlashAttentionType,
    pub(super) parallel_override: Option<usize>,
    pub(super) local_source_required: bool,
    pub(super) resource_planning_profile: RuntimeResourcePlanningProfile,
    pub(super) openai_guardrail_policy: OpenAiGuardrailPolicyHandle,
    pub(super) skippy_telemetry: &'a skippy::SkippyTelemetryOptions,
    pub(super) survey_telemetry: &'a survey::SurveyTelemetry,
    pub(super) launch_kind: survey::SurveyLaunchKind,
    pub(super) dashboard_processes: &'a Arc<tokio::sync::Mutex<Vec<api::RuntimeProcessPayload>>>,
    pub(super) dashboard_context_usage: &'a DashboardContextUsage,
    pub(super) runtime_instance_registry: &'a RuntimeInstanceRegistry,
    pub(super) console_state: Option<&'a api::MeshApi>,
    pub(super) api_port: u16,
    pub(super) runtime_data_producer: Option<&'a crate::runtime_data::RuntimeDataProducer>,
    pub(super) lifecycle: &'a Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>,
    pub(super) lifecycle_port: &'a Arc<AtomicU16>,
}

pub(in crate::runtime) struct StartupLoopState {
    pub(super) loaded_name: String,
    pub(super) handle: Option<LocalRuntimeModelHandle>,
    pub(super) death_rx: tokio::sync::oneshot::Receiver<()>,
    pub(super) split_cleanup: Option<local::SplitGenerationCleanup>,
    pub(super) split_event_rx: Option<tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>>,
    pub(super) survey_loaded_model: survey::SurveyLoadedModel,
    pub(super) capacity_reservation: Option<RuntimeCapacityReservation>,
    pub(super) survey_exited_unexpectedly: bool,
}

pub(in crate::runtime) struct StartupLoopEventContext<'a> {
    pub(super) context_usage_tick: &'a mut tokio::time::Interval,
    pub(super) stop_rx: &'a mut tokio::sync::watch::Receiver<bool>,
    pub(super) local_capacity: u64,
    pub(super) model_bytes: u64,
}

pub(in crate::runtime) enum StartupLoopControl {
    Continue,
    Break,
    Return,
    /// Tear down the current split runtime, then re-enter the launch phase
    /// (wait for eligible split participants again) instead of ending the
    /// model task. Used when a split topology is withdrawn but the model
    /// cannot fit locally: the peer may come back, and a healthy standing-by
    /// worker must not require a manual restart of both sides.
    RelaunchSplit,
    /// Like `RelaunchSplit`, but leaving a working local fallback: if the
    /// split cannot start, the launch phase serves the model locally again.
    /// Carries the coordinator's ack, answered once the relaunch is settled.
    ReturnToSplit(tokio::sync::oneshot::Sender<SplitCoordinatorAck>),
}

/// Outcome of the local-model event loop, consumed by
/// `startup_local_model_loop` to decide between clean teardown, immediate
/// return, and split relaunch.
pub(in crate::runtime) enum StartupLoopOutcome {
    /// Tear down and end the model task.
    Shutdown,
    /// End the model task without the shared teardown (already handled).
    Exit,
    /// Tear down, then loop back to the launch phase and wait for peers.
    RelaunchSplit,
    /// Tear down the local fallback, then loop back to the launch phase; a
    /// split that cannot start restores the local runtime.
    ReturnToSplit(tokio::sync::oneshot::Sender<SplitCoordinatorAck>),
}

pub(in crate::runtime) struct StartupPreparedLaunch {
    pub(super) local_capacity: u64,
    pub(super) model_bytes: u64,
    pub(super) compact_meta: Option<crate::models::gguf::GgufCompactMeta>,
    pub(super) cpu_onnx: bool,
    pub(super) device_override: Option<String>,
    pub(super) runtime_plan: StartupRuntimePlan,
    pub(super) launch_kind: survey::SurveyLaunchKind,
}

pub(in crate::runtime) struct StartupPrepareLaunchContext<'a> {
    pub(super) node: &'a mesh::Node,
    pub(super) pinned_gpu: Option<&'a StartupPinnedGpuTarget>,
    pub(super) device_override: Option<&'a str>,
    pub(super) model_path: &'a Path,
    pub(super) target_tx: &'a Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    pub(super) model_name: &'a str,
    pub(super) console_state: Option<&'a api::MeshApi>,
    pub(super) split: bool,
    pub(super) ctx_size: Option<u32>,
    pub(super) survey_launch_kind: survey::SurveyLaunchKind,
}

pub(in crate::runtime) struct StartupLaunchRuntimeContext<'a> {
    pub(super) node: &'a mesh::Node,
    pub(super) config: &'a plugin::MeshConfig,
    pub(super) target_tx: &'a Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    pub(super) model_path: &'a PathBuf,
    pub(super) model_ref: &'a str,
    pub(super) preindexed_split_package: Option<&'a skippy::SkippyPackageIdentity>,
    pub(super) config_model_id: Option<&'a str>,
    pub(super) runtime_profile: &'a str,
    pub(super) model_name: &'a str,
    pub(super) instance_id: &'a str,
    pub(super) mmproj_path: Option<&'a PathBuf>,
    pub(super) ctx_size: Option<u32>,
    pub(super) pinned_gpu: Option<&'a StartupPinnedGpuTarget>,
    pub(super) device_override: Option<String>,
    pub(super) compact_meta: Option<&'a crate::models::gguf::GgufCompactMeta>,
    pub(super) cpu_onnx: bool,
    pub(super) runtime_capacity_ledger: &'a RuntimeCapacityLedger,
    pub(super) cache_type_k: Option<&'a str>,
    pub(super) cache_type_v: Option<&'a str>,
    pub(super) n_batch: Option<u32>,
    pub(super) n_ubatch: Option<u32>,
    pub(super) flash_attention: FlashAttentionType,
    pub(super) parallel_override: Option<usize>,
    pub(super) local_source_required: bool,
    pub(super) split_topology_lock: Option<&'a Path>,
    pub(super) placement: crate::runtime::split_planning::SplitPlacementPolicy,
    pub(super) resource_planning_profile: RuntimeResourcePlanningProfile,
    pub(super) openai_guardrail_policy: OpenAiGuardrailPolicyHandle,
    pub(super) skippy_telemetry: &'a skippy::SkippyTelemetryOptions,
    pub(super) survey_telemetry: &'a survey::SurveyTelemetry,
    pub(super) console_state: Option<&'a api::MeshApi>,
    pub(super) startup_load_gate: &'a Arc<tokio::sync::Mutex<()>>,
    pub(super) stop_rx: &'a mut tokio::sync::watch::Receiver<bool>,
    pub(super) local_capacity: u64,
    pub(super) model_bytes: u64,
    pub(super) runtime_plan: StartupRuntimePlan,
    pub(super) launch_kind: survey::SurveyLaunchKind,
    /// The split relaunch leaves a working local fallback: when the split
    /// cannot start, serve the model locally again instead of waiting.
    pub(super) restore_local_on_split_failure: bool,
}

pub(in crate::runtime) fn startup_fallback_survey_spec<'a>(
    ctx: &'a StartupLoopContext<'a>,
    model_name: &'a str,
    backend: Option<&'a str>,
    context_length: Option<u32>,
) -> survey::SurveyModelSpec<'a> {
    survey::SurveyModelSpec {
        model: model_name,
        configured_model_selector: ctx.config_model_id,
        model_path: Some(ctx.model_path),
        launch_kind: survey::SurveyLaunchKind::MoeFallback,
        pinned_gpu: ctx.pinned_gpu,
        backend,
        context_length: context_length.map(u64::from),
    }
}

pub(in crate::runtime) async fn startup_handle_fallback_failure(
    ctx: &StartupLoopContext<'_>,
    event: &local::SplitCoordinatorLocalFallbackEvent,
    model_name: &str,
    launch_started: Instant,
    err: &anyhow::Error,
    unavailable_stage_nodes: &str,
) -> StartupLoopControl {
    ctx.survey_telemetry.record_launch_failure(
        startup_fallback_survey_spec(ctx, model_name, None, ctx.ctx_size),
        launch_started.elapsed(),
        survey::classify_launch_failure(err),
    );
    let _ = emit_event(OutputEvent::Warning {
        message: format!(
            "Split runtime topology '{}' lost required stage peer(s); local fallback failed, withdrawing model '{}'",
            event.topology_id, model_name
        ),
        context: Some(format!(
            "reason={} generation={} unavailable_stage_nodes=[{}] error={err:#}",
            event.reason, event.generation, unavailable_stage_nodes
        )),
    });
    // The failed fallback exits without the shared shutdown path, so release
    // the local-model host claim explicitly before returning to the runtime.
    ctx.node
        .release_host_role(mesh::HostRoleClaim::LocalModel)
        .await;
    startup_remove_runtime_instance_artifacts(ctx, model_name).await;
    StartupLoopControl::Return
}

pub(in crate::runtime) async fn startup_handle_local_fallback_event(
    ctx: &StartupLoopContext<'_>,
    state: &mut StartupLoopState,
    event: local::SplitCoordinatorLocalFallbackEvent,
    local_capacity: u64,
    model_bytes: u64,
) -> StartupLoopControl {
    let unavailable_stage_nodes =
        startup_split_unavailable_stage_nodes(&event.unavailable_stage_nodes);
    let old_loaded_name = state.loaded_name.clone();
    let withdrew_topology = ctx
        .node
        .withdraw_stage_topology(&event.topology_id, &event.run_id)
        .await;
    let Some(old_handle) = state.handle.take() else {
        let _ = event.ack.send(SplitCoordinatorAck::Accepted);
        return StartupLoopControl::Break;
    };

    let old_port = old_handle.port;
    remove_runtime_local_target(ctx.target_tx, &old_loaded_name, old_port);
    remove_dashboard_context_usage(ctx.dashboard_context_usage, &old_loaded_name, &old_handle)
        .await;
    old_handle.shutdown().await;
    ctx.survey_telemetry
        .record_unload(&state.survey_loaded_model);
    if let Some(cleanup) = state.split_cleanup.take() {
        stop_split_generation_cleanup(ctx.node, cleanup, event.generation.saturating_add(1)).await;
    }

    let launch_started = Instant::now();
    let reservation = match reserve_runtime_capacity_for_model(
        ctx.runtime_capacity_ledger,
        ctx.instance_id,
        &old_loaded_name,
        RuntimeCapacityTarget {
            compact_meta: ctx.compact_meta,
            pinned_gpu: ctx.pinned_gpu,
            device_override: ctx.device_override,
            cpu_onnx: ctx.cpu_onnx,
            node_capacity_bytes: local_capacity,
            host_ram_capacity_bytes: ctx.node.host_ram_capacity_bytes,
            cpu_onnx_capacity_bytes: ctx.node.cpu_onnx_capacity_bytes,
        },
        model_bytes,
    ) {
        Ok(reservation) => reservation,
        Err(err) => {
            let result = startup_handle_fallback_failure(
                ctx,
                &event,
                &old_loaded_name,
                launch_started,
                &err,
                &unavailable_stage_nodes,
            )
            .await;
            let _ = event.ack.send(SplitCoordinatorAck::Failed);
            return result;
        }
    };

    let start_result = start_runtime_local_model(
        LocalRuntimeModelStartSpec {
            node: ctx.node,
            mesh_config: ctx.config,
            config_model_id: ctx.config_model_id,
            runtime_profile: ctx.runtime_profile,
            model_path: ctx.model_path,
            preindexed_split_package: ctx.preindexed_split_package,
            model_bytes,
            mmproj_override: ctx.mmproj_path.map(PathBuf::as_path),
            ctx_size_override: ctx.ctx_size,
            pinned_gpu: ctx.pinned_gpu,
            device_override: ctx.device_override.map(str::to_string),
            capacity_budget_bytes: Some(reservation.capacity_budget_bytes()),
            cache_type_k_override: ctx.cache_type_k,
            cache_type_v_override: ctx.cache_type_v,
            n_batch_override: ctx.n_batch,
            n_ubatch_override: ctx.n_ubatch,
            flash_attention_override: ctx.flash_attention,
            parallel_override: ctx.parallel_override,
            local_source_required: ctx.local_source_required,
            split_topology_lock: None,
            placement: Default::default(),
            planning_profile: ctx.resource_planning_profile,
            openai_guardrail_policy: ctx.openai_guardrail_policy.clone(),
            skippy_telemetry: ctx.skippy_telemetry.clone(),
            survey_telemetry: ctx.survey_telemetry.clone(),
        },
        ctx.model_ref,
        // Split-fallback startup loads have no `LoadOperation` reservation
        // of their own (event-system-fixes deferral D2) -- degrade rather
        // than fabricate an uncorrelated root.
        None,
    )
    .await;

    let (next_loaded_name, next_handle, next_death_rx) = match start_result {
        Ok(result) => result,
        Err(err) => {
            drop(reservation);
            let result = startup_handle_fallback_failure(
                ctx,
                &event,
                &old_loaded_name,
                launch_started,
                &err,
                &unavailable_stage_nodes,
            )
            .await;
            let _ = event.ack.send(SplitCoordinatorAck::Failed);
            return result;
        }
    };

    state.capacity_reservation = Some(reservation);
    state.loaded_name = next_loaded_name;
    // The split generation was already serving. Register the replacement local
    // generation from Warming, just as for a split-to-split cutover.
    rearm_lifecycle_for_cutover(ctx.lifecycle).await;
    let payload = startup_register_loaded_runtime(ctx, &state.loaded_name, &next_handle).await;
    if let Some(cs) = ctx.console_state {
        cs.upsert_local_process(payload).await;
        cs.update(true, true).await;
    }
    state.survey_loaded_model = ctx.survey_telemetry.model(startup_fallback_survey_spec(
        ctx,
        &state.loaded_name,
        Some(&next_handle.backend),
        Some(next_handle.context_length),
    ));
    ctx.survey_telemetry
        .record_launch_success(&state.survey_loaded_model, launch_started.elapsed());
    refresh_dashboard_context_usage(
        ctx.dashboard_context_usage,
        &state.loaded_name,
        &next_handle,
    )
    .await;
    publish_runtime_llama_slots(
        ctx.runtime_data_producer,
        &state.loaded_name,
        Some(ctx.instance_id),
        &next_handle,
    );
    let new_port = next_handle.port;
    let new_context_length = next_handle.context_length;
    state.handle = Some(next_handle);
    state.death_rx = next_death_rx;
    // Keep listening: the coordinator asks for a split relaunch once the
    // lost peers are back.
    let _ = event.ack.send(SplitCoordinatorAck::Accepted);
    let _ = emit_event(OutputEvent::Warning {
        message: format!(
            "Split runtime topology '{}' lost required stage peer(s); recovered model '{}' locally",
            event.topology_id, state.loaded_name
        ),
        context: Some(format!(
            "reason={} generation={} run_id={} topology_withdrawn={} unavailable_stage_nodes=[{}] previous_port={} new_port={} new_ctx={}",
            event.reason,
            event.generation,
            event.run_id,
            withdrew_topology,
            unavailable_stage_nodes,
            old_port,
            new_port,
            new_context_length
        )),
    });
    StartupLoopControl::Continue
}

pub(in crate::runtime) async fn startup_handle_replace_event(
    ctx: &StartupLoopContext<'_>,
    state: &mut StartupLoopState,
    event: local::SplitCoordinatorReplaceEvent,
) -> StartupLoopControl {
    let mut next = event.loaded;
    let old_loaded_name = state.loaded_name.clone();
    let Some(old_handle) = state.handle.take() else {
        let _ = event.ack.send(SplitCoordinatorAck::Accepted);
        return StartupLoopControl::Break;
    };

    let old_port = old_handle.port;
    let old_context_length = old_handle.context_length;
    remove_runtime_local_target(ctx.target_tx, &old_loaded_name, old_port);
    add_runtime_local_target(ctx.target_tx, &next.loaded_name, next.handle.port);
    if old_loaded_name != next.loaded_name
        && startup_unregister_runtime_instance(ctx, &old_loaded_name).await
    {
        publish_runtime_llama_unavailable(
            ctx.runtime_data_producer,
            &old_loaded_name,
            Some(ctx.instance_id),
        );
    }
    rearm_lifecycle_for_cutover(ctx.lifecycle).await;
    let payload = startup_register_loaded_runtime(ctx, &next.loaded_name, &next.handle).await;
    if let Some(cs) = ctx.console_state {
        cs.upsert_local_process(payload).await;
        cs.update(true, true).await;
    }
    remove_dashboard_context_usage(ctx.dashboard_context_usage, &old_loaded_name, &old_handle)
        .await;
    ctx.survey_telemetry
        .record_unload(&state.survey_loaded_model);
    state.loaded_name = next.loaded_name;
    state.survey_loaded_model = ctx.survey_telemetry.model(survey::SurveyModelSpec {
        model: &state.loaded_name,
        configured_model_selector: ctx.config_model_id,
        model_path: Some(ctx.model_path),
        launch_kind: ctx.launch_kind,
        pinned_gpu: ctx.pinned_gpu,
        backend: Some(&next.handle.backend),
        context_length: Some(u64::from(next.handle.context_length)),
    });
    ctx.survey_telemetry
        .record_launch_success(&state.survey_loaded_model, Duration::from_secs(0));
    refresh_dashboard_context_usage(
        ctx.dashboard_context_usage,
        &state.loaded_name,
        &next.handle,
    )
    .await;
    publish_runtime_llama_slots(
        ctx.runtime_data_producer,
        &state.loaded_name,
        Some(ctx.instance_id),
        &next.handle,
    );
    let new_port = next.handle.port;
    let new_context_length = next.handle.context_length;
    state.death_rx = next.death_rx;
    state.split_cleanup = next.cleanup.take();
    state.handle = Some(next.handle);
    let _ = event.ack.send(SplitCoordinatorAck::Accepted);
    old_handle.shutdown().await;
    drop(state.capacity_reservation.take());
    let _ = emit_event(OutputEvent::Info {
        message: format!(
            "Split runtime cut over model '{}' from :{} to :{}",
            state.loaded_name, old_port, new_port
        ),
        context: Some(format!(
            "reason={} generation={} previous_ctx={} new_ctx={}",
            event.reason, event.generation, old_context_length, new_context_length
        )),
    });
    StartupLoopControl::Continue
}

async fn startup_handle_drain_event(
    ctx: &StartupLoopContext<'_>,
    state: &StartupLoopState,
    event: local::SplitCoordinatorDrainEvent,
) -> StartupLoopControl {
    let reason = event.reason;
    let answer = local::answer_drain(ctx.lifecycle, event).await;
    log_drain_answer(&state.loaded_name, reason, answer);
    StartupLoopControl::Continue
}

fn log_drain_answer(model: &str, reason: &'static str, answer: local::DrainAnswer) {
    match answer {
        local::DrainAnswer::Draining => tracing::info!(
            model,
            reason,
            "split runtime draining for a planned cutover; new requests are turned away until it completes"
        ),
        local::DrainAnswer::Refused(error) => tracing::warn!(
            model,
            reason,
            %error,
            "split runtime could not enter draining for a planned cutover"
        ),
        local::DrainAnswer::Abandoned => log_abandoned_drain(model, reason),
    }
}

fn log_abandoned_drain(model: &str, reason: &'static str) {
    tracing::warn!(
        model,
        reason,
        "drain request arrived after the coordinator stopped waiting; split runtime keeps serving"
    );
}

pub(in crate::runtime) async fn startup_handle_split_event(
    ctx: &StartupLoopContext<'_>,
    state: &mut StartupLoopState,
    event: SplitCoordinatorEvent,
    local_capacity: u64,
    model_bytes: u64,
) -> StartupLoopControl {
    match event {
        SplitCoordinatorEvent::Drain(event) => startup_handle_drain_event(ctx, state, event).await,
        SplitCoordinatorEvent::Replace(event) => {
            startup_handle_replace_event(ctx, state, *event).await
        }
        SplitCoordinatorEvent::LocalFallback(event) => {
            startup_handle_local_fallback_event(ctx, state, event, local_capacity, model_bytes)
                .await
        }
        SplitCoordinatorEvent::Withdraw(event) => {
            let unavailable_stage_nodes =
                startup_split_unavailable_stage_nodes(&event.unavailable_stage_nodes);
            let withdrew_topology = ctx
                .node
                .withdraw_stage_topology(&event.topology_id, &event.run_id)
                .await;
            let _ = emit_event(OutputEvent::Warning {
                message: format!(
                    "Split runtime topology '{}' lost required stage peer(s); withdrawing model '{}' and waiting for peers to relaunch",
                    event.topology_id, state.loaded_name
                ),
                context: Some(format!(
                    "reason={} generation={} run_id={} topology_withdrawn={} unavailable_stage_nodes=[{}]",
                    event.reason,
                    event.generation,
                    event.run_id,
                    withdrew_topology,
                    unavailable_stage_nodes
                )),
            });
            let _ = event.ack.send(SplitCoordinatorAck::Accepted);
            StartupLoopControl::RelaunchSplit
        }
        SplitCoordinatorEvent::ReturnToSplit(event) => {
            let _ = emit_event(OutputEvent::Info {
                message: format!(
                    "Split peers for model '{}' are back; relaunching the split",
                    state.loaded_name
                ),
                context: Some(format!("reason={}", event.reason)),
            });
            StartupLoopControl::ReturnToSplit(event.ack)
        }
    }
}

pub(in crate::runtime) async fn startup_shutdown_local_model_loop(
    ctx: &StartupLoopContext<'_>,
    state: &mut StartupLoopState,
    coordinator_task: &mut Option<tokio::task::JoinHandle<()>>,
) {
    if let Some(task) = coordinator_task.take() {
        task.abort();
        let _ = task.await;
    }
    ctx.node
        .release_host_role(mesh::HostRoleClaim::LocalModel)
        .await;
    if !state.survey_exited_unexpectedly {
        ctx.survey_telemetry
            .record_unload(&state.survey_loaded_model);
    }
    let Some(handle) = state.handle.take() else {
        drop(state.capacity_reservation.take());
        return;
    };
    let port = handle.port;
    remove_runtime_local_target(ctx.target_tx, &state.loaded_name, port);
    if startup_unregister_runtime_instance(ctx, &state.loaded_name).await {
        publish_runtime_llama_unavailable(
            ctx.runtime_data_producer,
            &state.loaded_name,
            Some(ctx.instance_id),
        );
    }
    let shutting_down_payload = runtime_process_payload_with_status(
        &state.loaded_name,
        Some(ctx.instance_id),
        &handle,
        "shutting down",
    );
    upsert_dashboard_process(ctx.dashboard_processes, shutting_down_payload.clone()).await;
    if let Some(cs) = ctx.console_state {
        cs.upsert_local_process(shutting_down_payload).await;
    }
    remove_dashboard_context_usage(ctx.dashboard_context_usage, &state.loaded_name, &handle).await;
    handle.shutdown().await;
    drop(state.capacity_reservation.take());
    if let Some(cleanup) = state.split_cleanup.take() {
        stop_split_generation_cleanup(ctx.node, cleanup, u64::MAX).await;
    }
    remove_dashboard_process(ctx.dashboard_processes, ctx.instance_id).await;
    if let Some(cs) = ctx.console_state {
        cs.remove_local_process(ctx.instance_id).await;
        cs.update(false, false).await;
    }
    let _ = emit_event(OutputEvent::Info {
        message: format!(
            "Stopped startup model '{}' from :{}",
            state.loaded_name, port
        ),
        context: None,
    });
}

pub(in crate::runtime) async fn startup_local_model_loop(params: StartupLocalModelTask) {
    let runtime_data_producer =
        runtime_data_producer_for_console(params.console_state.as_ref()).await;
    // Task 9: a cold-start `--model` load is still a load. Reserved before
    // any inspection/launch work begins, and skipped entirely for
    // `--split` (split startup is Task 10's stage-topology domain, not
    // this task's single-node model-loading family).
    let mut load_op = (!params.split).then(|| LoadOperation::begin(&params.model_ref));
    let Some((prepared, mut load_started)) = run_startup_load_attempt(
        || record_startup_load_started(&params),
        || prepare_startup_local_model_task(&params),
        |load_started| {
            record_startup_task_failure(&params, "model inspection failed", load_started)
        },
    )
    .await
    else {
        if let Some(load_op) = load_op.take() {
            load_op.load_failed(&params.model_ref);
        }
        return;
    };
    let mut stop_rx = params.stop_rx.clone();
    let mut first_attempt = true;
    let mut pending_return: Option<PendingSplitReturn> = None;
    loop {
        let restore_local_on_split_failure = pending_return.is_some();
        reset_startup_lifecycle(&params.lifecycle).await;
        if !first_attempt {
            load_started = record_startup_load_started(&params);
        }
        first_attempt = false;
        let Some((launch_handles, launch_started)) = launch_startup_local_model_task(
            &params,
            &mut stop_rx,
            &prepared,
            restore_local_on_split_failure,
        )
        .await
        else {
            if let Some(pending) = pending_return.take() {
                let Some(pending) = pending
                    .wait_to_retry(&params.model_name, &mut stop_rx)
                    .await
                else {
                    // A stop requested while waiting to return to the split is
                    // the stop the user asked for, not a failed launch.
                    return;
                };
                pending_return = Some(pending);
                continue;
            }
            if let Some(load_op) = load_op.take() {
                load_op.load_failed(&params.model_ref);
            }
            record_startup_task_failure(&params, "model launch failed", load_started).await;
            return;
        };
        let StartupLaunchHandles {
            loaded_name,
            handle,
            death_rx,
            split_cleanup,
            mut split_event_rx,
            mut coordinator_task,
            capacity_reservation,
        } = launch_handles;
        let mut launch_kind = prepared.launch_kind;
        if let Some(pending) = pending_return.take() {
            // A split start brings its own coordinator; a restored local
            // runtime has none and takes back the one that asked to return.
            if let Some(rearmed) = pending.settle(coordinator_task.is_some()) {
                coordinator_task = rearmed.coordinator_task;
                split_event_rx = rearmed.split_event_rx;
                // The split relaunch failed and the local fallback is back:
                // the survey records it as the fallback it is, as
                // `startup_fallback_survey_spec` does the first time.
                launch_kind = survey::SurveyLaunchKind::MoeFallback;
            }
        }
        params
            .lifecycle
            .lock()
            .await
            .transition_to(InstanceLifecycleState::Warming)
            .expect("managed runtime lifecycle loading to warming");

        let survey_loaded_model = params.survey_telemetry.model(survey::SurveyModelSpec {
            model: &loaded_name,
            configured_model_selector: params.config_model_id.as_deref(),
            model_path: Some(&params.model_path),
            launch_kind,
            pinned_gpu: params.pinned_gpu.as_ref(),
            backend: Some(&handle.backend),
            context_length: Some(u64::from(handle.context_length)),
        });
        params
            .survey_telemetry
            .record_launch_success(&survey_loaded_model, launch_started.elapsed());

        let ctx = startup_loop_context(
            &params,
            &prepared,
            runtime_data_producer.as_ref(),
            launch_kind,
        );
        publish_startup_local_model(
            &params,
            &ctx,
            &loaded_name,
            &handle,
            launch_started.elapsed(),
        )
        .await;
        // Native load already succeeded; Rust serving surfaces (routing,
        // instance registry, dashboard) were just registered above by
        // `publish_startup_local_model` -- resolve the loading terminal
        // and public availability together here, matching the ordering
        // `finish_runtime_model_load` uses for the mesh `--auto` path.
        if let Some(load_op) = load_op.take() {
            let availability = load_op.native_load_completed(&loaded_name);
            availability.model_available(&loaded_name);
        }

        let mut state = StartupLoopState {
            loaded_name,
            handle: Some(handle),
            death_rx,
            split_cleanup,
            split_event_rx,
            survey_loaded_model,
            capacity_reservation,
            survey_exited_unexpectedly: false,
        };
        let mut context_usage_tick =
            tokio::time::interval(DASHBOARD_CONTEXT_USAGE_REFRESH_INTERVAL);
        context_usage_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let outcome = startup_run_local_model_event_loop(
            &ctx,
            &mut state,
            StartupLoopEventContext {
                context_usage_tick: &mut context_usage_tick,
                stop_rx: &mut stop_rx,
                local_capacity: prepared.local_capacity,
                model_bytes: prepared.model_bytes,
            },
        )
        .await;

        pending_return = match startup_resolve_loop_outcome(
            outcome,
            &ctx,
            &mut state,
            &mut coordinator_task,
            &stop_rx,
            &params.model_name,
        )
        .await
        {
            StartupNextLaunch::End => return,
            StartupNextLaunch::Split => None,
            StartupNextLaunch::SplitOrLocal(pending) => Some(pending),
        };
    }
}

async fn prepare_startup_local_model_task(
    params: &StartupLocalModelTask,
) -> Option<StartupPreparedLaunch> {
    startup_prepare_launch(StartupPrepareLaunchContext {
        node: &params.node,
        pinned_gpu: params.pinned_gpu.as_ref(),
        device_override: params.device_override.as_deref(),
        model_path: &params.model_path,
        target_tx: &params.target_tx,
        model_name: &params.model_name,
        console_state: params.console_state.as_ref(),
        split: params.split,
        ctx_size: params.ctx_size,
        survey_launch_kind: params.survey_launch_kind,
    })
    .await
}

/// Re-arm a serving (or draining) instance's lifecycle for a generation
/// cutover: a fresh record walked up to `Warming`, so registering the new
/// generation can take it to `Serving`. In-flight requests of the previous
/// generation keep their own tracker, and `Draining` is otherwise one-way.
pub(in crate::runtime) async fn rearm_lifecycle_for_cutover(
    lifecycle: &Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>,
) {
    let mut record = lifecycle.lock().await;
    *record = InstanceLifecycleRecord::new(InstanceLifecycleState::Planned, 32);
    for next in [
        InstanceLifecycleState::Resolving,
        InstanceLifecycleState::Loading,
        InstanceLifecycleState::Warming,
    ] {
        record
            .transition_to(next)
            .expect("fresh lifecycle record walks planned to warming");
    }
}

async fn reset_startup_lifecycle(lifecycle: &Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>) {
    let mut record = lifecycle.lock().await;
    *record = InstanceLifecycleRecord::new(InstanceLifecycleState::Planned, 32);
    record
        .transition_to(InstanceLifecycleState::Resolving)
        .expect("managed runtime lifecycle planned to resolving");
    record
        .transition_to(InstanceLifecycleState::Loading)
        .expect("managed runtime lifecycle resolving to loading");
}

async fn launch_startup_local_model_task(
    params: &StartupLocalModelTask,
    stop_rx: &mut tokio::sync::watch::Receiver<bool>,
    prepared: &StartupPreparedLaunch,
    restore_local_on_split_failure: bool,
) -> Option<(StartupLaunchHandles, Instant)> {
    startup_launch_runtime(StartupLaunchRuntimeContext {
        node: &params.node,
        config: &params.config,
        target_tx: &params.target_tx,
        model_path: &params.model_path,
        model_ref: &params.model_ref,
        preindexed_split_package: params.preindexed_split_package.as_ref(),
        config_model_id: params.config_model_id.as_deref(),
        runtime_profile: &params.profile,
        model_name: &params.model_name,
        instance_id: &params.instance_id,
        mmproj_path: params.mmproj_path.as_ref(),
        ctx_size: params.ctx_size,
        pinned_gpu: params.pinned_gpu.as_ref(),
        device_override: prepared.device_override.clone(),
        compact_meta: prepared.compact_meta.as_ref(),
        cpu_onnx: prepared.cpu_onnx,
        runtime_capacity_ledger: &params.runtime_capacity_ledger,
        cache_type_k: params.cache_type_k.as_deref(),
        cache_type_v: params.cache_type_v.as_deref(),
        n_batch: params.n_batch,
        n_ubatch: params.n_ubatch,
        flash_attention: params.flash_attention,
        parallel_override: params.parallel_override,
        local_source_required: params.local_source_required,
        split_topology_lock: params.split_topology_lock.as_deref(),
        placement: params.placement,
        resource_planning_profile: params.resource_planning_profile,
        openai_guardrail_policy: params.openai_guardrail_policy.clone(),
        skippy_telemetry: &params.skippy_telemetry,
        survey_telemetry: &params.survey_telemetry,
        console_state: params.console_state.as_ref(),
        startup_load_gate: &params.startup_load_gate,
        stop_rx,
        local_capacity: prepared.local_capacity,
        model_bytes: prepared.model_bytes,
        runtime_plan: prepared.runtime_plan,
        launch_kind: prepared.launch_kind,
        restore_local_on_split_failure,
    })
    .await
}

fn startup_loop_context<'a>(
    params: &'a StartupLocalModelTask,
    prepared: &'a StartupPreparedLaunch,
    runtime_data_producer: Option<&'a crate::runtime_data::RuntimeDataProducer>,
    launch_kind: survey::SurveyLaunchKind,
) -> StartupLoopContext<'a> {
    StartupLoopContext {
        node: &params.node,
        config: &params.config,
        target_tx: &params.target_tx,
        model_path: &params.model_path,
        model_ref: &params.model_ref,
        preindexed_split_package: params.preindexed_split_package.as_ref(),
        config_model_id: params.config_model_id.as_deref(),
        runtime_profile: &params.profile,
        readiness_index: params.readiness_index,
        instance_id: &params.instance_id,
        primary_model_name: &params.primary_model_name,
        mmproj_path: params.mmproj_path.as_ref(),
        ctx_size: params.ctx_size,
        pinned_gpu: params.pinned_gpu.as_ref(),
        device_override: prepared.device_override.as_deref(),
        compact_meta: prepared.compact_meta.as_ref(),
        cpu_onnx: prepared.cpu_onnx,
        runtime_capacity_ledger: &params.runtime_capacity_ledger,
        cache_type_k: params.cache_type_k.as_deref(),
        cache_type_v: params.cache_type_v.as_deref(),
        n_batch: params.n_batch,
        n_ubatch: params.n_ubatch,
        flash_attention: params.flash_attention,
        parallel_override: params.parallel_override,
        local_source_required: params.local_source_required,
        resource_planning_profile: params.resource_planning_profile,
        openai_guardrail_policy: params.openai_guardrail_policy.clone(),
        skippy_telemetry: &params.skippy_telemetry,
        survey_telemetry: &params.survey_telemetry,
        launch_kind,
        dashboard_processes: &params.dashboard_processes,
        dashboard_context_usage: &params.dashboard_context_usage,
        runtime_instance_registry: &params.runtime_instance_registry,
        console_state: params.console_state.as_ref(),
        api_port: params.api_port,
        runtime_data_producer,
        lifecycle: &params.lifecycle,
        lifecycle_port: &params.lifecycle_port,
    }
}

async fn publish_startup_local_model(
    params: &StartupLocalModelTask,
    ctx: &StartupLoopContext<'_>,
    loaded_name: &str,
    handle: &LocalRuntimeModelHandle,
    load_duration: Duration,
) {
    startup_publish_loaded_runtime(
        ctx,
        loaded_name,
        handle,
        &params.startup_ready_reporter,
        load_duration,
    )
    .await;
    let response = api::RuntimeLoadResponse {
        model_ref: params.model_ref.clone(),
        model: loaded_name.to_string(),
        instance_id: params.instance_id.clone(),
        profile: params.profile.clone(),
        backend: Some(handle.backend.clone()),
        context_length: Some(handle.context_length),
    };
    let _ = params
        .runtime_event_tx
        .send(RuntimeEvent::StartupModelLoadFinished {
            model_ref: params.model_ref.clone(),
            profile: params.profile.clone(),
            result: Ok(response),
        });
    maybe_spawn_startup_interactive_handler(
        params.input_handler_enabled,
        loaded_name,
        &params.primary_model_name,
        &params.interactive_started,
        params.interactive_control_tx.clone(),
        params.interactive_console_state.clone(),
    );
}

async fn record_startup_task_failure(
    params: &StartupLocalModelTask,
    detail: &str,
    load_started: Instant,
) {
    record_startup_terminal_failure(
        &params.lifecycle,
        &params.startup_ready_reporter,
        &params.interactive_control_tx,
        &params.runtime_event_tx,
        &params.model_ref,
        &params.profile,
        &params.model_name,
        &params.instance_id,
        detail,
        load_started,
    )
    .await;
}

#[expect(
    clippy::too_many_arguments,
    reason = "terminal failure reporting explicitly updates lifecycle, reconciler, readiness, and fail-fast control sinks"
)]
async fn record_startup_terminal_failure(
    lifecycle: &Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>,
    reporter: &StartupReadyReporter,
    control_tx: &tokio::sync::mpsc::UnboundedSender<api::RuntimeControlRequest>,
    runtime_event_tx: &tokio::sync::mpsc::UnboundedSender<RuntimeEvent>,
    model_ref: &str,
    profile: &str,
    model_name: &str,
    instance_id: &str,
    detail: &str,
    load_started: Instant,
) {
    let mut record = lifecycle.lock().await;
    let transitioned_to_failure = if !record.state().is_terminal() {
        let _ = record.transition_to(InstanceLifecycleState::Failed);
        true
    } else {
        false
    };
    drop(record);

    if transitioned_to_failure {
        record_runtime_operational_event(RuntimeOperationalEvent::StartupFailed);
        record_runtime_operational_event_with_context(
            RuntimeOperationalEvent::ModelLoadFailed,
            runtime_model_audit_context(Some(model_name), instance_id)
                .outcome("failed")
                .duration_ms(u64::try_from(load_started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        );
    }

    let _ = runtime_event_tx.send(RuntimeEvent::StartupModelLoadFinished {
        model_ref: model_ref.to_string(),
        profile: profile.to_string(),
        result: Err(detail.to_string()),
    });
    if reporter.record_terminal_failure(model_name, detail) {
        let _ = control_tx.send(api::RuntimeControlRequest::Shutdown {
            source: "startup-fail-fast",
        });
    }
}

/// What the launch phase does after an event-loop pass.
enum StartupNextLaunch {
    /// End the model task.
    End,
    /// Loop back and wait for split participants.
    Split,
    /// Loop back to the split, restoring the local runtime if it cannot start.
    SplitOrLocal(PendingSplitReturn),
}

/// The local fallback's coordinator, kept alive across a return to the
/// split. It asked for the relaunch and waits on `ack`; once the launch phase
/// knows the outcome, [`PendingSplitReturn::settle`] either retires it (the
/// split started with its own coordinator) or hands it back to the restored
/// local runtime, which would otherwise have nothing watching for peers.
pub(in crate::runtime) struct PendingSplitReturn {
    pub(in crate::runtime) ack: tokio::sync::oneshot::Sender<SplitCoordinatorAck>,
    pub(in crate::runtime) coordinator_task: Option<tokio::task::JoinHandle<()>>,
    pub(in crate::runtime) split_event_rx:
        Option<tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>>,
}

/// What a settled return leaves for the next event-loop pass.
pub(in crate::runtime) struct SettledSplitReturn {
    pub(in crate::runtime) coordinator_task: Option<tokio::task::JoinHandle<()>>,
    pub(in crate::runtime) split_event_rx:
        Option<tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>>,
}

impl PendingSplitReturn {
    /// `split_started` is true when the relaunch brought up a split runtime,
    /// which comes with a coordinator of its own; the old one is retired.
    /// Otherwise the model is local again and the old coordinator, told the
    /// relaunch was declined, keeps watching and is returned for re-arming.
    pub(in crate::runtime) fn settle(self, split_started: bool) -> Option<SettledSplitReturn> {
        if split_started {
            if let Some(task) = self.coordinator_task {
                task.abort();
            }
            let _ = self.ack.send(SplitCoordinatorAck::Accepted);
            return None;
        }
        let _ = self.ack.send(SplitCoordinatorAck::Declined);
        Some(SettledSplitReturn {
            coordinator_task: self.coordinator_task,
            split_event_rx: self.split_event_rx,
        })
    }

    /// Neither the split nor the local model started, for instance because
    /// another model took the memory in between. The model was serving before
    /// the return, so the launch is tried again after a delay instead of
    /// leaving it offline. `None` when a stop ends the wait.
    async fn wait_to_retry(
        self,
        model_name: &str,
        stop_rx: &mut tokio::sync::watch::Receiver<bool>,
    ) -> Option<Self> {
        if !*stop_rx.borrow() {
            let _ = emit_event(OutputEvent::Warning {
                message: format!(
                    "Model '{model_name}' is offline: neither the split nor the local copy started; trying again in {}s",
                    SPLIT_STANDBY_RETRY_INTERVAL.as_secs()
                ),
                context: None,
            });
            tokio::select! {
                _ = tokio::time::sleep(SPLIT_STANDBY_RETRY_INTERVAL) => return Some(self),
                _ = stop_rx.changed() => {}
            }
        }
        self.abandon();
        None
    }

    /// The launch phase ended without serving: nothing is left to watch for.
    pub(in crate::runtime) fn abandon(self) {
        if let Some(task) = self.coordinator_task {
            task.abort();
        }
        let _ = self.ack.send(SplitCoordinatorAck::Failed);
    }
}

/// Handles the outcome of one event-loop pass.
async fn startup_resolve_loop_outcome(
    outcome: StartupLoopOutcome,
    ctx: &StartupLoopContext<'_>,
    state: &mut StartupLoopState,
    coordinator_task: &mut Option<tokio::task::JoinHandle<()>>,
    stop_rx: &tokio::sync::watch::Receiver<bool>,
    model_name: &str,
) -> StartupNextLaunch {
    match outcome {
        StartupLoopOutcome::Exit => {
            // A failed local fallback ends here; its coordinator must not
            // outlive the model task.
            if let Some(task) = coordinator_task.take() {
                task.abort();
            }
            StartupNextLaunch::End
        }
        StartupLoopOutcome::Shutdown => {
            startup_shutdown_local_model_loop(ctx, state, coordinator_task).await;
            StartupNextLaunch::End
        }
        StartupLoopOutcome::RelaunchSplit => {
            startup_shutdown_local_model_loop(ctx, state, coordinator_task).await;
            if *stop_rx.borrow() {
                return StartupNextLaunch::End;
            }
            let _ = emit_event(OutputEvent::Info {
                message: format!(
                    "Split model '{model_name}' withdrawn; waiting for eligible peers to relaunch"
                ),
                context: None,
            });
            StartupNextLaunch::Split
        }
        StartupLoopOutcome::ReturnToSplit(ack) => {
            // The coordinator asked for this relaunch and waits for its
            // outcome: keep it, and its events, out of the teardown.
            let pending = PendingSplitReturn {
                ack,
                coordinator_task: coordinator_task.take(),
                split_event_rx: state.split_event_rx.take(),
            };
            startup_shutdown_local_model_loop(ctx, state, &mut None).await;
            if *stop_rx.borrow() {
                pending.abandon();
                return StartupNextLaunch::End;
            }
            StartupNextLaunch::SplitOrLocal(pending)
        }
    }
}

pub(in crate::runtime) async fn startup_publish_loaded_runtime(
    ctx: &StartupLoopContext<'_>,
    loaded_name: &str,
    handle: &LocalRuntimeModelHandle,
    startup_ready_reporter: &StartupReadyReporter,
    load_duration: Duration,
) {
    let payload = startup_register_loaded_runtime(ctx, loaded_name, handle).await;
    ctx.node
        .claim_host_role(mesh::HostRoleClaim::LocalModel, ctx.api_port)
        .await;
    refresh_dashboard_context_usage(ctx.dashboard_context_usage, loaded_name, handle).await;
    publish_runtime_llama_slots(
        ctx.runtime_data_producer,
        loaded_name,
        Some(ctx.instance_id),
        handle,
    );
    if let Some(cs) = ctx.console_state {
        cs.upsert_local_process(payload).await;
        cs.update(true, true).await;
    }
    update_pi_models_json(loaded_name, ctx.api_port);
    startup_ready_reporter.mark_ready_and_maybe_emit(ctx.readiness_index, loaded_name);
    let _ = emit_event(OutputEvent::ModelReady {
        model: loaded_name.to_string(),
        internal_port: Some(handle.port),
        role: Some(handle.backend.clone()),
    });
    let _ = emit_event(OutputEvent::Info {
        message: format!("Startup-loaded model '{}' on :{}", loaded_name, handle.port),
        context: None,
    });
    record_runtime_operational_event_with_context(
        RuntimeOperationalEvent::ModelReady,
        runtime_model_audit_context(Some(loaded_name), ctx.instance_id)
            .outcome("ready")
            .duration_ms(u64::try_from(load_duration.as_millis()).unwrap_or(u64::MAX)),
    );
}

pub(in crate::runtime) async fn startup_run_local_model_event_loop(
    ctx: &StartupLoopContext<'_>,
    state: &mut StartupLoopState,
    event_ctx: StartupLoopEventContext<'_>,
) -> StartupLoopOutcome {
    let StartupLoopEventContext {
        context_usage_tick,
        stop_rx,
        local_capacity,
        model_bytes,
    } = event_ctx;
    loop {
        tokio::select! {
            _ = context_usage_tick.tick() => {
                if let Some(handle) = state.handle.as_ref() {
                    refresh_dashboard_context_usage(ctx.dashboard_context_usage, &state.loaded_name, handle).await;
                    publish_runtime_llama_slots(ctx.runtime_data_producer, &state.loaded_name, Some(ctx.instance_id), handle);
                }
            }
            _ = &mut state.death_rx => {
                state.survey_exited_unexpectedly = true;
                ctx.survey_telemetry.record_unexpected_exit(&state.survey_loaded_model);
                record_runtime_operational_event_with_context(
                    RuntimeOperationalEvent::ModelExited,
                    runtime_model_audit_context(Some(&state.loaded_name), ctx.instance_id)
                        .reason_code("runtime_process_exited")
                        .outcome("failed"),
                );
                let port = state.handle.as_ref().map(|handle| handle.port).unwrap_or_default();
                let _ = emit_event(OutputEvent::Warning {
                    message: format!("Startup model '{}' exited unexpectedly", state.loaded_name),
                    context: Some(format!("model={} port={port}", state.loaded_name)),
                });
                return StartupLoopOutcome::Shutdown;
            }
            event = async {
                if let Some(rx) = state.split_event_rx.as_mut() {
                    rx.recv().await
                } else {
                    std::future::pending().await
                }
            } => {
                let Some(event) = event else {
                    state.split_event_rx = None;
                    continue;
                };
                match startup_handle_split_event(ctx, state, event, local_capacity, model_bytes).await {
                    StartupLoopControl::Continue => continue,
                    StartupLoopControl::Break => return StartupLoopOutcome::Shutdown,
                    StartupLoopControl::Return => return StartupLoopOutcome::Exit,
                    StartupLoopControl::RelaunchSplit => return StartupLoopOutcome::RelaunchSplit,
                    StartupLoopControl::ReturnToSplit(ack) => {
                        return StartupLoopOutcome::ReturnToSplit(ack);
                    }
                }
            }
            res = stop_rx.changed() => {
                let _ = res;
                return StartupLoopOutcome::Shutdown;
            }
        }
    }
}

#[cfg(test)]
mod pending_split_return_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Stands in for a fallen-back coordinator: asks to return to the split
    /// and, while the relaunch is declined, keeps watching and asks again.
    /// Counts its requests.
    fn fake_fallback_coordinator(
        event_tx: tokio::sync::mpsc::Sender<SplitCoordinatorEvent>,
        requests: Arc<AtomicU32>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            loop {
                requests.fetch_add(1, Ordering::SeqCst);
                let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
                let event = SplitCoordinatorEvent::ReturnToSplit(
                    crate::runtime::local_split::SplitCoordinatorReturnEvent {
                        reason: "membership_changed",
                        ack: ack_tx,
                    },
                );
                if event_tx.send(event).await.is_err() {
                    return;
                }
                if !matches!(ack_rx.await, Ok(SplitCoordinatorAck::Declined)) {
                    return;
                }
            }
        })
    }

    async fn next_return_ack(
        rx: &mut tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>,
    ) -> tokio::sync::oneshot::Sender<SplitCoordinatorAck> {
        match rx.recv().await {
            Some(SplitCoordinatorEvent::ReturnToSplit(event)) => event.ack,
            _ => panic!("expected a return-to-split request"),
        }
    }

    #[tokio::test]
    async fn a_failed_relaunch_rearms_the_coordinator_for_a_second_recovery() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests.clone());

        // First return: the split does not start, the model is local again.
        let mut event_rx = event_rx;
        let ack = next_return_ack(&mut event_rx).await;
        let rearmed = PendingSplitReturn {
            ack,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        }
        .settle(false)
        .expect("a restored local runtime takes the coordinator back");
        let task = rearmed.coordinator_task.expect("coordinator kept");
        let mut event_rx = rearmed.split_event_rx.expect("its events are rewired");

        // Peers are healthy later: the same coordinator asks again through
        // the rewired channel, and this time the split starts.
        let ack = next_return_ack(&mut event_rx).await;
        assert!(!task.is_finished(), "the coordinator kept watching");
        assert_eq!(requests.load(Ordering::SeqCst), 2);
        let settled = PendingSplitReturn {
            ack,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        }
        .settle(true);
        assert!(settled.is_none(), "the old coordinator is retired");
    }

    /// The relaunch failed and so did the local reload: the return is kept for
    /// another try, with its coordinator still waiting for the outcome.
    #[tokio::test(start_paused = true)]
    async fn a_return_that_restored_nothing_is_tried_again_after_a_delay() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests.clone());
        let pending = PendingSplitReturn {
            ack: next_return_ack(&mut event_rx).await,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        };
        let (_stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);

        let failed_at = tokio::time::Instant::now();
        let pending = pending
            .wait_to_retry("model-a", &mut stop_rx)
            .await
            .expect("the launch is tried again");
        assert!(failed_at.elapsed() >= SPLIT_STANDBY_RETRY_INTERVAL);

        // This try restores the local model: the coordinator watches again.
        let mut rearmed = pending.settle(false).expect("coordinator handed back");
        let mut event_rx = rearmed.split_event_rx.take().expect("its events");
        let _ack = next_return_ack(&mut event_rx).await;
        assert_eq!(requests.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_ends_the_wait_to_retry_a_return() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests);
        let pending = PendingSplitReturn {
            ack: next_return_ack(&mut event_rx).await,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        };
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        let failed_at = tokio::time::Instant::now();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let _ = stop_tx.send(true);
        });

        let retried = pending.wait_to_retry("model-a", &mut stop_rx).await;
        assert!(retried.is_none());
        assert!(failed_at.elapsed() < SPLIT_STANDBY_RETRY_INTERVAL);
    }

    #[tokio::test]
    async fn an_abandoned_return_stops_the_coordinator() {
        let requests = Arc::new(AtomicU32::new(0));
        let (event_tx, mut event_rx) = tokio::sync::mpsc::channel(4);
        let task = fake_fallback_coordinator(event_tx, requests.clone());
        let ack = next_return_ack(&mut event_rx).await;
        PendingSplitReturn {
            ack,
            coordinator_task: Some(task),
            split_event_rx: Some(event_rx),
        }
        .abandon();
        tokio::task::yield_now().await;
        assert_eq!(requests.load(Ordering::SeqCst), 1, "no second request");
    }
}
