use super::model_lifecycle::runtime_model_audit_context;
use super::split_start_diagnostics::{
    StandbyStallTracker, clear_split_start_warnings, report_split_start_failed,
};
use super::startup_retry::{is_retryable_split_start_failure, next_split_stage_went_away};
use super::status::current_time_unix_ms;
use super::status::single_quote_shell_arg;
use super::{
    DASHBOARD_CONTEXT_USAGE_REFRESH_INTERVAL, DashboardContextUsage, InitialPromptMode,
    InstanceLifecycleRecord, InstanceLifecycleState, LocalRuntimeModelHandle,
    LocalRuntimeModelStartSpec, OpenAiGuardrailPolicyHandle, RuntimeCapacityLedger,
    RuntimeCapacityPool, RuntimeCapacityReservation, RuntimeCapacityTarget,
    RuntimeInstanceRegistry, RuntimeModelRegistration, RuntimeModelSizing, RuntimeOperationalEvent,
    RuntimeResourcePlanningProfile, SPLIT_STANDBY_RETRY_INTERVAL, SplitCoordinatorAck,
    SplitCoordinatorEvent, SplitRuntimeReason, SplitRuntimeStart, StartupPinnedGpuTarget,
    StartupRuntimePlan, add_runtime_local_target, local_process_payload,
    publish_runtime_llama_slots, publish_runtime_llama_unavailable,
    record_runtime_operational_event, record_runtime_operational_event_with_context,
    refresh_dashboard_context_usage, register_runtime_instance, remove_dashboard_context_usage,
    remove_dashboard_process, remove_runtime_local_target, reserve_runtime_capacity_for_model,
    runtime_capacity_for_model, runtime_model_required_bytes, runtime_model_sizing,
    runtime_process_payload_with_status, start_runtime_local_model, start_runtime_split_model,
    startup_runtime_plan, stop_split_generation_cleanup, unregister_runtime_instance,
    update_pi_models_json, upsert_dashboard_process,
};
use crate::api;
use crate::inference::{election, skippy};
use crate::mesh;
use crate::plugin;
use crate::runtime::interactive;
use crate::runtime::local;
use crate::runtime::survey;
use anyhow::Context;
use mesh_llm_events::{OutputEvent, emit_event, output_sink, schedule_ready_prompt};
use skippy_protocol::FlashAttentionType;
use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU16, Ordering},
};
use std::time::{Duration, Instant};

mod return_to_split;
mod stage_release;
mod startup_loop;
use return_to_split::{
    PendingSplitReturn, check_standby_limit, split_retry_wait, stage_assigned_by, standby_gives_up,
};
use stage_release::release_split_stage;
pub(super) use startup_loop::*;

pub(super) type BootstrapProxyStopTx = tokio::sync::mpsc::Sender<
    tokio::sync::oneshot::Sender<crate::network::openai::accept::IngressListener>,
>;

pub(super) struct StartupLaunchHandles {
    pub(super) loaded_name: String,
    pub(super) handle: LocalRuntimeModelHandle,
    pub(super) death_rx: tokio::sync::oneshot::Receiver<()>,
    pub(super) split_cleanup: Option<local::SplitGenerationCleanup>,
    pub(super) split_event_rx: Option<tokio::sync::mpsc::Receiver<SplitCoordinatorEvent>>,
    pub(super) coordinator_task: Option<tokio::task::JoinHandle<()>>,
    pub(super) capacity_reservation: Option<RuntimeCapacityReservation>,
}

pub(super) struct StartupLocalModelTask {
    pub(super) node: mesh::Node,
    pub(super) config: plugin::MeshConfig,
    pub(super) target_tx: Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    pub(super) model_path: PathBuf,
    pub(super) model_ref: String,
    pub(super) preindexed_split_package: Option<skippy::SkippyPackageIdentity>,
    pub(super) config_model_id: Option<String>,
    pub(super) readiness_index: usize,
    pub(super) profile: String,
    pub(super) model_name: String,
    pub(super) instance_id: String,
    pub(super) primary_model_name: String,
    pub(super) mmproj_path: Option<PathBuf>,
    pub(super) ctx_size: Option<u32>,
    pub(super) pinned_gpu: Option<StartupPinnedGpuTarget>,
    pub(super) device_override: Option<String>,
    pub(super) runtime_capacity_ledger: RuntimeCapacityLedger,
    pub(super) cache_type_k: Option<String>,
    pub(super) cache_type_v: Option<String>,
    pub(super) n_batch: Option<u32>,
    pub(super) n_ubatch: Option<u32>,
    pub(super) flash_attention: FlashAttentionType,
    pub(super) parallel_override: Option<usize>,
    pub(super) local_source_required: bool,
    pub(super) split_topology_lock: Option<PathBuf>,
    pub(super) placement: super::split_planning::SplitPlacementPolicy,
    pub(super) resource_planning_profile: RuntimeResourcePlanningProfile,
    pub(super) openai_guardrail_policy: OpenAiGuardrailPolicyHandle,
    pub(super) split: bool,
    pub(super) skippy_telemetry: skippy::SkippyTelemetryOptions,
    pub(super) survey_telemetry: survey::SurveyTelemetry,
    pub(super) survey_launch_kind: survey::SurveyLaunchKind,
    pub(super) stop_rx: tokio::sync::watch::Receiver<bool>,
    pub(super) dashboard_processes: Arc<tokio::sync::Mutex<Vec<api::RuntimeProcessPayload>>>,
    pub(super) dashboard_context_usage: DashboardContextUsage,
    pub(super) runtime_instance_registry: RuntimeInstanceRegistry,
    pub(super) console_state: Option<api::MeshApi>,
    pub(super) api_port: u16,
    pub(super) startup_ready_reporter: StartupReadyReporter,
    pub(super) runtime_event_tx: tokio::sync::mpsc::UnboundedSender<super::RuntimeEvent>,
    pub(super) startup_load_gate: Arc<tokio::sync::Mutex<()>>,
    pub(super) input_handler_enabled: bool,
    pub(super) interactive_started: Arc<AtomicBool>,
    pub(super) interactive_control_tx:
        tokio::sync::mpsc::UnboundedSender<api::RuntimeControlRequest>,
    pub(super) interactive_console_state: Option<api::MeshApi>,
    pub(super) lifecycle: Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>,
    pub(super) lifecycle_port: Arc<AtomicU16>,
}

pub(super) struct StartupLaunchFailureContext<'a> {
    pub(super) target_tx: &'a Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    pub(super) console_state: Option<&'a api::MeshApi>,
    pub(super) survey_telemetry: &'a survey::SurveyTelemetry,
}

pub(super) struct StartupSplitRuntimeLoopParams<'a, F, G>
where
    F: Fn() -> LocalRuntimeModelStartSpec<'a>,
    G: Fn() -> survey::SurveyModelSpec<'a> + Copy,
{
    make_start_spec: F,
    instance_id: &'a str,
    model_ref: &'a str,
    model_name: &'a str,
    local_capacity: u64,
    model_bytes: u64,
    node: &'a mesh::Node,
    startup_load_gate: &'a Arc<tokio::sync::Mutex<()>>,
    stop_rx: &'a mut tokio::sync::watch::Receiver<bool>,
    launch_failure: StartupLaunchFailureContext<'a>,
    make_survey_spec: G,
    announce_capacity_fallback: bool,
    /// `runtime.startup_failure_policy = "fail_fast"`: a launch that cannot
    /// find a first peer fails instead of waiting for one.
    fail_fast: bool,
    /// What `gpu.host_ram_offload = true` would add to this node's local fit
    /// budget. Zero when it is already on or cannot change anything here, in
    /// which case the capacity fallback does not name the setting.
    host_ram_offload_gain_bytes: u64,
    /// Hand the first start failure back instead of waiting or giving up, so
    /// the caller can restore the local runtime this split replaced.
    restore_local_on_failure: bool,
}

pub(super) struct StartupLocalRuntimeOnceParams<'a, F>
where
    F: Fn() -> survey::SurveyModelSpec<'a>,
{
    make_start_spec: LocalRuntimeModelStartSpec<'a>,
    runtime_capacity_ledger: &'a RuntimeCapacityLedger,
    instance_id: &'a str,
    model_name: &'a str,
    pinned_gpu: Option<&'a StartupPinnedGpuTarget>,
    device_override: Option<&'a str>,
    compact_meta: Option<&'a crate::models::gguf::GgufCompactMeta>,
    cpu_onnx: bool,
    local_capacity: u64,
    host_ram_capacity_bytes: u64,
    cpu_onnx_capacity_bytes: u64,
    model_bytes: u64,
    startup_load_gate: &'a Arc<tokio::sync::Mutex<()>>,
    launch_failure: StartupLaunchFailureContext<'a>,
    make_survey_spec: F,
    model_ref: &'a str,
}

pub(super) struct PreparedRuntimeStartup {
    pub(super) startup_specs: Vec<super::StartupModelSpec>,
    pub(super) requested_model_names: Vec<String>,
    pub(super) bin_dir: PathBuf,
}

pub(super) struct RunAutoJoinOutcome {
    pub(super) joined: bool,
    pub(super) last_join_error: Option<String>,
    pub(super) successful_join: Option<(String, Option<String>)>,
}

pub(super) struct ShutdownRuntimeLoadedModelsContext<'a> {
    pub(super) survey_telemetry: &'a survey::SurveyTelemetry,
    pub(super) dashboard_processes: &'a Arc<tokio::sync::Mutex<Vec<api::RuntimeProcessPayload>>>,
    pub(super) console_state: Option<&'a api::MeshApi>,
    pub(super) target_tx: &'a Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    pub(super) runtime_instance_registry: &'a RuntimeInstanceRegistry,
    pub(super) node: &'a mesh::Node,
    pub(super) runtime_data_producer: Option<&'a crate::runtime_data::RuntimeDataProducer>,
    pub(super) dashboard_context_usage: &'a DashboardContextUsage,
}

pub(super) async fn startup_reset_model_target(
    target_tx: &Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    model_name: &str,
    console_state: Option<&api::MeshApi>,
) {
    update_startup_target(target_tx, model_name, election::InferenceTarget::None);
    if let Some(cs) = console_state {
        cs.update(false, false).await;
    }
}

pub(super) async fn startup_emit_model_inspection_failure(
    target_tx: &Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    model_name: &str,
    err: &anyhow::Error,
    console_state: Option<&api::MeshApi>,
) {
    let _ = emit_event(OutputEvent::Error {
        message: format!("Failed to inspect model {model_name}: {err:#}"),
        context: Some(format!("model={model_name}")),
    });
    startup_reset_model_target(target_tx, model_name, console_state).await;
}

pub(super) async fn startup_emit_launch_failure(
    survey_telemetry: &survey::SurveyTelemetry,
    survey_spec: survey::SurveyModelSpec<'_>,
    launch_started: Instant,
    err: anyhow::Error,
    target_tx: &Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    model_name: &str,
    console_state: Option<&api::MeshApi>,
) {
    survey_telemetry.record_launch_failure(
        survey_spec,
        launch_started.elapsed(),
        survey::classify_launch_failure(&err),
    );
    let _ = emit_event(OutputEvent::Error {
        message: format!("Failed to start model {model_name}: {err:#}"),
        context: Some(format!("model={model_name}")),
    });
    startup_reset_model_target(target_tx, model_name, console_state).await;
}

pub(super) async fn startup_start_split_runtime_loop<'a, F, G>(
    params: StartupSplitRuntimeLoopParams<'a, F, G>,
) -> anyhow::Result<Option<(StartupLaunchHandles, Instant)>>
where
    F: Fn() -> LocalRuntimeModelStartSpec<'a>,
    G: Fn() -> survey::SurveyModelSpec<'a> + Copy,
{
    let StartupSplitRuntimeLoopParams {
        make_start_spec,
        instance_id,
        model_ref,
        model_name,
        local_capacity,
        model_bytes,
        node,
        startup_load_gate,
        stop_rx,
        launch_failure,
        make_survey_spec,
        announce_capacity_fallback,
        fail_fast,
        host_ram_offload_gain_bytes,
        restore_local_on_failure,
    } = params;
    let StartupLaunchFailureContext {
        target_tx,
        console_state,
        survey_telemetry,
    } = launch_failure;

    if announce_capacity_fallback {
        let required_bytes = runtime_model_required_bytes(model_bytes);
        let offload_hint =
            host_ram_offload_hint(required_bytes, local_capacity, host_ram_offload_gain_bytes);
        let _ = emit_event(OutputEvent::Info {
            message: format!(
                "Model {model_name} exceeds local runtime capacity; attempting split runtime{offload_hint}"
            ),
            context: Some(format!(
                "model={model_name} local_capacity_gb={:.1} required_capacity_gb={:.1} model_size_gb={:.1}",
                local_capacity as f64 / 1e9,
                required_bytes as f64 / 1e9,
                model_bytes as f64 / 1e9
            )),
        });
    }

    let mut peer_rx = node.peer_change_rx.clone();
    let mut asked_for_peers = false;
    let mut standby_since = None;
    let mut standby_coordinator = None;
    // Dropped on every return below, which clears a raised stall warning.
    let mut standby_stall = StandbyStallTracker::new(instance_id, model_ref, model_name);
    loop {
        // The wait below wakes at the standby deadline: give up before
        // another attempt (and its election delay) runs past it.
        check_standby_limit(
            node,
            model_ref,
            restore_local_on_failure,
            standby_since.zip(standby_coordinator),
        )
        .await?;
        let startup_load_guard = startup_load_gate.lock().await;
        let launch_started = Instant::now();
        match start_runtime_split_model(make_start_spec(), model_ref).await {
            Ok(SplitRuntimeStart::Started(loaded)) => {
                drop(startup_load_guard);
                clear_split_start_warnings(instance_id, model_ref);
                let mut loaded = *loaded;
                return Ok(Some((
                    StartupLaunchHandles {
                        loaded_name: loaded.loaded_name,
                        handle: loaded.handle,
                        death_rx: loaded.death_rx,
                        split_cleanup: loaded.cleanup.take(),
                        split_event_rx: loaded.coordinator_rx.take(),
                        coordinator_task: loaded.coordinator_task.take(),
                        capacity_reservation: None,
                    },
                    launch_started,
                )));
            }
            Ok(SplitRuntimeStart::Standby { coordinator }) => {
                drop(startup_load_guard);
                announce_split_standby(
                    coordinator,
                    model_ref,
                    target_tx,
                    model_name,
                    console_state,
                )
                .await;
                standby_stall.record_round(node, coordinator).await;
                standby_since.get_or_insert(Instant::now());
                standby_coordinator = Some(coordinator);
                check_standby_limit(
                    node,
                    model_ref,
                    restore_local_on_failure,
                    standby_since.zip(standby_coordinator),
                )
                .await?;
            }
            Err(err) if restore_local_on_failure => {
                drop(startup_load_guard);
                // A start superseded by another coordinator can leave this
                // node running that coordinator's stage: a full local copy
                // beside it may not fit. Stand by while any stage of the
                // model runs here, or while that is unknown.
                if standby_gives_up(stage_assigned_by(node, model_ref, None).await) {
                    return Err(err);
                }
                let _ = emit_event(OutputEvent::Info {
                    message: format!(
                        "Split relaunch failed but this node runs a stage of model '{model_name}'; standing by instead of loading it locally"
                    ),
                    context: Some(format!("error={err:#}")),
                });
                standby_stall.lose_coordinator();
            }
            Err(err) => {
                drop(startup_load_guard);
                let fallback = CapacityFallback {
                    announced: announce_capacity_fallback,
                    fail_fast,
                    model_name,
                    required_bytes: runtime_model_required_bytes(model_bytes),
                    local_capacity_bytes: local_capacity,
                    host_ram_offload_gain_bytes,
                };
                match split_start_retry_decision(node, err, &fallback).await {
                    SplitStartRetry::Wait(err_msg) => {
                        standby_stall.lose_coordinator();
                        asked_for_peers = false;
                        let _ = emit_event(OutputEvent::Info {
                            message: format!("Split waiting to retry: {err_msg}"),
                            context: Some(format!("model={model_name}")),
                        });
                    }
                    SplitStartRetry::WaitForPeers(message) => {
                        standby_stall.lose_coordinator();
                        ask_for_split_peers(&mut asked_for_peers, message, model_name);
                    }
                    SplitStartRetry::Stop(err) => {
                        let config_model_id = make_start_spec().config_model_id;
                        report_split_start_failed(
                            instance_id,
                            model_ref,
                            &[model_name, config_model_id.unwrap_or_default()],
                            &format!("{err:#}"),
                        );
                        startup_emit_launch_failure(
                            survey_telemetry,
                            make_survey_spec(),
                            launch_started,
                            err,
                            target_tx,
                            model_name,
                            console_state,
                        )
                        .await;
                        return Ok(None);
                    }
                }
            }
        }

        let delay = split_retry_wait(restore_local_on_failure, standby_since, Instant::now());
        if !wait_for_split_retry(&mut peer_rx, stop_rx, delay).await {
            return Ok(None);
        }
    }
}

async fn wait_for_split_retry(
    peer_rx: &mut tokio::sync::watch::Receiver<usize>,
    stop_rx: &mut tokio::sync::watch::Receiver<bool>,
    delay: Duration,
) -> bool {
    tokio::select! {
        result = peer_rx.changed() => {
            if result.is_err() {
                return false;
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(2)) => true,
                result = stop_rx.changed() => result.is_ok() && !*stop_rx.borrow(),
            }
        }
        _ = tokio::time::sleep(delay) => true,
        result = stop_rx.changed() => result.is_ok() && !*stop_rx.borrow(),
    }
}

/// Say once what to start on another node, however often a lone node retries.
fn ask_for_split_peers(already_asked: &mut bool, message: String, model_name: &str) {
    if !std::mem::replace(already_asked, true) {
        let _ = emit_event(OutputEvent::Warning {
            message,
            context: Some(format!("model={model_name}")),
        });
    }
}

async fn announce_split_standby(
    coordinator: iroh::EndpointId,
    model_ref: &str,
    target_tx: &Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    model_name: &str,
    console_state: Option<&api::MeshApi>,
) {
    let _ = emit_event(OutputEvent::Info {
        message: format!(
            "Split runtime coordinator is {}; standing by for stage assignment",
            coordinator.fmt_short()
        ),
        context: Some(format!("model={model_ref}")),
    });
    startup_reset_model_target(target_tx, model_name, console_state).await;
}

pub(super) async fn startup_start_local_runtime_once<'a, F>(
    params: StartupLocalRuntimeOnceParams<'a, F>,
) -> Option<(StartupLaunchHandles, Instant)>
where
    F: Fn() -> survey::SurveyModelSpec<'a>,
{
    let StartupLocalRuntimeOnceParams {
        mut make_start_spec,
        runtime_capacity_ledger,
        instance_id,
        model_name,
        pinned_gpu,
        device_override,
        compact_meta,
        cpu_onnx,
        local_capacity,
        host_ram_capacity_bytes,
        cpu_onnx_capacity_bytes,
        model_bytes,
        startup_load_gate,
        launch_failure,
        make_survey_spec,
        model_ref,
    } = params;
    let StartupLaunchFailureContext {
        target_tx,
        console_state,
        survey_telemetry,
    } = launch_failure;

    let startup_load_guard = startup_load_gate.lock().await;
    let launch_started = Instant::now();
    let reservation = match reserve_runtime_capacity_for_model(
        runtime_capacity_ledger,
        instance_id,
        model_name,
        RuntimeCapacityTarget {
            compact_meta,
            pinned_gpu,
            device_override,
            cpu_onnx,
            node_capacity_bytes: local_capacity,
            host_ram_capacity_bytes,
            cpu_onnx_capacity_bytes,
        },
        model_bytes,
    ) {
        Ok(reservation) => reservation,
        Err(err) => {
            drop(startup_load_guard);
            startup_emit_launch_failure(
                survey_telemetry,
                make_survey_spec(),
                launch_started,
                err,
                target_tx,
                model_name,
                console_state,
            )
            .await;
            return None;
        }
    };

    make_start_spec.capacity_budget_bytes = Some(reservation.capacity_budget_bytes());
    // Startup-time loads have no `LoadOperation` reservation of their own
    // (event-system-fixes deferral D2 scopes `ModelLoadProgress` to the
    // runtime-load path via `LoadOperation::progress_ingress`) -- degrade
    // to no progress reporting here rather than fabricate an uncorrelated
    // root.
    let start_result = start_runtime_local_model(make_start_spec, model_ref, None).await;
    drop(startup_load_guard);

    match start_result {
        Ok((loaded_name, handle, death_rx)) => Some((
            StartupLaunchHandles {
                loaded_name,
                handle,
                death_rx,
                split_cleanup: None,
                split_event_rx: None,
                coordinator_task: None,
                capacity_reservation: Some(reservation),
            },
            launch_started,
        )),
        Err(err) => {
            drop(reservation);
            startup_emit_launch_failure(
                survey_telemetry,
                make_survey_spec(),
                launch_started,
                err,
                target_tx,
                model_name,
                console_state,
            )
            .await;
            None
        }
    }
}

pub(super) fn startup_split_unavailable_stage_nodes(nodes: &[iroh::EndpointId]) -> String {
    nodes
        .iter()
        .map(|node| node.fmt_short().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) async fn startup_unregister_runtime_instance(
    ctx: &StartupLoopContext<'_>,
    model_name: &str,
) -> bool {
    let port = ctx.lifecycle_port.swap(0, Ordering::AcqRel);
    if port != 0 {
        ctx.node.unregister_runtime_instance_lifecycle(port);
    }
    unregister_runtime_instance(
        ctx.runtime_instance_registry,
        ctx.node,
        model_name,
        ctx.instance_id,
    )
    .await
}

pub(super) async fn startup_remove_runtime_instance_artifacts(
    ctx: &StartupLoopContext<'_>,
    model_name: &str,
) {
    if startup_unregister_runtime_instance(ctx, model_name).await {
        publish_runtime_llama_unavailable(
            ctx.runtime_data_producer,
            model_name,
            Some(ctx.instance_id),
        );
    }
    remove_dashboard_process(ctx.dashboard_processes, ctx.instance_id).await;
    if let Some(cs) = ctx.console_state {
        cs.remove_local_process(ctx.instance_id).await;
        cs.update(false, false).await;
    }
}

pub(super) async fn startup_register_loaded_runtime(
    ctx: &StartupLoopContext<'_>,
    loaded_name: &str,
    handle: &LocalRuntimeModelHandle,
) -> api::RuntimeProcessPayload {
    let previous_port = ctx.lifecycle_port.swap(handle.port, Ordering::AcqRel);
    if previous_port != 0 && previous_port != handle.port {
        ctx.node
            .unregister_runtime_instance_lifecycle(previous_port);
    }
    {
        let mut lifecycle = ctx.lifecycle.lock().await;
        lifecycle
            .transition_to(InstanceLifecycleState::Serving)
            .expect("managed runtime lifecycle must reach serving from warming");
    }
    ctx.node
        .register_runtime_instance_lifecycle(handle.port, ctx.lifecycle.clone());
    // Publish Skippy's render-only reasoning-control observations for this model,
    // so `/mesh/v1/models` can attach them to the entry this node serves. The
    // on-demand lifecycle does this in `finish_runtime_model_load`; the startup
    // path must too, or startup-served models never publish `thinking`.
    skippy::register_local_thinking(loaded_name, handle.thinking.as_ref());
    add_runtime_local_target(ctx.target_tx, loaded_name, handle.port);
    register_runtime_instance(
        ctx.runtime_instance_registry,
        ctx.node,
        RuntimeModelRegistration {
            primary_model_name: ctx.primary_model_name,
            model_name: loaded_name,
            instance_id: ctx.instance_id,
            context_length: Some(handle.context_length),
            thinking: handle.thinking.as_ref(),
            backend: handle.inference_backend(),
            task_executor: handle.task_executor(),
            port: handle.port,
            capabilities: handle.capabilities,
            workload_class: handle.workload_class,
            discovery_metadata: handle.discovery_metadata.as_ref(),
            receipts: handle.receipts,
        },
    )
    .await;
    let payload = local_process_payload(
        loaded_name,
        Some(ctx.instance_id),
        "",
        &handle.backend,
        handle.port,
        handle.pid(),
        handle.slots,
        handle.context_length,
    );
    upsert_dashboard_process(ctx.dashboard_processes, payload.clone()).await;
    payload
}

/// Why a split start fell back from a local launch, for the decision below.
pub(super) struct CapacityFallback<'a> {
    announced: bool,
    fail_fast: bool,
    model_name: &'a str,
    required_bytes: u64,
    local_capacity_bytes: u64,
    host_ram_offload_gain_bytes: u64,
}

enum SplitStartRetry {
    /// Keep waiting: a participant can still appear. Carries the message.
    Wait(String),
    /// Keep waiting for a first peer. Carries what to start on another node.
    WaitForPeers(String),
    /// Stop the launch with this error.
    Stop(anyhow::Error),
}

/// Whether a failed split start keeps waiting. A capacity fallback with no
/// peer connected or joining says what to start on another node and waits for
/// it: this node stays up and advertises the model, so a node that joins later
/// can elect it coordinator. Under `fail_fast` it stops the launch instead.
/// Other failures keep their retry policy.
async fn split_start_retry_decision(
    node: &mesh::Node,
    err: anyhow::Error,
    fallback: &CapacityFallback<'_>,
) -> SplitStartRetry {
    let err_msg = format!("{err:#}");
    // A client never takes a stage: it is no reason to keep quiet. It still keeps
    // a fail_fast node up when a split that was serving it loses its last peer.
    let connected_peers = node
        .peers()
        .await
        .iter()
        .filter(|peer| fallback.fail_fast || !matches!(peer.role, mesh::NodeRole::Client))
        .count();
    let pending_join_targets = node.join_targets.lock().await.len();
    if split_fallback_cannot_gather_peers(
        fallback.announced,
        &err_msg,
        connected_peers,
        pending_join_targets,
    ) {
        let message = no_split_peer_message(fallback, node.vram_bytes);
        return if fallback.fail_fast {
            SplitStartRetry::Stop(err.context(message))
        } else {
            SplitStartRetry::WaitForPeers(message)
        };
    }
    if is_retryable_split_start_failure(&err_msg) || next_split_stage_went_away(&err) {
        SplitStartRetry::Wait(err_msg)
    } else {
        SplitStartRetry::Stop(err)
    }
}

/// Local capacity a startup launch plans against. A pinned GPU plans on its
/// own device memory plus the node's RAM-backed share, which is zero unless
/// the owner opted into host-RAM offload, so pinning honours the same setting
/// as the whole node; an unpinned launch uses the node's local fit budget.
pub(super) fn startup_local_capacity_bytes(
    pinned_gpu: Option<&StartupPinnedGpuTarget>,
    node_local_capacity_bytes: u64,
    node_ram_share_bytes: u64,
) -> u64 {
    pinned_gpu
        .map(|gpu| {
            gpu.allocatable_vram_bytes()
                .saturating_add(node_ram_share_bytes)
        })
        .unwrap_or(node_local_capacity_bytes)
}

/// Turning on host-RAM offload is worth suggesting only where the RAM it adds
/// lets this node hold the model alone, by the same test the local fit applies.
fn host_ram_offload_would_fit(
    required_bytes: u64,
    local_capacity_bytes: u64,
    gain_bytes: u64,
) -> bool {
    gain_bytes > 0 && local_capacity_bytes.saturating_add(gain_bytes) >= required_bytes
}

/// The capacity fallback names `gpu.host_ram_offload` only where turning it on
/// would let this node run the model alone.
pub(super) fn host_ram_offload_hint(
    required_bytes: u64,
    local_capacity_bytes: u64,
    gain_bytes: u64,
) -> String {
    if !host_ram_offload_would_fit(required_bytes, local_capacity_bytes, gain_bytes) {
        return String::new();
    }
    format!(
        "; set gpu.host_ram_offload = true to let this node also count {:.1} GB of system RAM (an order of magnitude slower)",
        gain_bytes as f64 / 1e9
    )
}

/// A capacity fallback whose split cannot find a second participant while no
/// peer is connected and no join target is being dialled.
pub(super) fn split_fallback_cannot_gather_peers(
    capacity_fallback: bool,
    split_error: &str,
    connected_peers: usize,
    pending_join_targets: usize,
) -> bool {
    capacity_fallback
        && (split_error.contains("at least two participating nodes")
            || split_error.contains("at least two stage participants"))
        && connected_peers == 0
        && pending_join_targets == 0
}

/// `offered_bytes` is the memory this node advertises to a split.
pub(super) fn no_split_peer_message(fallback: &CapacityFallback<'_>, offered_bytes: u64) -> String {
    let next_step = if fallback.fail_fast {
        "no peer is connected or joining to take split stages. Start it on a mesh whose peers can (--join or --auto)".to_string()
    } else {
        format!(
            "{}. Start the same --model on that node with `mesh-llm serve --join <invite token of this node>`",
            mesh_llm_events::WAITING_FOR_SPLIT_PEER
        )
    };
    // Peers leave out a node that offers no memory.
    let lend = if offered_bytes == 0 {
        ". This node offers no memory to a split: restart it with --max-vram set to the GB of system RAM it may lend"
    } else {
        ""
    };
    let offload = if host_ram_offload_would_fit(
        fallback.required_bytes,
        fallback.local_capacity_bytes,
        fallback.host_ram_offload_gain_bytes,
    ) {
        format!(
            ". To run it on this node alone instead, set gpu.host_ram_offload = true in its config and restart it: {:.1} GB of system RAM, an order of magnitude slower",
            fallback.host_ram_offload_gain_bytes as f64 / 1e9
        )
    } else {
        String::new()
    };
    format!(
        "Model {} needs {:.1} GB but this node plans on {:.1} GB: {next_step}{lend}{offload}",
        fallback.model_name,
        fallback.required_bytes as f64 / 1e9,
        fallback.local_capacity_bytes as f64 / 1e9,
    )
}

pub(super) async fn startup_prepare_launch(
    ctx: StartupPrepareLaunchContext<'_>,
) -> Option<StartupPreparedLaunch> {
    let sizing = startup_planning_model_sizing(&ctx).await?;
    let device_override = if super::local_laya::is_laya(sizing.compact_meta.as_ref()) {
        super::local_laya::resolve_laya_device(
            ctx.device_override,
            ctx.pinned_gpu.map(|gpu| gpu.backend_device.as_str()),
        )
    } else {
        ctx.device_override.map(str::to_owned)
    };
    let cpu_onnx = if sizing.is_onnx {
        let selection =
            match super::local_onnx::device_selection(device_override.as_deref(), ctx.pinned_gpu) {
                Ok(selection) => selection,
                Err(err) => {
                    startup_emit_model_inspection_failure(
                        ctx.target_tx,
                        ctx.model_name,
                        &err,
                        ctx.console_state,
                    )
                    .await;
                    return None;
                }
            };
        match super::local_onnx::is_cpu_execution(selection) {
            Ok(cpu) => cpu,
            Err(err) => {
                startup_emit_model_inspection_failure(
                    ctx.target_tx,
                    ctx.model_name,
                    &err,
                    ctx.console_state,
                )
                .await;
                return None;
            }
        }
    } else {
        false
    };
    let (capacity_pool, capacity_bytes) = runtime_capacity_for_model(RuntimeCapacityTarget {
        compact_meta: sizing.compact_meta.as_ref(),
        pinned_gpu: ctx.pinned_gpu,
        device_override: device_override.as_deref(),
        cpu_onnx,
        node_capacity_bytes: ctx.node.local_runtime_capacity_bytes(),
        host_ram_capacity_bytes: ctx.node.host_ram_capacity_bytes,
        cpu_onnx_capacity_bytes: ctx.node.cpu_onnx_capacity_bytes,
    });
    let local_capacity = if matches!(capacity_pool, RuntimeCapacityPool::PinnedGpu(_)) {
        startup_local_capacity_bytes(
            ctx.pinned_gpu,
            capacity_bytes,
            ctx.node.advertised_memory.ram_offload_bytes,
        )
    } else {
        capacity_bytes
    };
    let runtime_plan = if super::local_clef::is_clef(sizing.compact_meta.as_ref()) {
        if ctx.split {
            startup_emit_model_inspection_failure(
                ctx.target_tx,
                ctx.model_name,
                &anyhow::anyhow!("Clef requires a complete local GGUF file"),
                ctx.console_state,
            )
            .await;
            return None;
        }
        StartupRuntimePlan::Local
    } else if super::local_onnx::bundle(ctx.model_path)
        .ok()
        .flatten()
        .is_some()
    {
        if ctx.split {
            startup_emit_model_inspection_failure(
                ctx.target_tx,
                ctx.model_name,
                &anyhow::anyhow!("ONNX bundles must be served on an unsplit local runtime"),
                ctx.console_state,
            )
            .await;
            return None;
        }
        StartupRuntimePlan::Local
    } else {
        startup_runtime_plan(ctx.split, local_capacity, sizing.model_bytes)
    };
    let launch_kind = startup_launch_kind(runtime_plan, ctx.survey_launch_kind);
    Some(StartupPreparedLaunch {
        local_capacity,
        model_bytes: sizing.model_bytes,
        compact_meta: sizing.compact_meta,
        cpu_onnx,
        device_override,
        runtime_plan,
        launch_kind,
    })
}

pub(super) async fn startup_planning_model_sizing(
    ctx: &StartupPrepareLaunchContext<'_>,
) -> Option<RuntimeModelSizing> {
    let model_path_for_sizing = ctx.model_path.to_path_buf();
    let context = ctx.ctx_size;
    match tokio::task::spawn_blocking(move || {
        runtime_model_sizing(&model_path_for_sizing)?.with_clef_context(context)
    })
    .await
    .context("join runtime model sizing task")
    .and_then(|result| result)
    {
        Ok(sizing) => Some(sizing),
        Err(err) => {
            startup_emit_model_inspection_failure(
                ctx.target_tx,
                ctx.model_name,
                &err,
                ctx.console_state,
            )
            .await;
            None
        }
    }
}

pub(super) fn startup_launch_kind(
    runtime_plan: StartupRuntimePlan,
    survey_launch_kind: survey::SurveyLaunchKind,
) -> survey::SurveyLaunchKind {
    match runtime_plan {
        StartupRuntimePlan::Local => survey_launch_kind,
        StartupRuntimePlan::Split {
            reason: SplitRuntimeReason::Forced,
        } => survey::SurveyLaunchKind::MoeShard,
        StartupRuntimePlan::Split {
            reason: SplitRuntimeReason::LocalCapacity,
        } => survey::SurveyLaunchKind::MoeFallback,
    }
}

pub(super) async fn startup_launch_runtime(
    ctx: StartupLaunchRuntimeContext<'_>,
) -> Option<(StartupLaunchHandles, Instant)> {
    let StartupLaunchRuntimeContext {
        node,
        config,
        target_tx,
        model_path,
        preindexed_split_package,
        model_ref,
        config_model_id,
        runtime_profile,
        model_name,
        instance_id,
        mmproj_path,
        ctx_size,
        pinned_gpu,
        device_override,
        runtime_capacity_ledger,
        cache_type_k,
        cache_type_v,
        n_batch,
        n_ubatch,
        flash_attention,
        parallel_override,
        local_source_required,
        split_topology_lock,
        return_retry,
        placement,
        resource_planning_profile,
        openai_guardrail_policy,
        skippy_telemetry,
        survey_telemetry,
        console_state,
        startup_load_gate,
        stop_rx,
        local_capacity,
        model_bytes,
        compact_meta,
        cpu_onnx,
        runtime_plan,
        launch_kind,
        restore_local_on_split_failure,
    } = ctx;
    let make_start_spec = || LocalRuntimeModelStartSpec {
        node,
        mesh_config: config,
        config_model_id,
        runtime_profile,
        model_path,
        preindexed_split_package,
        model_bytes,
        local_only: false,
        source_version: None,
        recovery: None,
        mmproj_override: mmproj_path.map(PathBuf::as_path),
        ctx_size_override: ctx_size,
        pinned_gpu,
        device_override: device_override.clone(),
        capacity_budget_bytes: None,
        cache_type_k_override: cache_type_k,
        cache_type_v_override: cache_type_v,
        n_batch_override: n_batch,
        n_ubatch_override: n_ubatch,
        flash_attention_override: flash_attention,
        parallel_override,
        local_source_required,
        split_topology_lock,
        return_retry: return_retry.clone(),
        placement,
        planning_profile: resource_planning_profile,
        openai_guardrail_policy: openai_guardrail_policy.clone(),
        skippy_telemetry: skippy_telemetry.clone(),
        survey_telemetry: survey_telemetry.clone(),
    };
    let make_launch_failure_spec = || survey::SurveyModelSpec {
        model: model_name,
        configured_model_selector: config_model_id,
        model_path: Some(model_path),
        launch_kind,
        pinned_gpu,
        backend: None,
        context_length: ctx_size.map(u64::from),
    };
    let start_local_once = || {
        startup_start_local_runtime_once(StartupLocalRuntimeOnceParams {
            make_start_spec: make_start_spec(),
            runtime_capacity_ledger,
            instance_id,
            model_name,
            pinned_gpu,
            device_override: device_override.as_deref(),
            compact_meta,
            cpu_onnx,
            local_capacity,
            host_ram_capacity_bytes: node.host_ram_capacity_bytes,
            cpu_onnx_capacity_bytes: node.cpu_onnx_capacity_bytes,
            model_bytes,
            startup_load_gate,
            launch_failure: StartupLaunchFailureContext {
                target_tx,
                console_state,
                survey_telemetry,
            },
            make_survey_spec: make_launch_failure_spec,
            model_ref,
        })
    };
    match runtime_plan {
        StartupRuntimePlan::Split { reason } => {
            let stop_watch = stop_rx.clone();
            let split = startup_start_split_runtime_loop(StartupSplitRuntimeLoopParams {
                make_start_spec: &make_start_spec,
                instance_id,
                model_ref,
                model_name,
                local_capacity,
                model_bytes,
                node,
                startup_load_gate,
                stop_rx,
                launch_failure: StartupLaunchFailureContext {
                    target_tx,
                    console_state,
                    survey_telemetry,
                },
                make_survey_spec: make_launch_failure_spec,
                announce_capacity_fallback: reason == SplitRuntimeReason::LocalCapacity,
                fail_fast: config.runtime.startup_failure_policy
                    == mesh_llm_config::StartupFailurePolicy::FailFast,
                host_ram_offload_gain_bytes: node.host_ram_offload_gain_bytes,
                restore_local_on_failure: restore_local_on_split_failure,
            })
            .await;
            match split {
                Ok(started) => started,
                Err(err) => {
                    if *stop_watch.borrow() {
                        // Stopping: restoring a model about to be unloaded
                        // would only delay the stop.
                        return None;
                    }
                    let _ = emit_event(OutputEvent::Warning {
                        message: format!(
                            "Split relaunch for model '{model_name}' failed; serving it locally again"
                        ),
                        context: Some(format!("error={err:#}")),
                    });
                    start_local_once().await
                }
            }
        }
        StartupRuntimePlan::Local => start_local_once().await,
    }
}

pub(super) fn maybe_spawn_startup_interactive_handler(
    input_handler_enabled: bool,
    loaded_name: &str,
    primary_model_name: &str,
    interactive_started: &AtomicBool,
    interactive_control_tx: tokio::sync::mpsc::UnboundedSender<api::RuntimeControlRequest>,
    interactive_console_state: Option<api::MeshApi>,
) {
    if !input_handler_enabled || loaded_name != primary_model_name {
        return;
    }
    if interactive_started.swap(true, Ordering::AcqRel) || !std::io::stdin().is_terminal() {
        return;
    }
    if let Some(cs) = interactive_console_state {
        let Some(sink) = output_sink() else {
            return;
        };
        interactive::spawn_handler(
            interactive_control_tx,
            cs,
            sink,
            InitialPromptMode::Deferred,
        );
    }
}

pub(super) async fn runtime_data_producer_for_console(
    console_state: Option<&api::MeshApi>,
) -> Option<crate::runtime_data::RuntimeDataProducer> {
    match console_state {
        Some(cs) => Some(cs.runtime_data_producer().await),
        None => None,
    }
}

fn record_startup_load_started(params: &StartupLocalModelTask) -> Instant {
    let load_started = Instant::now();
    record_runtime_operational_event_with_context(
        RuntimeOperationalEvent::ModelLoadStarted,
        runtime_model_audit_context(Some(&params.model_name), &params.instance_id)
            .outcome("started"),
    );
    load_started
}

async fn run_startup_load_attempt<T, Start, Prepare, PrepareFuture, Failure, FailureFuture>(
    start: Start,
    prepare: Prepare,
    failure: Failure,
) -> Option<(T, Instant)>
where
    Start: FnOnce() -> Instant,
    Prepare: FnOnce() -> PrepareFuture,
    PrepareFuture: std::future::Future<Output = Option<T>>,
    Failure: FnOnce(Instant) -> FailureFuture,
    FailureFuture: std::future::Future<Output = ()>,
{
    let load_started = start();
    match prepare().await {
        Some(prepared) => Some((prepared, load_started)),
        None => {
            failure(load_started).await;
            None
        }
    }
}

pub(super) fn update_startup_target(
    target_tx: &Arc<tokio::sync::watch::Sender<election::ModelTargets>>,
    model_name: &str,
    target: election::InferenceTarget,
) {
    let mut targets = target_tx.borrow().clone();
    targets.targets.insert(model_name.to_string(), vec![target]);
    target_tx.send_replace(targets);
}

enum StartupSlot {
    Pending,
    Ready(String),
    Failed,
    /// Final: a load that was still running can report ready after it.
    Unloaded,
}

impl StartupSlot {
    fn withdrawn(relaunching: bool) -> Self {
        if relaunching {
            Self::Pending
        } else {
            Self::Unloaded
        }
    }
}

fn pending_slots(count: usize) -> BTreeMap<usize, StartupSlot> {
    (0..count)
        .map(|index| (index, StartupSlot::Pending))
        .collect()
}

#[derive(Clone)]
pub(super) struct StartupReadyReporter {
    /// By readiness index.
    slots: Arc<Mutex<BTreeMap<usize, StartupSlot>>>,
    pub(super) emitted: Arc<AtomicBool>,
    pub(super) shutdown_requested: Arc<AtomicBool>,
    startup_failure_policy: mesh_llm_config::StartupFailurePolicy,
    terminal_failures: Arc<Mutex<Vec<String>>>,
    pub(super) api_url: String,
    pub(super) console_url: Option<String>,
    pub(super) api_port: u16,
    pub(super) console_port: Option<u16>,
}

impl StartupReadyReporter {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "default-policy constructor remains covered by readiness tests"
        )
    )]
    pub(super) fn new(
        models: &[String],
        api_url: String,
        console_url: Option<String>,
        api_port: u16,
        console_port: Option<u16>,
    ) -> Self {
        Self::new_with_failure_policy(
            models,
            api_url,
            console_url,
            api_port,
            console_port,
            mesh_llm_config::StartupFailurePolicy::BestEffort,
        )
    }

    pub(super) fn new_with_failure_policy(
        models: &[String],
        api_url: String,
        console_url: Option<String>,
        api_port: u16,
        console_port: Option<u16>,
        startup_failure_policy: mesh_llm_config::StartupFailurePolicy,
    ) -> Self {
        Self {
            slots: Arc::new(Mutex::new(pending_slots(models.len()))),
            emitted: Arc::new(AtomicBool::new(false)),
            shutdown_requested: Arc::new(AtomicBool::new(false)),
            startup_failure_policy,
            terminal_failures: Arc::new(Mutex::new(Vec::new())),
            api_url,
            console_url,
            api_port,
            console_port,
        }
    }

    /// Record an eager startup failure. Returns true when fail-fast shutdown is required.
    pub(super) fn record_terminal_failure(&self, model_name: &str, detail: &str) -> bool {
        let mut failures = self
            .terminal_failures
            .lock()
            .expect("startup failure mutex poisoned");
        if failures.len() < 32 {
            let mut failure = format!("{model_name}: {detail}");
            if failure.len() > 512 {
                let mut end = 512;
                while !failure.is_char_boundary(end) {
                    end -= 1;
                }
                failure.truncate(end);
            }
            failures.push(failure);
        }
        self.startup_failure_policy == mesh_llm_config::StartupFailurePolicy::FailFast
    }

    pub(super) fn fail_fast_summary(&self) -> Option<String> {
        if self.startup_failure_policy != mesh_llm_config::StartupFailurePolicy::FailFast {
            return None;
        }
        let mut failures = self
            .terminal_failures
            .lock()
            .expect("startup failure mutex poisoned")
            .clone();
        if failures.is_empty() {
            return None;
        }
        failures.sort();
        let mut summary = format!(
            "eager startup failed ({}): {}",
            failures.len(),
            failures.join("; ")
        );
        if summary.len() > 1_024 {
            let mut end = 1_024;
            while !summary.is_char_boundary(end) {
                end -= 1;
            }
            summary.truncate(end);
        }
        Some(summary)
    }

    pub(super) fn mark_shutdown_requested(&self) {
        self.shutdown_requested.store(true, Ordering::SeqCst);
    }

    /// Wait only for the models that will be launched. A startup model that did
    /// not resolve, or was unloaded first, never reports anything.
    pub(super) fn expect_models(&self, count: usize) {
        *self.slots.lock().expect("startup readiness mutex poisoned") = pending_slots(count);
    }

    #[cfg(test)]
    pub(super) fn mark_ready_and_build_event(
        &self,
        readiness_index: usize,
        loaded_model: &str,
    ) -> Option<OutputEvent> {
        self.settle_and_publish(
            readiness_index,
            StartupSlot::Ready(loaded_model.to_string()),
            std::convert::identity,
        )
    }

    #[cfg(test)]
    pub(super) fn mark_failed_and_build_event(
        &self,
        readiness_index: usize,
    ) -> Option<OutputEvent> {
        self.settle_and_publish(readiness_index, StartupSlot::Failed, std::convert::identity)
    }

    #[cfg(test)]
    pub(super) fn mark_withdrawn_and_build_event(
        &self,
        readiness_index: usize,
        relaunching: bool,
    ) -> Option<OutputEvent> {
        self.settle_and_publish(
            readiness_index,
            StartupSlot::withdrawn(relaunching),
            std::convert::identity,
        )
    }

    /// The runtime is ready once every slot is settled and a model is loaded.
    /// A model that nobody waited for counts too: it can be the first to load.
    fn settle_and_publish<R>(
        &self,
        readiness_index: usize,
        outcome: StartupSlot,
        publish: impl FnOnce(OutputEvent) -> R,
    ) -> Option<R> {
        // A fail-fast slot stays pending while the runtime stops.
        if matches!(outcome, StartupSlot::Failed)
            && self.startup_failure_policy == mesh_llm_config::StartupFailurePolicy::FailFast
        {
            return None;
        }
        // Keep withdrawals ordered with the one-shot publication. A relaunch
        // cannot return a slot to pending between the count and RuntimeReady.
        let mut slots = self.slots.lock().expect("startup readiness mutex poisoned");
        let (models_count, primary_model) = {
            let slot = slots.entry(readiness_index).or_insert(StartupSlot::Pending);
            if !matches!(slot, StartupSlot::Unloaded) {
                *slot = outcome;
            }
            if slots
                .values()
                .any(|slot| matches!(slot, StartupSlot::Pending))
            {
                return None;
            }
            let loaded = slots
                .values()
                .filter_map(|slot| match slot {
                    StartupSlot::Ready(model) => Some(model),
                    StartupSlot::Pending | StartupSlot::Failed | StartupSlot::Unloaded => None,
                })
                .collect::<Vec<_>>();
            (loaded.len(), (*loaded.first()?).clone())
        };

        if self.shutdown_requested.load(Ordering::SeqCst) {
            return None;
        };

        if self.emitted.swap(true, Ordering::SeqCst) {
            return None;
        }

        let pi_command = Some(format!(
            "mesh-llm pi --host 127.0.0.1:{} --model {}",
            self.api_port,
            single_quote_shell_arg(&primary_model)
        ));
        let goose_command = Some(format!(
            "GOOSE_PROVIDER=openai OPENAI_HOST={} OPENAI_API_KEY=mesh GOOSE_MODEL={} goose session",
            self.api_url, primary_model
        ));
        let published = publish(OutputEvent::RuntimeReady {
            api_url: self.api_url.clone(),
            console_url: self.console_url.clone(),
            api_port: self.api_port,
            console_port: self.console_port,
            models_count: Some(models_count),
            pi_command,
            goose_command,
        });
        drop(slots);
        Some(published)
    }

    fn mark_ready_and_maybe_emit(&self, readiness_index: usize, loaded_model: &str) {
        self.settle_and_emit(
            readiness_index,
            StartupSlot::Ready(loaded_model.to_string()),
        );
    }

    fn mark_failed_and_maybe_emit(&self, readiness_index: usize) {
        self.settle_and_emit(readiness_index, StartupSlot::Failed);
    }

    pub(super) fn mark_withdrawn_and_maybe_emit(&self, readiness_index: usize, relaunching: bool) {
        self.settle_and_emit(readiness_index, StartupSlot::withdrawn(relaunching));
    }

    fn settle_and_emit(&self, readiness_index: usize, outcome: StartupSlot) {
        if self
            .settle_and_publish(readiness_index, outcome, emit_event)
            .is_none()
        {
            return;
        }
        record_runtime_operational_event(RuntimeOperationalEvent::Ready);
        super::node_lifecycle_events::emit_node_accepting_requests();
        let _ = schedule_ready_prompt();
    }
}

pub(super) async fn record_first_joined_mesh_ts(node: &mesh::Node) {
    let now_ms = current_time_unix_ms();
    node.set_first_joined_mesh_ts_if_absent(now_ms).await;
}

#[cfg(test)]
mod startup_failure_policy_tests {
    use super::{StartupReadyReporter, run_startup_load_attempt};
    use mesh_llm_config::StartupFailurePolicy;
    use mesh_llm_events::OutputEvent;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    fn reporter(policy: StartupFailurePolicy) -> StartupReadyReporter {
        StartupReadyReporter::new_with_failure_policy(
            &["model-a".to_string()],
            "http://127.0.0.1:1".to_string(),
            None,
            1,
            None,
            policy,
        )
    }

    #[test]
    fn best_effort_startup_failure_does_not_request_shutdown() {
        let reporter = reporter(StartupFailurePolicy::BestEffort);
        assert!(!reporter.record_terminal_failure("model-a", "launch failed"));
        assert_eq!(reporter.fail_fast_summary(), None);
    }

    fn two_model_reporter(policy: StartupFailurePolicy) -> StartupReadyReporter {
        let reporter = reporter(policy);
        reporter.expect_models(2);
        reporter
    }

    fn assert_ready_with_only(event: Option<OutputEvent>, model: &str) {
        let Some(OutputEvent::RuntimeReady {
            models_count,
            goose_command,
            ..
        }) = event
        else {
            panic!("the runtime should be ready with {model}, got {event:?}");
        };
        assert_eq!(models_count, Some(1));
        let goose_command = goose_command.expect("goose command");
        assert!(goose_command.contains(model), "{goose_command}");
    }

    #[test]
    fn a_failed_model_does_not_hold_back_the_loaded_one() {
        let failed_last = two_model_reporter(StartupFailurePolicy::BestEffort);
        assert!(
            failed_last
                .mark_ready_and_build_event(0, "model-a")
                .is_none()
        );
        assert_ready_with_only(failed_last.mark_failed_and_build_event(1), "model-a");

        let failed_first = two_model_reporter(StartupFailurePolicy::BestEffort);
        assert!(failed_first.mark_failed_and_build_event(0).is_none());
        assert_ready_with_only(
            failed_first.mark_ready_and_build_event(1, "model-b"),
            "model-b",
        );
    }

    #[test]
    fn a_model_that_is_never_launched_does_not_hold_back_the_loaded_one() {
        let reporter = two_model_reporter(StartupFailurePolicy::BestEffort);
        reporter.expect_models(1);
        assert_ready_with_only(reporter.mark_ready_and_build_event(0, "model-b"), "model-b");
    }

    #[test]
    fn a_model_that_nobody_waited_for_can_be_the_first_to_load() {
        let after_a_failure = reporter(StartupFailurePolicy::BestEffort);
        assert!(after_a_failure.mark_failed_and_build_event(0).is_none());
        assert_ready_with_only(
            after_a_failure.mark_ready_and_build_event(1, "model-b"),
            "model-b",
        );

        let alone = reporter(StartupFailurePolicy::BestEffort);
        alone.expect_models(0);
        assert_ready_with_only(alone.mark_ready_and_build_event(0, "model-b"), "model-b");
    }

    #[test]
    fn a_model_unloaded_before_the_others_settle_is_not_reported() {
        let reporter = two_model_reporter(StartupFailurePolicy::BestEffort);
        assert!(reporter.mark_ready_and_build_event(0, "model-a").is_none());
        assert!(reporter.mark_withdrawn_and_build_event(0, false).is_none());
        assert!(reporter.mark_failed_and_build_event(1).is_none());
        assert_ready_with_only(reporter.mark_ready_and_build_event(2, "model-c"), "model-c");
        assert!(reporter.mark_ready_and_build_event(3, "model-d").is_none());
    }

    #[test]
    fn a_model_unloaded_during_its_load_neither_holds_back_nor_counts() {
        let reporter = two_model_reporter(StartupFailurePolicy::BestEffort);
        assert!(reporter.mark_withdrawn_and_build_event(0, false).is_none());
        assert!(
            reporter.mark_ready_and_build_event(0, "model-a").is_none(),
            "its load ended after the unload"
        );
        assert_ready_with_only(reporter.mark_ready_and_build_event(1, "model-b"), "model-b");
    }

    #[test]
    fn readiness_is_published_before_a_concurrent_withdrawal_can_change_the_count() {
        let reporter = two_model_reporter(StartupFailurePolicy::BestEffort);
        assert!(reporter.mark_ready_and_build_event(0, "model-a").is_none());
        let other = reporter.clone();
        let ready = reporter.settle_and_publish(1, super::StartupSlot::Failed, |event| {
            assert!(matches!(
                other.slots.try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ));
            event
        });
        assert_ready_with_only(ready, "model-a");
        assert!(other.mark_withdrawn_and_build_event(0, true).is_none());
        assert!(other.mark_ready_and_build_event(0, "replacement").is_none());
    }

    #[test]
    fn a_split_that_relaunches_is_waited_for_again() {
        let reporter = two_model_reporter(StartupFailurePolicy::BestEffort);
        assert!(reporter.mark_ready_and_build_event(0, "model-a").is_none());
        assert!(reporter.mark_withdrawn_and_build_event(0, true).is_none());
        assert!(reporter.mark_failed_and_build_event(1).is_none());
        assert_ready_with_only(reporter.mark_ready_and_build_event(0, "model-a"), "model-a");
    }

    #[test]
    fn the_runtime_is_not_ready_when_every_model_failed() {
        let reporter = two_model_reporter(StartupFailurePolicy::BestEffort);
        assert!(reporter.mark_failed_and_build_event(0).is_none());
        assert!(reporter.mark_failed_and_build_event(1).is_none());
    }

    #[test]
    fn a_fail_fast_failure_never_makes_the_runtime_ready() {
        let reporter = two_model_reporter(StartupFailurePolicy::FailFast);
        assert!(reporter.mark_ready_and_build_event(0, "model-a").is_none());
        assert!(reporter.mark_failed_and_build_event(1).is_none());
    }

    #[test]
    fn fail_fast_startup_failure_has_bounded_deterministic_summary() {
        let reporter = reporter(StartupFailurePolicy::FailFast);
        assert!(reporter.record_terminal_failure("model-z", &"é".repeat(400)));
        assert!(reporter.record_terminal_failure("model-a", "inspection failed"));

        let summary = reporter.fail_fast_summary().expect("fail-fast summary");
        assert!(summary.starts_with("eager startup failed (2): model-a:"));
        assert!(summary.len() <= 1_024);
    }

    #[tokio::test]
    async fn startup_preparation_failure_orders_start_before_failure() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let start_events = Arc::clone(&events);
        let prepare_events = Arc::clone(&events);
        let failure_events = Arc::clone(&events);

        let result = run_startup_load_attempt(
            move || {
                start_events.lock().unwrap().push("started");
                Instant::now()
            },
            move || async move {
                prepare_events.lock().unwrap().push("prepared");
                None::<()>
            },
            move |_load_started| async move {
                failure_events.lock().unwrap().push("failed");
            },
        )
        .await;

        assert!(result.is_none());
        assert_eq!(*events.lock().unwrap(), ["started", "prepared", "failed"]);
    }
}

#[cfg(test)]
mod capacity_fallback_tests {
    use super::{
        CapacityFallback, SplitStartRetry, StartupPinnedGpuTarget, host_ram_offload_hint,
        no_split_peer_message, split_fallback_cannot_gather_peers, split_start_retry_decision,
        startup_local_capacity_bytes,
    };
    use crate::mesh;
    use crate::runtime::local_split::test_support::split_test_peer;

    fn pinned_12gb() -> StartupPinnedGpuTarget {
        StartupPinnedGpuTarget {
            unified_memory: false,
            index: 0,
            stable_id: "pci:0000:01:00.0".to_string(),
            backend_device: "CUDA0".to_string(),
            vram_bytes: 12_878_610_432,
            reserved_bytes: None,
        }
    }

    #[test]
    fn a_pinned_gpu_plans_on_its_device_memory_plus_the_opted_in_ram_share() {
        let gpu = pinned_12gb();
        // Default: the node reports no RAM-backed share, so the pinned GPU
        // plans on its own memory only.
        assert_eq!(
            startup_local_capacity_bytes(Some(&gpu), 12_878_610_432, 0),
            12_878_610_432
        );
        // Opted in: the same RAM share the whole node would count.
        assert_eq!(
            startup_local_capacity_bytes(Some(&gpu), 31_427_447_193, 18_548_836_761),
            31_427_447_193
        );
        // Unpinned launches keep the node's local fit budget.
        assert_eq!(
            startup_local_capacity_bytes(None, 12_878_610_432, 0),
            12_878_610_432
        );
    }

    #[test]
    fn the_offload_hint_appears_only_where_the_setting_lets_the_model_fit() {
        // 12.9 GB planned plus 18.5 GB of RAM brings a 20.2 GB model in.
        let hint = host_ram_offload_hint(20_240_000_000, 12_878_610_432, 18_548_836_761);
        assert!(hint.contains("gpu.host_ram_offload = true"), "{hint}");
        assert!(hint.contains("18.5 GB"), "{hint}");
        // Exactly the enabled budget still fits, as in the local fit.
        assert!(!host_ram_offload_hint(31_427_447_193, 12_878_610_432, 18_548_836_761).is_empty());
        // No gain, or a model too large even with it: no hint.
        assert_eq!(host_ram_offload_hint(20_240_000_000, 12_878_610_432, 0), "");
        assert_eq!(
            host_ram_offload_hint(40_000_000_000, 12_878_610_432, 18_548_836_761),
            ""
        );
    }

    #[test]
    fn a_capacity_fallback_without_any_reachable_peer_is_told_apart() {
        let quorum = "split runtime needs at least two participating nodes for m; found 1 eligible";
        assert!(split_fallback_cannot_gather_peers(true, quorum, 0, 0));
        // A connected peer or a recorded join target can still bring a stage.
        assert!(!split_fallback_cannot_gather_peers(true, quorum, 1, 0));
        assert!(!split_fallback_cannot_gather_peers(true, quorum, 0, 1));
        // A forced split and unrelated failures keep their existing handling.
        assert!(!split_fallback_cannot_gather_peers(false, quorum, 0, 0));
        assert!(!split_fallback_cannot_gather_peers(
            true,
            "stage_control_unreachable: connection lost",
            0,
            0
        ));
    }

    const NO_QUORUM: &str =
        "split runtime needs at least two participating nodes for m; found 1 eligible";

    fn too_large_for_this_node(
        required_bytes: u64,
        offload_gain_bytes: u64,
    ) -> CapacityFallback<'static> {
        CapacityFallback {
            announced: true,
            fail_fast: false,
            model_name: "Qwen3-32B",
            required_bytes,
            local_capacity_bytes: 12_878_610_432,
            host_ram_offload_gain_bytes: offload_gain_bytes,
        }
    }

    #[tokio::test]
    async fn a_model_too_large_for_a_lone_node_waits_for_a_peer() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .expect("test node should start");
        let fallback = too_large_for_this_node(20_240_000_000, 0);
        match split_start_retry_decision(&node, anyhow::anyhow!(NO_QUORUM), &fallback).await {
            SplitStartRetry::WaitForPeers(message) => {
                assert!(message.contains("--join"), "{message}");
            }
            SplitStartRetry::Wait(message) => panic!("waits without saying what to do: {message}"),
            SplitStartRetry::Stop(error) => {
                panic!("a node that joins later would wait for this one: {error:#}")
            }
        }
    }

    /// A client never takes a stage, so the node still says what to start.
    #[tokio::test]
    async fn a_connected_client_does_not_hide_what_to_start() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .expect("test node should start");
        let fallback = too_large_for_this_node(20_240_000_000, 0);
        let mut peer = split_test_peer(0x21, "m", true);
        peer.role = mesh::NodeRole::Client;
        node.insert_test_peer(peer.clone()).await;
        assert!(matches!(
            split_start_retry_decision(&node, anyhow::anyhow!(NO_QUORUM), &fallback).await,
            SplitStartRetry::WaitForPeers(_)
        ));

        // A worker that is left out for now gets its own reason in the message.
        peer.role = mesh::NodeRole::Worker;
        node.insert_test_peer(peer).await;
        assert!(matches!(
            split_start_retry_decision(&node, anyhow::anyhow!(NO_QUORUM), &fallback).await,
            SplitStartRetry::Wait(_)
        ));
    }

    #[tokio::test]
    async fn a_split_whose_next_node_left_during_the_load_keeps_waiting() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .expect("test node should start");
        let fallback = too_large_for_this_node(20_240_000_000, 0);
        let opening_lanes = |kind: std::io::ErrorKind| {
            anyhow::Error::from(std::io::Error::from(kind))
                .context("persistent downstream lane did not become ready")
        };
        let left = opening_lanes(std::io::ErrorKind::UnexpectedEof);
        assert!(matches!(
            split_start_retry_decision(&node, left, &fallback).await,
            SplitStartRetry::Wait(_)
        ));
        let other_version = opening_lanes(std::io::ErrorKind::InvalidData);
        assert!(matches!(
            split_start_retry_decision(&node, other_version, &fallback).await,
            SplitStartRetry::Stop(_)
        ));
    }

    #[tokio::test]
    async fn fail_fast_still_stops_a_lone_node_with_a_model_too_large() {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .expect("test node should start");
        let fallback = CapacityFallback {
            fail_fast: true,
            ..too_large_for_this_node(20_240_000_000, 0)
        };
        match split_start_retry_decision(&node, anyhow::anyhow!(NO_QUORUM), &fallback).await {
            SplitStartRetry::Stop(error) => {
                let error = format!("{error:#}");
                assert!(error.contains("--join or --auto"), "{error}");
                assert!(
                    !error.contains(mesh_llm_events::WAITING_FOR_SPLIT_PEER),
                    "{error}"
                );
            }
            SplitStartRetry::Wait(message) | SplitStartRetry::WaitForPeers(message) => {
                panic!("fail_fast promises to abort startup: {message}")
            }
        }

        let mut client = split_test_peer(0x21, "m", true);
        client.role = mesh::NodeRole::Client;
        node.insert_test_peer(client).await;
        assert!(matches!(
            split_start_retry_decision(&node, anyhow::anyhow!(NO_QUORUM), &fallback).await,
            SplitStartRetry::Wait(_)
        ));
    }

    #[test]
    fn the_no_peer_message_says_what_to_do() {
        const OFFERED: u64 = 12_878_610_432;
        let message = no_split_peer_message(
            &too_large_for_this_node(20_240_000_000, 18_548_836_761),
            OFFERED,
        );
        assert!(message.contains("needs 20.2 GB"), "{message}");
        assert!(message.contains("plans on 12.9 GB"), "{message}");
        assert!(message.contains("serve --join"), "{message}");
        assert!(
            message.contains(mesh_llm_events::WAITING_FOR_SPLIT_PEER),
            "{message}"
        );
        assert!(message.contains("gpu.host_ram_offload = true"), "{message}");
        assert!(!message.contains("--max-vram"), "{message}");

        // Peers leave out a node that offers no memory, whoever joins it.
        let cpu_only = no_split_peer_message(&too_large_for_this_node(20_240_000_000, 0), 0);
        assert!(!cpu_only.contains("host_ram_offload"), "{cpu_only}");
        assert!(cpu_only.contains("--max-vram"), "{cpu_only}");

        // 31.4 GB with offload still falls short of 40 GB: only peers can help.
        let too_large = no_split_peer_message(
            &too_large_for_this_node(40_000_000_000, 18_548_836_761),
            OFFERED,
        );
        assert!(too_large.contains("serve --join"), "{too_large}");
        assert!(!too_large.contains("host_ram_offload"), "{too_large}");
    }
}
