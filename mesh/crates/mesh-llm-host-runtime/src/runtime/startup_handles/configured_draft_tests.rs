use super::*;
use crate::inference::skippy::test_hub::{Hub, MODEL, companion_config, gguf};
use serial_test::serial;

const COMPANION: &str = "mtp-startup-BF16.gguf";

async fn launch(
    config: &plugin::MeshConfig,
    model_path: &Path,
    runtime_plan: StartupRuntimePlan,
    startup_load_gate: &Arc<tokio::sync::Mutex<()>>,
) -> Option<(StartupLaunchHandles, Instant)> {
    let (_stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
    let (_shutdown, shutdown_rx) = tokio::sync::watch::channel(false);
    launch_until_stop(
        config,
        model_path,
        runtime_plan,
        startup_load_gate,
        &mut stop_rx,
        shutdown_rx,
    )
    .await
}

async fn launch_until_stop(
    config: &plugin::MeshConfig,
    model_path: &Path,
    runtime_plan: StartupRuntimePlan,
    startup_load_gate: &Arc<tokio::sync::Mutex<()>>,
    stop_rx: &mut tokio::sync::watch::Receiver<bool>,
    shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> Option<(StartupLaunchHandles, Instant)> {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let (target_tx, _targets) = tokio::sync::watch::channel(election::ModelTargets::default());
    startup_launch_runtime(StartupLaunchRuntimeContext {
        node: &node,
        config,
        target_tx: &Arc::new(target_tx),
        model_path: &model_path.to_path_buf(),
        model_ref: MODEL,
        preindexed_split_package: None,
        config_model_id: Some(MODEL),
        runtime_profile: "",
        model_name: MODEL,
        instance_id: "startup-1",
        mmproj_path: None,
        ctx_size: None,
        pinned_gpu: None,
        device_override: None,
        compact_meta: None,
        cpu_onnx: false,
        runtime_capacity_ledger: &RuntimeCapacityLedger::default(),
        cache_type_k: None,
        cache_type_v: None,
        n_batch: None,
        n_ubatch: None,
        flash_attention: FlashAttentionType::Auto,
        parallel_override: None,
        local_source_required: false,
        split_topology_lock: None,
        return_retry: &Default::default(),
        restore_local_on_split_failure: false,
        placement: Default::default(),
        resource_planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
        openai_guardrail_policy: local::openai_guardrail_policy_handle(
            skippy_inference_api::GuardrailMode::Disabled,
        ),
        skippy_telemetry: &skippy::SkippyTelemetryOptions::off(),
        survey_telemetry: &survey::SurveyTelemetry::disabled(),
        console_state: None,
        startup_load_gate,
        shutdown_rx,
        stop_rx,
        local_capacity: 64_000_000_000,
        model_bytes: 1,
        runtime_plan,
        launch_kind: survey::SurveyLaunchKind::Startup,
    })
    .await
}

/// While one model downloads its draft, others must be able to load.
#[tokio::test]
#[serial]
async fn a_start_downloads_its_draft_without_the_load_gate() {
    let hub = Hub::start(None).await;
    let model_path = hub.write_target();
    let startup_load_gate = Arc::new(tokio::sync::Mutex::new(()));
    let _other_model_loads = startup_load_gate.lock().await;
    let config = companion_config("mtp", COMPANION);

    tokio::select! {
        _ = launch(&config, &model_path, StartupRuntimePlan::Local, &startup_load_gate) => {
            panic!("loaded without the gate")
        }
        () = hub.companion_downloaded(COMPANION) => {}
    }
}

/// Startup models run in separate tasks. A stop while the draft arrives must
/// end this load even if another model still owns the launch gate.
#[tokio::test]
#[serial]
async fn a_stopped_start_does_not_wait_for_the_load_gate_when_its_companion_arrives() {
    let hub = Hub::start(None).await;
    let target = hub.write_target();
    let gate = Arc::new(tokio::sync::Mutex::new(()));
    let _other_model = gate.lock().await;
    let (stop, mut stopping) = tokio::sync::watch::channel(false);
    let (_shutdown, shutdown_rx) = tokio::sync::watch::channel(false);
    let config = companion_config("mtp", COMPANION);
    let start = launch_until_stop(
        &config,
        &target,
        StartupRuntimePlan::Local,
        &gate,
        &mut stopping,
        shutdown_rx,
    );
    tokio::pin!(start);
    tokio::select! {
        _ = &mut start => panic!("started without the gate"),
        () = hub.companion_downloaded(COMPANION) => {}
    }
    stop.send(true).unwrap();
    let stopped = tokio::time::timeout(std::time::Duration::from_secs(30), start)
        .await
        .expect("a stopped startup load waited for the gate");
    assert!(stopped.is_none());
}

#[tokio::test]
#[serial]
async fn fail_fast_stops_a_sibling_startup_download_before_model_teardown() {
    let hub = Hub::start(None).await;
    hub.stall(true);
    let target = hub.write_target();
    let config = companion_config("mtp", COMPANION);
    let gate = Arc::new(tokio::sync::Mutex::new(()));
    let (_stop, mut stopping) = tokio::sync::watch::channel(false);
    let reporter = StartupReadyReporter::new_with_failure_policy(
        &[],
        String::new(),
        None,
        0,
        None,
        mesh_llm_config::StartupFailurePolicy::FailFast,
    );
    let start = launch_until_stop(
        &config,
        &target,
        StartupRuntimePlan::Local,
        &gate,
        &mut stopping,
        reporter.shutdown_requested.subscribe(),
    );
    tokio::pin!(start);
    tokio::select! {
        _ = &mut start => panic!("startup ended before the companion arrived"),
        () = hub.half_arrived(COMPANION) => {}
    }
    assert!(reporter.record_terminal_failure("other-model", "launch failed"));
    let stopped = tokio::time::timeout(Duration::from_secs(5), start)
        .await
        .expect("sibling download ignored fail-fast shutdown");
    assert!(stopped.is_none());
    assert!(!hub.has_companion(COMPANION));
}

#[tokio::test]
#[serial]
async fn a_companion_is_not_served_as_a_model() {
    let hub = Hub::start(None).await;
    let companion = hub.write_target();
    std::fs::write(&companion, gguf(true)).unwrap();

    let started = launch(
        &Default::default(),
        &companion,
        StartupRuntimePlan::Local,
        &Default::default(),
    )
    .await;

    assert!(started.is_none());
    let messages = hub.messages();
    assert!(messages.contains("is an MTP companion"), "{messages}");
}

/// A split that lost a peer loads the model unsplit, and only that load uses
/// the companion. This node has no capacity, so the load ends at the
/// reservation.
#[tokio::test]
#[serial]
async fn the_unsplit_load_after_a_split_downloads_its_draft_before_it_reserves_capacity() {
    let hub = Hub::start(None).await;
    unsplit_fallback(&hub, None).await;
    assert!(hub.has_companion(COMPANION), "{}", hub.messages());
}

#[tokio::test]
#[serial]
async fn a_stopped_unsplit_fallback_withdraws_the_split_and_acknowledges_the_event() {
    for signal in [StopSignal::Model, StopSignal::Node] {
        let hub = Hub::start(None).await;
        hub.stall(true);
        unsplit_fallback(&hub, Some(signal)).await;
        assert!(!hub.has_companion(COMPANION));
        assert!(!hub.messages().contains("local fallback failed"));
    }
}

enum StopSignal {
    Model,
    Node,
}

async fn register_split(ctx: &startup_loop::StartupLoopContext<'_>) {
    ctx.node
        .claim_host_role(mesh::HostRoleClaim::LocalModel, ctx.api_port)
        .await;
    register_runtime_instance(
        ctx.runtime_instance_registry,
        ctx.node,
        RuntimeModelRegistration {
            primary_model_name: MODEL,
            model_name: MODEL,
            instance_id: ctx.instance_id,
            context_length: Some(8192),
            thinking: None,
            backend: None,
            task_executor: None,
            port: 0,
            capabilities: Default::default(),
            workload_class: mesh::ModelWorkloadClass::CausalGeneration,
            discovery_metadata: None,
            receipts: false,
        },
    )
    .await;
    upsert_dashboard_process(
        ctx.dashboard_processes,
        local_process_payload(MODEL, Some(ctx.instance_id), "", "split", 0, 1, 1, 8192),
    )
    .await;
    assert!(matches!(ctx.node.role().await, mesh::NodeRole::Host { .. }));
    assert!(
        ctx.runtime_instance_registry
            .lock()
            .await
            .contains_key(MODEL)
    );
    assert_eq!(ctx.dashboard_processes.lock().await.len(), 1);
    assert_eq!(ctx.node.hosted_models().await, [MODEL]);
    assert_eq!(ctx.node.serving_models().await, [MODEL]);
    assert_eq!(ctx.node.native_models().await.unwrap().len(), 1);
}

async fn assert_split_withdrawn(ctx: &startup_loop::StartupLoopContext<'_>) {
    assert!(ctx.node.hosted_models().await.is_empty());
    assert!(ctx.node.serving_models().await.is_empty());
    assert!(ctx.node.native_models().await.unwrap().is_empty());
    assert!(ctx.runtime_instance_registry.lock().await.is_empty());
    assert!(ctx.dashboard_processes.lock().await.is_empty());
}

fn assert_fallback_outcome(
    outcome: startup_loop::StartupLoopControl,
    ack: SplitCoordinatorAck,
    stop_during_download: bool,
) {
    use startup_loop::StartupLoopControl::{Break, RelaunchSplit};
    if stop_during_download {
        assert!(matches!(
            (outcome, ack),
            (Break, SplitCoordinatorAck::Accepted)
        ));
    } else {
        // A completed download reaches admission and the zero-capacity node refuses the load.
        assert!(matches!(
            (outcome, ack),
            (RelaunchSplit, SplitCoordinatorAck::Failed)
        ));
    }
}

async fn unsplit_fallback(hub: &Hub, stop_during_download: Option<StopSignal>) {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let (target_tx, _targets) = tokio::sync::watch::channel(election::ModelTargets::default());
    let lifecycle = InstanceLifecycleRecord::new(InstanceLifecycleState::Serving, 8);
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let (shutdown, shutdown_rx) = tokio::sync::watch::channel(false);
    let ctx = startup_loop::StartupLoopContext {
        shutdown_rx,
        node: &node,
        stop_rx: &stop_rx,
        config: &companion_config("mtp", COMPANION),
        target_tx: &Arc::new(target_tx),
        model_path: &hub.write_target(),
        model_ref: MODEL,
        preindexed_split_package: None,
        config_model_id: Some(MODEL),
        runtime_profile: "",
        readiness_index: 0,
        instance_id: "startup-1",
        primary_model_name: MODEL,
        mmproj_path: None,
        ctx_size: None,
        pinned_gpu: None,
        device_override: None,
        compact_meta: None,
        cpu_onnx: false,
        runtime_capacity_ledger: &RuntimeCapacityLedger::default(),
        cache_type_k: None,
        cache_type_v: None,
        n_batch: None,
        n_ubatch: None,
        flash_attention: FlashAttentionType::Auto,
        parallel_override: None,
        local_source_required: false,
        resource_planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
        openai_guardrail_policy: local::openai_guardrail_policy_handle(
            skippy_inference_api::GuardrailMode::Disabled,
        ),
        skippy_telemetry: &skippy::SkippyTelemetryOptions::off(),
        survey_telemetry: &survey::SurveyTelemetry::disabled(),
        launch_kind: survey::SurveyLaunchKind::Startup,
        dashboard_processes: &Default::default(),
        dashboard_context_usage: &DashboardContextUsage::default(),
        runtime_instance_registry: &RuntimeInstanceRegistry::default(),
        console_state: None,
        api_port: 0,
        runtime_data_producer: None,
        lifecycle: &Arc::new(tokio::sync::Mutex::new(lifecycle)),
        lifecycle_port: &Default::default(),
    };

    let survey_loaded_model =
        ctx.survey_telemetry
            .model(startup_loop::startup_fallback_survey_spec(
                &ctx, MODEL, None, None,
            ));
    let mut state = startup_loop::StartupLoopState {
        loaded_name: MODEL.to_string(),
        handle: None,
        death_rx: tokio::sync::oneshot::channel().1,
        split_cleanup: None,
        split_event_rx: None,
        survey_loaded_model,
        capacity_reservation: None,
        survey_exited_unexpectedly: false,
    };
    let (ack, acknowledged) = tokio::sync::oneshot::channel();
    let event = local::SplitCoordinatorLocalFallbackEvent {
        reason: "test",
        generation: 1,
        topology_id: "topology".to_string(),
        run_id: "run".to_string(),
        unavailable_stage_nodes: Vec::new(),
        ack,
    };

    register_split(&ctx).await;
    let fallback = startup_loop::startup_load_unsplit(&ctx, &mut state, event, true, 0, 0, 1);
    let stop = async {
        if let Some(signal) = &stop_during_download {
            hub.half_arrived(COMPANION).await;
            // Observe the model while the download is stalled, before cancellation.
            assert_split_withdrawn(&ctx).await;
            match signal {
                StopSignal::Model => stop_tx.send(true).unwrap(),
                StopSignal::Node => shutdown.send(true).unwrap(),
            }
        }
    };
    let (outcome, ()) = tokio::join!(
        tokio::time::timeout(Duration::from_secs(90), fallback),
        stop,
    );
    let outcome = outcome.expect("unsplit fallback ignored shutdown");
    assert_fallback_outcome(
        outcome,
        acknowledged.await.unwrap(),
        stop_during_download.is_some(),
    );
    assert!(state.handle.is_none(), "loaded without capacity");
    startup_loop::startup_shutdown_local_model_loop(&ctx, &mut state, &mut None).await;
    assert_eq!(node.role().await, mesh::NodeRole::Worker);
    assert_split_withdrawn(&ctx).await;
}

/// Every node of a split starts here, and none loads a companion. The missing
/// model ends the start.
#[tokio::test]
#[serial]
async fn a_split_start_downloads_no_companion() {
    let hub = Hub::start(None).await;
    let plan = StartupRuntimePlan::Split {
        reason: SplitRuntimeReason::Forced,
    };

    let started = launch(
        &companion_config("mtp", COMPANION),
        Path::new("/missing/target.gguf"),
        plan,
        &Arc::new(tokio::sync::Mutex::new(())),
    )
    .await;

    assert!(started.is_none());
    let requests = hub.requests();
    let for_companion = |path: &String| path.contains("companion");
    assert!(!requests.iter().any(for_companion), "{requests:?}");
}
