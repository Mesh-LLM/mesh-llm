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
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let (target_tx, _targets) = tokio::sync::watch::channel(election::ModelTargets::default());
    let (_stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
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
        placement: Default::default(),
        resource_planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
        openai_guardrail_policy: local::openai_guardrail_policy_handle(
            skippy_inference_api::GuardrailMode::Disabled,
        ),
        skippy_telemetry: &skippy::SkippyTelemetryOptions::off(),
        survey_telemetry: &survey::SurveyTelemetry::disabled(),
        console_state: None,
        startup_load_gate,
        stop_rx: &mut stop_rx,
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
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let (target_tx, _targets) = tokio::sync::watch::channel(election::ModelTargets::default());
    let lifecycle = InstanceLifecycleRecord::new(InstanceLifecycleState::Serving, 8);
    let ctx = startup_loop::StartupLoopContext {
        node: &node,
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
    let event = local::SplitCoordinatorLocalFallbackEvent {
        reason: "test",
        generation: 1,
        topology_id: "topology".to_string(),
        run_id: "run".to_string(),
        unavailable_stage_nodes: Vec::new(),
        ack: tokio::sync::oneshot::channel().0,
    };

    startup_loop::startup_load_unsplit(&ctx, &mut state, event, true, 0, 0, 1).await;

    assert!(state.handle.is_none(), "loaded without capacity");
    assert!(hub.has_companion(COMPANION), "{}", hub.messages());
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
