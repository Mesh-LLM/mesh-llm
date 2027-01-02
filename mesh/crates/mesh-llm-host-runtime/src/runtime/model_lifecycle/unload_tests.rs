//! A stopped startup task may exit or be aborted without a load-finished event.
use super::*;
use crate::runtime::{
    run_auto::initialize_run_auto_runtime_state, run_auto_handle_control_request,
};
use tokio::sync::{oneshot, oneshot::error::TryRecvError, watch};

const MODEL: &str = "org/stacked@main:model.gguf";
const ALIAS: &str = "org/stacked:model.gguf";
const PROFILE: &str = "low-ctx";
const INSTANCE: &str = "runtime-low";

type LoadReply = oneshot::Receiver<Result<api::RuntimeLoadResponse>>;

async fn stack_load(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    spec: &str,
    profile: &str,
) -> LoadReply {
    assert!(
        ctx.model_target_reconciliation_state
            .is_load_pending(spec, profile)
    );
    let (resp, mut rx) = oneshot::channel();
    let request = api::RuntimeControlRequest::Load {
        spec: spec.into(),
        config_model_id: None,
        profile: profile.into(),
        sizing: Default::default(),
        resp,
    };
    run_auto_handle_control_request(ctx, request).await;
    assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
    rx
}

async fn unload(
    ctx: &mut RunAutoRuntimeLoopContext<'_>,
    target: UnloadTarget,
    options: UnloadOptions,
) -> Result<api::RuntimeUnloadResponse> {
    let (resp, mut rx) = oneshot::channel();
    let request = api::RuntimeControlRequest::Unload {
        target,
        options,
        resp,
    };
    run_auto_handle_control_request(ctx, request).await;
    rx.try_recv().expect("unload answered")
}

fn starting_model(cooperative: bool) -> (ManagedModelController, oneshot::Receiver<()>) {
    let (stop_tx, mut stop_rx) = watch::channel(false);
    let (stopped, outcome) = oneshot::channel();
    let task = tokio::spawn(async move {
        if !cooperative {
            std::future::pending::<()>().await;
        }
        stop_rx.wait_for(|stop| *stop).await.unwrap();
        stopped.send(()).unwrap();
    });
    let controller = ManagedModelController {
        model_name: MODEL.into(),
        profile: PROFILE.into(),
        stop_tx,
        task,
        lifecycle: Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
            InstanceLifecycleState::Planned,
            32,
        ))),
        port: Default::default(),
    };
    (controller, outcome)
}

async fn check_stacked_loads(target: UnloadTarget, options: UnloadOptions, cooperative: bool) {
    let runtime = RuntimeOptions::default();
    let mut state = initialize_run_auto_runtime_state(&runtime);
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let mut ctx = RunAutoRuntimeLoopContext {
        options: &runtime,
        config: &plugin::MeshConfig::default(),
        node: &node,
        primary_model_name: MODEL,
        target_tx: &Arc::new(watch::channel(election::ModelTargets::default()).0),
        control_tx: &tokio::sync::mpsc::unbounded_channel().0,
        runtime_models: &mut state.runtime_models,
        runtime_survey_models: &mut state.runtime_survey_models,
        managed_models: &mut state.managed_models,
        runtime_capacity_ledger: &state.runtime_capacity_ledger,
        next_runtime_instance_sequence: &mut state.next_runtime_instance_sequence,
        runtime_instance_registry: &state.runtime_instance_registry,
        dashboard_processes: &state.dashboard_processes,
        dashboard_context_usage: &state.dashboard_context_usage,
        console_state: None,
        runtime_data_producer: None,
        runtime_event_tx: &tokio::sync::mpsc::unbounded_channel().0,
        survey_telemetry: &survey::SurveyTelemetry::disabled(),
        startup_ready_reporter: &StartupReadyReporter::new(&[], String::new(), None, 0, None),
        openai_guardrail_policy: &state.openai_guardrail_policy,
        model_target_reconciliation_policy: ModelTargetReconciliationPolicy::default(),
        model_target_reconciliation_state: ModelTargetReconciliationState::default(),
        waiting_startup_models: Default::default(),
    };
    for profile in [PROFILE, ""] {
        ctx.model_target_reconciliation_state
            .mark_load_started(MODEL, profile);
    }
    let mut first = stack_load(&mut ctx, MODEL, PROFILE).await;
    let mut second = stack_load(&mut ctx, ALIAS, PROFILE).await;
    let other = stack_load(&mut ctx, MODEL, "").await;

    // An unresolved unload must leave the pending load and both callers alone.
    let missing = unload(&mut ctx, UnloadTarget::Model(MODEL.into()), options.clone()).await;
    assert!(missing.unwrap_err().to_string().contains("not loaded"));
    assert!(matches!(first.try_recv(), Err(TryRecvError::Empty)));
    assert!(matches!(second.try_recv(), Err(TryRecvError::Empty)));
    assert!(
        ctx.model_target_reconciliation_state
            .manual_unload_models
            .is_empty()
    );

    let (controller, mut stopped) = starting_model(cooperative);
    ctx.managed_models.insert(INSTANCE.into(), controller);
    let response = unload(&mut ctx, target, options).await.unwrap();
    assert!(response.unloaded);
    assert_eq!(response.instance_id, INSTANCE);
    assert_eq!(
        stopped.try_recv(),
        if cooperative {
            Ok(())
        } else {
            Err(TryRecvError::Closed)
        }
    );
    assert!(ctx.managed_models.is_empty());
    assert_cancelled_loads(
        &ctx.model_target_reconciliation_state,
        [first, second],
        other,
    );
}

fn assert_cancelled_loads(
    state: &ModelTargetReconciliationState,
    callers: [LoadReply; 2],
    mut other: LoadReply,
) {
    for mut caller in callers {
        let error = caller
            .try_recv()
            .expect("manual unload left a stacked load unanswered")
            .unwrap_err();
        assert!(error.to_string().contains("unloaded"), "{error:#}");
    }
    assert!(!state.is_load_pending(MODEL, PROFILE));
    assert!(!state.is_load_pending(ALIAS, PROFILE));
    assert!(state.failed_models.is_empty());
    assert!(
        state
            .manual_unload_models
            .contains_key(&(MODEL.into(), PROFILE.into()))
    );
    assert!(state.is_load_pending(MODEL, ""));
    assert!(matches!(other.try_recv(), Err(TryRecvError::Empty)));
}

#[tokio::test]
#[serial_test::serial(runtime_event_engine_state)]
async fn clean_unload_answers_stacked_loads() {
    check_stacked_loads(
        UnloadTarget::Model(MODEL.into()),
        UnloadOptions::default(),
        true,
    )
    .await;
}

#[tokio::test]
#[serial_test::serial(runtime_event_engine_state)]
async fn forced_unload_answers_stacked_loads() {
    let options = UnloadOptions {
        force: true,
        ..Default::default()
    };
    check_stacked_loads(UnloadTarget::Instance(INSTANCE.into()), options, false).await;
}

#[tokio::test]
#[serial_test::serial(runtime_event_engine_state)]
async fn drain_timeout_answers_stacked_loads() {
    let options = UnloadOptions {
        drain_timeout: Duration::ZERO,
        force: false,
    };
    check_stacked_loads(UnloadTarget::Instance(INSTANCE.into()), options, false).await;
}
