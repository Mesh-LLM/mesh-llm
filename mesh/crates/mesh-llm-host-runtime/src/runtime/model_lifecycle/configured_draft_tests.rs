use super::*;
use crate::inference::skippy::test_hub::{Hub, MODEL, companion_config};
use crate::runtime::RuntimeCapacityLedger;
use serial_test::serial;

const COMPANION: &str = "mtp-applied-BF16.gguf";

/// The node started with another draft in its config.
#[tokio::test]
#[serial]
async fn an_on_demand_load_downloads_the_draft_of_its_own_config_before_it_advertises_the_model() {
    let hub = Hub::start(None).await;
    hub.stall(true);
    let node = node(u64::MAX).await;

    tokio::select! {
        loaded = load(&hub, &node) => panic!("{:?}", loaded.err()),
        () = hub.half_arrived(COMPANION) => {}
    }

    assert!(node.serving_models().await.is_empty());
    let requests = hub.requests();
    assert!(
        !requests
            .iter()
            .any(|request| request.contains("mtp-startup")),
        "{requests:?}"
    );
}

#[tokio::test]
#[serial]
async fn an_on_demand_load_that_has_no_room_downloads_no_draft() {
    let hub = Hub::start(None).await;

    let error = load(&hub, &node(0).await).await.unwrap_err();

    assert!(error.to_string().contains("capacity"), "{error:#}");
    assert_eq!(hub.requests(), [""; 0]);
}

async fn node(capacity: u64) -> mesh::Node {
    let mut node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    node.local_runtime_capacity_bytes = capacity;
    node.set_applied_config_for_test(companion_config("mtp", COMPANION))
        .await;
    node
}

async fn load(hub: &Hub, node: &mesh::Node) -> Result<api::RuntimeLoadResponse> {
    let options = RuntimeOptions::default();
    let startup = companion_config("mtp", "mtp-startup-BF16.gguf");
    let config = load::effective_model_load_config(node, &options, &startup).await;
    let (target_tx, _targets) = tokio::sync::watch::channel(election::ModelTargets::default());
    let (control_tx, _control_rx) = tokio::sync::mpsc::unbounded_channel();
    let (runtime_event_tx, _runtime_event_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut ctx = RunAutoRuntimeLoopContext {
        options: &options,
        config: &startup,
        node,
        primary_model_name: "",
        target_tx: &Arc::new(target_tx),
        control_tx: &control_tx,
        runtime_models: &mut HashMap::new(),
        runtime_survey_models: &mut HashMap::new(),
        managed_models: &mut HashMap::new(),
        runtime_capacity_ledger: &RuntimeCapacityLedger::default(),
        next_runtime_instance_sequence: &mut 0,
        runtime_instance_registry: &RuntimeInstanceRegistry::default(),
        dashboard_processes: &Default::default(),
        dashboard_context_usage: &DashboardContextUsage::default(),
        console_state: None,
        runtime_data_producer: None,
        runtime_event_tx: &runtime_event_tx,
        survey_telemetry: &survey::SurveyTelemetry::disabled(),
        startup_ready_reporter: &StartupReadyReporter::new(&[], String::new(), None, 0, None),
        openai_guardrail_policy: &crate::runtime::local::openai_guardrail_policy_handle(
            skippy_inference_api::GuardrailMode::Disabled,
        ),
        model_target_reconciliation_policy: ModelTargetReconciliationPolicy::default(),
        model_target_reconciliation_state: ModelTargetReconciliationState::default(),
    };

    load::load_runtime_model(
        &mut ctx,
        &config,
        hub.write_target().to_string_lossy().into_owned(),
        Some(MODEL.to_string()),
        String::new(),
        false,
        api::RuntimeLoadSizing::default(),
    )
    .await
}
