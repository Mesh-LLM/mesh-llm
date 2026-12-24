use super::*;
use crate::inference::skippy::test_hub::{Hub, MODEL, companion_config};
use crate::runtime::RuntimeCapacityLedger;
use serial_test::serial;

const COMPANION: &str = "mtp-on-demand-BF16.gguf";

#[tokio::test]
#[serial]
async fn an_on_demand_load_downloads_a_draft_it_needs_before_it_reserves_capacity() {
    let hub = Hub::start(None).await;

    let error = load_without_capacity(&hub).await;

    assert!(hub.has_companion(COMPANION), "{error:#}");
}

/// The test node has no capacity, so this load ends at the reservation, before
/// it advertises the model.
async fn load_without_capacity(hub: &Hub) -> anyhow::Error {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let config = companion_config("mtp", COMPANION);
    let (target_tx, _targets) = tokio::sync::watch::channel(election::ModelTargets::default());
    let (control_tx, _control_rx) = tokio::sync::mpsc::unbounded_channel();
    let (runtime_event_tx, _runtime_event_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut ctx = RunAutoRuntimeLoopContext {
        options: &RuntimeOptions::default(),
        config: &config,
        node: &node,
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

    let result = load::load_runtime_model(
        &mut ctx,
        &config,
        hub.write_target().to_string_lossy().into_owned(),
        Some(MODEL.to_string()),
        String::new(),
        false,
        api::RuntimeLoadSizing::default(),
    )
    .await;

    let error = result.expect_err("the node has no capacity");
    assert!(node.serving_models().await.is_empty(), "{error:#}");
    error
}
