use super::*;
use crate::inference::skippy::test_hub::{Hub, MODEL, companion_config};
use crate::runtime::{RuntimeCapacityLedger, RuntimeCapacityPool};
use serial_test::serial;

const COMPANION: &str = "mtp-applied-BF16.gguf";

/// The node started with another draft in its config.
#[tokio::test]
#[serial]
#[serial(runtime_event_engine_state)]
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
#[serial(runtime_event_engine_state)]
async fn an_on_demand_load_that_has_no_room_downloads_no_draft() {
    let hub = Hub::start(None).await;

    let error = load(&hub, &node(0).await).await.unwrap_err();

    assert!(error.to_string().contains("capacity"), "{error:#}");
    assert_eq!(hub.requests(), [""; 0]);
}

/// Stop an embedded node while a second downloader fills the cache. Keep the
/// load unpolled between the stop and the completed download so both are
/// visible when it wakes, regardless of which task the executor runs first.
#[tokio::test]
#[serial]
#[serial(runtime_event_engine_state)]
async fn a_stopped_load_does_not_advertise_the_model_when_its_companion_arrives() {
    let hub = Hub::start(None).await;
    let node = node(u64::MAX).await;
    let ledger = RuntimeCapacityLedger::default();
    let lock = hub.companion_lock(COMPANION);
    std::fs::create_dir_all(lock.parent().unwrap()).unwrap();
    let writer = std::fs::File::create(lock).unwrap();
    writer.lock().unwrap();
    let (stop, stopping) = tokio::sync::watch::channel(false);
    let loading = crate::sdk::embedded_shutdown::SHUTDOWN
        .scope(stopping, load_with_ledger(&hub, &node, &ledger));
    tokio::pin!(loading);
    let waiting = format!("Waiting for another download of {COMPANION}");
    tokio::select! {
        result = &mut loading => panic!("did not wait for the companion: {:?}", result.err()),
        () = hub.said(&waiting) => {}
    }
    assert!(ledger.used_bytes(&RuntimeCapacityPool::Node) > 0);
    assert!(node.serving_models().await.is_empty());

    stop.send(true).unwrap();
    drop(writer);
    crate::models::catalog::download_hf_repo_file("owner/companion-GGUF", None, COMPANION)
        .await
        .unwrap();
    assert!(hub.has_companion(COMPANION));
    let config = companion_config("mtp", COMPANION);
    assert!(mesh_llm_skippy_adapter::config::missing_draft_source(&config, Some(MODEL)).is_none());

    // Publishing updates the assignment before it refreshes the descriptors.
    // Hold that refresh so an erroneous launch cannot reach a native runtime
    // or undo the assignment before we observe it.
    let _descriptors = node.served_model_descriptors.lock().await;
    let assigned = async {
        while node.serving_models().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    let error = tokio::select! {
        result = &mut loading => result.unwrap_err(),
        () = assigned => panic!("a stopped load advertised the model after the companion arrived"),
        () = tokio::time::sleep(Duration::from_secs(60)) => panic!("load ignored shutdown"),
    };
    assert!(error.to_string().contains("stopping"), "{error:#}");
    assert!(node.serving_models().await.is_empty());
    assert_eq!(ledger.used_bytes(&RuntimeCapacityPool::Node), 0);
    assert!(!hub.messages().contains("Could not download the draft"));
}

/// The control loop cannot read its queued Shutdown while it awaits this load.
/// Keep the cache lock held until the load has released its capacity.
#[tokio::test]
#[serial]
#[serial(runtime_event_engine_state)]
async fn fail_fast_cancels_a_companion_wait_before_the_control_loop_reads_shutdown() {
    use crate::runtime::shutdown_signal::{node_stopping, waited_for_by_node};
    use futures_util::FutureExt;
    use mesh_llm_config::StartupFailurePolicy;

    // A process signal from another test stays delivered permanently. Start
    // with a fresh process so only this node's fail-fast can wake the load.
    const CHILD: &str = "MESH_LLM_TEST_FAIL_FAST_COMPANION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let test = concat!(
            module_path!(),
            "::fail_fast_cancels_a_companion_wait_before_the_control_loop_reads_shutdown"
        );
        let test = test.split_once("::").map_or(test, |(_, path)| path);
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let hub = Hub::start(None).await;
    let node = node(u64::MAX).await;
    let ledger = RuntimeCapacityLedger::default();
    let lock = hub.companion_lock(COMPANION);
    std::fs::create_dir_all(lock.parent().unwrap()).unwrap();
    let writer = std::fs::File::create(lock).unwrap();
    writer.lock().unwrap();
    let reporter = StartupReadyReporter::new_with_failure_policy(
        &[],
        String::new(),
        None,
        0,
        None,
        StartupFailurePolicy::FailFast,
    );
    let startup = reporter.clone();
    let loading = waited_for_by_node(
        reporter.shutdown_requested.clone(),
        load_with_ledger(&hub, &node, &ledger),
    );
    tokio::pin!(loading);
    let waiting = format!("Waiting for another download of {COMPANION}");
    tokio::select! {
        result = &mut loading => panic!("did not wait for the companion: {:?}", result.err()),
        () = hub.said(&waiting) => {}
    }
    assert!(ledger.used_bytes(&RuntimeCapacityPool::Node) > 0);
    assert!(startup.record_terminal_failure("another-model", "launch failed"));
    // A late subscriber sees this failure too. Other nodes remain independent.
    let stopping = |sender| waited_for_by_node(sender, node_stopping()).now_or_never();
    assert_eq!(stopping(reporter.shutdown_requested.clone()), Some(()));
    assert_eq!(stopping(tokio::sync::watch::Sender::new(false)), None);

    let error = tokio::time::timeout(Duration::from_secs(30), loading)
        .await
        .expect("fail-fast did not wake the blocked load")
        .unwrap_err();
    assert!(error.to_string().contains("stopping"), "{error:#}");
    assert!(node.serving_models().await.is_empty());
    assert_eq!(ledger.used_bytes(&RuntimeCapacityPool::Node), 0);
    assert!(!hub.has_companion(COMPANION));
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
    load_with_ledger(hub, node, &RuntimeCapacityLedger::default()).await
}

async fn load_with_ledger(
    hub: &Hub,
    node: &mesh::Node,
    ledger: &RuntimeCapacityLedger,
) -> Result<api::RuntimeLoadResponse> {
    load_with_options(hub, node, ledger, Default::default()).await
}

#[tokio::test]
#[serial]
#[serial(runtime_event_engine_state)]
async fn a_local_only_load_with_a_missing_companion_never_contacts_the_hub() {
    let hub = Hub::start(None).await;
    let node = node(u64::MAX).await;
    let ledger = RuntimeCapacityLedger::default();
    let options = load::RuntimeLoadOptions {
        local_only: true,
        ..Default::default()
    };
    let error = load_with_options(&hub, &node, &ledger, options)
        .await
        .unwrap_err();
    assert!(hub.requests().is_empty(), "{error:#}");
    assert!(node.serving_models().await.is_empty());
    assert_eq!(ledger.used_bytes(&RuntimeCapacityPool::Node), 0);
    assert!(error.to_string().contains(COMPANION), "{error:#}");
}

async fn load_with_options(
    hub: &Hub,
    node: &mesh::Node,
    ledger: &RuntimeCapacityLedger,
    load_options: load::RuntimeLoadOptions<'_>,
) -> Result<api::RuntimeLoadResponse> {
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
        runtime_capacity_ledger: ledger,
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
        waiting_startup_models: Default::default(),
    };

    load::load_runtime_model(
        &mut ctx,
        &config,
        hub.write_target().to_string_lossy().into_owned(),
        Some(MODEL.to_string()),
        String::new(),
        load_options,
    )
    .await
}
