use super::super::control_loop::{run_auto_finish_load_intent, run_auto_handle_model_intent};
use super::super::model_lifecycle::model_target_reconciliation_policy;
use super::super::run_auto::{
    RunAutoRuntimeState, RuntimeUnloadCandidate, RuntimeUnloadOwner,
    initialize_run_auto_runtime_state,
};
use super::super::survey::SurveyTelemetry;
use super::super::{
    InstanceLifecycleRecord, InstanceLifecycleState, IntentSource, ManagedModelController,
    ModelIntent, ModelTargetReconciliationState, RunAutoRuntimeLoopContext, StartupReadyReporter,
    UnloadTarget,
};
use super::*;
use crate::api::RuntimeLoadResponse;
use crate::inference::election::ModelTargets;
use crate::mesh::{Node, NodeRole};
use crate::models::download_policy::set_download_policy_for_test;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, watch};

/// Whether this is the process to run `test` in. No failure counts as one of the
/// network while `HF_HUB_OFFLINE` is on, and whoever runs the tests may have set it.
fn runs_online(test: &str) -> bool {
    let test = format!("{}::{test}", module_path!());
    mesh_llm_config::env_override_in_child_for_test(&test, "HF_HUB_OFFLINE", "0")
}

/// The error of a Hub request when each connection gets `response` and is closed.
async fn hub_error(response: &'static str) -> anyhow::Error {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let _ = socket.read(&mut [0; 4096]).await;
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.shutdown().await;
        }
    });
    request_error(&endpoint).await
}

async fn request_error(endpoint: &str) -> anyhow::Error {
    let _ = skippy_model_hf::configure_hf_tls_provider();
    let hub = hf_hub::HFClientBuilder::new()
        .endpoint(endpoint)
        .retry_max_attempts(0)
        .build()
        .unwrap();
    let error = hub.model("org", "repo").info().send().await.unwrap_err();
    anyhow::Error::from(error).context("Fetch Hugging Face repo org/repo@main")
}

#[tokio::test]
async fn only_failures_of_the_network_are_worth_waiting_for() {
    if !runs_online("only_failures_of_the_network_are_worth_waiting_for") {
        return;
    }
    let closed_port = {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        format!("http://{}", listener.local_addr().unwrap())
    };
    for (case, error) in [
        ("closed port", request_error(&closed_port).await),
        ("no answer", hub_error("").await),
        (
            "cut transfer",
            hub_error("HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{\"id\":").await,
        ),
        (
            "overloaded",
            hub_error("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n").await,
        ),
        (
            "too many requests",
            hub_error("HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n").await,
        ),
    ] {
        assert!(is_network_failure(&error), "{case}: {error:?}");
    }
    for (case, error) in [
        (
            "unknown repository",
            hub_error("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n").await,
        ),
        (
            "gated repository",
            hub_error("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n").await,
        ),
        (
            "not the Hub",
            hub_error("HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\n<html/>").await,
        ),
        ("text", anyhow::anyhow!("Network error: connection reset")),
    ] {
        assert!(!is_network_failure(&error), "{case}: {error:?}");
    }
}

#[tokio::test]
async fn a_name_is_worth_waiting_for_while_no_catalog_can_be_read() {
    if !runs_online("a_name_is_worth_waiting_for_while_no_catalog_can_be_read") {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    // SAFETY: this process runs no other test.
    unsafe {
        std::env::set_var("HF_HOME", home.path());
        // Nothing listens on port 1, unlike a freed port another socket can take.
        std::env::set_var("HF_ENDPOINT", "http://127.0.0.1:1");
        std::env::set_var("SKIPPY_HF_RETRY_MAX_ATTEMPTS", "0");
    }
    let may_come_back = async |name: &str| {
        let (options, config) = (RuntimeOptions::default(), plugin::MeshConfig::default());
        let resolved = resolve_eager_startup_models(&options, &config, &[spec(name, None)]).await;
        is_network_failure(&resolved.unwrap_err())
    };

    assert!(may_come_back("Some-Model-Q4_K_M").await);
    assert!(!may_come_back(r"C:\models\missing.gguf").await);

    let _catalog = crate::models::remote_catalog::set_catalog_entries_for_test(Vec::new());
    assert!(!may_come_back("Some-Model-Q4_K_M").await);
}

#[tokio::test]
async fn a_model_is_tried_again_less_and_less_often_until_it_resolves() {
    if !runs_online("a_model_is_tried_again_less_and_less_often_until_it_resolves") {
        return;
    }
    let offline = Cell::new(Some(hub_error("").await));
    tokio::time::pause();
    let started = tokio::time::Instant::now();
    let probes = Cell::new(0);

    let resolved = retry_while_offline(
        "org/repo:Q8_0",
        || {
            probes.set(probes.get() + 1);
            std::future::ready(probes.get() > 6)
        },
        || std::future::ready(offline.take().map_or(Ok("resolved"), Err)),
    )
    .await;

    assert_eq!(resolved.unwrap(), "resolved");
    assert_eq!(probes.get(), 8);
    let waited = 15 + 30 + 60 + 120 + 240 + 300 + 300 + 300;
    assert_eq!(started.elapsed().as_secs(), waited);
}

#[tokio::test(start_paused = true)]
async fn a_final_error_ends_the_wait() {
    let attempts = Cell::new(0);
    let resolved: Result<()> = retry_while_offline(
        "org/repo:Q8_0",
        || std::future::ready(true),
        || {
            attempts.set(attempts.get() + 1);
            std::future::ready(Err(anyhow::anyhow!("no such file")))
        },
    )
    .await;

    assert_eq!(resolved.unwrap_err().to_string(), "no such file");
    assert_eq!(attempts.get(), 1);
}

fn spec(model_ref: &str, config_model_id: Option<&str>) -> StartupModelSpec {
    StartupModelSpec {
        model_ref: PathBuf::from(model_ref),
        declared_ref: None,
        config_model_id: config_model_id.map(str::to_string),
        mmproj_ref: None,
        ctx_size: None,
        gpu_id: None,
        cli_device_override: false,
        resolve_pinned_gpu: false,
        parallel: None,
        cache_type_k: None,
        cache_type_v: None,
        n_batch: None,
        n_ubatch: None,
        flash_attention: skippy_protocol::FlashAttentionType::Auto,
        local_source_required: false,
        profile: String::new(),
    }
}

fn plan(declared_ref: &str) -> StartupModelPlan {
    StartupModelPlan {
        declared_ref: declared_ref.to_string(),
        model_source: declared_ref.to_string(),
        resolved_path: PathBuf::from("missing.gguf"),
        ..Default::default()
    }
}

#[tokio::test]
#[serial_test::serial]
async fn a_model_source_plugin_is_tried_while_hugging_face_does_not_answer() {
    let sources = vec!["mirror".into(), "huggingface".into()];
    let _policy = set_download_policy_for_test(
        vec!["huggingface".into()],
        BTreeMap::from([("small".into(), sources)]),
        None,
        None,
    );
    let mirrored = spec("org/first:Q8_0", Some("small"));
    let other = spec("org/second:Q8_0", None);

    assert!(may_be_fetched(&mirrored, std::future::ready(false)).await);
    assert!(!may_be_fetched(&other, std::future::ready(false)).await);
    assert!(may_be_fetched(&other, std::future::ready(true)).await);
}

#[tokio::test]
async fn a_cancelled_model_never_comes_back() {
    let mut models = WaitingStartupModels::default();
    models.spawn("first", &spec("org/first:Q8_0", None), async {
        Ok(vec![plan("org/first:Q8_0")])
    });
    models.spawn("second", &spec("org/second:Q8_0", Some("small")), async {
        Ok(vec![plan("org/second:Q8_0")])
    });
    assert_eq!(
        models.resolution(),
        StartupResolution::Names(vec![
            "org/first:Q8_0".into(),
            "org/second:Q8_0".into(),
            "small".into()
        ])
    );
    // Both have their answer by now, and the control loop has not read it yet.
    tokio::task::yield_now().await;

    assert!(!models.cancel("org/first:Q4_K_M", ""));
    assert!(!models.cancel("org/first:Q8_0", "other"));
    assert!(models.cancel("org/first@main:Q8_0", ""));

    assert_eq!(models.next().await.unwrap().intent_id, "second");
    assert!(models.next().await.is_none());
    assert_eq!(models.resolution(), StartupResolution::Done);
}

/// What the control loop of a node holds, with one startup model that waits.
struct WaitingNode {
    options: RuntimeOptions,
    config: plugin::MeshConfig,
    node: Node,
    state: RunAutoRuntimeState,
    target_tx: Arc<watch::Sender<ModelTargets>>,
    control: mpsc::UnboundedSender<crate::api::RuntimeControlRequest>,
    events: mpsc::UnboundedSender<super::super::RuntimeEvent>,
    survey: SurveyTelemetry,
    ready: StartupReadyReporter,
}

const MODEL: &str = "org/repo:Q8_0";

impl WaitingNode {
    async fn new() -> Self {
        let options = RuntimeOptions::default();
        Self {
            state: initialize_run_auto_runtime_state(&options),
            options,
            config: plugin::MeshConfig::default(),
            node: Node::new_for_tests(NodeRole::Worker).await.unwrap(),
            target_tx: Arc::new(watch::channel(ModelTargets::default()).0),
            control: mpsc::unbounded_channel().0,
            events: mpsc::unbounded_channel().0,
            survey: SurveyTelemetry::disabled(),
            ready: StartupReadyReporter::new(&[MODEL.into()], String::new(), None, 0, None),
        }
    }

    /// The context of the loop, and the intent of the model.
    fn context(&mut self) -> (RunAutoRuntimeLoopContext<'_>, String) {
        let mut desired = ModelTargetReconciliationState::default();
        let intent_id = desired.add_desired(MODEL, "", IntentSource::StartupConfig);
        let mut models = WaitingStartupModels::default();
        models.spawn(&intent_id, &spec(MODEL, None), std::future::pending());
        let context = RunAutoRuntimeLoopContext {
            options: &self.options,
            config: &self.config,
            node: &self.node,
            primary_model_name: MODEL,
            target_tx: &self.target_tx,
            control_tx: &self.control,
            runtime_models: &mut self.state.runtime_models,
            runtime_survey_models: &mut self.state.runtime_survey_models,
            managed_models: &mut self.state.managed_models,
            runtime_capacity_ledger: &self.state.runtime_capacity_ledger,
            next_runtime_instance_sequence: &mut self.state.next_runtime_instance_sequence,
            runtime_instance_registry: &self.state.runtime_instance_registry,
            dashboard_processes: &self.state.dashboard_processes,
            dashboard_context_usage: &self.state.dashboard_context_usage,
            console_state: None,
            runtime_data_producer: None,
            runtime_event_tx: &self.events,
            survey_telemetry: &self.survey,
            startup_ready_reporter: &self.ready,
            openai_guardrail_policy: &self.state.openai_guardrail_policy,
            model_target_reconciliation_policy: model_target_reconciliation_policy(&self.config),
            model_target_reconciliation_state: desired,
            waiting_startup_models: models,
        };
        (context, intent_id)
    }
}

fn unload() -> ModelIntent {
    ModelIntent::Unload {
        intent_id: None,
        canonical_model_ref: None,
        target: UnloadTarget::Model(MODEL.into()),
        options: Default::default(),
        source: IntentSource::ApiUnload,
        completion: None,
    }
}

#[tokio::test]
async fn an_unload_ends_the_wait() {
    let mut node = WaitingNode::new().await;
    let (mut ctx, _) = node.context();
    let waiting = ctx.waiting_startup_models.resolution();
    ctx.node.set_startup_resolution(waiting).await;
    assert!(ctx.node.startup_model_may_be(MODEL).await);

    run_auto_handle_model_intent(&mut ctx, unload()).await;

    assert!(ctx.waiting_startup_models.waiting.is_empty());
    assert!(!ctx.node.startup_model_may_be(MODEL).await);
}

#[tokio::test]
async fn a_load_that_fails_does_not_end_the_wait() {
    let mut node = WaitingNode::new().await;
    // With this policy, the load fails before it fetches anything.
    node.config = toml::from_str("defaults.skippy.source_policy = 'local-required'").unwrap();
    let (mut ctx, _) = node.context();
    let (completion, answer) = oneshot::channel();

    let load = ModelIntent::Load {
        intent_id: None,
        spec: MODEL.into(),
        config_model_id: None,
        profile: String::new(),
        sizing: Default::default(),
        source: IntentSource::OwnerLoad,
        completion: Some(completion),
    };
    run_auto_handle_model_intent(&mut ctx, load).await;

    assert!(answer.await.unwrap().is_err());
    assert_eq!(ctx.waiting_startup_models.waiting.len(), 1);
    assert!(ctx.model_target_reconciliation_state.is_desired(MODEL, ""));
}

#[tokio::test]
async fn a_load_that_works_ends_the_wait() {
    for asked in [MODEL, "a-catalog-name"] {
        let mut node = WaitingNode::new().await;
        let (mut ctx, _) = node.context();
        let loaded = RuntimeLoadResponse {
            model_ref: asked.into(),
            model: MODEL.into(),
            instance_id: "instance".into(),
            profile: String::new(),
            backend: None,
            context_length: None,
        };

        run_auto_finish_load_intent(&mut ctx, "load", asked, "", &[], Ok(loaded)).await;

        assert!(ctx.waiting_startup_models.waiting.is_empty(), "{asked}");
    }
}

#[tokio::test]
async fn a_model_that_had_to_wait_starts_next_to_the_others() {
    let mut node = WaitingNode::new().await;
    let running = "org/running:Q8_0".to_string();
    node.node.set_models(vec![running.clone()]).await;
    node.node.set_serving_models(vec![running.clone()]).await;
    let requested = vec![running.clone(), "a-catalog-name".into()];
    node.node.set_requested_models(requested).await;
    let (mut ctx, intent_id) = node.context();
    ctx.waiting_startup_models.record_started(&[plan(&running)]);

    let settled = SettledStartupModel {
        intent_id,
        name: "a-catalog-name".into(),
        result: Ok(vec![plan(MODEL)]),
    };
    start_settled_startup_model(&mut ctx, settled).await;

    // Its task shares the gate the other startup models load behind.
    assert_eq!(Arc::strong_count(&ctx.waiting_startup_models.load_gate), 2);
    for controller in ctx.managed_models.values() {
        controller.task.abort();
    }
    let started: Vec<_> = ctx
        .managed_models
        .values()
        .map(|controller| controller.model_name.as_str())
        .collect();
    assert_eq!(started, [MODEL]);
    assert!(
        ctx.model_target_reconciliation_state
            .is_load_pending(MODEL, "")
    );
    let expected = [running, MODEL.to_string()];
    assert_eq!(ctx.node.models().await, expected);
    assert_eq!(ctx.node.serving_models().await, expected);
    assert_eq!(ctx.node.requested_models().await, expected);
}

fn loaded_model(profile: &str) -> ManagedModelController {
    let (stop_tx, mut stop_rx) = watch::channel(false);
    ManagedModelController {
        model_name: MODEL.into(),
        profile: profile.into(),
        readiness_index: 0,
        stop_tx,
        task: tokio::spawn(async move {
            let _ = stop_rx.changed().await;
        }),
        lifecycle: Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
            InstanceLifecycleState::Serving,
            1,
        ))),
        port: Default::default(),
    }
}

#[tokio::test]
async fn an_unloaded_model_does_not_make_the_runtime_ready() {
    let mut node = WaitingNode::new().await;
    let (mut ctx, _) = node.context();
    ctx.startup_ready_reporter.expect_models(2);
    let ready = ctx
        .startup_ready_reporter
        .mark_ready_and_build_event(0, MODEL);
    assert!(ready.is_none(), "another model is still loading");
    ctx.managed_models
        .insert("runtime-1".into(), loaded_model(""));

    run_auto_handle_model_intent(&mut ctx, unload()).await;

    assert!(ctx.managed_models.is_empty());
    let ready = ctx.startup_ready_reporter.mark_failed_and_build_event(1);
    assert!(ready.is_none(), "no model is left: {ready:?}");
}

#[tokio::test]
async fn an_unload_also_ends_the_wait_of_another_profile() {
    let mut node = WaitingNode::new().await;
    let (mut ctx, _) = node.context();
    ctx.managed_models
        .insert("runtime-1".into(), loaded_model("gaming"));

    run_auto_handle_model_intent(&mut ctx, unload()).await;

    assert!(ctx.managed_models.is_empty());
    assert!(ctx.waiting_startup_models.waiting.is_empty());
}

#[test]
fn an_unload_by_the_loaded_name_also_reaches_the_config_entry() {
    let loaded = RuntimeUnloadCandidate {
        owner: RuntimeUnloadOwner::Runtime,
        config_model_id: Some(MODEL.into()),
        instance_id: "runtime-1".into(),
        model_name: "short-name".into(),
        profile: "gaming".into(),
    };
    let names: Vec<_> = unloaded_model_names("short-name", Some(&loaded)).collect();
    assert_eq!(names, ["short-name", MODEL]);
    assert_eq!(unloaded_model_names(MODEL, None).count(), 1);
}

#[tokio::test]
async fn a_model_unloaded_while_it_resolved_does_not_start() {
    let mut node = WaitingNode::new().await;
    let (mut ctx, intent_id) = node.context();
    ctx.model_target_reconciliation_state.suppress_desired(
        MODEL,
        "",
        None,
        IntentSource::ApiUnload,
        false,
    );

    let settled = SettledStartupModel {
        intent_id,
        name: MODEL.into(),
        result: Ok(vec![plan(MODEL)]),
    };
    start_settled_startup_model(&mut ctx, settled).await;

    assert!(ctx.managed_models.is_empty());
}
