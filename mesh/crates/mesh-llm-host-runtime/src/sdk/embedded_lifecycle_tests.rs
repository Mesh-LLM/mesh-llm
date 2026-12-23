//! Real SDK lifecycle regressions. Each scenario runs in a disposable process:
//! native state and environment are process-wide, and a stuck worker must not
//! hang the test runner or escape a successful stop assertion.
use super::*;
use std::net::{Ipv4Addr, TcpListener};
use std::process::{Command, Stdio};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Notify;

const CHILD: &str = "MESH_EMBEDDED_LIFECYCLE_CHILD";
// Child processes inherit the parent environment at spawn; serialize with
// other environment fixtures so a concurrent test cannot supply their config.
#[test]
#[serial_test::serial]
#[ignore = "real embedded serving; requires an installed compatible native runtime"]
fn stop_during_download_releases_runtime_and_restarts() {
    isolated(
        "stop_during_download_releases_runtime_and_restarts",
        download_scenario,
    );
}

#[test]
#[serial_test::serial]
fn stop_during_join_releases_runtime_and_restarts() {
    isolated(
        "stop_during_join_releases_runtime_and_restarts",
        join_scenario,
    );
}

#[test]
#[serial_test::serial]
fn stop_releases_quic_before_caller_blocking_pool_runs() {
    isolated(
        "stop_releases_quic_before_caller_blocking_pool_runs",
        busy_caller_pool_scenario,
    );
}

#[test]
#[serial_test::serial]
fn cancelling_startup_releases_runtime_and_restarts() {
    isolated(
        "cancelling_startup_releases_runtime_and_restarts",
        cancelled_startup_scenario,
    );
}

#[test]
#[serial_test::serial]
fn in_memory_configuration_starts_and_restarts_without_config_files() {
    isolated(
        "in_memory_configuration_starts_and_restarts_without_config_files",
        in_memory_configuration_scenario,
    );
}

async fn in_memory_configuration_scenario() {
    let temp = std::path::PathBuf::from(std::env::var_os(CHILD).unwrap());
    let legacy_toml = r#"
        [logging]
        enabled = false
        [[plugin]]
        name = "telemetry"
        enabled = false
        [[plugin]]
        name = "blobstore"
        enabled = false
    "#;
    let mut isolated = isolated_config();
    isolated.admission.owner_required = true;
    let owner = crate::crypto::OwnerKeypair::generate();
    crate::crypto::save_keystore(
        isolated.admission.owner_key.as_ref().unwrap(),
        &owner,
        None,
        false,
    )
    .expect("prepare owner identity");
    let control_token = crate::api::owner_control_token::load_or_create_owner_control_token(
        isolated.admission.owner_key.as_deref(),
    )
    .expect("prepare owner-control credential");
    isolated.admission.trust_policy = Some(EmbeddedTrustPolicy::RequireOwned);
    isolated.admission.trusted_owners = vec![owner.owner_id()];
    let state_dir = temp.join("profile");
    for parallel in [1, 2] {
        let mut editor = crate::plugin::ConfigEditor::new(crate::plugin::MeshConfig::default());
        for plugin in ["telemetry", "blobstore"] {
            editor.upsert_plugin(plugin).unwrap().enabled(false);
        }
        let mut mesh = editor.into_config();
        mesh.logging.enabled = false;
        mesh.gpu.parallel = Some(parallel);
        let mut document = EmbeddedMeshConfigDocument::default();
        *document.mesh_mut() = mesh;
        let mut config = document
            .into_builder()
            .client()
            .state_dir(&state_dir)
            .build();
        config.http = isolated.http.clone();
        config.network = isolated.network.clone();
        config.admission = isolated.admission.clone();
        let handle = start_embedded_node(config)
            .await
            .expect("start from memory");
        check_in_memory_owner_config(&handle, &control_token, parallel).await;
        handle.stop().await.expect("stop the embedded node");
    }
    assert!(
        !state_dir.exists(),
        "config startup must not create the profile directory"
    );
    assert!(!temp.join("config.toml").exists());

    let legacy_path = temp.join("legacy.toml");
    std::fs::write(&legacy_path, legacy_toml).unwrap();
    isolated.storage.config_path = Some(legacy_path.clone());
    let legacy = start_embedded_node(isolated)
        .await
        .expect("start with config_path");
    legacy
        .status()
        .await
        .expect("file-backed node serves requests");
    legacy.stop().await.expect("stop the file-backed node");
    assert!(
        temp.join("home/.mesh-llm/node-ownership.json").exists(),
        "the certificate belongs in the test home, not the real one"
    );
    assert_eq!(std::fs::read_to_string(legacy_path).unwrap(), legacy_toml);
}

async fn check_in_memory_owner_config(
    handle: &EmbeddedServeHandle,
    control_token: &str,
    parallel: usize,
) {
    let url = handle.console_url();
    // The management listener handles one request per connection.
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();
    let bootstrap: serde_json::Value = client
        .get(format!("{url}/api/runtime/control-bootstrap"))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let endpoint = bootstrap["endpoint"]
        .as_str()
        .expect("owner control is enabled");
    let get_config = || async {
        let reply: serde_json::Value = client
            .post(format!("{url}/api/runtime/control/get-config"))
            .bearer_auth(control_token)
            .json(&serde_json::json!({"endpoint": endpoint}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json()
            .await
            .unwrap();
        reply["snapshot"].clone()
    };
    let mut snapshot = get_config().await;
    assert_eq!(snapshot["revision"], 0);
    assert_eq!(snapshot["config"]["gpu"]["parallel"], parallel);
    snapshot["config"]["gpu"]["parallel"] = serde_json::json!(4);
    let reply: serde_json::Value = client
        .post(format!("{url}/api/runtime/control/apply-config"))
        .bearer_auth(control_token)
        .json(&serde_json::json!({
            "endpoint": endpoint,
            "expected_revision": 0,
            "config": snapshot["config"],
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(reply["success"], true, "owner apply: {reply}");
    let updated = get_config().await;
    assert_eq!(updated["revision"], 1);
    assert_eq!(updated["config"]["gpu"]["parallel"], 4);
}

#[test]
#[serial_test::serial]
#[ignore = "native inference; requires MESH_EMBEDDED_TEST_GGUF and an installed native runtime"]
fn cancelled_download_can_restart_and_generate() {
    isolated(
        "cancelled_download_can_restart_and_generate",
        inference_scenario,
    );
}

#[test]
#[serial_test::serial]
#[ignore = "native serving; requires MESH_TEST_CHAT_GGUF and MESH_TEST_CLEF_REF"]
fn clef_loads_on_demand_alongside_chat() {
    isolated_with_hub(
        "clef_loads_on_demand_alongside_chat",
        clef_alongside_chat_scenario,
        Duration::from_secs(780),
        TestHub::Configured,
    );
}

async fn clef_alongside_chat_scenario() {
    use super::native::Model;
    use super::task::{TaskRequest, TaskResponse, TaskRouting};
    use mesh_llm_config::{PrefixCacheConfig, SpeculativeConfig};
    use mesh_llm_events::{OutputEvent, OutputSink, set_output_sink};
    use mesh_llm_types::mesh::ModelWorkloadClass;
    use serde_json::json;

    struct ModelEvents;
    impl OutputSink for ModelEvents {
        fn emit_event(&self, event: OutputEvent) -> std::io::Result<()> {
            match event {
                OutputEvent::Error { message, .. }
                | OutputEvent::Fatal { message, .. }
                | OutputEvent::Warning { message, .. } => eprintln!("{message}"),
                OutputEvent::ModelReady { model, .. } => eprintln!("Ready {model}"),
                _ => {}
            }
            Ok(())
        }
    }

    set_output_sink(std::sync::Arc::new(ModelEvents));
    let state = tempfile::tempdir().unwrap();
    let chat = std::env::var("MESH_TEST_CHAT_GGUF").expect("local chat GGUF");
    let clef = std::env::var("MESH_TEST_CLEF_REF").expect("Clef GGUF reference");
    let mut document = EmbeddedMeshConfigDocument::default();
    document
        .edit_mesh(|mesh| {
            mesh.upsert_model(&chat, String::new())?
                .context_size(8192)
                .parallel(1);
            mesh.upsert_model(&clef, String::new())?
                .context_size(2048)
                .parallel(1);
            mesh.disable_plugin("telemetry")?
                .disable_plugin("blobstore")?;
            Ok(())
        })
        .unwrap();
    let mesh = document.mesh_mut();
    let defaults = mesh.defaults.get_or_insert_with(Default::default);
    let fit = defaults.model_fit.get_or_insert_with(Default::default);
    fit.cache_type_k = Some("q8_0".into());
    fit.cache_type_v = Some("q8_0".into());
    fit.prefix_cache = Some(PrefixCacheConfig {
        enabled: Some(true),
        ..Default::default()
    });
    let speculative = defaults
        .speculative
        .get_or_insert_with(SpeculativeConfig::default);
    speculative.mode = Some("disabled".into());
    speculative.strategy = Some("disabled".into());
    speculative.pairing_fault = Some("warn_disable".into());
    let clef_config = &mut mesh.models[1];
    clef_config.lifecycle.load = mesh_llm_config::managed_models::ModelLoadPolicy::OnDemand;
    clef_config.lifecycle.prefetch = false;
    let api = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let console = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let (api_port, console_port) = (
        api.local_addr().unwrap().port(),
        console.local_addr().unwrap().port(),
    );
    drop((api, console));
    let node = start_embedded_node(
        document
            .into_builder()
            .serve()
            .api_port(api_port)
            .console_port(console_port)
            .disable_iroh_relays(true)
            .state_dir(state.path())
            .publish(false)
            .auto_join(false)
            .build(),
    )
    .await
    .unwrap();

    let models = tokio::time::timeout(Duration::from_secs(360), async {
        loop {
            let models = node.models().await.unwrap();
            if !models.is_empty() {
                break models;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await;
    let models = match models {
        Ok(models) => models,
        Err(error) => panic!("chat model did not become ready: {error}"),
    };
    let is_decision = |model: &Model| {
        model
            .descriptor
            .metadata
            .as_ref()
            .and_then(|meta| meta.workload_class)
            == Some(ModelWorkloadClass::Decision)
    };
    assert_eq!(models.len(), 1);
    assert!(!models.iter().any(is_decision));
    let chat_target = &models[0].target;
    eprintln!("Chat model is ready, requesting a Clef decision");

    let request = TaskRequest::Decide {
        input: "I was charged twice for one order and need a refund.".into(),
        schema: json!({
            "type":"object",
            "additionalProperties":false,
            "required":["team"],
            "properties":{"team":{"type":"string","enum":["billing","technical"]}}
        }),
        steps: None,
        samples: None,
        think: None,
    };
    let result = tokio::time::timeout(
        Duration::from_secs(300),
        node.run_task_with_routing(&clef, request, TaskRouting::LocalOnly),
    )
    .await
    .expect("on-demand Clef decision")
    .unwrap();
    let TaskResponse::Decide { value, .. } = result else {
        panic!("expected a decision response, got {result:?}");
    };
    assert_eq!(value, json!({"team":"billing"}));
    let models = node.models().await.unwrap();
    assert!(
        models.iter().any(is_decision),
        "catalog after Clef decision: {models:?}"
    );
    assert!(models.iter().any(|model| &model.target == chat_target));
    eprintln!("Clef returned {value}; the chat target is still registered");
    node.stop().await.unwrap();
    mesh_llm_events::clear_output_sink();
}

async fn inference_scenario() {
    use sha2::Digest;
    let model =
        std::env::var("MESH_EMBEDDED_TEST_GGUF").expect("path to pinned stories15M-q4_0.gguf");
    let bytes = std::fs::read(&model).unwrap();
    assert_eq!(
        hex::encode(sha2::Sha256::digest(&bytes)),
        "66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739",
        "native acceptance uses the documented pinned model"
    );
    let mut config = cancel_download().await;
    config.serving.models = vec![model];
    config.network.enumerate_host = true;
    let handle = start_embedded_node(config)
        .await
        .expect("restart serving after cancellation");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .unwrap();
    let model = tokio::time::timeout(Duration::from_secs(45), async {
        loop {
            let response: serde_json::Value = client
                .get(format!("{}/models", handle.api_base_url()))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if let Some(model) = response["data"].as_array().and_then(|models| {
                models
                    .iter()
                    .filter_map(|model| model["id"].as_str())
                    .find(|model| !matches!(*model, "auto" | "mesh"))
            }) {
                break model.to_string();
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("restarted model becomes ready");
    let response = client.post(format!("{}/chat/completions", handle.api_base_url()))
        .json(&serde_json::json!({"model": model, "messages": [{"role": "user", "content": "Once upon a time"}], "max_tokens": 8, "temperature": 0}))
        .send().await.unwrap();
    let status = response.status();
    let body: serde_json::Value = response.json().await.unwrap();
    assert!(status.is_success(), "inference failed: {body}");
    assert!(
        body["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|text| !text.trim().is_empty()),
        "no generated response: {body}"
    );
    assert!(
        body["usage"]["completion_tokens"]
            .as_u64()
            .is_some_and(|tokens| tokens > 0)
    );
    tokio::time::timeout(Duration::from_secs(5), handle.stop())
        .await
        .unwrap()
        .unwrap();
}

enum TestHub {
    Fixture,
    Configured,
}

fn isolated<F: std::future::Future<Output = ()>>(name: &str, scenario: fn() -> F) {
    // The offline scenarios have shorter waits for startup, restart and teardown.
    isolated_with_hub(name, scenario, Duration::from_secs(150), TestHub::Fixture);
}

fn isolated_with_hub<F: std::future::Future<Output = ()>>(
    name: &str,
    scenario: fn() -> F,
    timeout: Duration,
    hub: TestHub,
) {
    if std::env::var_os(CHILD).is_some() {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap()
            .block_on(scenario());
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    // Preserve installed runtimes for opt-in native tests, but fall back to the
    // fixture when HOME and platform cache paths are unavailable.
    let runtime_cache = std::env::var_os("MESH_LLM_NATIVE_RUNTIME_CACHE_DIR")
        .filter(|path| !path.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            crate::system::native_runtime_install::default_native_runtime_cache()
                .ok()
                .map(|cache| cache.root().to_path_buf())
        })
        .unwrap_or_else(|| temp.path().join("native-runtimes"));
    let executable = std::env::current_exe().unwrap();
    #[cfg(target_os = "macos")]
    let executable = {
        // CoreFoundation scans the executable's directory during initialization.
        // A large Cargo deps directory can consume the lifecycle deadline before
        // the node starts. Run identical bytes from this isolated fixture instead.
        let isolated_executable = temp.path().join("host-runtime-tests");
        std::fs::hard_link(&executable, &isolated_executable)
            .or_else(|_| std::fs::copy(&executable, &isolated_executable).map(|_| ()))
            .expect("stage the unchanged child test executable");
        isolated_executable
    };
    let log = std::fs::File::create(temp.path().join("child.log")).unwrap();
    let home = temp.path().join("home");
    let mut command = Command::new(executable);
    if matches!(hub, TestHub::Fixture) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        command
            .env("HF_ENDPOINT", endpoint)
            .env("HF_HOME", temp.path().join("hf"))
            .env("HF_HUB_CACHE", temp.path().join("hf/hub"))
            .env("HF_XET_CACHE", temp.path().join("hf/xet"))
            .env_remove("HF_TOKEN")
            .env_remove("HUGGING_FACE_HUB_TOKEN");
    }
    let mut child = command
        .args([
            "--exact",
            &format!("sdk::embedded_lifecycle_tests::{name}"),
            "--include-ignored",
            "--nocapture",
        ])
        .env(CHILD, temp.path())
        .env(mesh_llm_config::MESH_LLM_NO_UPDATE_CHECK_ENV, "1")
        .env("MESH_LLM_NATIVE_RUNTIME_CACHE_DIR", runtime_cache)
        .env("MESH_LLM_RUNTIME_ROOT", temp.path().join("runtime"))
        .env("MESH_LLM_NODE_KEY_PATH", temp.path().join("node.key"))
        .env("MESH_LLM_DATA_DIR", temp.path().join("data"))
        .env("CAPSULES_DATA_DIR", temp.path().join("capsules"))
        .env("XDG_CACHE_HOME", temp.path().join("cache"))
        // The node keeps its state under ~/.mesh-llm; keep it out of the real
        // home, which may also be read-only or missing. `dirs::home_dir()`
        // ignores HOME on Windows, hence the test home and key path too.
        .env("HOME", &home)
        .env("MESH_LLM_TEST_HOME", &home)
        .env("MESH_LLM_NODE_KEY_PATH", home.join(".mesh-llm").join("key"))
        .env_remove("MESH_LLM_EPHEMERAL_KEY")
        .stdout(Stdio::from(log.try_clone().unwrap()))
        .stderr(Stdio::from(log))
        .spawn()
        .unwrap();
    let deadline = Instant::now() + timeout;
    let result = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break Some(status);
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let output = std::fs::read_to_string(temp.path().join("child.log")).unwrap();
    assert!(
        result.is_some_and(|status| status.success()),
        "child failed or leaked runtime threads: {result:?}\n{output}"
    );
}

async fn download_scenario() {
    restart_and_stop(cancel_download().await).await;
}

async fn cancel_download() -> EmbeddedMeshNodeConfig {
    use mesh_llm_events::{LogFormat, ModelProgressStatus, OutputEvent, OutputSink};

    struct ProgressSink(Arc<Notify>);
    impl OutputSink for ProgressSink {
        fn mode(&self) -> LogFormat {
            LogFormat::Json
        }

        fn emit_event(&self, event: OutputEvent) -> std::io::Result<()> {
            if matches!(
                event,
                OutputEvent::ModelDownloadProgress {
                    file: Some(file),
                    downloaded_bytes: Some(_),
                    total_bytes: Some(1_048_576),
                    status: ModelProgressStatus::Downloading,
                    ..
                } if file == "model.gguf"
            ) {
                self.0.notify_one();
            }
            Ok(())
        }
    }

    let progress = Arc::new(Notify::new());
    mesh_llm_events::set_output_sink(Arc::new(ProgressSink(progress.clone())));
    let server = StalledHub::start().await;
    let mut config = isolated_config();
    config.mode = EmbeddedMeshNodeMode::Serve;
    config.serving.models = vec!["owner/repo@main:model.gguf".into()];
    let handle = start_embedded_node(config.clone())
        .await
        .expect("start real serving SDK");
    tokio::time::timeout(Duration::from_secs(30), server.downloading.notified())
        .await
        .expect("fixture must observe an active model transfer before cancellation");
    tokio::time::timeout(Duration::from_secs(10), progress.notified())
        .await
        .expect("the embedded output sink receives file progress during the transfer");
    handle
        .status()
        .await
        .expect("status remains available during download");
    // The fixture NEVER completes its response. Only cancellation can release
    // this operation; a longer download timeout cannot make this test pass.
    tokio::time::timeout(Duration::from_secs(5), handle.stop())
        .await
        .expect("stop must interrupt the stalled transfer")
        .expect("runtime stopped cleanly");
    tokio::time::timeout(Duration::from_secs(2), server.disconnected.notified())
        .await
        .expect("stop closed the download connection");
    config
}

fn isolated_config() -> EmbeddedMeshNodeConfig {
    let temp = std::path::PathBuf::from(std::env::var_os(CHILD).unwrap());
    let api = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let console = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let mut config = EmbeddedMeshNodeConfig::default();
    config.http.api_port = api.local_addr().unwrap().port();
    config.http.console_port = console.local_addr().unwrap().port();
    config.network.disable_iroh_relays = true;
    config.network.enumerate_host = false;
    config.network.bind_ip = Some(Ipv4Addr::LOCALHOST.into());
    let quic = std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    config.network.bind_port = Some(quic.local_addr().unwrap().port());
    config.network.mesh_name = Some("sdk-cancellation-regression".into());
    config.admission.owner_key = Some(temp.join("owner.json"));
    drop((api, console, quic));
    config.mode = EmbeddedMeshNodeMode::Client;
    config
}

async fn restart_and_stop(mut config: EmbeddedMeshNodeConfig) {
    for port in [config.http.api_port, config.http.console_port] {
        TcpListener::bind((Ipv4Addr::LOCALHOST, port)).expect("stop released listener");
    }
    std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, config.network.bind_port.unwrap()))
        .expect("stop released QUIC listener");
    config.network.join_tokens.clear();
    config.mode = EmbeddedMeshNodeMode::Client;
    config.serving.models.clear();
    let restarted = start_embedded_node(config)
        .await
        .expect("restart on the same ports");
    restarted.status().await.expect("restarted SDK responds");
    tokio::time::timeout(Duration::from_secs(5), restarted.stop())
        .await
        .expect("restarted runtime stops promptly")
        .unwrap();
}

async fn unresponsive_peer() -> (tokio::net::UdpSocket, String) {
    use base64::Engine;
    let socket = tokio::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let address = iroh::EndpointAddr::new(iroh::SecretKey::generate().public())
        .with_ip_addr(socket.local_addr().unwrap());
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .encode(serde_json::to_vec(&address).unwrap());
    (socket, token)
}

async fn join_scenario() {
    let config = isolated_config();
    let (peer, token) = unresponsive_peer().await;
    let handle = start_embedded_node(config.clone()).await.unwrap();
    {
        let join = handle.join_token(token);
        tokio::pin!(join);
        let mut packet = [0; 2048];
        tokio::time::timeout(Duration::from_secs(10), async {
            tokio::select! {
                result = &mut join => panic!("join finished before the fixture gate: {result:?}"),
                packet = peer.recv(&mut packet) => { packet.unwrap(); }
            }
        })
        .await
        .expect("peer observed an actual dial");
        // Dropping the caller's join future does not withdraw the runtime's
        // queued command. Shutdown must interrupt that operation itself.
    }
    handle.status().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), handle.stop())
        .await
        .expect("shutdown preempts in-flight join")
        .unwrap();
    restart_and_stop(config).await;
}

/// Require the QUIC port to be reusable before the caller's blocking worker runs.
async fn busy_caller_pool_scenario() {
    let config = isolated_config();
    let handle = start_embedded_node(config.clone()).await.unwrap();
    let stop = handle.stop();
    tokio::pin!(stop);
    // Poll once to enqueue the runtime-thread join on the caller's sole
    // blocking worker, then queue a blocker behind it. Any socket close
    // deferred to the caller after that join must wait for our release.
    assert!(futures_util::poll!(&mut stop).is_pending());
    let (release, wait) = std::sync::mpsc::channel::<()>();
    let (started, running) = tokio::sync::oneshot::channel();
    let blocker = tokio::task::spawn_blocking(move || {
        let _ = started.send(());
        let _ = wait.recv();
    });
    tokio::time::timeout(Duration::from_secs(10), stop)
        .await
        .expect("stop joins its worker without waiting for the caller's pool")
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), running)
        .await
        .expect("caller blocking worker reaches the fixture gate")
        .unwrap();
    let rebound =
        std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, config.network.bind_port.unwrap()));
    // Release even on failure, so the fixture cannot hang runtime teardown.
    drop(release);
    blocker.await.unwrap();
    drop(rebound.expect("stop released QUIC before caller-side deferred cleanup"));
    restart_and_stop(config).await;
}

async fn cancelled_startup_scenario() {
    let mut config = isolated_config();
    let (peer, token) = unresponsive_peer().await;
    config.network.join_tokens = vec![token];
    // Startup must outlast the 30s dial wait below (the default startup timeout
    // equals it), so only the abort can release the runtime, never a
    // startup-timeout cleanup. The restart keeps the default timeout.
    let mut startup_config = config.clone();
    startup_config.startup_timeout = Duration::from_secs(60);
    let mut startup = tokio::spawn(start_embedded_node(startup_config));
    let mut packet = [0; 2048];
    // Cold startup can compete with the full workspace suite on busy builders.
    // Wait for its dial before measuring the cancellation barriers below.
    tokio::time::timeout(Duration::from_secs(30), async {
        tokio::select! {
            result = &mut startup => match result {
                Ok(Err(error)) => panic!("startup failed before dialing the fixture: {error:#}"),
                Ok(Ok(_)) => panic!("startup returned before dialing the fixture"),
                Err(error) => panic!("startup task failed before dialing the fixture: {error}"),
            },
            packet = peer.recv(&mut packet) => { packet.unwrap(); }
        }
    })
    .await
    .expect("startup is dialing the fixture");
    assert!(
        !startup.is_finished(),
        "fixture must hold startup before it returns a handle"
    );
    startup.abort();
    assert!(matches!(startup.await, Err(error) if error.is_cancelled()));
    // Rebinding the QUIC port is a completion barrier for the runtime created
    // before the startup future was dropped, not just for that future.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if std::net::UdpSocket::bind((Ipv4Addr::LOCALHOST, config.network.bind_port.unwrap()))
                .is_ok()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelled startup releases its runtime");
    restart_and_stop(config).await;
}

struct StalledHub {
    downloading: Arc<Notify>,
    disconnected: Arc<Notify>,
    task: tokio::task::JoinHandle<()>,
}

impl StalledHub {
    async fn start() -> Self {
        let endpoint = std::env::var("HF_ENDPOINT").unwrap();
        let listener = tokio::net::TcpListener::bind(endpoint.trim_start_matches("http://"))
            .await
            .unwrap();
        let downloading = Arc::new(Notify::new());
        let disconnected = Arc::new(Notify::new());
        let started = downloading.clone();
        let closed = disconnected.clone();
        let task = tokio::spawn(async move {
            let mut requests = tokio::task::JoinSet::new();
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                requests.spawn(serve_hub_request(stream, started.clone(), closed.clone()));
            }
        });
        Self {
            downloading,
            disconnected,
            task,
        }
    }
}

impl Drop for StalledHub {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn serve_hub_request(
    mut stream: tokio::net::TcpStream,
    started: Arc<Notify>,
    closed: Arc<Notify>,
) {
    let mut request = Vec::new();
    while !request.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        if stream.read_exact(&mut byte).await.is_err() {
            return;
        }
        request.push(byte[0]);
    }
    let request = String::from_utf8(request).unwrap();
    if request.contains("/api/models/owner/repo") {
        let body = r#"{"id":"owner/repo","sha":"0123456789012345678901234567890123456789","siblings":[{"rfilename":"model.gguf","size":1048576}]}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
    } else if request.contains("/resolve/") && request.contains("model.gguf") {
        let header = "HTTP/1.1 200 OK\r\nContent-Length: 1048576\r\nETag: \"fixture-blob\"\r\nx-repo-commit: 0123456789012345678901234567890123456789\r\nConnection: close\r\n\r\n";
        stream.write_all(header.as_bytes()).await.unwrap();
        if request.starts_with("HEAD ") {
            return;
        }
        stream.write_all(b"GGUF").await.unwrap();
        started.notify_one();
        let mut byte = [0];
        let _ = stream.read(&mut byte).await;
        closed.notify_one();
    } else {
        stream
            .write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
            )
            .await
            .unwrap();
    }
}

#[cfg(windows)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial_test::serial]
#[serial_test::serial(runtime_event_engine_state)]
async fn embedded_listen_all_rejects_foreign_loopback_console() {
    let foreign = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind foreign console");
    let console_port = foreign.local_addr().expect("foreign address").port();
    let api = TcpListener::bind("127.0.0.1:0").expect("reserve API port");
    let api_port = api.local_addr().expect("API address").port();
    drop(api);

    let result = start_embedded_serve(EmbeddedServeConfig {
        mode: EmbeddedMeshNodeMode::Client,
        api_port,
        console_port,
        listen_all: true,
        startup_timeout: Duration::from_secs(30),
        ..EmbeddedServeConfig::default()
    })
    .await;

    if let Ok(handle) = result {
        let _ = handle.stop().await;
        panic!("embedded startup must reject a foreign loopback console");
    }
}
