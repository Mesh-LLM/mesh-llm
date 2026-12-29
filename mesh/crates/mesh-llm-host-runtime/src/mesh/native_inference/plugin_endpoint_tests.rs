//! A plugin's OpenAI endpoint is a native target over the real plugin protocol:
//! listed, sized and answered in process and over a real mesh link, like a
//! native backend.
use super::*;
use crate::plugin::{
    InProcessPlugins, PluginHostMode, PluginManager, ResolvedPlugins, in_process_builtin_spec,
};
use mesh_llm_plugin::{PluginMetadata, PluginRuntime, SimplePlugin};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const MODEL: &str = "plugin-model";

/// A minimal OpenAI server: a listing with context, and a chat that answers in
/// one response or two streamed chunks. Records each chat body.
async fn spawn_upstream() -> (String, Arc<std::sync::Mutex<Vec<serde_json::Value>>>) {
    spawn_gated_upstream(None, false).await
}

async fn spawn_gated_upstream(
    chat_gate: Option<Arc<tokio::sync::Notify>>,
    truncate: bool,
) -> (String, Arc<std::sync::Mutex<Vec<serde_json::Value>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}/v1", listener.local_addr().unwrap());
    let bodies: Arc<std::sync::Mutex<Vec<serde_json::Value>>> = Default::default();
    let seen = bodies.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let seen = seen.clone();
            let chat_gate = chat_gate.clone();
            tokio::spawn(async move {
                let mut request = Vec::new();
                let mut buf = [0u8; 8192];
                let (head, body) = loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    if n == 0 {
                        return;
                    }
                    request.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&request).to_string();
                    let Some((head, body)) = text.split_once("\r\n\r\n") else {
                        continue;
                    };
                    let length = head
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if body.len() >= length {
                        break (head.to_string(), body.to_string());
                    }
                };
                let (content_type, payload) = if head.starts_with("GET /v1/models") {
                    (
                        "application/json",
                        format!(r#"{{"data":[{{"id":"{MODEL}","context_length":32768}}]}}"#),
                    )
                } else {
                    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
                    let streaming = body["stream"] == true;
                    seen.lock().unwrap().push(body);
                    if streaming {
                        let chunk = |text: &str| {
                            format!(
                                "data: {{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"{MODEL}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}},\"finish_reason\":null}}]}}\n\n"
                            )
                        };
                        (
                            "text/event-stream",
                            format!("{}{}data: [DONE]\n\n", chunk("hel"), chunk("lo")),
                        )
                    } else {
                        (
                            "application/json",
                            format!(
                                r#"{{"id":"c","object":"chat.completion","created":0,"model":"{MODEL}","choices":[{{"index":0,"message":{{"role":"assistant","content":"hello"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}}}"#
                            ),
                        )
                    }
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                if let Some(gate) = chat_gate
                    && head.starts_with("POST ")
                {
                    // Hold a unary response before headers, or a stream before its terminal event.
                    let split = response.find("data: [DONE]").unwrap_or(0);
                    let _ = stream.write_all(&response.as_bytes()[..split]).await;
                    gate.notified().await;
                    if !truncate {
                        let _ = stream.write_all(&response.as_bytes()[split..]).await;
                    }
                } else {
                    let _ = stream.write_all(response.as_bytes()).await;
                }
                let _ = stream.shutdown().await;
            });
        }
    });
    (address, bodies)
}

async fn plugin_node(address: String) -> Node {
    plugin_node_with_address(move || address.clone()).await
}

async fn plugin_node_with_address(address: impl Fn() -> String + Send + Sync + 'static) -> Node {
    let node = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    let runner: crate::plugin::InProcessPluginRunner = Arc::new(move |stream| {
        let manifest = mesh_llm_plugin::plugin_manifest()
            .item(mesh_llm_plugin::openai_http_inference_endpoint(
                "upstream",
                address(),
            ))
            .build();
        let plugin = SimplePlugin::new(
            PluginMetadata::new(
                "engine",
                "1.0.0",
                mesh_llm_plugin::plugin_server_info(
                    "engine",
                    "1.0.0",
                    "Engine",
                    "Serves a model",
                    None::<String>,
                ),
            )
            .with_manifest(manifest),
        );
        Box::pin(PluginRuntime::run_with_stream(plugin, stream))
    });
    let mut spec = in_process_builtin_spec("engine");
    spec.startup.optional = false;
    let (mesh_tx, _mesh_rx) = tokio::sync::mpsc::channel(16);
    let manager = PluginManager::start_with_in_process(
        &ResolvedPlugins {
            externals: vec![spec],
            inactive: Vec::new(),
        },
        PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
        InProcessPlugins::default().with("engine", runner),
    )
    .await
    .unwrap();
    *node.plugin_manager.lock().await = Some(manager);
    node
}

fn call(provider: &Node, stream: bool) -> NativeChatRequest {
    NativeChatRequest {
        target: ModelTarget {
            provider_node_id: provider.id().to_string(),
            serving_id: MODEL.into(),
        },
        request: serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        }))
        .unwrap(),
    }
}

async fn streamed_text(node: &Node, provider: &Node) -> String {
    let mut stream = node
        .native_chat_completion_stream(call(provider, true))
        .await
        .unwrap();
    let mut text = String::new();
    while let Some(chunk) = stream.next_chunk().await {
        let chunk = chunk.unwrap();
        text.push_str(
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .unwrap_or(""),
        );
    }
    text
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plugin_endpoint_model_is_a_native_target_locally_and_over_real_mesh() {
    let (address, bodies) = spawn_upstream().await;
    let provider = plugin_node(address).await;

    let (handle, _) = crate::sdk::EmbeddedServeHandle::for_native_task_test(provider.clone());
    let capacity = handle
        .runtime_capacity(MODEL)
        .unwrap()
        .expect("capacity observed before discovery");
    assert_eq!(capacity.execution_lanes, 1);
    assert_eq!(capacity.context_tokens_per_lane, 32768);
    let models = provider.native_models().await.unwrap();
    let local = models
        .iter()
        .find(|model| model.target.serving_id == MODEL)
        .expect("plugin model is listed");
    assert_eq!(local.target.provider_node_id, provider.id().to_string());

    let response = provider
        .native_chat_completion(call(&provider, false))
        .await
        .unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "hello");
    assert_eq!(streamed_text(&provider, &provider).await, "hello");
    // The request reaches the plugin under the exact serving ID.
    assert!(bodies.lock().unwrap().iter().all(|b| b["model"] == MODEL));

    let client = connect(&provider).await;
    let response = client
        .native_chat_completion(call(&provider, false))
        .await
        .unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "hello");
    assert_eq!(streamed_text(&client, &provider).await, "hello");
    assert_eq!(bodies.lock().unwrap().len(), 4);

    client.endpoint.close().await;
    provider.endpoint.close().await;
}

async fn connect(provider: &Node) -> Node {
    let client = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    client.start_accepting();
    provider.start_accepting();
    for node in [client.clone(), provider.clone()] {
        tokio::spawn(async move { node.accept_loop().await });
    }
    client
        .connect_to_peer(provider.endpoint_addr_for_advertisement())
        .await
        .unwrap();
    client
}

fn endpoint(address: String) -> crate::plugin::InferenceEndpointRoute {
    crate::plugin::InferenceEndpointRoute {
        plugin_name: "engine".into(),
        endpoint_id: "upstream".into(),
        protocol: Some("openai_compatible".into()),
        address,
        observe_local_inference: false,
        models: vec![MODEL.into()],
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn policy_stops_local_and_peer_chat_before_dispatch() {
    use crate::plugin::selected_attempt_test_support::{PolicyDeny, policy_probe};
    let (address, bodies) = spawn_upstream().await;
    let provider = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    let (probe, seen) = policy_probe(
        Some(u64::MAX),
        false,
        PolicyDeny {
            status: Some(402),
            reason: Some("private reason".into()),
            ..Default::default()
        },
    )
    .await;
    probe
        .manager
        .set_test_inference_endpoints(vec![endpoint(address)])
        .await;
    provider.set_plugin_manager(probe.manager).await;
    let client = connect(&provider).await;
    for caller in [&provider, &client] {
        let error = caller
            .native_chat_completion(call(&provider, false))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("policy denied"), "{error}");
        assert!(!error.to_string().contains("private reason"));
        if caller.id() == provider.id() {
            assert_eq!(
                error
                    .downcast_ref::<skippy_inference_api::InferenceError>()
                    .unwrap()
                    .status()
                    .as_u16(),
                402
            );
        }
        let mut stream = caller
            .native_chat_completion_stream(call(&provider, true))
            .await
            .unwrap();
        let error = stream.next_chunk().await.unwrap().unwrap_err();
        assert!(error.to_string().contains("policy denied"), "{error}");
        assert!(stream.next_chunk().await.is_none());
    }
    assert_eq!(seen.lock().unwrap().len(), 4);
    assert!(bodies.lock().unwrap().is_empty());
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test]
async fn refuses_the_bound_api_port_even_before_the_host_claim() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    node.record_native_api_listener(&listener, 0);
    let manager = PluginManager::for_test_summaries(Vec::new());
    manager
        .set_test_inference_endpoints(vec![endpoint(format!(
            "http://localhost:{}",
            listener.local_addr().unwrap().port()
        ))])
        .await;
    node.set_plugin_manager(manager).await;
    let error = node
        .native_chat_completion(call(&node, false))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("Mesh API port"));
}

#[tokio::test]
async fn native_model_shadows_plugin_descriptor_and_capacity() {
    let (address, _) = spawn_upstream().await;
    let provider = plugin_node(address).await;
    let (native, backend, _) = super::tests::serving_node(Some(vec!["high".into()])).await;
    let manager = provider.plugin_manager().await.unwrap();
    let mut route = endpoint("http://127.0.0.1:9".into());
    route.models = vec!["native-test".into()];
    manager.set_test_inference_endpoints(vec![route]).await;
    native.set_plugin_manager(manager).await;
    let models = native.native_models().await.unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].thinking_efforts, Some(vec!["high".into()]));
    let (handle, _) = crate::sdk::EmbeddedServeHandle::for_native_task_test(provider.clone());
    assert!(handle.runtime_capacity(MODEL).unwrap().is_some());
    let collector = provider.runtime_data_collector();
    collector.register_runtime_instance(MODEL, "pending");
    assert!(handle.runtime_capacity(MODEL).unwrap().is_none());
    collector.unregister_runtime_instance("pending");
    provider
        .register_native_backend(MODEL, "no-observation", 9, Some(backend), None, None)
        .await;
    assert!(handle.runtime_capacity(MODEL).unwrap().is_none());
}

#[tokio::test]
async fn invocation_guards_follow_stream_until_done() {
    use crate::mesh::request_tier::InferenceRequestTier;
    let (address, _) = spawn_upstream().await;
    let provider = plugin_node(address).await;
    let manager = provider.plugin_manager().await.unwrap();
    let mut chunks = restricted_chat(&provider, true).await;
    assert!(chunks.next().await.unwrap().is_ok());
    assert_eq!(
        manager.nested_request_tier("engine"),
        InferenceRequestTier::Mesh
    );
    assert!(manager.private_nested_scope("engine").is_some());
    assert!(chunks.next().await.unwrap().is_ok());
    assert!(chunks.next().await.is_none());
    assert_eq!(
        manager.nested_request_tier("engine"),
        InferenceRequestTier::Local
    );
    assert!(manager.private_nested_scope("engine").is_none());
}

async fn restricted_chat(provider: &Node, stream: bool) -> super::plugin_endpoint::PluginChat {
    use crate::mesh::request_tier::{InferenceRequestTier, with_request_tier};
    let mut request = call(provider, stream);
    let scope = provider.entry_private_scope();
    super::super::with_private_scope(
        Some(scope),
        with_request_tier(
            InferenceRequestTier::Mesh,
            provider.prepare_plugin_chat(&mut request, None),
        ),
    )
    .await
    .unwrap()
    .unwrap()
}

#[tokio::test]
async fn cancelled_chat_drains_to_done_or_disconnects_the_stalled_worker() {
    use crate::mesh::request_tier::InferenceRequestTier;

    for (streaming, stalled) in [(true, false), (true, true), (false, false)] {
        let gate = Arc::new(tokio::sync::Notify::new());
        let (address, bodies) = spawn_gated_upstream(Some(gate.clone()), false).await;
        let provider = plugin_node(address).await;
        let manager = provider.plugin_manager().await.unwrap();
        let generation = manager.endpoint_generation("engine").await.unwrap();
        let slots = &provider.native_inference.slots;
        let available = slots.available_permits();
        let mut chat = restricted_chat(&provider, streaming).await;
        if streaming {
            assert!(chat.next().await.unwrap().is_ok());
            drop(chat);
        } else {
            let task = tokio::spawn(chat.complete());
            tokio::time::timeout(Duration::from_secs(5), async {
                while bodies.lock().unwrap().is_empty() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            task.abort();
            assert!(task.await.unwrap_err().is_cancelled());
        }
        tokio::task::yield_now().await;
        assert_eq!(slots.available_permits(), available - 1);
        assert_eq!(
            manager.nested_request_tier("engine"),
            InferenceRequestTier::Mesh
        );
        assert!(manager.private_nested_scope("engine").is_some());

        if stalled {
            tokio::time::pause();
            tokio::time::advance(
                crate::plugin::private_invocations::ABANDONED_LINGER + Duration::from_secs(1),
            )
            .await;
            tokio::time::resume();
        } else {
            gate.notify_one();
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            while manager.private_nested_scope("engine").is_some() {
                if manager.endpoint_generation("engine").await == Some(generation) {
                    assert_eq!(
                        manager.nested_request_tier("engine"),
                        InferenceRequestTier::Mesh
                    );
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let after = manager.endpoint_generation("engine").await;
        if stalled {
            // Health probing can already have started a replacement worker.
            assert_ne!(after, Some(generation));
            manager.stop_abandoned_chat("engine", generation).await;
            if after.is_some() {
                assert_eq!(manager.endpoint_generation("engine").await, after);
            }
        } else {
            assert_eq!(after, Some(generation));
        }
        assert_eq!(
            manager.nested_request_tier("engine"),
            InferenceRequestTier::Local
        );
        assert_eq!(slots.available_permits(), available);
        assert_eq!(bodies.lock().unwrap().len(), 1);
        gate.notify_one();
        provider.endpoint.close().await;
    }
}

async fn exclusive_gpu_node(address: String) -> Node {
    let node = plugin_node(address).await;
    enable_exclusive_gpu(&node).await;
    node
}

async fn enable_exclusive_gpu(
    node: &Node,
) -> tokio::sync::mpsc::Receiver<crate::runtime::ModelIntent> {
    let config = toml::from_str(
        r#"
        [[models]]
        model = "native"
        [models.lifecycle]
        load = "on_demand"
        idle_timeout_secs = 300
        prefetch = false

        [[plugin]]
        name = "engine"
        exclusive_gpu = true
    "#,
    )
    .unwrap();
    let (lifecycle, intents, _) =
        crate::runtime::native_model_lifecycle::NativeModelLifecycle::test_service(&config);
    node.set_applied_config_for_test(config).await;
    assert!(node.native_model_lifecycle.set(lifecycle).is_ok());
    intents
}

#[tokio::test]
async fn local_gpu_chat_keeps_handoff_while_draining_after_cancel() {
    use futures_util::FutureExt;
    let gate = Arc::new(tokio::sync::Notify::new());
    let (address, _) = spawn_gated_upstream(Some(gate.clone()), false).await;
    let node = exclusive_gpu_node(address).await;
    let manager = node.plugin_manager().await.unwrap();
    let generation = manager.endpoint_generation("engine").await.unwrap();
    let lifecycle = node.native_model_lifecycle.get().unwrap();
    let mut chat = node
        .prepare_plugin_chat(&mut call(&node, true), None)
        .await
        .unwrap()
        .unwrap();
    assert!(chat.next().await.unwrap().is_ok());
    assert!(manager.has_active_exclusive_gpu_handoff("engine"));
    drop(chat);
    tokio::task::yield_now().await;
    assert!(
        lifecycle
            .acquire_exclusive_gpu_handoff()
            .now_or_never()
            .is_none()
    );
    assert!(manager.has_active_exclusive_gpu_handoff("engine"));
    gate.notify_one();
    let _next = tokio::time::timeout(
        Duration::from_secs(5),
        lifecycle.acquire_exclusive_gpu_handoff(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(!manager.has_active_exclusive_gpu_handoff("engine"));
    assert_eq!(
        manager.endpoint_generation("engine").await,
        Some(generation)
    );
}

#[tokio::test]
async fn truncated_gpu_chat_holds_admission_until_disconnect() {
    use futures_util::FutureExt;
    let gate = Arc::new(tokio::sync::Notify::new());
    let (address, _) = spawn_gated_upstream(Some(gate.clone()), true).await;
    let node = exclusive_gpu_node(address).await;
    let lifecycle = node.native_model_lifecycle.get().unwrap();
    let manager = node.plugin_manager().await.unwrap();
    let generation = manager.endpoint_generation("engine").await.unwrap();
    let slots = &node.native_inference.slots;
    let available = slots.available_permits();
    let mut chat = restricted_chat(&node, true).await;
    assert!(chat.next().await.unwrap().is_ok());
    assert!(chat.next().await.unwrap().is_ok());
    gate.notify_one();
    assert!(chat.next().await.unwrap().is_err());
    // On this single-thread runtime the spawned disconnect cannot run until we yield.
    assert!(
        lifecycle
            .acquire_exclusive_gpu_handoff()
            .now_or_never()
            .is_none()
    );
    assert!(manager.has_active_exclusive_gpu_handoff("engine"));
    assert_eq!(slots.available_permits(), available - 1);
    assert_eq!(node.inflight_requests(), 1);
    let _next = tokio::time::timeout(
        Duration::from_secs(5),
        lifecycle.acquire_exclusive_gpu_handoff(),
    )
    .await
    .unwrap()
    .unwrap();
    assert_ne!(
        manager.endpoint_generation("engine").await,
        Some(generation)
    );
    assert!(!manager.has_active_exclusive_gpu_handoff("engine"));
    assert_eq!(slots.available_permits(), available);
    assert_eq!(node.inflight_requests(), 0);
}

#[tokio::test]
async fn prepared_chat_never_sends_to_a_replacement_at_the_same_address() {
    use crate::mesh::request_tier::InferenceRequestTier;
    let (address, bodies) = spawn_upstream().await;
    let node = exclusive_gpu_node(address.clone()).await;
    let manager = node.plugin_manager().await.unwrap();
    // Keep the address advertised across the restart, independent of the
    // supervisor's next health check. Only the worker generation changes.
    manager
        .set_test_inference_endpoints(vec![endpoint(address)])
        .await;
    let generation = manager.endpoint_generation("engine").await.unwrap();
    let mut chat = restricted_chat(&node, true).await;
    // The HTTP request is lazy. Restart the plugin with its original
    // endpoint after selection but before the connection is established.
    manager.stop_abandoned_chat("engine", generation).await;
    manager.manifest("engine").await.unwrap().unwrap();
    let replacement = manager.endpoint_generation("engine").await.unwrap();
    assert_ne!(replacement, generation);

    assert!(chat.next().await.unwrap().is_err());
    assert!(bodies.lock().unwrap().is_empty());
    assert_eq!(
        manager.endpoint_generation("engine").await,
        Some(replacement)
    );
    assert!(!manager.has_active_exclusive_gpu_handoff("engine"));
    assert!(manager.private_nested_scope("engine").is_none());
    assert_eq!(
        manager.nested_request_tier("engine"),
        InferenceRequestTier::Local
    );

    // A new selection can still use the replacement.
    assert!(restricted_chat(&node, false).await.complete().await.is_ok());
    assert_eq!(bodies.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn worker_change_during_gpu_wait_never_sends_to_the_old_address() {
    let (old, old_bodies) = spawn_upstream().await;
    let (new, new_bodies) = spawn_upstream().await;
    let address = Arc::new(std::sync::Mutex::new(old.clone()));
    let advertised = address.clone();
    let node = plugin_node_with_address(move || advertised.lock().unwrap().clone()).await;
    enable_exclusive_gpu(&node).await;
    let manager = node.plugin_manager().await.unwrap();
    let generation = manager.endpoint_generation("engine").await.unwrap();
    let lifecycle = node.native_model_lifecycle.get().unwrap();
    let lease = lifecycle.acquire_exclusive_gpu_handoff().await.unwrap();
    let mut waits = lifecycle.install_gate_wait_checkpoint();
    let provider = node.clone();
    let chat = tokio::spawn(async move {
        super::super::with_private_scope(
            Some(provider.entry_private_scope()),
            provider.native_chat_completion(call(&provider, false)),
        )
        .await
    });
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), waits.recv())
            .await
            .unwrap(),
        Some("exclusive_gpu_handoff_write")
    );
    *address.lock().unwrap() = new.clone();
    manager.stop_abandoned_chat("engine", generation).await;
    manager.manifest("engine").await.unwrap().unwrap();
    let replacement = manager.endpoint_generation("engine").await.unwrap();
    assert_ne!(generation, replacement);
    drop(lease);
    assert!(chat.await.unwrap().is_err());
    // A stale discovery report must also fail before a new handoff.
    manager
        .set_test_inference_endpoints(vec![endpoint(old)])
        .await;
    assert!(
        node.native_chat_completion(call(&node, false))
            .await
            .is_err()
    );
    assert!(old_bodies.lock().unwrap().is_empty());
    assert!(new_bodies.lock().unwrap().is_empty());
    manager
        .set_test_inference_endpoints(vec![endpoint(new)])
        .await;
    node.native_chat_completion(call(&node, false))
        .await
        .unwrap();
    assert_eq!(new_bodies.lock().unwrap().len(), 1);
    assert_eq!(
        manager.endpoint_generation("engine").await,
        Some(replacement)
    );
}

#[tokio::test]
async fn worker_change_holds_gpu_until_concurrent_shutdown_finishes() {
    use futures_util::FutureExt;
    let gate = Arc::new(tokio::sync::Notify::new());
    let (address, _) = spawn_gated_upstream(Some(gate.clone()), true).await;
    let node = exclusive_gpu_node(address).await;
    let lifecycle = node.native_model_lifecycle.get().unwrap();
    let manager = node.plugin_manager().await.unwrap();
    let generation = manager.endpoint_generation("engine").await.unwrap();
    let mut chat = restricted_chat(&node, true).await;
    assert!(chat.next().await.unwrap().is_ok());
    assert!(chat.next().await.unwrap().is_ok());
    // Pause the same runtime failure path used by supervision at the join,
    // after it has removed the worker but before it drops the runtime.
    let shutdown = manager.stop_abandoned_chat("engine", generation);
    tokio::pin!(shutdown);
    assert!(shutdown.as_mut().now_or_never().is_none());
    assert_ne!(
        manager.endpoint_generation("engine").await,
        Some(generation)
    );
    gate.notify_one();
    assert!(chat.next().await.unwrap().is_err());
    tokio::task::yield_now().await;
    assert!(lifecycle.gate_is_held("native"));
    assert!(manager.private_nested_scope("engine").is_some());
    shutdown.await;
    let _next = tokio::time::timeout(
        Duration::from_secs(5),
        lifecycle.acquire_exclusive_gpu_handoff(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(!manager.has_active_exclusive_gpu_handoff("engine"));
    assert!(manager.private_nested_scope("engine").is_none());
}

#[tokio::test]
async fn native_plugin_endpoint_never_receives_chat_after_failed_gpu_handoff() {
    use crate::runtime::ModelIntent;

    let (address, bodies) = spawn_upstream().await;
    let node = plugin_node(address).await;
    let mut intents = enable_exclusive_gpu(&node).await;
    node.native_model_lifecycle
        .get()
        .unwrap()
        .record_loaded("native", "runtime-1", "native", 4321);
    let dispatch =
        tokio::spawn(async move { node.native_chat_completion(call(&node, false)).await });
    let Some(ModelIntent::Unload {
        completion: Some(completion),
        ..
    }) = tokio::time::timeout(Duration::from_secs(5), intents.recv())
        .await
        .unwrap()
    else {
        panic!("expected GPU unload intent")
    };
    assert!(bodies.lock().unwrap().is_empty());
    completion
        .send(Err(anyhow::anyhow!("cannot unload")))
        .unwrap();
    let error = dispatch.await.unwrap().unwrap_err();
    assert!(error.to_string().contains("plugin_gpu_handoff_failed"));
    assert!(bodies.lock().unwrap().is_empty());
}
