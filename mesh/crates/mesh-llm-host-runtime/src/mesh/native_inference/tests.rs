use super::*;
use crate::runtime::{InstanceLifecycleRecord, InstanceLifecycleState};
use async_trait::async_trait;
use futures_util::StreamExt;
use skippy_inference_api::common::ReasoningEffort;
use skippy_inference_api::generation::{
    GenerationEvent, GenerationEventStream, GenerationRequest, GenerationResponse,
};
use skippy_inference_api::{ChatCompletionRequest, InferenceResult, ModelObject, Usage};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Instant;

#[test]
fn native_chat_requires_peer_admission_under_every_trust_policy() {
    for policy in [
        crate::crypto::TrustPolicy::Off,
        crate::crypto::TrustPolicy::PreferOwned,
        crate::crypto::TrustPolicy::RequireOwned,
        crate::crypto::TrustPolicy::Allowlist,
    ] {
        assert!(!stream_allowed_before_admission(STREAM_NATIVE_CHAT, policy));
    }
}

#[derive(Default)]
pub(super) struct RecordingBackend {
    failure: Option<skippy_inference_api::errors::InferenceError>,
    requests: Mutex<Vec<GenerationRequest>>,
    stream_tokens: Mutex<Vec<skippy_inference_api::CancellationToken>>,
    generated_chunks: Arc<AtomicUsize>,
    stream_forever: bool,
    pacing: Option<Pacing>,
    stream_events: Option<Vec<GenerationEvent>>,
}

/// Shapes a test stream: either slow enough that the whole generation outlives
/// a short inactivity window, or silent after the first chunk.
#[derive(Clone, Copy)]
enum Pacing {
    Slow { every: Duration, chunks: usize },
    Stalled,
}

#[async_trait]
impl InferenceBackend for RecordingBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("native-test")])
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        let answer = format!("effort={:?}", request.reasoning_effort);
        let model = request.model.clone();
        self.requests.lock().unwrap().push(request);
        Ok(GenerationResponse::new(model, answer, Usage::new(2, 1)))
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        self.stream_tokens
            .lock()
            .unwrap()
            .push(context.cancellation_token());
        let model = request.model.clone();
        self.requests.lock().unwrap().push(request);
        if let Some(events) = &self.stream_events {
            return Ok(Box::pin(futures_util::stream::iter(
                events.clone().into_iter().map(Ok),
            )));
        }
        if self.stream_forever {
            let generated = self.generated_chunks.clone();
            return Ok(Box::pin(futures_util::stream::repeat_with(move || {
                generated.fetch_add(1, Ordering::Relaxed);
                Ok(GenerationEvent::delta(model.clone(), "x".repeat(64 * 1024)))
            })));
        }
        if let Some(pacing) = self.pacing {
            return Ok(match pacing {
                Pacing::Slow { every, chunks } => {
                    Box::pin(futures_util::stream::unfold(0usize, move |index| {
                        let model = model.clone();
                        async move {
                            if index == chunks {
                                return None;
                            }
                            tokio::time::sleep(every).await;
                            Some((Ok(GenerationEvent::delta(model, "tok")), index + 1))
                        }
                    }))
                }
                Pacing::Stalled => Box::pin(
                    futures_util::stream::iter(vec![Ok(GenerationEvent::delta(model, "tok"))])
                        .chain(futures_util::stream::pending()),
                ),
            });
        }
        Ok(Box::pin(futures_util::stream::iter(vec![
            Ok(GenerationEvent::delta(model.clone(), "first")),
            Ok(GenerationEvent::delta(model.clone(), "second")),
            Ok(GenerationEvent::done(model)),
        ])))
    }
}

pub(super) async fn serving_node(
    efforts: Option<Vec<String>>,
) -> (
    Node,
    Arc<RecordingBackend>,
    Arc<tokio::sync::Mutex<InstanceLifecycleRecord>>,
) {
    let node = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    node.set_serving_models(vec!["native-test".into()]).await;
    node.set_hosted_models(vec!["native-test".into()]).await;
    node.upsert_served_model_descriptor(ServedModelDescriptor {
        identity: super::super::ServedModelIdentity {
            model_name: "native-test".into(),
            is_primary: true,
            ..Default::default()
        },
        capabilities_known: true,
        metadata: Some(super::super::ServedModelMetadata {
            thinking_efforts: efforts.clone(),
            workload_class: Some(super::super::ModelWorkloadClass::CausalGeneration),
            ..Default::default()
        }),
        ..Default::default()
    })
    .await;
    let lifecycle = Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
        InstanceLifecycleState::Serving,
        8,
    )));
    node.register_runtime_instance_lifecycle(31337, lifecycle.clone());
    let backend = Arc::new(RecordingBackend::default());
    node.register_native_backend(
        "native-test",
        "instance-1",
        31337,
        Some(backend.clone()),
        efforts,
        None,
    )
    .await;
    (node, backend, lifecycle)
}

fn call(node: &Node, effort: Option<ReasoningEffort>) -> NativeChatRequest {
    NativeChatRequest {
        target: ModelTarget {
            provider_node_id: node.id().to_string(),
            serving_id: "native-test".into(),
        },
        request: ChatCompletionRequest {
            reasoning_effort: effort,
            ..Default::default()
        },
    }
}

async fn connect(client: &Node, provider: &Node) {
    client.start_accepting();
    provider.start_accepting();
    for node in [client.clone(), provider.clone()] {
        tokio::spawn(async move { node.accept_loop().await });
    }
    client
        .connect_to_peer(provider.endpoint_addr_for_advertisement())
        .await
        .unwrap();
}

#[tokio::test]
async fn local_native_inference_preserves_effort_and_rejects_stale_or_draining_targets() {
    let (node, backend, lifecycle) = serving_node(Some(vec!["high".into()])).await;
    let models = node.native_models().await.unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].thinking_efforts, Some(vec!["high".into()]));
    let response = node
        .native_chat_completion(call(&node, Some(ReasoningEffort::High)))
        .await
        .unwrap();
    assert_eq!(response["object"], "chat.completion");
    assert_eq!(response["usage"]["total_tokens"], 3);
    assert_eq!(
        response["choices"][0]["message"]["content"],
        "effort=Some(High)"
    );
    assert_eq!(backend.requests.lock().unwrap()[0].model, "native-test");
    assert!(
        node.native_chat_completion(call(&node, Some(ReasoningEffort::Low)))
            .await
            .is_err()
    );
    lifecycle
        .lock()
        .await
        .mark_draining(std::time::Instant::now())
        .unwrap();
    assert!(
        node.native_chat_completion(call(&node, None))
            .await
            .is_err()
    );
    assert_eq!(backend.requests.lock().unwrap().len(), 1);
    node.unregister_native_backend("native-test", "instance-1")
        .await;
    assert!(
        node.native_chat_completion(call(&node, None))
            .await
            .is_err()
    );
}

#[tokio::test]
async fn absent_instance_lifecycle_cannot_execute_a_retired_backend_snapshot() {
    let (node, backend, _) = serving_node(Some(vec!["high".into()])).await;
    node.unregister_runtime_instance_lifecycle(31337);
    assert!(
        node.native_chat_completion(call(&node, Some(ReasoningEffort::High)))
            .await
            .is_err()
    );
    assert!(backend.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn reload_during_admission_cannot_execute_an_old_backend_on_a_reused_port() {
    let (node, old_backend, lifecycle) = serving_node(Some(vec!["high".into()])).await;
    let guard = lifecycle.lock().await;
    let request = node.native_chat_completion(call(&node, Some(ReasoningEffort::High)));
    tokio::pin!(request);
    // Poll through the backend snapshot and suspend at lifecycle admission.
    assert!(futures_util::poll!(&mut request).is_pending());
    let new_backend = Arc::new(RecordingBackend::default());
    node.register_native_backend(
        "native-test",
        "instance-1",
        31337,
        Some(new_backend.clone()),
        Some(vec!["low".into()]),
        None,
    )
    .await;
    drop(guard);
    assert!(request.await.is_err());
    assert!(old_backend.requests.lock().unwrap().is_empty());
    assert!(new_backend.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn native_catalog_preserves_unknown_and_observed_empty_efforts() {
    for efforts in [None, Some(vec![])] {
        let (node, backend, _) = serving_node(efforts.clone()).await;
        assert_eq!(
            node.native_models().await.unwrap()[0].thinking_efforts,
            efforts
        );
        assert!(
            node.native_chat_completion(call(&node, Some(ReasoningEffort::High)))
                .await
                .is_err()
        );
        node.native_chat_completion(call(&node, None))
            .await
            .unwrap();
        assert_eq!(backend.requests.lock().unwrap().len(), 1);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_mesh_discovery_keeps_provider_controls_and_executes_selected_remote_model() {
    let (provider, remote_backend, _) = serving_node(Some(vec!["high".into()])).await;
    let (client, local_backend, _) = serving_node(Some(vec!["low".into()])).await;
    provider
        .update_served_model_descriptor("native-test", |descriptor| {
            let mut descriptor = descriptor.unwrap();
            descriptor.identity.source_kind = ModelSourceKind::Catalog;
            descriptor.identity.canonical_ref = Some("publisher/native-model:Q4_K_M".into());
            descriptor
        })
        .await;
    connect(&client, &provider).await;
    let peer = client.peers().await.pop().unwrap();
    assert_ne!(http_routable_models(&peer), vec!["native-test".to_string()]);
    let models = client.native_models().await.unwrap();
    assert_eq!(
        models.len(),
        2,
        "same serving name must retain separate providers"
    );
    let remote = models
        .iter()
        .find(|model| model.target.provider_node_id == provider.id().to_string())
        .unwrap();
    assert_eq!(remote.thinking_efforts, Some(vec!["high".into()]));
    let local = models
        .iter()
        .find(|model| model.target.provider_node_id == client.id().to_string())
        .unwrap();
    assert_eq!(local.thinking_efforts, Some(vec!["low".into()]));
    let response = client
        .native_chat_completion(call(&provider, Some(ReasoningEffort::High)))
        .await
        .unwrap();
    assert_eq!(response["object"], "chat.completion");
    assert_eq!(response["usage"]["total_tokens"], 3);
    assert_eq!(
        response["choices"][0]["message"]["content"],
        "effort=Some(High)"
    );
    assert_eq!(remote_backend.requests.lock().unwrap().len(), 1);
    assert_eq!(
        remote_backend.requests.lock().unwrap()[0].reasoning_effort,
        Some(ReasoningEffort::High)
    );
    assert!(local_backend.requests.lock().unwrap().is_empty());
    // A locally supported level must not cause fallback from the chosen provider.
    assert!(
        client
            .native_chat_completion(call(&provider, Some(ReasoningEffort::Low)))
            .await
            .is_err()
    );
    assert!(local_backend.requests.lock().unwrap().is_empty());
    provider
        .unregister_native_backend("native-test", "instance-1")
        .await;
    assert!(
        client
            .native_chat_completion(call(&provider, Some(ReasoningEffort::High)))
            .await
            .is_err()
    );
    assert!(local_backend.requests.lock().unwrap().is_empty());
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

async fn exchange_frame(
    client: &Node,
    provider: &Node,
    body: &[u8],
) -> crate::proto::node::NativeChatFrame {
    let connection = client.connection_to_peer(provider.id()).await.unwrap();
    let (mut send, mut recv) = connection.open_bi().await.unwrap();
    send.write_all(&[STREAM_NATIVE_CHAT]).await.unwrap();
    send.write_all(body).await.unwrap();
    send.finish().unwrap();
    let bytes = tokio::time::timeout(Duration::from_secs(5), read_len_prefixed(&mut recv))
        .await
        .unwrap()
        .unwrap();
    decode_frame(&bytes).unwrap()
}

fn framed(frame: crate::proto::node::NativeChatFrame) -> Vec<u8> {
    let bytes = frame.encode_to_vec();
    let mut body = (bytes.len() as u32).to_le_bytes().to_vec();
    body.extend_from_slice(&bytes);
    body
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_wire_rejects_wrong_provider_generation_and_oversize_without_execution() {
    let (provider, backend, _) = serving_node(Some(vec!["high".into()])).await;
    let client = Node::new_for_tests(NodeRole::Client).await.unwrap();
    connect(&client, &provider).await;
    // Dial the provider while naming the client as the execution target.
    let wrong_target = crate::proto::node::NativeChatFrame {
        generation: 1,
        payload_json: serde_json::to_vec(&call(&client, None)).unwrap(),
        error: None,
    };
    let response = exchange_frame(&client, &provider, &framed(wrong_target)).await;
    assert!(response.error.unwrap().contains("different provider"));
    let bad_generation = crate::proto::node::NativeChatFrame {
        generation: 99,
        payload_json: serde_json::to_vec(&call(&provider, None)).unwrap(),
        error: None,
    };
    let response = exchange_frame(&client, &provider, &framed(bad_generation)).await;
    assert!(response.error.unwrap().contains("generation"));
    let oversize = ((crate::protocol::MAX_CONTROL_FRAME_BYTES + 1) as u32).to_le_bytes();
    let response = exchange_frame(&client, &provider, &oversize).await;
    assert!(response.error.is_some());
    assert!(backend.requests.lock().unwrap().is_empty());
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remote_native_stream_times_out_when_provider_withholds_stream_credit() {
    let secret = SecretKey::generate();
    let endpoint = Endpoint::builder(iroh::endpoint::presets::Minimal)
        .secret_key(secret.clone())
        .alpns(vec![ALPN.to_vec()])
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .transport_config(
            iroh::endpoint::QuicTransportConfig::builder()
                .max_concurrent_bidi_streams(0u32.into())
                .build(),
        )
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
        .unwrap()
        .bind()
        .await
        .unwrap();
    let provider =
        Node::new_test_node_from_endpoint(NodeRole::Host { http_port: 9 }, endpoint, secret);
    let client = Node::new_for_tests(NodeRole::Client).await.unwrap();
    let addr = provider.endpoint_addr_for_advertisement();
    let (connection, accepted) = tokio::join!(client.endpoint.connect(addr.clone(), ALPN), async {
        provider.endpoint.accept().await.unwrap().await
    },);
    let connection = connection.unwrap();
    let _accepted = accepted.unwrap();
    // Admit the test peer without gossip: zero stream credit intentionally
    // prevents even a gossip exchange, while the QUIC connection stays alive.
    let announcement = provider.collect_announcements().await.pop().unwrap();
    let mut peer = PeerInfo::from_announcement(
        provider.id(),
        addr,
        &announcement,
        OwnershipSummary::default(),
    );
    peer.admitted = true;
    {
        let mut state = client.state.lock().await;
        state.peers.insert(provider.id(), peer);
        state.connections.insert(provider.id(), connection.clone());
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(20), connection.open_bi())
            .await
            .is_err(),
        "the provider must withhold stream credit"
    );
    client.set_native_stream_idle(Duration::from_millis(150));
    let mut stream = client
        .native_chat_completion_stream(call(&provider, None))
        .await
        .unwrap();
    let error = tokio::time::timeout(Duration::from_secs(5), stream.next_chunk())
        .await
        .expect("opening the stream must be bounded")
        .expect("a blocked open must report an error")
        .expect_err("opening without stream credit cannot succeed");
    assert!(
        error
            .to_string()
            .contains("timed out opening the provider stream")
    );
    assert!(stream.next_chunk().await.is_none());
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_stream_keeps_one_response_identity_locally_and_over_real_mesh() {
    let model = "native-test";
    let mut reasoning = GenerationEvent::delta(model, "");
    reasoning.choices[0].delta.content = None;
    reasoning.choices[0].delta.reasoning_content = Some("Let me check.".into());
    let mut tool = GenerationEvent::delta(model, "");
    tool.choices[0].delta.content = None;
    tool.choices[0].delta.tool_calls = Some(serde_json::json!([
        {"index":0,"id":"call-1","type":"function","function":{"name":"read","arguments":"{}"}}
    ]));
    let events = [
        GenerationEvent::role(model),
        reasoning,
        GenerationEvent::delta(model, "Hello"),
        GenerationEvent::delta(model, " world!"),
        tool,
        GenerationEvent::done_with_reason(model, skippy_inference_api::FinishReason::ToolCalls),
        GenerationEvent::usage(model, Usage::new(10, 5)),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, mut event)| {
        event.id = format!("backend-chunk-{index}");
        event.created = 100 + index as u64;
        event
    })
    .collect::<Vec<_>>();
    let expected = events
        .iter()
        .cloned()
        .map(|mut event| {
            event.id.clone_from(&events[0].id);
            event.created = events[0].created;
            serde_json::to_value(ChatCompletionChunk::from(event)).unwrap()
        })
        .collect::<Vec<_>>();
    let (provider, _, _) = serving_node(None).await;
    provider
        .register_native_backend(
            model,
            "instance-1",
            31337,
            Some(Arc::new(RecordingBackend {
                stream_events: Some(events),
                ..Default::default()
            })),
            None,
            None,
        )
        .await;
    let client = Node::new_for_tests(NodeRole::Client).await.unwrap();
    connect(&client, &provider).await;
    for caller in [&provider, &client] {
        let mut stream = caller
            .native_chat_completion_stream(call(&provider, None))
            .await
            .unwrap();
        let mut actual = Vec::new();
        while let Some(chunk) = tokio::time::timeout(Duration::from_secs(5), stream.next_chunk())
            .await
            .unwrap()
        {
            actual.push(chunk.unwrap());
        }
        assert_eq!(actual, expected);
    }
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_stream_preserves_wire_chunks_and_effort_locally_and_over_real_mesh() {
    let (provider, backend, _) = serving_node(Some(vec!["high".into()])).await;
    let client = Node::new_for_tests(NodeRole::Client).await.unwrap();
    connect(&client, &provider).await;
    for caller in [&provider, &client] {
        let mut request = call(&provider, Some(ReasoningEffort::High));
        request.request.extra.insert(
            "native_extension".into(),
            serde_json::json!({"nested": ["preserved", 42]}),
        );
        request.request.extra.extend([
            ("id_slot".into(), serde_json::json!(2)),
            ("cache_prompt".into(), serde_json::json!(true)),
            (
                "chat_template_kwargs".into(),
                serde_json::json!({
                    "enable_thinking": true, "preserve_thinking": true,
                }),
            ),
        ]);
        request.request.messages = serde_json::from_value(serde_json::json!([
            {"role":"user", "content":[{"type":"image_url", "image_url":{"url":"data:image/png;base64,aW1hZ2U="}}]},
            {"role":"assistant", "tool_calls":[{"id":"call", "type":"function", "function":{"name":"read", "arguments":"{}"}}]},
            {"role":"tool", "tool_call_id":"call", "content":"result"},
        ])).unwrap();
        request.request.tools = Some(serde_json::json!([
            {"type":"function", "function":{"name":"read", "parameters":{"type":"object"}}},
        ]));
        request.request.stream_options =
            Some(serde_json::from_value(serde_json::json!({"include_usage":true})).unwrap());
        let mut stream = caller.native_chat_completion_stream(request).await.unwrap();
        let mut text = String::new();
        let mut finished = false;
        while let Some(chunk) = tokio::time::timeout(Duration::from_secs(5), stream.next_chunk())
            .await
            .unwrap()
        {
            let chunk = chunk.unwrap();
            assert_eq!(chunk["object"], "chat.completion.chunk");
            assert_eq!(chunk["model"], "native-test");
            if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
                text.push_str(delta);
            }
            finished |= chunk["choices"][0]["finish_reason"] == "stop";
        }
        assert_eq!(text, "firstsecond");
        assert!(
            finished,
            "the native stream must retain its terminal reason"
        );
    }
    {
        let requests = backend.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests.iter() {
            assert!(request.stream);
            assert_eq!(request.reasoning_effort, Some(ReasoningEffort::High));
            assert_eq!(request.extra["id_slot"], 2);
            assert_eq!(request.extra["cache_prompt"], true);
            assert_eq!(
                request.extra["chat_template_kwargs"]["preserve_thinking"],
                true
            );
            assert!(request.include_usage());
            assert_eq!(
                request.tools.as_ref().unwrap()[0]["function"]["name"],
                "read"
            );
            let messages = serde_json::to_value(&request.messages).unwrap();
            assert_eq!(
                messages[0]["content"][0]["image_url"]["url"],
                "data:image/png;base64,aW1hZ2U="
            );
            assert_eq!(messages[2]["tool_call_id"], "call");
            assert_eq!(
                request.extra["native_extension"],
                serde_json::json!({"nested": ["preserved", 42]}),
            );
        }
    }
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test]
async fn local_native_stream_retains_typed_backend_errors() {
    use crate::sdk::native::InferenceError;

    let (provider, _, _) = serving_node(None).await;
    let backend = Arc::new(RecordingBackend {
        failure: Some(InferenceError::context_length_exceeded(
            "request exceeds context",
        )),
        ..Default::default()
    });
    provider
        .register_native_backend(
            "native-test",
            "instance-1",
            31337,
            Some(backend),
            None,
            None,
        )
        .await;
    let mut stream = provider
        .native_chat_completion_stream(call(&provider, None))
        .await
        .unwrap();
    let error = tokio::time::timeout(Duration::from_secs(5), stream.next_chunk())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    let typed = error
        .downcast_ref::<InferenceError>()
        .expect("preserve native error type");
    assert_eq!(
        typed.body().error.code.as_deref(),
        Some("context_length_exceeded")
    );
    assert_eq!(typed.message(), "request exceeds context");
    assert!(stream.next_chunk().await.is_none());
    provider.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_native_stream_cancels_local_and_remote_generation_under_backpressure() {
    for remote in [false, true] {
        let (provider, _, lifecycle) = serving_node(Some(vec!["high".into()])).await;
        let backend = Arc::new(RecordingBackend {
            stream_forever: true,
            ..Default::default()
        });
        provider
            .register_native_backend(
                "native-test",
                "instance-1",
                31337,
                Some(backend.clone()),
                Some(vec!["high".into()]),
                None,
            )
            .await;
        let client = Node::new_for_tests(NodeRole::Client).await.unwrap();
        if remote {
            connect(&client, &provider).await;
        }
        let consumer = if remote { &client } else { &provider };
        let stream = consumer
            .native_chat_completion_stream(call(&provider, Some(ReasoningEffort::High)))
            .await
            .unwrap();
        // With no user reads, the local bounded queue stalls after 16 chunks.
        // Remote execution additionally exercises QUIC receive cancellation.
        tokio::time::timeout(Duration::from_secs(5), async {
            while backend.generated_chunks.load(Ordering::Relaxed) < 17 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|error| panic!("native queue did not fill (remote={remote}): {error}"));
        drop(stream);
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if backend
                    .stream_tokens
                    .lock()
                    .unwrap()
                    .first()
                    .is_some_and(|token| token.is_cancelled())
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("consumer drop must cancel backend context");
        assert_eq!(lifecycle.lock().await.in_flight_tracker().get(), 0);
        client.endpoint.close().await;
        provider.endpoint.close().await;
    }
}

/// Paces a backend whose total generation outlives a short inactivity window.
/// Both the consumer and the provider must keep it alive: the window is per
/// chunk, not per request, wherever the chunk is produced.
async fn slow_generation_survives_the_window(remote: bool) {
    // Allow for scheduling and QUIC setup on shared CI runners. The paced
    // fixture still takes at least 1.5 inactivity windows to deliver all chunks.
    let window = Duration::from_secs(2);
    let chunks = 12;
    let (provider, _, _) = serving_node(Some(vec!["high".into()])).await;
    provider.set_native_stream_idle(window);
    let backend = Arc::new(RecordingBackend {
        pacing: Some(Pacing::Slow {
            every: window / 8,
            chunks,
        }),
        ..Default::default()
    });
    provider
        .register_native_backend(
            "native-test",
            "instance-1",
            31337,
            Some(backend),
            Some(vec!["high".into()]),
            None,
        )
        .await;
    let client = Node::new_for_tests(NodeRole::Client).await.unwrap();
    client.set_native_stream_idle(window);
    if remote {
        connect(&client, &provider).await;
    }
    let consumer = if remote { &client } else { &provider };
    let started = Instant::now();
    let mut stream = consumer
        .native_chat_completion_stream(call(&provider, Some(ReasoningEffort::High)))
        .await
        .unwrap();
    let mut seen = 0usize;
    while let Some(chunk) = tokio::time::timeout(Duration::from_secs(30), stream.next_chunk())
        .await
        .unwrap_or_else(|error| panic!("slow stream stalled (remote={remote}): {error}"))
    {
        chunk.unwrap_or_else(|error| panic!("slow stream failed (remote={remote}): {error:#}"));
        seen += 1;
    }
    let elapsed = started.elapsed();
    assert_eq!(seen, chunks, "remote={remote}");
    assert!(
        elapsed > window,
        "the generation must outlive the inactivity window (remote={remote}): {elapsed:?}"
    );
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slow_native_stream_outlives_the_inactivity_window_local_and_remote() {
    slow_generation_survives_the_window(false).await;
    slow_generation_survives_the_window(true).await;
}

/// A generation that stops producing must fail inside the inactivity window
/// instead of waiting for a total-time limit, wherever it runs.
async fn stalled_generation_fails_inside_the_window(remote: bool) {
    let window = Duration::from_millis(150);
    let (provider, _, _) = serving_node(Some(vec!["high".into()])).await;
    provider.set_native_stream_idle(window);
    let backend = Arc::new(RecordingBackend {
        pacing: Some(Pacing::Stalled),
        ..Default::default()
    });
    provider
        .register_native_backend(
            "native-test",
            "instance-1",
            31337,
            Some(backend),
            Some(vec!["high".into()]),
            None,
        )
        .await;
    let client = Node::new_for_tests(NodeRole::Client).await.unwrap();
    client.set_native_stream_idle(window);
    if remote {
        connect(&client, &provider).await;
    }
    let consumer = if remote { &client } else { &provider };
    let mut stream = consumer
        .native_chat_completion_stream(call(&provider, Some(ReasoningEffort::High)))
        .await
        .unwrap();
    let first = tokio::time::timeout(Duration::from_secs(5), stream.next_chunk())
        .await
        .unwrap()
        .expect("first chunk")
        .expect("first chunk succeeds");
    assert!(first["choices"][0]["delta"]["content"].is_string());
    let error = tokio::time::timeout(Duration::from_secs(5), stream.next_chunk())
        .await
        .unwrap_or_else(|error| panic!("stalled stream never failed (remote={remote}): {error}"))
        .expect("a stalled stream reports an error instead of completing")
        .expect_err("a stalled stream must not complete");
    assert!(
        error.to_string().contains("timed out"),
        "remote={remote}: {error}"
    );
    client.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_native_stream_fails_inside_the_inactivity_window_local_and_remote() {
    stalled_generation_fails_inside_the_window(false).await;
    stalled_generation_fails_inside_the_window(true).await;
}
