use super::core::{LocalTurnMeta, execute_local_chat_turn};
use super::http1_sink::{Http1SseSink, TEST_STREAM_WRITE_TIMEOUT, TransportWriteError};
use super::request_parse::{
    TEST_AGENT_SESSION_HEADER, parse_http1_chat_request_with_agent_session_header,
};
use super::{
    is_eligible_surface, is_in_local_direct_stream, local_direct_stream_fallback_error,
    try_route_local_streaming,
};
use crate::logging::OpenAiLifecycleAttachment;
use crate::mesh::{self, NodeStartupSpec, ScopedNodeIdentity};
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::openai::response::cache_cost::CacheCostObservation;
use crate::network::openai::response::common::{
    CommittedStreamFailureCause, ResponseRetryPolicy, RouteAttemptLoggingContext,
    RouteAttemptResult,
};
use crate::network::openai::response::probe::TEST_RESPONSE_FIRST_BYTE_TIMEOUT;
use crate::network::openai::response::served_model_headers::ServedModelHeaders;
use crate::network::request_trust::RequestTrust;
use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use mesh_llm_events::logging::identifiers::RequestId;
use serde_json::json;
use skippy_inference_api::generation::{
    GeneratedMessage, GenerationChoice, GenerationEvent, GenerationEventStream, GenerationRequest,
    GenerationResponse,
};
use skippy_inference_api::http_exchange::{HttpExchangeAdmission, HttpExchangePolicy};
use skippy_inference_api::{
    CapsuleMarker, FinishReason, InferenceBackend, InferenceError, InferenceErrorKind,
    InferenceRequestContext, LocalStreamMode, ModelObject, StreamCancelReason, Usage,
};
use std::collections::BTreeMap;
use std::net::Ipv4Addr;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncReadExt;

struct StubPolicy {
    enabled: bool,
}

#[async_trait]
impl HttpExchangePolicy for StubPolicy {
    async fn is_enabled(&self) -> bool {
        self.enabled
    }

    async fn received(
        &self,
        _method: &str,
        _path: &str,
        _headers: &axum::http::HeaderMap,
        _body: &[u8],
        _request_id: skippy_inference_api::RequestId,
    ) -> HttpExchangeAdmission {
        HttpExchangeAdmission::default()
    }
}

pub(super) enum StubBehavior {
    StreamEvents {
        events: Vec<Result<GenerationEvent, InferenceError>>,
        exchange_id: Option<String>,
        wait_cancel: bool,
    },
    UnaryResponse {
        response: GenerationResponse,
        exchange_id: Option<String>,
    },
    PreCommitError {
        error: InferenceError,
        exchange_id: Option<String>,
    },
    Pending {
        exchange_id: Option<String>,
    },
    StalledAfterOpen {
        exchange_id: Option<String>,
    },
    CheckDirectStreamToctou,
}

pub(super) struct StubBackend {
    behavior: Mutex<Option<StubBehavior>>,
    policy_enabled: bool,
    last_context: Mutex<Option<InferenceRequestContext>>,
    last_model: Mutex<Option<String>>,
    entered_tx: tokio::sync::watch::Sender<bool>,
    entered_rx: tokio::sync::watch::Receiver<bool>,
}

impl StubBackend {
    pub(super) fn new(behavior: StubBehavior) -> Arc<Self> {
        let (entered_tx, entered_rx) = tokio::sync::watch::channel(false);
        Arc::new(Self {
            behavior: Mutex::new(Some(behavior)),
            policy_enabled: false,
            last_context: Mutex::new(None),
            last_model: Mutex::new(None),
            entered_tx,
            entered_rx,
        })
    }

    fn with_policy_enabled(behavior: StubBehavior) -> Arc<Self> {
        let (entered_tx, entered_rx) = tokio::sync::watch::channel(false);
        Arc::new(Self {
            behavior: Mutex::new(Some(behavior)),
            policy_enabled: true,
            last_context: Mutex::new(None),
            last_model: Mutex::new(None),
            entered_tx,
            entered_rx,
        })
    }

    pub(super) fn last_context(&self) -> Option<InferenceRequestContext> {
        self.last_context.lock().unwrap().clone()
    }

    async fn wait_entered(&self) {
        let mut rx = self.entered_rx.clone();
        while !*rx.borrow() {
            rx.changed().await.expect("stub backend dropped");
        }
    }
}

#[async_trait]
impl InferenceBackend for StubBackend {
    async fn models(&self) -> skippy_inference_api::InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("test-model")])
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
        self.chat_completion_with_context(request, InferenceRequestContext::new())
            .await
    }

    async fn chat_completion_with_context(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
        *self.last_model.lock().unwrap() = Some(request.model.clone());
        *self.last_context.lock().unwrap() = Some(context.clone());
        let _ = self.entered_tx.send(true);
        let behavior = self.behavior.lock().unwrap().take().unwrap();
        match behavior {
            StubBehavior::UnaryResponse {
                response,
                exchange_id,
            } => {
                if let Some(id) = exchange_id {
                    context.publish_exchange_id(id);
                }
                Ok(response)
            }
            StubBehavior::PreCommitError { error, exchange_id } => {
                if let Some(id) = exchange_id {
                    context.publish_exchange_id(id);
                }
                Err(error)
            }
            StubBehavior::Pending { exchange_id } => {
                if let Some(id) = exchange_id {
                    context.publish_exchange_id(id);
                }
                context.cancellation_token().cancelled().await;
                Err(InferenceError::cancelled("cancelled"))
            }
            StubBehavior::CheckDirectStreamToctou => {
                assert!(is_in_local_direct_stream());
                Err(local_direct_stream_fallback_error())
            }
            StubBehavior::StreamEvents { .. } | StubBehavior::StalledAfterOpen { .. } => {
                Err(InferenceError::internal("unexpected unary call"))
            }
        }
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> skippy_inference_api::InferenceResult<GenerationEventStream> {
        *self.last_model.lock().unwrap() = Some(request.model.clone());
        *self.last_context.lock().unwrap() = Some(context.clone());
        let _ = self.entered_tx.send(true);
        let behavior = self.behavior.lock().unwrap().take().unwrap();
        match behavior {
            StubBehavior::StreamEvents {
                events,
                exchange_id,
                wait_cancel,
            } => {
                if let Some(id) = exchange_id {
                    context.publish_exchange_id(id);
                }
                if wait_cancel {
                    let cancel_ctx = context.clone();
                    let s = stream::iter(events).chain(stream::once(async move {
                        cancel_ctx.cancellation_token().cancelled().await;
                        Err(InferenceError::cancelled("cancelled"))
                    }));
                    Ok(Box::pin(s))
                } else {
                    Ok(Box::pin(stream::iter(events)))
                }
            }
            StubBehavior::PreCommitError { error, exchange_id } => {
                if let Some(id) = exchange_id {
                    context.publish_exchange_id(id);
                }
                Err(error)
            }
            StubBehavior::Pending { exchange_id } => {
                if let Some(id) = exchange_id {
                    context.publish_exchange_id(id);
                }
                context.cancellation_token().cancelled().await;
                Err(InferenceError::cancelled("cancelled"))
            }
            StubBehavior::StalledAfterOpen { exchange_id } => {
                if let Some(id) = exchange_id {
                    context.publish_exchange_id(id);
                }
                let cancel_ctx = context.clone();
                Ok(Box::pin(stream::once(async move {
                    cancel_ctx.cancellation_token().cancelled().await;
                    Err(InferenceError::cancelled("cancelled"))
                })))
            }
            StubBehavior::CheckDirectStreamToctou => {
                assert!(is_in_local_direct_stream());
                Err(local_direct_stream_fallback_error())
            }
            StubBehavior::UnaryResponse { .. } => {
                Err(InferenceError::internal("unexpected stream call"))
            }
        }
    }

    fn http_exchange_policy(&self) -> Option<Arc<dyn HttpExchangePolicy>> {
        Some(Arc::new(StubPolicy {
            enabled: self.policy_enabled,
        }))
    }
}

pub(super) fn http_chat_request(headers: &[(&str, &str)], body: &serde_json::Value) -> Vec<u8> {
    let body_str = body.to_string();
    let mut raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body_str.len()
    );
    for (name, value) in headers {
        raw.push_str(&format!("{name}: {value}\r\n"));
    }
    raw.push_str("\r\n");
    raw.push_str(&body_str);
    raw.into_bytes()
}

pub(super) fn sample_timings() -> BTreeMap<String, serde_json::Value> {
    BTreeMap::from([
        ("queue_wait_ms".to_string(), json!(1.5)),
        ("cache_restore_ms".to_string(), json!(2.0)),
        ("prompt_ms".to_string(), json!(514.0)),
        ("suffix_prefill_n".to_string(), json!(256)),
    ])
}

pub(super) async fn closed_loopback_port() -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral loopback port");
    let port = listener.local_addr().expect("ephemeral local addr").port();
    drop(listener);
    port
}

pub(super) fn register_ready_test_lifecycle(node: &mesh::Node, port: u16) {
    node.register_runtime_instance_lifecycle(
        port,
        Arc::new(tokio::sync::Mutex::new(
            crate::runtime::InstanceLifecycleRecord::new(
                crate::runtime::InstanceLifecycleState::Serving,
                4,
            ),
        )),
    );
}

pub(super) async fn start_test_node(
    backend: Arc<dyn InferenceBackend>,
    port: u16,
) -> (mesh::Node, tempfile::TempDir) {
    let state_dir = tempfile::TempDir::new().expect("temp state dir");
    let (node, _channels) = mesh::Node::start_with_spec(NodeStartupSpec {
        role: mesh::NodeRole::Host { http_port: 0 },
        relay: mesh::RelayConfig {
            urls: &[],
            auths: &Default::default(),
            policy: mesh::RelayPolicy::Disabled,
        },
        quic_bind: mesh::QuicBindSelection {
            ip: Some(Ipv4Addr::LOCALHOST.into()),
            port: None,
        },
        max_vram_gb: Some(0.0),
        enumerate_host: false,
        owner_config: None,
        config_path: None,
        memory_config_state: Some(Box::default()),
        local_mesh_requirements: crate::MeshRequirements::unrestricted(),
        identity: Some(ScopedNodeIdentity {
            key: iroh::SecretKey::generate(),
            state_dir: state_dir.path().to_path_buf(),
        }),
        stage_device: None,
        local_stream_mode: crate::RuntimeOptions::default().local_stream_mode,
    })
    .await
    .expect("start test node");
    node.register_native_backend("test-model", "inst-1", port, Some(backend), None, None)
        .await;
    register_ready_test_lifecycle(&node, port);
    (node, state_dir)
}

#[test]
fn eligibility_accepts_chat_adapters_and_rejects_exchange_wrappers() {
    let attachment = OpenAiLifecycleAttachment::unowned();
    let make_ctx = |adapter| RouteAttemptLoggingContext {
        request_id: RequestId::new(),
        retry_policy: ResponseRetryPolicy::next_target_available(false),
        response_adapter: adapter,
        responses_turn: None,
        route_observer: attachment.route_observer(),
        served_by: None,
        peer_served_model_sink: None,
        trust: RequestTrust::UNRESTRICTED,
        receipt_audit: None,
    };

    let plain = ClientStream::null();
    for adapter in [
        ResponseAdapter::None,
        ResponseAdapter::OpenAiChatCompletionsJson,
        ResponseAdapter::OpenAiChatCompletionsStream,
    ] {
        assert!(is_eligible_surface(&plain, &make_ctx(adapter)));
    }
    assert!(!is_eligible_surface(
        &plain,
        &make_ctx(ResponseAdapter::OpenAiResponsesJson)
    ));

    let wrapped = ClientStream::null().with_response_metadata(vec![("x-test".into(), "1".into())]);
    assert!(!is_eligible_surface(
        &wrapped,
        &make_ctx(ResponseAdapter::None)
    ));
}

#[tokio::test]
async fn streaming_turn_emits_headers_normalizes_tools_holds_usage_computes_digests_and_disarms_cancel()
 {
    let mut tc1 = GenerationEvent::delta("test-model", "");
    tc1.choices[0].delta.content = None;
    tc1.choices[0].delta.tool_calls = Some(json!([
        {"index": 0, "type": "function", "function": {"name": "read", "arguments": "{\"p\":"}}
    ]));
    let mut tc2 = GenerationEvent::delta("test-model", "");
    tc2.choices[0].delta.content = None;
    tc2.choices[0].delta.tool_calls = Some(json!([
        {"index": 0, "function": {"arguments": "\"a\"}"}}
    ]));
    let mut final_usage =
        GenerationEvent::usage("test-model", Usage::new(12, 4).with_cached_tokens(8));
    final_usage.timings = Some(sample_timings());

    let backend = StubBackend::new(StubBehavior::StreamEvents {
        events: vec![
            Ok(GenerationEvent::delta("test-model", "hi")),
            Ok(GenerationEvent::usage("test-model", Usage::new(0, 1))),
            Ok(tc1),
            Ok(GenerationEvent::usage("test-model", Usage::new(0, 2))),
            Ok(tc2),
            Ok(GenerationEvent::done_with_reason(
                "test-model",
                FinishReason::ToolCalls,
            )),
            Ok(final_usage),
        ],
        exchange_id: Some("exch-stream-1".to_string()),
        wait_cancel: false,
    });

    let req_bytes = http_chat_request(
        &[],
        &json!({
            "model": "test-model",
            "stream": true,
            "stream_options": {"include_usage": true, "include_obfuscation": true},
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );
    let input = parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let request_id = RequestId::new();
    let (mut writer, mut reader) = ClientStream::capture_pair(64 * 1024);
    let served_model = ServedModelHeaders {
        weights_digest: Some("sha256:abc".into()),
        canonical_ref: Some("bad\r\ninjected".into()),
    };

    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let server = tokio::spawn(async move {
        let attachment = OpenAiLifecycleAttachment::unowned();
        let sink = Http1SseSink::new(&mut writer);
        execute_local_chat_turn(
            backend_dyn,
            sink,
            input,
            LocalTurnMeta {
                model: Some("test-model"),
                private: false,
                request_id,
                response_adapter: ResponseAdapter::OpenAiChatCompletionsStream,
                served_by: Some("node-1"),
                served_model: Some(&served_model),
                retry_policy: ResponseRetryPolicy::next_target_available(false),
                route_observer: attachment.route_observer(),
            },
        )
        .await
    });

    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.unwrap();
    let result = server.await.unwrap().expect("direct route");

    assert!(!backend.last_context().unwrap().is_cancelled());
    let RouteAttemptResult::Delivered {
        status_code,
        usage,
        cache_cost,
        output_digests,
    } = result
    else {
        panic!("expected delivered, got {result:?}");
    };
    assert_eq!(status_code, 200);
    assert_eq!(usage.unwrap().cached_prompt_tokens, Some(8));
    assert_eq!(
        cache_cost,
        Some(CacheCostObservation {
            queue_delay_micros: 1_500,
            restore_micros: 2_000,
            prefill_micros_per_token: Some(2_000),
        })
    );
    assert!(output_digests.response.is_some());
    assert!(output_digests.tool_calls.is_some());

    let text = String::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let req_uuid = request_id.as_uuid().to_string();
    assert!(
        head.lines()
            .any(|line| line == format!("x-request-id: {req_uuid}"))
    );
    assert!(
        head.lines()
            .any(|line| line == format!("x-mesh-request-id: {req_uuid}"))
    );
    assert!(
        head.lines()
            .any(|line| line == "x-exchange-id: exch-stream-1")
    );
    assert!(
        head.lines()
            .any(|line| line.starts_with("x-capsule-client-nonce: "))
    );
    assert!(
        head.lines()
            .any(|line| line == "x-capsule-nonce-origin: frontend")
    );
    assert!(
        head.lines()
            .any(|line| line == "x-mesh-weights-digest: sha256:abc")
    );
    assert!(!head.contains("x-mesh-model-canonical-ref:"));

    let data_frames: Vec<&str> = body
        .split("\n\n")
        .filter_map(|f| f.strip_prefix("data: "))
        .collect();
    assert_eq!(data_frames.last().copied(), Some("[DONE]"));
    let json_frames: Vec<serde_json::Value> = data_frames[..data_frames.len() - 1]
        .iter()
        .map(|s| {
            assert_eq!(s.len() % 256, 0);
            serde_json::from_str(s).unwrap()
        })
        .collect();
    let usage_frames: Vec<&serde_json::Value> = json_frames
        .iter()
        .filter(|v| v["usage"].is_object())
        .collect();
    assert_eq!(
        usage_frames.len(),
        1,
        "intermediate watermarks must be held/dropped"
    );
    assert_eq!(usage_frames[0]["usage"]["prompt_tokens"], 12);

    let tool_ids: Vec<&str> = json_frames
        .iter()
        .filter_map(|v| v["choices"][0]["delta"]["tool_calls"][0]["id"].as_str())
        .collect();
    assert_eq!(tool_ids.len(), 2);
    assert_eq!(tool_ids[0], tool_ids[1]);
    assert!(tool_ids[0].starts_with("call_mesh_"));
}

#[tokio::test]
async fn unary_turn_normalizes_tool_ids_publishes_exchange_id_and_disarms_cancel() {
    let mut response = GenerationResponse::from_parts(
        "chatcmpl-u1",
        100,
        "test-model",
        vec![GenerationChoice {
            index: 0,
            message: GeneratedMessage {
                role: "assistant",
                content: Some(String::new()),
                reasoning_content: None,
                tool_calls: Some(json!([
                    {"type": "function", "function": {"name": "ls", "arguments": "{}"}}
                ])),
            },
            logprobs: None,
            finish_reason: Some(FinishReason::ToolCalls),
            stop_sequence: None,
        }],
        Usage::new(10, 5),
        Some(sample_timings()),
    );
    response.capsule_marker = Some(CapsuleMarker {
        capsule_id: "0123456789abcdef".into(),
        nonce: "nonce-1".into(),
    });
    let backend = StubBackend::new(StubBehavior::UnaryResponse {
        response,
        exchange_id: Some("exch-unary-ok".to_string()),
    });

    let req_bytes = http_chat_request(
        &[],
        &json!({"model": "test-model", "stream": false, "messages": [{"role": "user", "content": "hi"}]}),
    );
    let input = parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let (mut writer, mut reader) = ClientStream::capture_pair(64 * 1024);
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();

    let server = tokio::spawn(async move {
        let attachment = OpenAiLifecycleAttachment::unowned();
        execute_local_chat_turn(
            backend_dyn,
            Http1SseSink::new(&mut writer),
            input,
            LocalTurnMeta {
                model: Some("test-model"),
                private: false,
                request_id: RequestId::new(),
                response_adapter: ResponseAdapter::OpenAiChatCompletionsJson,
                served_by: None,
                served_model: None,
                retry_policy: ResponseRetryPolicy::next_target_available(false),
                route_observer: attachment.route_observer(),
            },
        )
        .await
    });

    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.unwrap();
    let result = server.await.unwrap().expect("direct unary");
    assert!(!backend.last_context().unwrap().is_cancelled());
    assert!(matches!(
        result,
        RouteAttemptResult::Delivered {
            status_code: 200,
            cache_cost: Some(_),
            ..
        }
    ));

    let text = String::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    assert!(
        head.lines()
            .any(|line| line == "x-exchange-id: exch-unary-ok")
    );
    assert!(
        head.lines()
            .any(|line| line == "x-capsule-id: 0123456789abcdef")
    );
    let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(
        parsed["choices"][0]["message"]["tool_calls"][0]["id"],
        "call_mesh_chatcmpl_u1_0_0"
    );
}

#[tokio::test]
async fn pre_commit_errors_emit_exchange_id_and_honor_retry_policy() {
    let backend = StubBackend::new(StubBehavior::PreCommitError {
        error: InferenceError::invalid_request("bad prompt"),
        exchange_id: Some("exch-unary-err".to_string()),
    });
    let req_bytes = http_chat_request(
        &[],
        &json!({"model": "test-model", "stream": false, "messages": [{"role": "user", "content": "hi"}]}),
    );
    let input = parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let (mut writer, mut reader) = ClientStream::capture_pair(16 * 1024);
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let server = tokio::spawn(async move {
        let attachment = OpenAiLifecycleAttachment::unowned();
        execute_local_chat_turn(
            backend_dyn,
            Http1SseSink::new(&mut writer),
            input,
            LocalTurnMeta {
                model: Some("test-model"),
                private: false,
                request_id: RequestId::new(),
                response_adapter: ResponseAdapter::None,
                served_by: None,
                served_model: None,
                retry_policy: ResponseRetryPolicy::next_target_available(false),
                route_observer: attachment.route_observer(),
            },
        )
        .await
    });
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.unwrap();
    let result = server.await.unwrap().unwrap();
    assert!(matches!(
        result,
        RouteAttemptResult::Delivered {
            status_code: 400,
            ..
        }
    ));
    assert!(
        String::from_utf8(raw)
            .unwrap()
            .contains("x-exchange-id: exch-unary-err\r\n")
    );

    let rate_limit = StubBackend::new(StubBehavior::PreCommitError {
        error: InferenceError::from_kind(
            axum::http::StatusCode::TOO_MANY_REQUESTS,
            InferenceErrorKind::RateLimit,
            "busy",
        )
        .with_retry_after_secs(7),
        exchange_id: None,
    });
    let input = parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let (mut writer, _reader) = ClientStream::capture_pair(16 * 1024);
    let attachment = OpenAiLifecycleAttachment::unowned();
    let retry = execute_local_chat_turn(
        rate_limit,
        Http1SseSink::new(&mut writer),
        input,
        LocalTurnMeta {
            model: Some("test-model"),
            private: false,
            request_id: RequestId::new(),
            response_adapter: ResponseAdapter::None,
            served_by: None,
            served_model: None,
            retry_policy: ResponseRetryPolicy::next_target_available(true),
            route_observer: attachment.route_observer(),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        retry,
        RouteAttemptResult::RetryableShedding {
            retry_after: Duration::from_secs(7)
        }
    );
}

#[tokio::test]
async fn mid_stream_error_flushes_pending_usage_before_error_frame() {
    let backend = StubBackend::new(StubBehavior::StreamEvents {
        events: vec![
            Ok(GenerationEvent::delta("test-model", "partial")),
            Ok(GenerationEvent::usage("test-model", Usage::new(5, 2))),
            Err(InferenceError::backend("boom")),
        ],
        exchange_id: None,
        wait_cancel: false,
    });
    let req_bytes = http_chat_request(
        &[],
        &json!({
            "model": "test-model",
            "stream": true,
            "stream_options": {"include_usage": true, "include_obfuscation": false},
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );
    let input = parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let (mut writer, mut reader) = ClientStream::capture_pair(32 * 1024);
    let server = tokio::spawn(async move {
        let attachment = OpenAiLifecycleAttachment::unowned();
        execute_local_chat_turn(
            backend,
            Http1SseSink::new(&mut writer),
            input,
            LocalTurnMeta {
                model: Some("test-model"),
                private: false,
                request_id: RequestId::new(),
                response_adapter: ResponseAdapter::None,
                served_by: None,
                served_model: None,
                retry_policy: ResponseRetryPolicy::next_target_available(false),
                route_observer: attachment.route_observer(),
            },
        )
        .await
    });
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.unwrap();
    let result = server.await.unwrap().unwrap();
    assert_eq!(
        result,
        RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::BackendError,
        }
    );
    let text = String::from_utf8(raw).unwrap();
    let usage_pos = text.find("\"prompt_tokens\":5").expect("usage frame");
    let err_pos = text.find("\"boom\"").expect("error frame");
    assert!(
        usage_pos < err_pos,
        "pending usage must precede mid-stream error"
    );
}

#[tokio::test]
async fn disconnect_deadline_and_write_timeout_record_typed_cancel_reasons() {
    let req_bytes = http_chat_request(
        &[],
        &json!({"model": "test-model", "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
    );

    let disconnect_backend = StubBackend::new(StubBehavior::Pending { exchange_id: None });
    let (mut writer, reader) = ClientStream::capture_pair(16 * 1024);
    let disconnect_backend_dyn: Arc<dyn InferenceBackend> = disconnect_backend.clone();
    let disconnect_input =
        parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let disconnect_task = tokio::spawn(async move {
        let attachment = OpenAiLifecycleAttachment::unowned();
        execute_local_chat_turn(
            disconnect_backend_dyn,
            Http1SseSink::new(&mut writer),
            disconnect_input,
            LocalTurnMeta {
                model: Some("test-model"),
                private: false,
                request_id: RequestId::new(),
                response_adapter: ResponseAdapter::None,
                served_by: None,
                served_model: None,
                retry_policy: ResponseRetryPolicy::next_target_available(false),
                route_observer: attachment.route_observer(),
            },
        )
        .await
    });
    disconnect_backend.wait_entered().await;
    drop(reader);
    let res = disconnect_task.await.unwrap().unwrap();
    assert_eq!(res, RouteAttemptResult::ClientDisconnected);
    let ctx = disconnect_backend
        .last_context()
        .expect("backend must be entered before disconnect");
    assert_eq!(
        ctx.cancel_reason(),
        Some(StreamCancelReason::ClientDisconnected)
    );

    let post_open_timeout_backend = StubBackend::new(StubBehavior::StalledAfterOpen {
        exchange_id: Some("exch-post-open-timeout".into()),
    });
    let (mut writer, mut reader) = ClientStream::capture_pair(16 * 1024);
    let post_open_dyn: Arc<dyn InferenceBackend> = post_open_timeout_backend.clone();
    let post_open_input =
        parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let post_open_server = tokio::spawn(TEST_RESPONSE_FIRST_BYTE_TIMEOUT.scope(
        Duration::from_millis(25),
        async move {
            let attachment = OpenAiLifecycleAttachment::unowned();
            execute_local_chat_turn(
                post_open_dyn,
                Http1SseSink::new(&mut writer),
                post_open_input,
                LocalTurnMeta {
                    model: Some("test-model"),
                    private: false,
                    request_id: RequestId::new(),
                    response_adapter: ResponseAdapter::None,
                    served_by: None,
                    served_model: None,
                    retry_policy: ResponseRetryPolicy::next_target_available(false),
                    route_observer: attachment.route_observer(),
                },
            )
            .await
        },
    ));
    let mut post_open_raw = Vec::new();
    reader.read_to_end(&mut post_open_raw).await.unwrap();
    let post_open_res = post_open_server.await.unwrap().unwrap();
    assert!(matches!(
        post_open_res,
        RouteAttemptResult::Delivered {
            status_code: 504,
            ..
        }
    ));
    assert_eq!(
        post_open_timeout_backend
            .last_context()
            .unwrap()
            .cancel_reason(),
        Some(StreamCancelReason::DeadlineExceeded)
    );
    assert!(
        String::from_utf8(post_open_raw)
            .unwrap()
            .contains("x-exchange-id: exch-post-open-timeout\r\n")
    );

    let timeout_backend = StubBackend::new(StubBehavior::Pending {
        exchange_id: Some("exch-timeout".into()),
    });
    let (mut writer, mut reader) = ClientStream::capture_pair(16 * 1024);
    let timeout_backend_dyn: Arc<dyn InferenceBackend> = timeout_backend.clone();
    let input = parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap();
    let server = tokio::spawn(TEST_RESPONSE_FIRST_BYTE_TIMEOUT.scope(
        Duration::from_millis(25),
        async move {
            let attachment = OpenAiLifecycleAttachment::unowned();
            execute_local_chat_turn(
                timeout_backend_dyn,
                Http1SseSink::new(&mut writer),
                input,
                LocalTurnMeta {
                    model: Some("test-model"),
                    private: false,
                    request_id: RequestId::new(),
                    response_adapter: ResponseAdapter::None,
                    served_by: None,
                    served_model: None,
                    retry_policy: ResponseRetryPolicy::next_target_available(false),
                    route_observer: attachment.route_observer(),
                },
            )
            .await
        },
    ));
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.unwrap();
    let res = server.await.unwrap().unwrap();
    assert!(matches!(
        res,
        RouteAttemptResult::Delivered {
            status_code: 504,
            ..
        }
    ));
    assert_eq!(
        timeout_backend.last_context().unwrap().cancel_reason(),
        Some(StreamCancelReason::DeadlineExceeded)
    );
    assert!(
        String::from_utf8(raw)
            .unwrap()
            .contains("x-exchange-id: exch-timeout\r\n")
    );

    let stalled_backend = StubBackend::new(StubBehavior::StreamEvents {
        events: vec![Ok(GenerationEvent::delta("test-model", "x".repeat(1024)))],
        exchange_id: None,
        wait_cancel: true,
    });
    let (mut writer, _unread_reader) = ClientStream::capture_pair(16);
    let stalled_res = TEST_STREAM_WRITE_TIMEOUT
        .scope(Duration::from_millis(25), async {
            let attachment = OpenAiLifecycleAttachment::unowned();
            execute_local_chat_turn(
                stalled_backend.clone(),
                Http1SseSink::new(&mut writer),
                parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap(),
                LocalTurnMeta {
                    model: Some("test-model"),
                    private: false,
                    request_id: RequestId::new(),
                    response_adapter: ResponseAdapter::None,
                    served_by: None,
                    served_model: None,
                    retry_policy: ResponseRetryPolicy::next_target_available(false),
                    route_observer: attachment.route_observer(),
                },
            )
            .await
        })
        .await
        .unwrap();
    assert_eq!(
        stalled_res,
        RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::Truncated,
        }
    );
    assert_eq!(
        stalled_backend.last_context().unwrap().cancel_reason(),
        Some(StreamCancelReason::DownstreamWriteTimeout)
    );
}

#[tokio::test]
async fn forward_toctou_and_enabled_exchange_policy_fall_back_pre_commit() {
    let req_bytes = http_chat_request(
        &[],
        &json!({"model": "test-model", "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
    );
    let toctou_backend = StubBackend::new(StubBehavior::CheckDirectStreamToctou);
    let (mut writer, _reader) = ClientStream::capture_pair(16 * 1024);
    let attachment = OpenAiLifecycleAttachment::unowned();
    let toctou_result = execute_local_chat_turn(
        toctou_backend,
        Http1SseSink::new(&mut writer),
        parse_http1_chat_request_with_agent_session_header(&req_bytes, None, None).unwrap(),
        LocalTurnMeta {
            model: Some("test-model"),
            private: false,
            request_id: RequestId::new(),
            response_adapter: ResponseAdapter::None,
            served_by: None,
            served_model: None,
            retry_policy: ResponseRetryPolicy::next_target_available(false),
            route_observer: attachment.route_observer(),
        },
    )
    .await;
    assert!(toctou_result.is_none());

    let port = closed_loopback_port().await;
    let policy_backend =
        StubBackend::with_policy_enabled(StubBehavior::Pending { exchange_id: None });
    let (node, _dir) = start_test_node(policy_backend, port).await;
    node.set_local_stream_mode(LocalStreamMode::Legacy);
    assert!(!node.local_stream_mode().is_experimental_streaming());
    node.set_local_stream_mode(LocalStreamMode::ExperimentalStreaming);
    assert!(node.local_stream_mode().is_experimental_streaming());
    assert!(route_test_stream(&node, port, &req_bytes).await.is_none());
    node.close_endpoint().await;
}

async fn route_test_stream(
    node: &mesh::Node,
    port: u16,
    request: &[u8],
) -> Option<RouteAttemptResult> {
    let (mut writer, _reader) = ClientStream::capture_pair(16 * 1024);
    let attachment = OpenAiLifecycleAttachment::unowned();
    TEST_AGENT_SESSION_HEADER
        .scope(
            None,
            try_route_local_streaming(
                node,
                &mut writer,
                port,
                Some("test-model"),
                request,
                RouteAttemptLoggingContext {
                    request_id: RequestId::new(),
                    retry_policy: ResponseRetryPolicy::next_target_available(false),
                    response_adapter: ResponseAdapter::None,
                    responses_turn: None,
                    route_observer: attachment.route_observer(),
                    served_by: None,
                    peer_served_model_sink: None,
                    trust: RequestTrust::UNRESTRICTED,
                    receipt_audit: None,
                },
            ),
        )
        .await
}

#[tokio::test]
async fn direct_route_requires_a_registered_lifecycle_even_without_exchange_policy() {
    let port = closed_loopback_port().await;
    let request = http_chat_request(
        &[],
        &json!({"model":"test-model","stream":true,"messages":[{"role":"user","content":"test"}]}),
    );
    let backend = StubBackend::new(StubBehavior::StreamEvents {
        events: vec![
            Ok(GenerationEvent::delta("test-model", "ready")),
            Ok(GenerationEvent::done_with_reason(
                "test-model",
                FinishReason::Stop,
            )),
        ],
        exchange_id: None,
        wait_cancel: false,
    });
    let (node, _dir) = start_test_node(backend, port).await;
    assert!(matches!(
        route_test_stream(&node, port, &request).await,
        Some(RouteAttemptResult::Delivered {
            status_code: 200,
            ..
        })
    ));
    node.unregister_runtime_instance_lifecycle(port);
    assert!(route_test_stream(&node, port, &request).await.is_none());
    node.close_endpoint().await;
}

#[test]
fn transport_write_error_classifies_io_disconnect_kinds() {
    for kind in [
        std::io::ErrorKind::BrokenPipe,
        std::io::ErrorKind::ConnectionReset,
        std::io::ErrorKind::ConnectionAborted,
    ] {
        assert!(
            TransportWriteError::Io(std::io::Error::from(kind)).is_client_disconnect(),
            "expected {kind:?} to classify as client disconnect"
        );
    }
    assert!(
        !TransportWriteError::Io(std::io::Error::other("disk full")).is_client_disconnect(),
        "non-disconnect I/O error must not classify as client disconnect"
    );
    assert!(!TransportWriteError::WriteTimeout.is_client_disconnect());
}

async fn run_stub_turn(
    behavior: StubBehavior,
    req_bytes: &[u8],
    next_target: bool,
    buf_cap: usize,
) -> (
    RouteAttemptResult,
    crate::network::openai::client_stream::CapturedResponseStream,
) {
    let (mut w, r) = ClientStream::capture_pair(buf_cap);
    let att = OpenAiLifecycleAttachment::unowned();
    let res = execute_local_chat_turn(
        StubBackend::new(behavior),
        Http1SseSink::new(&mut w),
        parse_http1_chat_request_with_agent_session_header(req_bytes, None, None).unwrap(),
        LocalTurnMeta {
            model: Some("test-model"),
            private: false,
            request_id: RequestId::new(),
            response_adapter: ResponseAdapter::None,
            served_by: None,
            served_model: None,
            retry_policy: ResponseRetryPolicy::next_target_available(next_target),
            route_observer: att.route_observer(),
        },
    )
    .await
    .unwrap();
    (res, r)
}

#[tokio::test]
async fn retry_parity_host_timeout_and_error_write_failure_preserve_semantics() {
    let req_bytes = http_chat_request(
        &[],
        &json!({
            "model": "test-model",
            "stream": true,
            "stream_options": {"include_obfuscation": false},
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );

    // 429 Retry-After > 30s is capped to 30s (matching legacy common.rs).
    let (res, _r) = run_stub_turn(
        StubBehavior::PreCommitError {
            error: InferenceError::from_kind(
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                InferenceErrorKind::RateLimit,
                "busy",
            )
            .with_retry_after_secs(120),
            exchange_id: None,
        },
        &req_bytes,
        true,
        16 * 1024,
    )
    .await;
    assert_eq!(
        res,
        RouteAttemptResult::RetryableShedding {
            retry_after: Duration::from_secs(30),
        }
    );

    // 502 with non-unavailable kind retries when fallback is available; 500 stays terminal.
    let (res_502, _r) = run_stub_turn(
        StubBehavior::PreCommitError {
            error: InferenceError::from_kind(
                axum::http::StatusCode::BAD_GATEWAY,
                InferenceErrorKind::Internal,
                "bad gateway",
            ),
            exchange_id: None,
        },
        &req_bytes,
        true,
        16 * 1024,
    )
    .await;
    assert_eq!(res_502, RouteAttemptResult::RetryableUpstreamUnavailable);

    let (res_500, mut r) = run_stub_turn(
        StubBehavior::PreCommitError {
            error: InferenceError::internal("boom"),
            exchange_id: None,
        },
        &req_bytes,
        true,
        16 * 1024,
    )
    .await;
    let mut raw_500 = Vec::new();
    r.read_to_end(&mut raw_500).await.unwrap();
    assert!(matches!(
        res_500,
        RouteAttemptResult::Delivered {
            status_code: 500,
            ..
        }
    ));

    // Host first-byte timer expiry returns RetryableTimeout when another target is available.
    for behavior in [
        StubBehavior::Pending { exchange_id: None },
        StubBehavior::StalledAfterOpen { exchange_id: None },
    ] {
        let (res, _r) = TEST_RESPONSE_FIRST_BYTE_TIMEOUT
            .scope(
                Duration::from_millis(20),
                run_stub_turn(behavior, &req_bytes, true, 16 * 1024),
            )
            .await;
        assert_eq!(res, RouteAttemptResult::RetryableTimeout);
    }

    // Error body write timeout preserves the error HTTP status (400), not 200.
    let (res_400_timeout, _r) = TEST_STREAM_WRITE_TIMEOUT
        .scope(
            Duration::from_millis(25),
            run_stub_turn(
                StubBehavior::PreCommitError {
                    error: InferenceError::invalid_request("x".repeat(1024)),
                    exchange_id: None,
                },
                &req_bytes,
                false,
                64,
            ),
        )
        .await;
    assert_eq!(
        res_400_timeout,
        RouteAttemptResult::CommittedStreamFailure {
            status_code: 400,
            cause: CommittedStreamFailureCause::Truncated,
        }
    );

    // Mid-stream error frame write timeout reports Truncated rather than BackendError.
    let (res_mid_timeout, _r) = TEST_STREAM_WRITE_TIMEOUT
        .scope(
            Duration::from_millis(25),
            run_stub_turn(
                StubBehavior::StreamEvents {
                    events: vec![
                        Ok(GenerationEvent::delta("test-model", "a")),
                        Err(InferenceError::backend("e".repeat(4096))),
                    ],
                    exchange_id: None,
                    wait_cancel: false,
                },
                &req_bytes,
                false,
                1024,
            ),
        )
        .await;
    assert_eq!(
        res_mid_timeout,
        RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::Truncated,
        }
    );
}

#[tokio::test]
async fn first_event_failure_or_empty_generation_does_not_commit_success() {
    let request = http_chat_request(
        &[],
        &json!({
            "model":"test-model","stream":true,"messages":[{"role":"user","content":"test"}]
        }),
    );
    let failed = vec![Err(InferenceError::from_kind(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        InferenceErrorKind::ServiceUnavailable,
        "busy",
    ))];
    for (events, expected) in [(failed, 503), (vec![], 500)] {
        let (outcome, mut reader) = run_stub_turn(
            StubBehavior::StreamEvents {
                events,
                exchange_id: None,
                wait_cancel: false,
            },
            &request,
            true,
            16384,
        )
        .await;
        let mut wire = String::new();
        reader.read_to_string(&mut wire).await.unwrap();
        if expected == 503 {
            assert!(wire.is_empty(), "{wire}");
            assert_eq!(outcome, RouteAttemptResult::RetryableUpstreamUnavailable);
        } else {
            assert!(wire.starts_with("HTTP/1.1 500 "), "{wire}");
            assert!(
                !wire.contains("HTTP/1.1 200")
                    && !wire.contains("text/event-stream")
                    && !wire.contains("\ndata:"),
                "{wire}"
            );
            assert!(matches!(
                outcome,
                RouteAttemptResult::Delivered {
                    status_code: 500,
                    ..
                }
            ));
        }
    }
}
