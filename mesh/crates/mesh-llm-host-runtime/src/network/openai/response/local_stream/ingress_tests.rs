pub(super) use super::tests::closed_loopback_port;
use super::tests::{StubBackend, StubBehavior, http_chat_request, sample_timings, start_test_node};
use crate::logging::OpenAiLifecycleAttachment;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::openai::request_parse::{BufferedHttpRequest, read_http_request};
use crate::network::openai::response::common::{
    ResponseRetryPolicy, RouteAttemptLoggingContext, RouteAttemptResult,
};
use crate::network::openai::response::routing::route_local_attempt;
use crate::network::request_trust::RequestTrust;
use serde_json::json;
use skippy_inference_api::generation::{
    GeneratedMessage, GenerationChoice, GenerationEvent, GenerationResponse,
};
use skippy_inference_api::{FinishReason, InferenceBackend, LocalStreamMode, Usage};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub(super) async fn read_via_real_ingress(raw_request: &[u8]) -> BufferedHttpRequest {
    let (mut client, mut server) = tokio::io::duplex(64 * 1024);
    client
        .write_all(raw_request)
        .await
        .expect("write raw request");
    client.shutdown().await.expect("shutdown request writer");
    read_http_request(&mut server)
        .await
        .expect("read_http_request must parse valid HTTP/1.1 chat request")
}

pub(super) fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (k, v) = line.split_once(':')?;
        k.eq_ignore_ascii_case(name).then(|| v.trim())
    })
}

#[tokio::test]
async fn real_ingress_streaming_routes_in_process_without_loopback_tcp() {
    let closed_port = closed_loopback_port().await;

    let mut tc1 = GenerationEvent::delta("test-model", "");
    tc1.choices[0].delta.content = None;
    tc1.choices[0].delta.tool_calls = Some(json!([
        {"index": 0, "type": "function", "function": {"name": "search", "arguments": "{\"q\":"}}
    ]));
    let mut tc2 = GenerationEvent::delta("test-model", "");
    tc2.choices[0].delta.content = None;
    tc2.choices[0].delta.tool_calls = Some(json!([
        {"index": 0, "function": {"arguments": "\"mesh\"}"}}
    ]));
    let mut final_usage =
        GenerationEvent::usage("test-model", Usage::new(14, 6).with_cached_tokens(4));
    final_usage.timings = Some(sample_timings());

    let backend = StubBackend::new(StubBehavior::StreamEvents {
        events: vec![
            Ok(GenerationEvent::delta("test-model", "hello")),
            Ok(tc1),
            Ok(tc2),
            Ok(GenerationEvent::done_with_reason(
                "test-model",
                FinishReason::ToolCalls,
            )),
            Ok(final_usage),
        ],
        exchange_id: Some("exch-ingress-stream-1".to_string()),
        wait_cancel: false,
    });
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let (node, _dir) = start_test_node(backend_dyn, closed_port).await;

    let raw_request = http_chat_request(
        &[],
        &json!({
            "model": "test-model",
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );
    let buffered = read_via_real_ingress(&raw_request).await;
    assert_eq!(
        buffered.response_adapter,
        ResponseAdapter::OpenAiChatCompletionsStream
    );
    assert_eq!(buffered.model_name.as_deref(), Some("test-model"));

    let (mut writer, mut reader) = ClientStream::capture_pair(64 * 1024);
    let route_node = node.clone();
    let request_id = buffered.request_id;
    let model_name = buffered.model_name.clone();
    let raw_for_route = buffered.raw.clone();
    let adapter = buffered.response_adapter;
    let route_task = tokio::spawn(super::request_parse::TEST_AGENT_SESSION_HEADER.scope(
        None,
        async move {
            let attachment = OpenAiLifecycleAttachment::unowned();
            route_local_attempt(
                &route_node,
                &mut writer,
                closed_port,
                model_name.as_deref(),
                &raw_for_route,
                RouteAttemptLoggingContext {
                    request_id,
                    retry_policy: ResponseRetryPolicy::next_target_available(false),
                    response_adapter: adapter,
                    responses_turn: None,
                    route_observer: attachment.route_observer(),
                    served_by: None,
                    peer_served_model_sink: Some(
                        &crate::network::openai::response::common::PeerServedModelSink::new(),
                    ),
                    trust: RequestTrust::UNRESTRICTED,
                    receipt_audit: None,
                },
            )
            .await
        },
    ));

    let mut raw_response = Vec::new();
    reader
        .read_to_end(&mut raw_response)
        .await
        .expect("read streaming response");
    let result = route_task.await.expect("route task joined");

    assert!(!backend.last_context().expect("context").is_cancelled());
    let RouteAttemptResult::Delivered {
        status_code,
        usage,
        cache_cost,
        output_digests,
    } = result
    else {
        panic!("expected delivered streaming result, got {result:?}");
    };
    assert_eq!(status_code, 200);
    assert!(usage.is_some());
    assert!(cache_cost.is_some());
    assert!(output_digests.response.is_some());
    assert!(output_digests.tool_calls.is_some());

    let text = String::from_utf8(raw_response).expect("utf-8 response");
    let (head, body) = text.split_once("\r\n\r\n").expect("http head/body split");
    let expected_req_id = request_id.as_uuid().to_string();
    assert_eq!(
        header_value(head, "x-request-id"),
        Some(expected_req_id.as_str())
    );
    assert_eq!(
        header_value(head, "x-mesh-request-id"),
        Some(expected_req_id.as_str())
    );
    assert_eq!(
        header_value(head, "x-exchange-id"),
        Some("exch-ingress-stream-1")
    );
    let minted_nonce = header_value(head, "x-capsule-client-nonce").expect("minted nonce");
    assert!(uuid::Uuid::parse_str(minted_nonce).is_ok());

    let tool_ids: Vec<String> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .filter_map(|payload| {
            let v: serde_json::Value = serde_json::from_str(payload).ok()?;
            v["choices"][0]["delta"]["tool_calls"][0]["id"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(tool_ids.len(), 2);
    assert_eq!(tool_ids[0], tool_ids[1]);
    assert!(tool_ids[0].starts_with("call_mesh_"));

    node.set_local_stream_mode(LocalStreamMode::Legacy);
    let (mut legacy_writer, _legacy_reader) = ClientStream::capture_pair(16 * 1024);
    let attachment = OpenAiLifecycleAttachment::unowned();
    let legacy_result = super::request_parse::TEST_AGENT_SESSION_HEADER
        .scope(
            None,
            route_local_attempt(
                &node,
                &mut legacy_writer,
                closed_port,
                buffered.model_name.as_deref(),
                &buffered.raw,
                RouteAttemptLoggingContext {
                    request_id: buffered.request_id,
                    retry_policy: ResponseRetryPolicy::next_target_available(false),
                    response_adapter: buffered.response_adapter,
                    responses_turn: None,
                    route_observer: attachment.route_observer(),
                    served_by: None,
                    peer_served_model_sink: None,
                    trust: RequestTrust::UNRESTRICTED,
                    receipt_audit: None,
                },
            ),
        )
        .await;
    assert!(
        matches!(legacy_result, RouteAttemptResult::RetryableUnavailable),
        "legacy mode must fail dialing closed loopback port, got {legacy_result:?}"
    );

    node.close_endpoint().await;
}

#[tokio::test]
async fn real_ingress_unary_routes_in_process_without_loopback_tcp() {
    let closed_port = closed_loopback_port().await;

    let response = GenerationResponse::from_parts(
        "chatcmpl-ingress-u1",
        200,
        "test-model",
        vec![GenerationChoice {
            index: 0,
            message: GeneratedMessage {
                role: "assistant",
                content: Some("done".to_string()),
                reasoning_content: None,
                tool_calls: Some(json!([
                    {"type": "function", "function": {"name": "stat", "arguments": "{}"}}
                ])),
            },
            logprobs: None,
            finish_reason: Some(FinishReason::ToolCalls),
            stop_sequence: None,
        }],
        Usage::new(10, 5),
        Some(sample_timings()),
    );
    let backend = StubBackend::new(StubBehavior::UnaryResponse {
        response,
        exchange_id: Some("exch-ingress-unary-1".to_string()),
    });
    let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
    let (node, _dir) = start_test_node(backend_dyn, closed_port).await;

    let raw_request = http_chat_request(
        &[],
        &json!({
            "model": "test-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    );
    let buffered = read_via_real_ingress(&raw_request).await;
    assert_eq!(
        buffered.response_adapter,
        ResponseAdapter::OpenAiChatCompletionsJson
    );
    assert_eq!(buffered.model_name.as_deref(), Some("test-model"));

    let (mut writer, mut reader) = ClientStream::capture_pair(64 * 1024);
    let route_node = node.clone();
    let request_id = buffered.request_id;
    let model_name = buffered.model_name.clone();
    let raw_for_route = buffered.raw.clone();
    let adapter = buffered.response_adapter;
    let route_task = tokio::spawn(super::request_parse::TEST_AGENT_SESSION_HEADER.scope(
        None,
        async move {
            let attachment = OpenAiLifecycleAttachment::unowned();
            route_local_attempt(
                &route_node,
                &mut writer,
                closed_port,
                model_name.as_deref(),
                &raw_for_route,
                RouteAttemptLoggingContext {
                    request_id,
                    retry_policy: ResponseRetryPolicy::next_target_available(false),
                    response_adapter: adapter,
                    responses_turn: None,
                    route_observer: attachment.route_observer(),
                    served_by: None,
                    peer_served_model_sink: None,
                    trust: RequestTrust::UNRESTRICTED,
                    receipt_audit: None,
                },
            )
            .await
        },
    ));

    let mut raw_response = Vec::new();
    reader
        .read_to_end(&mut raw_response)
        .await
        .expect("read unary response");
    let result = route_task.await.expect("route task joined");

    assert!(!backend.last_context().expect("context").is_cancelled());
    let RouteAttemptResult::Delivered {
        status_code,
        usage,
        cache_cost,
        output_digests,
    } = result
    else {
        panic!("expected delivered unary result, got {result:?}");
    };
    assert_eq!(status_code, 200);
    assert!(usage.is_some());
    assert!(cache_cost.is_some());
    assert!(output_digests.response.is_some());
    assert!(output_digests.tool_calls.is_some());

    let text = String::from_utf8(raw_response).expect("utf-8 response");
    let (head, body) = text.split_once("\r\n\r\n").expect("http head/body split");
    let expected_req_id = request_id.as_uuid().to_string();
    assert_eq!(
        header_value(head, "x-request-id"),
        Some(expected_req_id.as_str())
    );
    assert_eq!(
        header_value(head, "x-mesh-request-id"),
        Some(expected_req_id.as_str())
    );
    assert_eq!(
        header_value(head, "x-exchange-id"),
        Some("exch-ingress-unary-1")
    );
    let minted_nonce = header_value(head, "x-capsule-client-nonce").expect("minted nonce");
    assert!(uuid::Uuid::parse_str(minted_nonce).is_ok());

    let parsed: serde_json::Value = serde_json::from_str(body).expect("valid json body");
    assert_eq!(
        parsed["choices"][0]["message"]["tool_calls"][0]["id"],
        "call_mesh_chatcmpl_ingress_u1_0_0"
    );

    node.close_endpoint().await;
}

#[tokio::test]
async fn route_with_peer_header_sink_reaches_the_local_backend_without_tcp() {
    use crate::inference::election::{InferenceTarget, ModelTargets};
    use crate::network::affinity::AffinityRouter;
    use crate::network::openai::response::common::PeerServedModelSink;
    use crate::network::openai::transport::{RouteModelRequestContext, route_model_request};
    let port = closed_loopback_port().await;
    let model = "test-model";
    let backend = StubBackend::new(StubBehavior::StreamEvents {
        events: vec![
            Ok(GenerationEvent::delta(model, "direct")),
            Ok(GenerationEvent::done_with_reason(model, FinishReason::Stop)),
        ],
        exchange_id: Some("route-direct".into()),
        wait_cancel: false,
    });
    let (node, _dir) = start_test_node(backend.clone(), port).await;
    let mut targets = ModelTargets::default();
    targets
        .targets
        .insert(model.into(), vec![InferenceTarget::Local(port)]);
    let mut request = read_via_real_ingress(&http_chat_request(
        &[],
        &json!({"model":model,"stream":true,"messages":[{"role":"user","content":"hi"}]}),
    ))
    .await;
    request.trust = crate::network::request_trust::RequestTrust::UNRESTRICTED;
    let (writer, mut reader) = ClientStream::capture_pair(65536);
    let attachment = OpenAiLifecycleAttachment::unowned();
    let sink = PeerServedModelSink::new();
    let affinity = AffinityRouter::new();
    let outcome = super::request_parse::TEST_AGENT_SESSION_HEADER
        .scope(
            None,
            Box::pin(route_model_request(
                node,
                writer,
                &targets,
                model,
                &request,
                RouteModelRequestContext {
                    local_execution_only: false,
                    automatic_retry: None,
                    required_tokens: None,
                    affinity: &affinity,
                    route_observer: attachment.route_observer(),
                    served_by_header: None,
                    peer_served_model_sink: Some(&sink),
                    served_by_node_id: None,
                },
            )),
        )
        .await;
    let mut wire = String::new();
    reader.read_to_string(&mut wire).await.unwrap();
    assert!(backend.last_context().is_some(), "{outcome:?} {wire}");
    assert!(wire.contains("direct") && wire.contains("[DONE]"), "{wire}");
}
