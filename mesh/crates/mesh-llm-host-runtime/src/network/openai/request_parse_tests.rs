use super::*;
#[path = "request_parse/audio_multipart_tests.rs"]
mod audio_multipart_tests;
#[path = "request_parse/responses_retention_tests.rs"]
mod responses_retention_tests;
#[path = "request_parse/responses_validation_tests.rs"]
mod responses_validation_tests;
#[path = "request_parse/routing_metadata_tests.rs"]
mod routing_metadata_tests;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::net::TcpStream;

#[test]
fn canonical_request_id_from_header_prefix_requires_one_valid_uuid() {
    let request_id = RequestId::new();
    let prefix = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nx-request-id: {}\r\n\r\nsecret-body",
        request_id.as_uuid()
    );
    assert_eq!(
        canonical_request_id_from_header_prefix(prefix.as_bytes()),
        Some(request_id)
    );
    assert_eq!(
        canonical_request_id_from_header_prefix(b"GET / HTTP/1.1\r\n\r\n"),
        None
    );
    assert_eq!(
        canonical_request_id_from_header_prefix(
            format!(
                "GET / HTTP/1.1\r\nx-request-id: {}\r\n",
                request_id.as_uuid()
            )
            .as_bytes(),
        ),
        None
    );
    assert_eq!(
        canonical_request_id_from_header_prefix(
            b"GET / HTTP/1.1\r\nx-request-id: not-a-uuid\r\n\r\n",
        ),
        None
    );
    assert_eq!(
        canonical_request_id_from_header_prefix(
            format!(
                "GET / HTTP/1.1\r\nx-request-id: {0}\r\nx-request-id: {0}\r\n\r\n",
                request_id.as_uuid()
            )
            .as_bytes(),
        ),
        None
    );
}

#[test]
fn raw_lifecycle_marker_requires_one_matching_canonical_request_id() {
    let request_id = RequestId::new();
    let valid = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nx-request-id: {}\r\n{}: {}\r\n\r\n",
        request_id.as_uuid(),
        RAW_LIFECYCLE_OWNER_HEADER,
        request_id.as_uuid()
    );
    assert_eq!(
        raw_lifecycle_owner_from_header_prefix(valid.as_bytes()),
        Some(request_id)
    );

    let mismatched = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nx-request-id: {}\r\n{}: {}\r\n\r\n",
        request_id.as_uuid(),
        RAW_LIFECYCLE_OWNER_HEADER,
        RequestId::new().as_uuid()
    );
    assert_eq!(
        raw_lifecycle_owner_from_header_prefix(mismatched.as_bytes()),
        None
    );

    let duplicate = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nx-request-id: {}\r\n{}: {}\r\n{}: {}\r\n\r\n",
        request_id.as_uuid(),
        RAW_LIFECYCLE_OWNER_HEADER,
        request_id.as_uuid(),
        RAW_LIFECYCLE_OWNER_HEADER,
        request_id.as_uuid()
    );
    assert_eq!(
        raw_lifecycle_owner_from_header_prefix(duplicate.as_bytes()),
        None
    );
}

#[tokio::test(start_paused = true)]
async fn stalled_request_headers_fail_after_the_read_deadline() {
    // A client that sends part of its headers and then goes quiet must not
    // hold the connection, and its task, open indefinitely (slowloris).
    let (mut client, mut server) = tokio::io::duplex(1024);
    client
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n")
        .await
        .unwrap();

    let read = tokio::time::timeout(
        HTTP_HEADER_READ_TIMEOUT * 2,
        read_http_request_with_limits(&mut server, HTTP_READ_LIMITS, None),
    )
    .await
    .expect("a stalled request must fail within the header read deadline");
    assert!(read.is_err());
    drop(client);
}

#[tokio::test(start_paused = true)]
async fn stalled_request_bodies_fail_after_the_body_read_deadline() {
    // Complete headers followed by a body that never arrives must not hold
    // the connection open either.
    for headers in [
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n{",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{",
    ] {
        let (mut client, mut server) = tokio::io::duplex(1024);
        client.write_all(headers.as_bytes()).await.unwrap();

        let read = tokio::time::timeout(
            HTTP_BODY_READ_GRACE * 2,
            read_http_request_with_limits(&mut server, HTTP_READ_LIMITS, None),
        )
        .await
        .expect("a stalled body must fail within the body read deadline");
        assert!(read.is_err());
        drop(client);
    }
}

#[tokio::test(start_paused = true)]
async fn stalled_continue_writes_expire_for_both_body_framings() {
    for framing in ["Content-Length: 10", "Transfer-Encoding: chunked"] {
        let (mut client, mut server) = tokio::io::duplex(256);
        // Exhaust only the response direction while the headers can still arrive.
        server.write_all(&[0; 256]).await.unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{framing}\r\nExpect: 100-continue\r\n\r\n"
        );
        client.write_all(head.as_bytes()).await.unwrap();
        let error = tokio::time::timeout(
            HTTP_BODY_READ_GRACE * 2,
            read_http_request_with_limits(&mut server, HTTP_READ_LIMITS, None),
        )
        .await
        .expect("the interim write must time out")
        .unwrap_err();
        assert_eq!(error.to_string(), "timed out writing HTTP 100 Continue");
    }
}

#[test]
fn body_read_deadline_grows_with_the_bytes_received() {
    let started = tokio::time::Instant::now();
    let deadline = BodyReadDeadline::new(started);
    assert_eq!(deadline.at(0), started + HTTP_BODY_READ_GRACE);
    assert_eq!(
        deadline.at(HTTP_BODY_MIN_BYTES_PER_SEC * 3),
        started + HTTP_BODY_READ_GRACE + std::time::Duration::from_secs(3)
    );
}

#[tokio::test]
async fn parse_failures_expose_lifecycle_context_only_after_complete_headers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let request_id = RequestId::new();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        read_http_request_with_plugin_manager_with_context(
            &mut stream.into(),
            None,
            RequestTransforms::Apply,
            None,
        )
        .await
        .unwrap_err()
    });
    let mut client = TcpStream::connect(address).await.unwrap();
    let request = format!(
        "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nx-request-id: {request_id}\r\nContent-Length: 1\r\n\r\n{{",
        request_id = request_id.as_uuid(),
    );
    client.write_all(request.as_bytes()).await.unwrap();
    let error = server.await.unwrap();
    let context = error.context().expect("complete headers establish context");
    assert_eq!(context.request_id, request_id);
    assert_eq!(context.client_path, "/v1/tokenize");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        read_http_request_with_plugin_manager_with_context(
            &mut stream.into(),
            None,
            RequestTransforms::Apply,
            None,
        )
        .await
        .unwrap_err()
    });
    let mut client = TcpStream::connect(address).await.unwrap();
    client
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nBad")
        .await
        .unwrap();
    client.shutdown().await.unwrap();
    assert!(server.await.unwrap().context().is_none());
}

async fn read_loopback_responses_request(
    body: serde_json::Value,
    extra_headers: impl AsRef<[u8]>,
    store: std::sync::Arc<skippy_inference_api::responses::ResponseStore>,
) -> std::result::Result<BufferedHttpRequest, OpenAiRequestReadError> {
    read_loopback_request("/v1/responses", body, extra_headers, store).await
}

async fn read_loopback_request(
    path: &str,
    body: serde_json::Value,
    extra_headers: impl AsRef<[u8]>,
    store: std::sync::Arc<skippy_inference_api::responses::ResponseStore>,
) -> std::result::Result<BufferedHttpRequest, OpenAiRequestReadError> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        read_http_request_with_plugin_manager_with_context(
            &mut stream.into(),
            None,
            RequestTransforms::Apply,
            Some(store),
        )
        .await
    });
    let body = body.to_string();
    let mut request =
        format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n")
            .into_bytes();
    request.extend_from_slice(extra_headers.as_ref());
    request.extend_from_slice(format!("Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes());
    let mut client = TcpStream::connect(address).await.unwrap();
    client.write_all(&request).await.unwrap();
    client.shutdown().await.unwrap();
    server.await.unwrap()
}

#[tokio::test]
async fn loopback_compaction_restores_into_a_new_responses_request() {
    let store = std::sync::Arc::new(skippy_inference_api::responses::ResponseStore::new(
        skippy_inference_api::responses::ResponseStoreLimits::default(),
    ));
    let compact_request = serde_json::json!({
        "model": "qwen",
        "input": [
            {"type":"message","role":"user","content":"code word slate"},
            {"type":"message","role":"assistant","content":"remembered"}
        ]
    });
    let original_len = compact_request.to_string().len();
    let compact =
        read_loopback_request("/v1/responses/compact", compact_request, "", store.clone())
            .await
            .unwrap();
    assert_eq!(compact.client_path, "/v1/responses/compact");
    assert_eq!(compact.path, "/v1/chat/completions");
    assert_eq!(
        compact.response_adapter,
        ResponseAdapter::OpenAiResponsesJson
    );
    let forwarded_body = compact
        .raw
        .split(|byte| *byte == b'\n')
        .next_back()
        .unwrap();
    assert_eq!(compact.body_len_bytes, forwarded_body.len());
    assert!(compact.body_len_bytes > original_len);
    let compacted = compact
        .responses_turn
        .unwrap()
        .finish_chat_completion(&serde_json::json!({
            "choices":[{"message":{"content":"The code word is slate."},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":11,"completion_tokens":6,"total_tokens":17}
        }));
    assert_eq!(compacted["object"], "response.compaction");
    assert_eq!(compacted["usage"]["total_tokens"], 17);

    let mut input = compacted["output"].as_array().unwrap().clone();
    input.push(serde_json::json!({
        "type":"message","role":"user","content":"What is the code word?"
    }));
    let next = read_loopback_responses_request(
        serde_json::json!({"model":"qwen","input":input}),
        "",
        store,
    )
    .await
    .unwrap();
    let forwarded = next.body_json.unwrap();
    assert!(
        forwarded["messages"]
            .to_string()
            .contains("The code word is slate.")
    );
    assert!(
        !forwarded["messages"]
            .to_string()
            .contains("encrypted_content")
    );
}

#[tokio::test]
async fn compact_expansion_over_body_limit_is_rejected_without_plugins() {
    let body = serde_json::to_vec(&serde_json::json!({
        "model":"qwen",
        "input":[{"type":"message","role":"user","content":"\"".repeat(3 * 1024 * 1024)}]
    }))
    .unwrap();
    assert!(body.len() < MAX_BODY_BYTES);
    let error = match rewrite_request_body_for_forwarding(
        "/v1/responses/compact",
        &body,
        None,
        Transformer {
            plugins: None,
            private_hint: false,
            node_limit: None,
        },
        true,
        Some(skippy_inference_api::responses::ResponseContinuation::disabled()),
    )
    .await
    {
        Err(error) => error,
        Ok(_) => panic!("oversized rewritten compact request should be rejected"),
    };
    assert!(error.to_string().contains("rewritten request body exceeds"));
}

#[tokio::test]
async fn responses_continuation_is_restored_at_ingress_before_worker_routing() {
    let store = std::sync::Arc::new(skippy_inference_api::responses::ResponseStore::default());
    let first = read_loopback_responses_request(
        serde_json::json!({
            "model": "m", "input": "use the weather tool",
            "tools": [{"type":"function","name":"weather"}]
        }),
        "",
        store.clone(),
    )
    .await
    .unwrap();
    let turn = first
        .responses_turn
        .expect("Responses ingress owns the turn");
    let first_response = turn.finish_chat_completion(&serde_json::json!({
        "choices": [{
            "message": {"role": "assistant", "content": null, "tool_calls": [{
                "id": "call_weather",
                "type": "function",
                "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}
            }]},
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    }));

    let second = read_loopback_responses_request(
        serde_json::json!({
            "previous_response_id": first_response["id"],
            "input": [{"type": "function_call_output", "call_id": "call_weather", "output": "sunny"}]
        }),
        "",
        store.clone(),
    )
    .await
    .unwrap();
    let messages = second.body_json.unwrap()["messages"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0]["content"], "use the weather tool");
    assert_eq!(messages[1]["tool_calls"][0]["id"], "call_weather");
    assert_eq!(messages[2]["tool_call_id"], "call_weather");
    assert_eq!(messages[2]["content"], "sunny");
    assert!(
        !String::from_utf8_lossy(&second.raw).contains("previous_response_id"),
        "workers receive expanded history, not an ingress-local id"
    );

    // Any forwarding header, even one whose value is not readable, means a
    // proxy relayed the request, so it cannot use the loopback scope.
    for forwarded in [
        b"X-Forwarded-For: 127.0.0.1\r\n".to_vec(),
        b"X-Forwarded-For: \xff\xfe\r\n".to_vec(),
    ] {
        let denied = read_loopback_responses_request(
            serde_json::json!({
                "previous_response_id": first_response["id"],
                "input": "continue"
            }),
            forwarded,
            store.clone(),
        )
        .await
        .unwrap_err();
        let inference = denied.inference_error().expect("typed continuation error");
        assert_eq!(inference.status(), http::StatusCode::NOT_FOUND);
        assert_eq!(
            inference.body().error.code.as_deref(),
            Some("previous_response_not_found")
        );
    }
}

#[tokio::test]
async fn mesh_http_and_sse_reject_orphan_outputs_before_forwarding() {
    let orphan = serde_json::json!({
        "type":"function_call_output","call_id":"orphan","output":"x"
    });
    let mut bodies = Vec::new();
    for stream in [false, true] {
        bodies.extend([
            serde_json::json!({"model":"m","stream":stream,"input":[orphan.clone()]}),
            serde_json::json!({"model":"m","stream":stream,"messages":[orphan.clone()]}),
            serde_json::json!({"model":"m","stream":stream,"input":orphan.clone()}),
        ]);
    }
    for body in bodies {
        let body = serde_json::to_vec(&body).unwrap();
        let error = match rewrite_request_body_for_forwarding(
            "/v1/responses",
            &body,
            None,
            Transformer {
                plugins: None,
                private_hint: false,
                node_limit: None,
            },
            true,
            Some(skippy_inference_api::responses::ResponseContinuation::disabled()),
        )
        .await
        {
            Err(error) => error,
            Ok(_) => panic!("orphan output should be rejected before forwarding"),
        };
        let inference = error
            .downcast_ref::<skippy_inference_api::InferenceError>()
            .expect("typed lineage error");
        assert_eq!(inference.status(), http::StatusCode::BAD_REQUEST);
        let body = inference.body().error;
        assert_eq!(body.error_type, "invalid_request_error");
        assert_eq!(body.code.as_deref(), Some("invalid_value"));
        assert_eq!(body.param.as_deref(), Some("input"));
    }
}

#[tokio::test]
async fn mesh_ingress_keeps_full_tools_but_owns_allowed_output_policy() {
    let store = std::sync::Arc::new(skippy_inference_api::responses::ResponseStore::default());
    let body = serde_json::to_vec(&serde_json::json!({
        "model":"m", "input":"use safe",
        "tools":[
            {"type":"function","name":"safe","parameters":{"type":"object"}},
            {"type":"function","name":"admin","description":"retained for backend"}
        ],
        "tool_choice":{"type":"allowed_tools","tools":[
            {"type":"function","name":"safe"}
        ]}
    }))
    .unwrap();
    let request = rewrite_request_body_for_forwarding(
        "/v1/responses",
        &body,
        None,
        Transformer {
            plugins: None,
            private_hint: false,
            node_limit: None,
        },
        true,
        Some(skippy_inference_api::responses::ResponseContinuation::new(
            Some(store.clone()),
            Some(skippy_inference_api::responses::CallerScope::LocalHost),
        )),
    )
    .await
    .unwrap();
    assert_eq!(request.body_json.as_ref().unwrap()["tool_choice"], "auto");
    assert_eq!(
        request.body_json.as_ref().unwrap()["tools"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        request.body_json.as_ref().unwrap()["tools"][1]["function"]["description"],
        "retained for backend"
    );
    let turn = request.responses_turn.expect("Mesh ingress owns the turn");
    let id = turn.id().to_string();
    let response = turn.finish_chat_completion(&serde_json::json!({
        "choices":[{"message":{"tool_calls":[{
            "id":"c","type":"function","function":{"name":"admin","arguments":"{}"}
        }]},"finish_reason":"tool_calls"}]
    }));
    assert_eq!(response["status"], "failed");
    assert_eq!(response["error"]["code"], "tool_choice_violation");
    assert!(
        store
            .get(
                &skippy_inference_api::responses::CallerScope::LocalHost,
                &id
            )
            .is_err()
    );
}

fn catalog_model_ref_descriptor(model_name: &str) -> mesh::ServedModelDescriptor {
    mesh::ServedModelDescriptor {
        identity: mesh::ServedModelIdentity {
            model_name: model_name.to_string(),
            source_kind: mesh::ModelSourceKind::Catalog,
            canonical_ref: Some("tiiuae/Falcon-H1-1.5B-Instruct-GGUF:Q4_K_M".to_string()),
            ..Default::default()
        },
        ..Default::default()
    }
}
async fn read_request_from_parts_with_limits(
    parts: Vec<Vec<u8>>,
    limits: HttpReadLimits,
) -> BufferedHttpRequest {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        read_http_request_with_limits(&mut stream, limits, None)
            .await
            .unwrap()
    });

    let client = tokio::spawn(async move {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        for part in parts {
            stream.write_all(&part).await.unwrap();
        }
    });

    client.await.unwrap();
    server.await.unwrap()
}

async fn read_request_from_parts(parts: Vec<Vec<u8>>) -> BufferedHttpRequest {
    read_request_from_parts_with_limits(parts, HTTP_READ_LIMITS).await
}

fn tokenize_http_request(model_id: &str, text_bytes: usize) -> (Vec<u8>, Vec<u8>) {
    let body = serde_json::to_vec(&serde_json::json!({
        "expected_identity": {
            "model_id": model_id,
            "source_model_sha256": "a".repeat(64),
            "tokenizer_id": format!("gguf-source-sha256:{}", "a".repeat(64)),
        },
        "text": "x".repeat(text_bytes),
        "add_special": false,
        "include_token_pieces": false,
    }))
    .expect("tokenizer request should serialize");
    let mut raw = format!(
            "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
    raw.extend_from_slice(&body);
    (raw, body)
}

fn forwarded_request_id_headers(raw: &[u8]) -> Vec<&str> {
    let header_end = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("forwarded request should contain headers");
    std::str::from_utf8(&raw[..header_end])
        .expect("forwarded headers should remain UTF-8")
        .split("\r\n")
        .filter(|line| {
            line.split_once(':')
                .is_some_and(|(name, _)| name.eq_ignore_ascii_case("x-request-id"))
        })
        .collect()
}

#[tokio::test]
async fn preserves_a_single_valid_request_id_in_forwarded_headers() {
    const REQUEST_ID: &str = "4c3ca94d-bc1f-4759-912d-f4f6d77d5515";
    let request = read_request_from_parts(vec![
        format!("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: {REQUEST_ID}\r\n\r\n")
            .into_bytes(),
    ])
    .await;

    assert_eq!(request.request_id.as_uuid().to_string(), REQUEST_ID);
    let headers = forwarded_request_id_headers(&request.raw);
    assert_eq!(headers.len(), 1);
    assert_eq!(headers[0], format!("x-request-id: {REQUEST_ID}"));
}

#[tokio::test]
async fn strips_client_supplied_raw_lifecycle_marker_before_forwarding() {
    let request = read_request_from_parts(vec![
        format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-request-id: {}\r\n{}: {}\r\n\r\n",
            RequestId::new().as_uuid(),
            RAW_LIFECYCLE_OWNER_HEADER,
            RequestId::new().as_uuid()
        )
        .into_bytes(),
    ])
    .await;
    let forwarded = std::str::from_utf8(&request.raw).unwrap();
    assert!(
        !forwarded
            .to_ascii_lowercase()
            .contains(RAW_LIFECYCLE_OWNER_HEADER)
    );
}

#[tokio::test]
async fn raw_lifecycle_marker_is_added_only_after_explicit_owner_claim() {
    let mut request = read_request_from_parts(vec![
        b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec(),
    ])
    .await;
    assert!(raw_lifecycle_owner_from_header_prefix(&request.raw).is_none());

    request.mark_raw_lifecycle_owned();
    assert_eq!(
        raw_lifecycle_owner_from_header_prefix(&request.raw),
        Some(request.request_id)
    );
}

#[tokio::test]
async fn generates_a_request_id_when_the_header_is_missing() {
    let request = read_request_from_parts(vec![
        b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec(),
    ])
    .await;

    let headers = forwarded_request_id_headers(&request.raw);
    assert_eq!(headers.len(), 1);
    assert_eq!(
        headers[0],
        format!("x-request-id: {}", request.request_id.as_uuid())
    );
}

#[tokio::test]
async fn replaces_an_invalid_request_id_header_with_one_canonical_uuid() {
    let request = read_request_from_parts(vec![
        b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: not-a-uuid\r\n\r\n".to_vec(),
    ])
    .await;

    let headers = forwarded_request_id_headers(&request.raw);
    assert_eq!(headers.len(), 1);
    assert_eq!(
        headers[0],
        format!("x-request-id: {}", request.request_id.as_uuid())
    );
    assert!(
        !std::str::from_utf8(&request.raw)
            .expect("forwarded request should remain UTF-8")
            .contains("not-a-uuid")
    );
}

#[tokio::test]
async fn replaces_duplicate_request_id_headers_with_one_canonical_uuid() {
    const FIRST_REQUEST_ID: &str = "4c3ca94d-bc1f-4759-912d-f4f6d77d5515";
    const SECOND_REQUEST_ID: &str = "35e3c909-bd0b-420a-8d7a-e7aeb5e34a32";
    let request = read_request_from_parts(vec![format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: {FIRST_REQUEST_ID}\r\nx-request-id: {SECOND_REQUEST_ID}\r\n\r\n"
        )
        .into_bytes()])
        .await;

    let headers = forwarded_request_id_headers(&request.raw);
    assert_eq!(headers.len(), 1);
    assert_eq!(
        headers[0],
        format!("x-request-id: {}", request.request_id.as_uuid())
    );
    assert_ne!(request.request_id.as_uuid().to_string(), FIRST_REQUEST_ID);
    assert_ne!(request.request_id.as_uuid().to_string(), SECOND_REQUEST_ID);
}

fn build_chunked_request(body: &[u8], chunks: &[usize]) -> Vec<u8> {
    let mut out = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    let mut pos = 0usize;
    for &chunk_len in chunks {
        let end = pos + chunk_len;
        out.extend_from_slice(format!("{chunk_len:x}\r\n").as_bytes());
        out.extend_from_slice(&body[pos..end]);
        out.extend_from_slice(b"\r\n");
        pos = end;
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
}

fn build_chunked_request_one_byte_chunks(body: &[u8], extension_len: usize) -> Vec<u8> {
    let mut out = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    let extension = "x".repeat(extension_len);
    for byte in body {
        out.extend_from_slice(b"1");
        if !extension.is_empty() {
            out.extend_from_slice(b";");
            out.extend_from_slice(extension.as_bytes());
        }
        out.extend_from_slice(b"\r\n");
        out.push(*byte);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
}
#[test]
fn public_model_alias_rewrites_request_to_internal_model_name() {
    let models = vec!["Falcon-H1-1.5B-Instruct-Q4_K_M".to_string()];
    let descriptors = vec![catalog_model_ref_descriptor(&models[0])];
    let body = serde_json::json!({
        "model": "tiiuae/Falcon-H1-1.5B-Instruct-GGUF:Q4_K_M",
        "messages": [{"role": "user", "content": "hello"}]
    });
    let body_bytes = serde_json::to_vec(&body).unwrap();
    let mut raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
        body_bytes.len()
    )
    .into_bytes();
    raw.extend_from_slice(&body_bytes);
    let mut request = BufferedHttpRequest {
        raw,
        method: "POST".to_string(),
        path: "/v1/chat/completions".to_string(),
        client_path: "/v1/chat/completions".to_string(),
        request_id: RequestId::default(),
        client_nonce: ClientNonce::mint(),
        body_json: Some(body),
        body_json_attempted: true,
        body_bytes: Some(body_bytes),
        body_len_bytes: 0,
        completion_tokens: None,
        model_name: Some("tiiuae/Falcon-H1-1.5B-Instruct-GGUF:Q4_K_M".to_string()),
        stream: None,
        request_object_request_ids: Vec::new(),
        response_adapter: ResponseAdapter::None,
        responses_turn: None,
        correlation_id: None,
        exchange_observation_id: None,
        exchange_seq: 0,
        parent_exchange_id: None,
        automatic_repick: 0,
        automatic_route: false,
        trust: crate::network::request_trust::RequestTrust::UNRESTRICTED,
    };

    rewrite_public_model_alias(&mut request, &models, &descriptors);

    assert_eq!(request.model_name.as_deref(), Some(models[0].as_str()));
    assert_eq!(request.body_json.as_ref().unwrap()["model"], models[0]);
}

#[test]
fn tokenize_route_is_strict() {
    assert!(is_tokenize_request("POST", "/v1/tokenize"));
    assert!(!is_tokenize_request("GET", "/v1/tokenize"));
    assert!(!is_tokenize_request("POST", "/v1/tokenize?mode=fast"));
    assert!(!is_tokenize_request("POST", "/v1/tokenize/"));
}

#[tokio::test]
async fn large_tokenize_request_routes_by_expected_identity_without_parsing_chat_body() {
    let model_id = "acme/code-model:Q4_K_M";
    let (raw, body) = tokenize_http_request(model_id, 140_000);
    let request = read_request_from_parts(vec![raw]).await;

    assert!(request.is_tokenize_request());
    assert_eq!(request.model_name.as_deref(), Some(model_id));
    assert!(request.body_json.is_none());
    assert!(!request.body_json_attempted);
    assert!(request.body_len_bytes / 4 > 32_768);
    assert_eq!(request.body_bytes.as_deref(), Some(body.as_slice()));
    let forwarded_body_start = request
        .raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("forwarded headers should terminate")
        + 4;
    assert_eq!(&request.raw[forwarded_body_start..], body.as_slice());
}

// Gate plugins key their terms by this mapping: a catalog/HF-ref model is
// advertised under its public ID but registered under an internal one.
#[test]
fn public_catalog_ref_resolves_to_internal_served_name() {
    let internal = "local-gguf/sha256-abc".to_owned();
    let descriptors = vec![catalog_model_ref_descriptor(&internal)];
    assert_eq!(
        internal_model_for_public_id(
            "tiiuae/Falcon-H1-1.5B-Instruct-GGUF:Q4_K_M",
            std::slice::from_ref(&internal),
            &descriptors
        ),
        Some(internal.clone())
    );
    assert_eq!(
        internal_model_for_public_id("other/model:Q4_K_M", &[internal], &descriptors),
        None
    );
}

#[tokio::test]
async fn tokenizer_identity_is_not_alias_rewritten() {
    let internal = "CodeModel-Q4_K_M".to_owned();
    let descriptors = vec![catalog_model_ref_descriptor(&internal)];
    let public = "tiiuae/Falcon-H1-1.5B-Instruct-GGUF:Q4_K_M";
    let (raw, _) = tokenize_http_request(public, 140_000);
    let mut request = read_request_from_parts(vec![raw]).await;
    let forwarded_before_alias_resolution = request.raw.clone();

    rewrite_public_model_alias(&mut request, std::slice::from_ref(&internal), &descriptors);

    assert_eq!(request.raw, forwarded_before_alias_resolution);
    assert_eq!(request.model_name.as_deref(), Some(public));
    assert!(request.body_json.is_none());
    assert!(!request.body_json_attempted);
}

#[test]
fn legacy_lifecycle_paths_are_rejected_even_with_query_strings() {
    for path in [
        "/mesh/load",
        "/mesh/load?model=ignored",
        "/mesh/drop",
        "/mesh/drop?model=ignored",
    ] {
        assert!(
            is_legacy_lifecycle_path(path),
            "expected legacy path: {path}"
        );
    }
    assert!(!is_legacy_lifecycle_path("/v1/chat/completions"));
    assert!(!is_legacy_lifecycle_path("/mesh/load/"));
}

#[tokio::test]
async fn test_read_http_request_fragmented_post_body() {
    let body = br#"{"model":"qwen","user":"alice","messages":[{"role":"user","content":"hi"}]}"#;
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );

    let request = read_request_from_parts(vec![
        headers.as_bytes()[..40].to_vec(),
        headers.as_bytes()[40..].to_vec(),
        body[..12].to_vec(),
        body[12..].to_vec(),
    ])
    .await;

    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(request.model_name.as_deref(), Some("qwen"));
    assert_eq!(
        request.response_adapter,
        ResponseAdapter::OpenAiChatCompletionsJson
    );

    assert!(request.body_json.is_none());
}

#[tokio::test]
async fn chat_reasoning_effort_none_is_canonicalized_before_forwarding() {
    let body = serde_json::json!({
        "model": "qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none"
    })
    .to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let request = read_request_from_parts(vec![raw.into_bytes()]).await;
    let forwarded = parse_json_body_from_http_request(&request.raw).unwrap();

    assert_eq!(
        forwarded["chat_template_kwargs"]["enable_thinking"],
        serde_json::json!(false)
    );
    assert_eq!(request.body_json, Some(forwarded));
}

#[tokio::test]
async fn chat_existing_template_kwargs_survive_forwarding_rewrite() {
    let body = serde_json::json!({
        "model": "qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 32,
        "reasoning_effort": "low",
        "chat_template_kwargs": {
            "enable_thinking": false,
            "custom": "kept"
        }
    })
    .to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let request = read_request_from_parts(vec![raw.into_bytes()]).await;
    let forwarded = parse_json_body_from_http_request(&request.raw).unwrap();

    assert_eq!(forwarded["max_tokens"], serde_json::json!(32));
    assert!(forwarded.get("max_completion_tokens").is_none());
    // Preserve the caller's opt-out and unrelated template options.
    assert_eq!(
        forwarded["chat_template_kwargs"],
        serde_json::json!({
            "custom": "kept",
            "enable_thinking": false,
            "reasoning_effort": "none"
        })
    );
}

#[tokio::test]
async fn chat_reasoning_enabled_false_wins_over_nested_effort_before_forwarding() {
    let body = serde_json::json!({
        "model": "qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning": {"enabled": false, "effort": "low"}
    })
    .to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let request = read_request_from_parts(vec![raw.into_bytes()]).await;
    let forwarded = parse_json_body_from_http_request(&request.raw).unwrap();

    assert_eq!(
        forwarded["chat_template_kwargs"]["enable_thinking"],
        serde_json::json!(false)
    );
    assert_eq!(request.body_json, Some(forwarded));
}

#[tokio::test]
async fn test_read_http_request_preserves_client_path_for_responses_capture() {
    let body = br#"{"model":"qwen","stream":true,"input":"hello"}"#;
    let request = format!(
        "POST /v1/responses?foo=1 HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        std::str::from_utf8(body).unwrap()
    );

    let request = read_request_from_parts(vec![request.into_bytes()]).await;

    assert_eq!(request.path, "/v1/chat/completions?foo=1");
    assert_eq!(request.client_path, "/v1/responses?foo=1");
}
#[tokio::test]
/// The canonical System One mount is forwarded on the legacy mount, which
/// every System One-capable peer serves; the client path is preserved.
async fn test_read_http_request_forwards_v1_systemone_on_legacy_mount() {
    let body = br#"{"model":"openjev-latest","state":"s","questions":{}}"#;
    for (client_path, forwarded_path) in [
        ("/v1/systemone", "/systemone"),
        ("/v1/systemone?trace=1", "/systemone?trace=1"),
        ("/systemone", "/systemone"),
    ] {
        let request = format!(
            "POST {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            client_path,
            body.len(),
            std::str::from_utf8(body).unwrap()
        );

        let request = read_request_from_parts(vec![request.into_bytes()]).await;

        assert_eq!(
            request.path, forwarded_path,
            "forwarded path for {client_path}"
        );
        assert_eq!(request.client_path, client_path);
    }
}

#[tokio::test]
/// Canonical `/v1/systemone` is normalized to the legacy `/systemone` mount
/// for forwarding so older System One peers stay reachable, while the
/// client path is preserved for routing, capability checks, and telemetry.
async fn test_read_http_request_forwards_canonical_systemone_on_legacy_mount() {
    let body = br#"{"model":"openjev-latest","state":"s","questions":{}}"#;
    let request = format!(
        "POST /v1/systemone?foo=1 HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        std::str::from_utf8(body).unwrap()
    );

    let request = read_request_from_parts(vec![request.into_bytes()]).await;

    assert_eq!(request.path, "/systemone?foo=1");
    assert_eq!(request.client_path, "/v1/systemone?foo=1");
    assert!(request.is_system_one_request());
}

#[tokio::test]
async fn test_read_http_request_large_body_over_32k() {
    let large = "x".repeat(40_000);
    let body = serde_json::json!({
        "model": "qwen",
        "messages": [{"role": "user", "content": large}],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let mut request = read_request_from_parts(vec![request.into_bytes()]).await;

    assert_eq!(request.model_name.as_deref(), Some("qwen"));
    request.ensure_body_json();
    let body_json = request.body_json.unwrap();
    let content = body_json["messages"][0]["content"].as_str().unwrap();
    assert_eq!(content.len(), 40_000);
}

#[tokio::test]
async fn test_read_http_request_chunked_body() {
    let body = br#"{"model":"auto","session_id":"sess-42","messages":[{"role":"user","content":"hello"}]}"#;
    let request = build_chunked_request(body, &[18, 17, body.len() - 35]);

    let request = read_request_from_parts(vec![request]).await;

    assert_eq!(request.model_name.as_deref(), Some("auto"));

    assert!(request.body_json.is_none());
}

#[tokio::test]
async fn test_read_http_request_chunked_body_allows_wire_overhead() {
    let limits = HttpReadLimits {
        max_header_bytes: MAX_HEADER_BYTES,
        max_body_bytes: 256,
        max_chunked_wire_bytes: 4 * 1024,
    };
    let large = "x".repeat(48);
    let body = serde_json::json!({
        "model": "qwen",
        "messages": [{"role": "user", "content": large}],
    })
    .to_string();
    let request = build_chunked_request_one_byte_chunks(body.as_bytes(), 16);

    let mut request = read_request_from_parts_with_limits(vec![request], limits).await;

    assert_eq!(request.model_name.as_deref(), Some("qwen"));
    assert!(request.raw.len() > limits.max_body_bytes);
    request.ensure_body_json();
    let body_json = request.body_json.unwrap();
    let content = body_json["messages"][0]["content"].as_str().unwrap();
    assert_eq!(content.len(), 48);
}

#[tokio::test]
async fn test_read_http_request_allows_large_object_upload_body() {
    let body = vec![b'x'; MAX_BODY_BYTES + 1];
    let headers = format!(
            "POST /api/objects HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();

    let request = read_request_from_parts(vec![headers, body.clone()]).await;

    assert_eq!(request.path, "/api/objects");
    assert!(request.raw.ends_with(&body));
    assert!(request.body_json.is_none());
    assert!(request.request_object_request_ids.is_empty());
}

#[tokio::test]
/// Audio uploads use their own body ceiling instead of the ordinary JSON limit.
async fn test_read_http_request_allows_large_audio_upload_body() {
    let file_bytes = vec![b'x'; MAX_BODY_BYTES + 1];
    let mut body =
        b"--audio\r\nContent-Disposition: form-data; name=\"file\"; filename=\"large.wav\"\r\n\r\n"
            .to_vec();
    body.extend_from_slice(&file_bytes);
    body.extend_from_slice(b"\r\n--audio\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\naudio-model\r\n--audio--\r\n");
    let headers = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=audio\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .into_bytes();

    let request = read_request_from_parts(vec![headers, body.clone()]).await;

    assert_eq!(request.path, "/v1/audio/transcriptions");
    assert!(request.raw.ends_with(&body));
    assert_eq!(request.body_len_bytes, body.len());
    assert_eq!(request.model_name.as_deref(), Some("audio-model"));
}

#[test]
/// Only the upload endpoints receive the larger binary-body budget.
fn audio_upload_limits_are_path_scoped() {
    let audio = body_limits_for_path("/v1/audio/translations?trace=1", HTTP_READ_LIMITS);
    assert_eq!(audio.max_body_bytes, MAX_AUDIO_UPLOAD_BODY_BYTES);
    assert_eq!(
        audio.max_chunked_wire_bytes,
        MAX_AUDIO_UPLOAD_CHUNKED_WIRE_BYTES
    );

    let embedding = body_limits_for_path("/v1/embeddings", HTTP_READ_LIMITS);
    assert_eq!(embedding.max_body_bytes, MAX_BODY_BYTES);
    assert_eq!(embedding.max_chunked_wire_bytes, MAX_CHUNKED_WIRE_BYTES);
}

#[tokio::test]
async fn document_ocr_upload_extracts_model_from_multipart() {
    let body = b"--ocr\r\nContent-Disposition: form-data; name=\"file\"; filename=\"page.png\"\r\n\r\nimage\r\n--ocr\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ndatalab/indra-ocr\r\n--ocr--\r\n";
    for path in [
        "/mesh/v1/documents/ocr?trace=1",
        "/skippy/v1/documents/ocr",
        "/mesh/v1/images/similarity",
        "/skippy/v1/images/similarity",
        "/mesh/v1/images/depth",
        "/skippy/v1/images/depth",
        "/skippy/v1/images/classify",
    ] {
        let headers = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=ocr\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        let request = read_request_from_parts(vec![headers, body.to_vec()]).await;
        assert_eq!(
            request.model_name.as_deref(),
            Some("datalab/indra-ocr"),
            "{path}"
        );
        assert_eq!(request.body_len_bytes, body.len(), "{path}");
    }
}

#[test]
fn document_ocr_upload_limits_are_path_scoped() {
    for path in [
        "/mesh/v1/documents/ocr?trace=1",
        "/mesh/v1/images/similarity",
        "/skippy/v1/images/classify",
    ] {
        let limits = body_limits_for_path(path, HTTP_READ_LIMITS);
        assert_eq!(
            limits.max_body_bytes, MAX_DOCUMENT_UPLOAD_BODY_BYTES,
            "{path}"
        );
        assert_eq!(
            limits.max_chunked_wire_bytes, MAX_DOCUMENT_UPLOAD_CHUNKED_WIRE_BYTES,
            "{path}"
        );
    }
}

#[tokio::test]
async fn test_read_http_request_expect_100_continue() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let body = br#"{"model":"qwen","user":"bob","messages":[]}"#.to_vec();
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nExpect: 100-continue\r\n\r\n",
        body.len()
    );

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        read_http_request(&mut stream).await.unwrap()
    });

    let client = tokio::spawn(async move {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(headers.as_bytes()).await.unwrap();

        let mut interim = [0u8; 64];
        let n = stream.read(&mut interim).await.unwrap();
        assert_eq!(
            std::str::from_utf8(&interim[..n]).unwrap(),
            "HTTP/1.1 100 Continue\r\n\r\n"
        );

        stream.write_all(&body).await.unwrap();
    });

    client.await.unwrap();
    let request = server.await.unwrap();
    assert_eq!(request.model_name.as_deref(), Some("qwen"));

    let raw = String::from_utf8(request.raw).unwrap();
    assert!(!raw.contains("Expect: 100-continue"));
    assert!(raw.contains("Connection: close"));
}
/// Keeps only the first HTTP request when a client pipelines another request
/// on the same connection, then closes the connection to reject the remainder.
#[tokio::test]
async fn test_read_http_request_truncates_pipelined_follow_up_bytes() {
    let request = read_request_from_parts(vec![
            b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\nGET /mesh/drop HTTP/1.1\r\nHost: localhost\r\n\r\n"
                .to_vec(),
        ])
        .await;

    let raw = String::from_utf8(request.raw).unwrap();
    assert!(raw.starts_with("GET /v1/models HTTP/1.1\r\n"));
    assert!(!raw.contains("/mesh/drop"));
    assert!(raw.contains("Connection: close\r\n\r\n"));
}

/// Enables both Mesh and Skippy hook flags in an OpenAI chat request while
/// keeping the rewritten body and `Content-Length` consistent.
#[test]
fn test_inject_skippy_hooks_enabled() {
    let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 25\r\n\r\n{\"model\":\"auto\",\"n\":1}".to_vec();
    inject_skippy_hooks_flag(&mut raw, true);
    let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    let body = std::str::from_utf8(&raw[body_start..]).unwrap();
    assert!(body.contains("\"mesh_hooks\":true"), "body: {body}");
    assert!(body.contains("\"skippy_hooks\":true"), "body: {body}");
    // Content-Length must match actual body length
    let cl_line = std::str::from_utf8(&raw[..body_start])
        .unwrap()
        .lines()
        .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
        .unwrap();
    let declared: usize = cl_line.split(':').nth(1).unwrap().trim().parse().unwrap();
    assert_eq!(declared, raw.len() - body_start);
}

#[test]
fn test_inject_skippy_hooks_disabled() {
    let mut raw = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 25\r\n\r\n{\"model\":\"auto\",\"n\":1}".to_vec();
    inject_skippy_hooks_flag(&mut raw, false);
    let body_start = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
    let body = std::str::from_utf8(&raw[body_start..]).unwrap();
    assert!(body.contains("\"mesh_hooks\":false"), "body: {body}");
    assert!(body.contains("\"skippy_hooks\":false"), "body: {body}");
}

#[test]
fn test_inject_skippy_hooks_no_body() {
    let mut raw = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec();
    let before = raw.clone();
    inject_skippy_hooks_flag(&mut raw, true);
    assert_eq!(raw, before, "GET with no body should be unchanged");
}

#[test]
fn test_rewrite_model_field_updates_body_and_content_length() {
    let mut request = BufferedHttpRequest {
            raw: b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 45\r\n\r\n{\"model\":\"auto\",\"messages\":[],\"mesh_hooks\":true}".to_vec(),
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            client_path: "/v1/chat/completions".to_string(),
            request_id: RequestId::default(),
            client_nonce: ClientNonce::mint(),
            body_json: None,
            body_json_attempted: false,
            body_bytes: None,
            body_len_bytes: 45,
            completion_tokens: None,
            model_name: Some("auto".to_string()),
            stream: None,
            request_object_request_ids: Vec::new(),
            response_adapter: ResponseAdapter::None,
            responses_turn: None,
            correlation_id: None,
            exchange_observation_id: None,
            exchange_seq: 0,
            parent_exchange_id: None,
            automatic_repick: 0,
            automatic_route: false,
            trust: crate::network::request_trust::RequestTrust::UNRESTRICTED,
        };

    rewrite_model_field(&mut request, "SmolLM2-135M-Instruct-Q8_0");

    let body_start = request
        .raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap()
        + 4;
    let body: serde_json::Value = serde_json::from_slice(&request.raw[body_start..]).unwrap();
    assert_eq!(body["model"], "SmolLM2-135M-Instruct-Q8_0");
    assert_eq!(body["mesh_hooks"], true);
    assert_eq!(
        request.model_name.as_deref(),
        Some("SmolLM2-135M-Instruct-Q8_0")
    );

    let cl_line = std::str::from_utf8(&request.raw[..body_start])
        .unwrap()
        .lines()
        .find(|line| line.to_ascii_lowercase().starts_with("content-length:"))
        .unwrap();
    let declared: usize = cl_line.split(':').nth(1).unwrap().trim().parse().unwrap();
    assert_eq!(declared, request.raw.len() - body_start);
    assert_eq!(declared, request.body_len_bytes);
}

#[test]
fn artifact_media_kind_is_closed_to_parsed_openai_json_routes() {
    let request = |path: &str, body: Option<&[u8]>| BufferedHttpRequest {
        raw: Vec::new(),
        method: "POST".into(),
        path: path.into(),
        client_path: path.into(),
        request_id: RequestId::default(),
        client_nonce: ClientNonce::mint(),
        body_json: None,
        body_json_attempted: true,
        body_bytes: body.map(ToOwned::to_owned),
        body_len_bytes: body.map_or(0, <[u8]>::len),
        completion_tokens: None,
        model_name: None,
        stream: None,
        request_object_request_ids: Vec::new(),
        response_adapter: ResponseAdapter::None,
        responses_turn: None,
        correlation_id: None,
        exchange_observation_id: None,
        exchange_seq: 0,
        parent_exchange_id: None,
        automatic_repick: 0,
        automatic_route: false,
        trust: crate::network::request_trust::RequestTrust::UNRESTRICTED,
    };

    assert_eq!(
        request("/v1/chat/completions?trace=ignored", Some(br#"{}"#)).artifact_request_media_kind(),
        Some("application/json")
    );
    assert_eq!(
        request("/v1/responses", Some(b"not json")).artifact_request_media_kind(),
        None
    );
    assert_eq!(
        request("/mesh/load", Some(br#"{}"#)).artifact_request_media_kind(),
        None
    );
}

#[test]
fn public_model_id_with_named_profile() {
    let result = public_model_id("Qwen3-8B", None, "low-ctx");
    assert_eq!(result, "Qwen3-8B#low-ctx");
}

#[test]
fn public_model_id_without_profile() {
    let result = public_model_id("Qwen3-8B", None, "");
    assert_eq!(result, "Qwen3-8B");
}

#[test]
fn public_model_id_with_empty_profile() {
    let result = public_model_id("Qwen3-8B", None, "");
    assert_eq!(result, "Qwen3-8B");
}

#[test]
fn public_model_id_with_huggingface_ref_and_profile() {
    let result = public_model_id("org/repo:Q4_K_M", None, "high-ctx");
    assert_eq!(result, "org/repo:Q4_K_M#high-ctx");
}

// ── Capsule client-nonce ingress normalization ──

fn client_nonce_header_values(raw: &[u8]) -> Vec<String> {
    let nonce_header = skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str();
    std::str::from_utf8(raw)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case(nonce_header)
                .then(|| value.trim().to_string())
        })
        .collect()
}

fn nonce_origin_header_values(raw: &[u8]) -> Vec<String> {
    let origin_header = skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER.as_str();
    std::str::from_utf8(raw)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case(origin_header)
                .then(|| value.trim().to_string())
        })
        .collect()
}

#[tokio::test]
async fn ingress_mints_exactly_one_stable_nonce_when_absent() {
    // The nonce is resolved once at ingress, so `request.raw` — the bytes
    // every retry/hop path forwards — carries one stable UUIDv4 nonce and a
    // trusted `frontend` origin marker.
    let request = read_request_from_parts(vec![
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}"
            .to_vec(),
    ])
    .await;

    let nonces = client_nonce_header_values(&request.raw);
    assert_eq!(
        nonces.len(),
        1,
        "exactly one nonce header must be forwarded"
    );
    assert_eq!(
        uuid::Uuid::parse_str(&nonces[0]).unwrap().get_version_num(),
        4
    );
    assert_eq!(
        nonce_origin_header_values(&request.raw),
        vec![skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_FRONTEND.to_string()],
        "a minted nonce carries exactly one trusted origin marker"
    );
}

#[tokio::test]
async fn ingress_preserves_a_client_supplied_valid_uuidv4_without_marker() {
    let supplied_nonce = "11111111-1111-4111-8111-111111111111";
    let request = read_request_from_parts(vec![
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{}: {supplied_nonce}\r\nContent-Length: 2\r\n\r\n{{}}",
            skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str(),
        )
        .into_bytes(),
    ])
    .await;

    assert_eq!(
        client_nonce_header_values(&request.raw),
        vec![supplied_nonce.to_string()]
    );
    assert!(
        nonce_origin_header_values(&request.raw).is_empty(),
        "forwarding a client-supplied nonce must not stamp a frontend marker"
    );
}

#[tokio::test]
async fn ingress_strips_forged_origin_marker_on_forwarded_nonce() {
    // RED-before-fix: prior to normalizing at ingress, the raw proxy paths
    // forwarded a client-supplied `x-capsule-nonce-origin: frontend` verbatim,
    // letting a caller assert this frontend minted a nonce it chose itself.
    let supplied_nonce = "11111111-1111-4111-8111-111111111111";
    let request = read_request_from_parts(vec![
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{}: {supplied_nonce}\r\n{}: frontend\r\nContent-Length: 2\r\n\r\n{{}}",
            skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str(),
            skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER.as_str(),
        )
        .into_bytes(),
    ])
    .await;

    assert_eq!(
        client_nonce_header_values(&request.raw),
        vec![supplied_nonce.to_string()],
        "the client-supplied nonce value is still forwarded"
    );
    assert!(
        nonce_origin_header_values(&request.raw).is_empty(),
        "a caller-forged frontend origin marker must be stripped on every ingress path"
    );
}

#[tokio::test]
async fn ingress_rejects_non_uuid_nonce_and_mints_a_marked_one() {
    let request = read_request_from_parts(vec![
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{}: attacker-chosen-value\r\nContent-Length: 2\r\n\r\n{{}}",
            skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str(),
        )
        .into_bytes(),
    ])
    .await;

    let nonces = client_nonce_header_values(&request.raw);
    assert_eq!(nonces.len(), 1);
    assert_ne!(nonces[0], "attacker-chosen-value");
    assert_eq!(
        uuid::Uuid::parse_str(&nonces[0]).unwrap().get_version_num(),
        4
    );
    assert_eq!(
        nonce_origin_header_values(&request.raw),
        vec![skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_FRONTEND.to_string()]
    );
}

#[tokio::test]
async fn ingress_rejects_duplicate_nonce_headers_and_mints_a_single_one() {
    let supplied_nonce = "11111111-1111-4111-8111-111111111111";
    let nonce_header = skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str();
    let request = read_request_from_parts(vec![
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{nonce_header}: {supplied_nonce}\r\n{nonce_header}: {supplied_nonce}\r\nContent-Length: 2\r\n\r\n{{}}",
        )
        .into_bytes(),
    ])
    .await;

    let nonces = client_nonce_header_values(&request.raw);
    assert_eq!(nonces.len(), 1, "duplicates must collapse to one nonce");
    assert_ne!(
        nonces[0], supplied_nonce,
        "a duplicated nonce is untrusted and must be replaced with a minted one"
    );
    assert_eq!(
        nonce_origin_header_values(&request.raw),
        vec![skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_FRONTEND.to_string()]
    );
}

fn request_with_raw(raw: &[u8]) -> BufferedHttpRequest {
    BufferedHttpRequest {
        raw: raw.to_vec(),
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        client_path: "/v1/chat/completions".to_owned(),
        request_id: RequestId::default(),
        client_nonce: ClientNonce::mint(),
        body_json: None,
        body_json_attempted: false,
        body_bytes: None,
        body_len_bytes: 0,
        completion_tokens: None,
        stream: None,
        model_name: None,
        request_object_request_ids: Vec::new(),
        response_adapter: ResponseAdapter::None,
        responses_turn: None,
        correlation_id: None,
        exchange_observation_id: None,
        exchange_seq: 0,
        parent_exchange_id: None,
        automatic_repick: 0,
        automatic_route: false,
        trust: crate::network::request_trust::RequestTrust::UNRESTRICTED,
    }
}

#[test]
fn mesh_routing_header_values_absent_is_empty() {
    let request = request_with_raw(
        concat!(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            "host: 127.0.0.1\r\n",
            "\r\n",
            "{}",
        )
        .as_bytes(),
    );
    let (target, exclude) = request.mesh_routing_header_values().unwrap();
    assert!(target.is_empty());
    assert!(exclude.is_empty());
}

#[test]
fn mesh_routing_header_values_reads_both_headers_verbatim() {
    let request = request_with_raw(
        concat!(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            "host: 127.0.0.1\r\n",
            "x-mesh-target: aabbcc\r\n",
            "x-mesh-exclude: 112233,445566\r\n",
            "\r\n",
            "{}",
        )
        .as_bytes(),
    );
    let (target, exclude) = request.mesh_routing_header_values().unwrap();
    assert_eq!(target, vec!["aabbcc".to_string()]);
    assert_eq!(exclude, vec!["112233,445566".to_string()]);
}

#[test]
fn mesh_routing_header_values_surfaces_every_duplicate_x_mesh_target() {
    // Ambiguity (more than one value) is the router's call, not this
    // parser's -- it must see every occurrence, not just the first.
    let request = request_with_raw(
        concat!(
            "POST /v1/chat/completions HTTP/1.1\r\n",
            "host: 127.0.0.1\r\n",
            "x-mesh-target: aabbcc\r\n",
            "x-mesh-target: ddeeff\r\n",
            "\r\n",
            "{}",
        )
        .as_bytes(),
    );
    let (target, exclude) = request.mesh_routing_header_values().unwrap();
    assert_eq!(target, vec!["aabbcc".to_string(), "ddeeff".to_string()]);
    assert!(exclude.is_empty());
}

#[test]
fn mesh_routing_header_values_rejects_non_utf8_x_mesh_target() {
    let mut raw =
        b"POST /v1/chat/completions HTTP/1.1\r\nhost: 127.0.0.1\r\nx-mesh-target: ".to_vec();
    raw.extend_from_slice(&[0xff, 0xfe]);
    raw.extend_from_slice(b"\r\n\r\n{}");
    let request = request_with_raw(&raw);
    assert!(request.mesh_routing_header_values().is_err());
}

#[test]
fn mesh_routing_header_values_rejects_non_utf8_x_mesh_exclude() {
    let mut raw =
        b"POST /v1/chat/completions HTTP/1.1\r\nhost: 127.0.0.1\r\nx-mesh-exclude: ".to_vec();
    raw.extend_from_slice(&[0xff, 0xfe]);
    raw.extend_from_slice(b"\r\n\r\n{}");
    let request = request_with_raw(&raw);
    assert!(request.mesh_routing_header_values().is_err());
}

/// Parse `bytes` from an in-memory stream that hands them over in one read,
/// so the head and anything after it arrive together.
async fn read_request_in_one_read(bytes: &[u8]) -> BufferedHttpRequest {
    let (mut client, mut server) = tokio::io::duplex(bytes.len() + 1);
    client.write_all(bytes).await.unwrap();
    read_http_request_with_limits(&mut server, HTTP_READ_LIMITS, None)
        .await
        .unwrap()
}

#[tokio::test]
async fn supported_websocket_upgrades_keep_bytes_after_the_head() {
    for head in [
        "GET /v1/realtime?model=m HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
        "GET /v1/responses HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
        "GET /v1/responses HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nContent-Length: 0\r\n\r\n",
    ] {
        let mut bytes = head.as_bytes().to_vec();
        bytes.extend_from_slice(b"\x81\x05early");
        let request = read_request_in_one_read(&bytes).await;
        assert!(request.raw.ends_with(b"\r\n\r\n\x81\x05early"), "{head}");
    }

    let other = read_request_from_parts(vec![
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nUpgrade: x\r\nConnection: upgrade\r\n\r\n{\"model\":\"m\"}".to_vec(),
    ])
    .await;
    assert!(
        other.raw.ends_with(b"\r\n\r\n"),
        "{:?}",
        String::from_utf8_lossy(&other.raw)
    );
}

#[test]
fn loopback_accepts_docker_bridge_and_rejects_duplicate_authorities() {
    let ip = std::net::Ipv4Addr::LOCALHOST.into();
    assert!(trusted_openai_headers(
        ip,
        b"GET /v1/models HTTP/1.1\r\nHost: host.docker.internal:9337\r\n\r\n"
    ));
    for extra in ["Host: example.org", "Origin: https://example.org"] {
        let raw = format!(
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost\r\n{extra}\r\n\r\n"
        );
        assert!(!trusted_openai_headers(ip, raw.as_bytes()));
    }
}

#[tokio::test]
async fn forwarding_preserves_opt_out_and_leaves_implicit_budgets_to_the_server() {
    for (extra, thinking, budget) in [
        (
            serde_json::json!({"reasoning_effort":"high","enable_thinking":false}),
            false,
            None,
        ),
        (serde_json::json!({"reasoning_effort":"low"}), true, None),
        (serde_json::json!({"enable_thinking":true}), true, None),
        (
            serde_json::json!({"reasoning_effort":"high","reasoning":{"max_tokens":512}}),
            true,
            Some(512),
        ),
    ] {
        let mut body = serde_json::json!({
            "model":"qwen", "messages":[{"role":"user","content":"hi"}], "max_tokens":4096
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let body = body.to_string();
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let request = read_request_from_parts(vec![raw.into_bytes()]).await;
        let forwarded = parse_json_body_from_http_request(&request.raw).unwrap();
        assert_eq!(
            forwarded["chat_template_kwargs"]["enable_thinking"],
            thinking
        );
        assert_eq!(forwarded["reasoning"]["max_tokens"].as_u64(), budget);
    }
}
