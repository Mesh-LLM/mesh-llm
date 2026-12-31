//! A plugin admission NO at `backend_selected` skips to the next candidate.
use super::*;
use crate::plugin::selected_attempt_test_support::{
    DENY_HEADER, PolicyDeny, attempt_policy_manager, denying_policy_manager,
};
use mesh_llm_events::logging::identifiers::RequestId;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const MODEL: &str = "qwen";

/// Route one request across two healthy backends under a plugin that denies
/// attempts `<= deny_through` (or fails). Returns the client's raw response,
/// how many backends were contacted, and the plugin's `(target, attempt)` log.
async fn route(deny_through: u64, fail: bool) -> (String, usize, Vec<(String, u64)>) {
    route_observed(deny_through, fail, false, None).await.0
}

/// `route`, optionally inside a real `ExchangeSession`; also returns the
/// terminal events the plugin received.
async fn route_observed(
    deny_through: u64,
    fail: bool,
    observed: bool,
    deny: Option<PolicyDeny>,
) -> ((String, usize, Vec<(String, u64)>), Vec<serde_json::Value>) {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let contacted = Arc::new(AtomicUsize::new(0));
    let mut ports = Vec::new();
    let mut tasks = Vec::new();
    for _ in 0..2 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        ports.push(listener.local_addr().unwrap().port());
        let contacted = contacted.clone();
        tasks.push(tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            contacted.fetch_add(1, Ordering::SeqCst);
            let mut buffer = [0u8; 4096];
            let mut seen = Vec::new();
            while let Ok(read) = stream.read(&mut buffer).await {
                if read == 0 {
                    break;
                }
                seen.extend_from_slice(&buffer[..read]);
                if seen.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            let body = r#"{"id":"c1","model":"qwen","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            stream.shutdown().await.unwrap();
        }));
    }
    let downstream = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = downstream.local_addr().unwrap();
    let client = tokio::spawn(async move {
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        String::from_utf8_lossy(&response).into_owned()
    });
    let (downstream_stream, _) = downstream.accept().await.unwrap();

    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let (mut manager, seen, terminals) = attempt_policy_manager(deny_through, fail).await;
    if let Some(deny) = deny {
        manager = denying_policy_manager(deny).await;
    }
    let mut session = None;
    let mut observation_id = None;
    if observed {
        let (started, admission) = crate::plugin::ExchangeSession::begin(
            &manager,
            crate::plugin::request_event(
                "skip-e2e".into(),
                "chat_completions",
                "POST",
                "/v1/chat/completions",
                b"{}",
                Default::default(),
                false,
            ),
        )
        .await;
        assert!(admission.error_status().is_none());
        observation_id = Some(started.observation_id().to_owned());
        session = Some(started);
    }
    node.set_plugin_manager(manager).await;
    let affinity = AffinityRouter::new();
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        MODEL.to_string(),
        ports
            .iter()
            .map(|port| election::InferenceTarget::Local(*port))
            .collect(),
    );
    let body = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}]}"#;
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes();
    let mut request = BufferedHttpRequest {
        raw,
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        client_path: "/v1/chat/completions".to_owned(),
        request_id: RequestId::default(),
        client_nonce: crate::network::openai::client_nonce::ClientNonce::mint(),
        body_json: None,
        body_json_attempted: false,
        body_bytes: None,
        body_len_bytes: body.len(),
        completion_tokens: None,
        stream: None,
        model_name: Some(MODEL.to_owned()),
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
    request.exchange_observation_id = observation_id;
    route_model_request(
        node,
        downstream_stream.into(),
        &targets,
        MODEL,
        &request,
        RouteModelRequestContext {
            local_execution_only: false,
            automatic_retry: None,
            required_tokens: None,
            affinity: &affinity,
            route_observer: OpenAiRouteObserver::default(),
            served_by_header: None,
            peer_served_model_sink: None,
            served_by_node_id: None,
        },
    )
    .await;
    let response = tokio::time::timeout(std::time::Duration::from_secs(20), client)
        .await
        .expect("the client must receive a response")
        .unwrap();
    let contacted = contacted.load(Ordering::SeqCst);
    for task in tasks {
        task.abort();
    }
    let seen = seen.lock().unwrap().clone();
    if let Some(mut session) = session {
        session
            .observer()
            .finish(skippy_inference_api::wire_bytes::commit_wire_bytes(b""));
        session.finish("completed").await;
    }
    let finished = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while observed && terminals.lock().unwrap().is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        terminals.lock().unwrap().clone()
    })
    .await
    .expect("the plugin must receive the terminal event");
    ((response, contacted, seen), finished)
}

#[tokio::test]
async fn a_no_on_the_first_candidate_routes_to_the_next_peer() {
    let (response, contacted, seen) = route(1, false).await;
    assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
    assert_eq!(contacted, 1, "the denied candidate is never contacted");
    assert_eq!(seen.iter().map(|(_, a)| *a).collect::<Vec<_>>(), [1, 2]);
    assert_ne!(
        seen[0].0, seen[1].0,
        "the next peer, not a retry of the first"
    );
}

#[tokio::test]
async fn a_no_on_every_candidate_returns_the_deny_once_none_admits() {
    let (response, contacted, seen) = route(u64::MAX, false).await;
    assert!(response.starts_with("HTTP/1.1 403"), "got: {response}");
    // The last deny's status and body, exactly as a single-candidate route sends.
    let body: serde_json::Value =
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(
        body,
        serde_json::json!({"error":{
            "message":"OpenAI plugin admission rejected the selected route",
            "type":"permission_error","code":"plugin_policy_denied"}})
    );
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert_eq!(contacted, 0);
    assert_eq!(seen.len(), 2, "every candidate was asked before giving up");
}

#[tokio::test]
async fn a_failed_admission_hook_does_not_skip_to_the_next_peer() {
    let (response, contacted, seen) = route(0, true).await;
    assert!(response.starts_with("HTTP/1.1 503"), "got: {response}");
    assert_eq!(contacted, 0);
    assert_eq!(seen.len(), 1, "fail closed on the first candidate");
}

#[tokio::test]
async fn a_skipped_peers_deny_is_recorded_but_does_not_mark_the_admitted_exchange() {
    let ((response, contacted, seen), terminals) = route_observed(1, false, true, None).await;
    assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
    assert!(
        !response.to_ascii_lowercase().contains(DENY_HEADER),
        "the skipped peer's deny headers must not reach the client"
    );
    assert_eq!(contacted, 1);
    assert_eq!(seen.len(), 2);
    let terminal = &terminals[0];
    assert_eq!(terminal["admission_denied"], false);
    let history = terminal["attempt_history"].as_array().unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0]["admission_denied"], true);
    assert!(history[1].get("admission_denied").is_none());
}

#[tokio::test]
async fn the_last_candidates_reason_is_the_message_a_local_caller_reads() {
    for (status, line) in [(None, "HTTP/1.1 403"), (Some(402), "HTTP/1.1 402")] {
        let deny = PolicyDeny {
            status,
            reason: Some("Not paid: over your ceiling.".into()),
            ..Default::default()
        };
        let ((response, contacted, _), _) =
            route_observed(u64::MAX, false, false, Some(deny)).await;
        assert!(response.starts_with(line), "got: {response}");
        let body: serde_json::Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"error":{
                "message":"Not paid: over your ceiling.",
                "type":"permission_error","code":"plugin_policy_denied"}})
        );
        assert_eq!(contacted, 0);
    }
}

/// Read one HTTP request with a `Content-Length` body; return it whole and
/// where its body starts.
async fn read_request(stream: &mut tokio::net::TcpStream) -> (Vec<u8>, usize) {
    let mut seen = Vec::new();
    let mut buffer = [0u8; 4096];
    loop {
        let read = stream.read(&mut buffer).await.unwrap();
        assert!(read > 0, "request ended before its head");
        seen.extend_from_slice(&buffer[..read]);
        let Some(head_end) = seen.windows(4).position(|window| window == b"\r\n\r\n") else {
            continue;
        };
        let body_start = head_end + 4;
        let head = String::from_utf8_lossy(&seen[..head_end]).to_ascii_lowercase();
        let length = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .map(|value| value.trim().parse::<usize>().unwrap())
            .unwrap_or(0);
        while seen.len() < body_start + length {
            let read = stream.read(&mut buffer).await.unwrap();
            assert!(read > 0, "request ended before its body");
            seen.extend_from_slice(&buffer[..read]);
        }
        return (seen, body_start);
    }
}

const SSE_HEAD: &str =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";

fn sse_chunk(id: &str, delta: serde_json::Value, finish: Option<&str>) -> serde_json::Value {
    serde_json::json!({"id":id,"object":"chat.completion.chunk","created":1,"model":MODEL,
        "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
}

/// A stream broken after an exact count: the usage watermark covers every
/// delivered content frame (4 tokens), then the connection closes before
/// `[DONE]`.
fn broken_stream() -> String {
    format!(
        "{SSE_HEAD}data: {}\n\ndata: {}\n\n",
        sse_chunk("c1", serde_json::json!({"content":"one two "}), None),
        serde_json::json!({"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}),
    )
}

/// A whole answer to the continuation request. Its prompt holds the 4
/// delivered tokens as prefill (5 + 4). `text` is its first output: plain
/// text continues the delivered answer, a `<think>` opens a new turn.
fn continuation_stream(text: &str) -> String {
    format!(
        "{SSE_HEAD}data: {}\n\ndata: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        sse_chunk("c2", serde_json::json!({"role":"assistant"}), None),
        sse_chunk("c2", serde_json::json!({"content":text}), None),
        sse_chunk("c2", serde_json::json!({}), Some("stop")),
        serde_json::json!({"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3,"total_tokens":12}}),
    )
}

/// One request a backend received: its port and body.
type Received = std::sync::Arc<std::sync::Mutex<Vec<(u16, Vec<u8>)>>>;

/// A backend that answers each request: a fresh one with a broken stream, a
/// continuation (its body carries `prefill_assistant`) with `continuation`.
async fn resume_backend(continuation: String, received: Received) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let (request, body_start) = read_request(&mut stream).await;
            let body = request[body_start..].to_vec();
            let continuing = String::from_utf8_lossy(&body).contains("prefill_assistant");
            received.lock().unwrap().push((port, body));
            let response = if continuing {
                continuation.clone()
            } else {
                broken_stream()
            };
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    port
}

/// A mesh host in front of `backend`: it serves what reaches it as a request
/// from a peer, through the same ingress a QUIC tunnel hands it to, and
/// relays its backend's answer back.
async fn peer_host(backend: u16) -> u16 {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        MODEL.to_string(),
        vec![election::InferenceTarget::Local(backend)],
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    // The route harness targets loopback ports. Bridge that socket to a real
    // peer stream so the host sees the same sender as in production.
    let caller = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let (connection, incoming) = tokio::join!(
        caller
            .endpoint
            .connect(node.endpoint.addr(), crate::protocol::ALPN_V1),
        async { node.endpoint.accept().await.unwrap().await.unwrap() }
    );
    let connection = connection.unwrap();
    let asking_peer = incoming.remote_id();
    tokio::spawn(async move {
        let _caller = caller;
        while let Ok((stream, _)) = listener.accept().await {
            let (mut send, mut recv) = connection.open_bi().await.unwrap();
            tokio::spawn(async move {
                let (mut reader, mut writer) = stream.into_split();
                tokio::select! {
                    _ = tokio::io::copy(&mut reader, &mut send) => {}
                    _ = tokio::io::copy(&mut recv, &mut writer) => {}
                }
            });
            let (send, recv) = incoming.accept_bi().await.unwrap();
            tokio::spawn(crate::network::openai::ingress::handle_remote_http_stream(
                node.clone(),
                crate::network::openai::client_stream::ClientStream::from_quic_with_prefix(
                    recv,
                    send,
                    Vec::new(),
                ),
                targets.clone(),
                AffinityRouter::new(),
                asking_peer,
            ));
        }
    });
    port
}

fn capped_stream_request() -> BufferedHttpRequest {
    let body = r#"{"model":"qwen","stream":true,"max_tokens":40,"messages":[{"role":"user","content":"count"}]}"#;
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes();
    BufferedHttpRequest {
        raw,
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        client_path: "/v1/chat/completions".to_owned(),
        request_id: RequestId::default(),
        client_nonce: crate::network::openai::client_nonce::ClientNonce::mint(),
        parent_exchange_id: None,
        body_json: None,
        body_json_attempted: false,
        body_bytes: None,
        body_len_bytes: body.len(),
        completion_tokens: Some(40),
        stream: Some(true),
        model_name: Some(MODEL.to_owned()),
        request_object_request_ids: Vec::new(),
        response_adapter: ResponseAdapter::OpenAiChatCompletionsStream,
        responses_turn: None,
        correlation_id: None,
        exchange_observation_id: None,
        exchange_seq: 0,
        automatic_repick: 0,
        automatic_route: false,
        trust: crate::network::request_trust::RequestTrust::UNRESTRICTED,
    }
}

/// Route the capped stream request over the backends on `ports` with
/// resume on. Returns the outcome and what the caller read.
async fn route_with_resume(
    node: &mesh::Node,
    affinity: &AffinityRouter,
    ports: &[u16],
) -> (RouteDispatchOutcome, String) {
    route_request_with_resume(node, affinity, ports, capped_stream_request()).await
}

async fn route_request_with_resume(
    node: &mesh::Node,
    affinity: &AffinityRouter,
    ports: &[u16],
    request: BufferedHttpRequest,
) -> (RouteDispatchOutcome, String) {
    use crate::network::openai::response::stream_resume::{
        ENABLED_FOR_TEST, MODEL_RESUMABLE_FOR_TEST,
    };

    let downstream = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = downstream.local_addr().unwrap();
    let client = tokio::spawn(async move {
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        String::from_utf8_lossy(&response).into_owned()
    });
    let (downstream_stream, _) = downstream.accept().await.unwrap();
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        MODEL.to_string(),
        ports
            .iter()
            .map(|port| election::InferenceTarget::Local(*port))
            .collect(),
    );
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        ENABLED_FOR_TEST.scope(
            true,
            MODEL_RESUMABLE_FOR_TEST.scope(
                true,
                route_model_request(
                    node.clone(),
                    downstream_stream.into(),
                    &targets,
                    MODEL,
                    &request,
                    RouteModelRequestContext {
                        local_execution_only: false,
                        automatic_retry: None,
                        required_tokens: None,
                        affinity,
                        route_observer: OpenAiRouteObserver::default(),
                        served_by_header: None,
                        peer_served_model_sink: None,
                        served_by_node_id: None,
                    },
                ),
            ),
        ),
    )
    .await
    .expect("the route must finish");
    let wire = tokio::time::timeout(std::time::Duration::from_secs(20), client)
        .await
        .expect("the client's stream must end")
        .unwrap();
    (outcome, wire)
}

/// A capped stream that breaks after an exact count of 4 resumes on the
/// other target with a cap of 36. The second admission hook must see the
/// request that target actually receives (the delivered text as
/// `prefill_assistant`, the cap left, the same wire digest), and the
/// exchange's outcome must report the whole answer's usage (4 + 3), the
/// delivered tokens counted once.
#[tokio::test]
async fn a_resumed_stream_is_admitted_and_dispatched_as_rewritten() {
    use crate::plugin::selected_attempt_test_support::attempt_policy_probe;
    use sha2::{Digest, Sha256};

    let received = Received::default();
    let mut ports = Vec::new();
    for _ in 0..2 {
        ports.push(resume_backend(continuation_stream("three"), received.clone()).await);
    }
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let (probe, _) = attempt_policy_probe(None, false).await;
    node.set_plugin_manager(probe.manager.clone()).await;
    let affinity = AffinityRouter::new();
    let (outcome, wire) = route_with_resume(&node, &affinity, &ports).await;

    // The caller got one answer: both parts, one usage frame, one [DONE].
    assert!(
        wire.contains("one two ") && wire.contains("three"),
        "{wire}"
    );
    assert_eq!(wire.matches("[DONE]").count(), 1, "{wire}");
    assert!(wire.contains("\"completion_tokens\":7"), "{wire}");
    assert!(wire.contains("\"prompt_tokens\":5"), "{wire}");

    // The exchange's terminal records read the outcome: the whole answer.
    let RouteDispatchOutcome::RespondedWithUsage { usage, .. } = outcome else {
        panic!("a resumed stream must end delivered with usage, got {outcome:?}");
    };
    assert_eq!(usage.prompt_tokens, Some(5));
    assert_eq!(usage.completion_tokens, Some(7));
    assert_eq!(usage.total_tokens, Some(12));

    // The second admission saw the request the second target received.
    let selected: Vec<serde_json::Value> = probe
        .lifecycle
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event["phase"] == "backend_selected")
        .cloned()
        .collect();
    assert_eq!(selected.len(), 2, "one admission per attempt");
    let second = &selected[1];
    let received = received
        .lock()
        .unwrap()
        .iter()
        .map(|(_, body)| body.clone())
        .find(|body| String::from_utf8_lossy(body).contains("prefill_assistant"))
        .expect("the second target was asked to continue");
    // The second target got the delivered text as the prefill and the cap
    // the first part left (40 - 4)...
    let continuation: serde_json::Value = serde_json::from_slice(&received).unwrap();
    assert_eq!(continuation["prefill_assistant"], "one two ");
    assert_eq!(continuation["max_tokens"], 36);
    // ...and the second admission hook was shown exactly that body.
    assert_eq!(
        second["effective_request_wire_digest"]["sha256"],
        hex::encode(Sha256::digest(&received))
    );
    assert_eq!(
        second["effective_request_wire_digest"]["byte_count"],
        received.len()
    );
}

/// A target that answers the continuation afresh (its first output opens a
/// thinking block instead of continuing the delivered text) ends the resume: the caller's stream stays
/// incomplete with no second answer in it, no later target is asked to
/// generate another answer that would be thrown away, and the target that
/// answered keeps its health, since it did nothing wrong.
#[tokio::test]
async fn a_continuation_opening_a_new_turn_ends_the_resume_without_blaming_its_target() {
    let received = Received::default();
    let mut ports = Vec::new();
    for _ in 0..3 {
        ports.push(
            resume_backend(
                continuation_stream("<think>a second answer"),
                received.clone(),
            )
            .await,
        );
    }
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let affinity = AffinityRouter::new();
    let (outcome, wire) = route_with_resume(&node, &affinity, &ports).await;

    assert!(wire.contains("one two "), "{wire}");
    assert!(!wire.contains("a second answer"), "{wire}");
    assert!(!wire.contains("[DONE]"), "{wire}");
    assert!(
        wire.ends_with("0\r\n\r\n"),
        "the held stream must be ended: {wire}"
    );
    assert!(
        matches!(
            outcome,
            RouteDispatchOutcome::FailedWithStatus {
                status_code: 200,
                reason: "continuation_not_confirmed",
            }
        ),
        "{outcome:?}"
    );

    // One answer broke, one continuation was refused, and nobody else was
    // asked for the same thing.
    let received = received.lock().unwrap().clone();
    assert_eq!(
        received.len(),
        2,
        "the resume must stop at the first refusal"
    );
    let (refusing_port, _) = received
        .iter()
        .find(|(_, body)| String::from_utf8_lossy(body).contains("prefill_assistant"))
        .expect("one target was asked to continue");
    let refusing = election::InferenceTarget::Local(*refusing_port);

    let metrics = node.routing_metrics.status_snapshot(0);
    assert_eq!(metrics.resumed_requests, 0);
    assert_eq!(metrics.successful_requests, 0);
    assert_eq!(metrics.request_count, 1);
    // The lost host carries its stream failure; the refusing one nothing.
    assert_eq!(
        affinity
            .stats_snapshot()
            .target_reputation
            .penalized_targets,
        1
    );
    assert_eq!(
        affinity.route_strict_eligible_candidates(MODEL, std::slice::from_ref(&refusing)),
        vec![refusing],
        "the refusing target must not be cooling"
    );
}

/// A continuation also works through a peer host: a host serving a peer's
/// request relays its backend's answer through a rebuilt response header,
/// and no backend header is needed for the peer to resume. Both targets
/// here are hosts in front of their own backend, so whichever is asked to
/// continue answers through that relay.
#[tokio::test]
async fn a_continuation_resumes_through_a_peer_host() {
    let received = Received::default();
    let mut ports = Vec::new();
    for _ in 0..2 {
        let backend = resume_backend(continuation_stream("three"), received.clone()).await;
        ports.push(peer_host(backend).await);
    }
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let affinity = AffinityRouter::new();
    let (outcome, wire) = route_with_resume(&node, &affinity, &ports).await;
    assert!(!wire.contains("upstream_stream_incomplete"), "{wire}");

    assert!(
        received
            .lock()
            .unwrap()
            .iter()
            .any(|(_, body)| String::from_utf8_lossy(body).contains("prefill_assistant")),
        "a backend behind a peer host must have been asked to continue"
    );
    assert!(
        wire.contains("one two ") && wire.contains("three"),
        "{wire}"
    );
    assert_eq!(wire.matches("[DONE]").count(), 1, "{wire}");
    assert!(
        matches!(outcome, RouteDispatchOutcome::RespondedWithUsage { .. }),
        "{outcome:?}"
    );
    assert_eq!(node.routing_metrics.status_snapshot(0).resumed_requests, 1);
}

/// A backend that states counts the way Skippy does: with
/// `x-stream-delta-usage: 1` each content chunk carries the tokens behind all
/// the text so far (`counts`, one per chunk), without it no chunk does. A fresh
/// request breaks after these chunks; a continuation gets `continuation`.
async fn counting_backend(counts: &'static [u64], continuation: String, received: Received) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (request, body_start) = read_request(&mut stream).await;
            let head = String::from_utf8_lossy(&request[..body_start]).to_ascii_lowercase();
            let counted = head.contains("x-stream-delta-usage: 1\r\n");
            let continuing =
                String::from_utf8_lossy(&request[body_start..]).contains("prefill_assistant");
            received.lock().unwrap().push((port, request));
            let part = |text: &str, tokens: u64| {
                let mut chunk = sse_chunk("c1", serde_json::json!({"content":text}), None);
                if counted {
                    chunk["usage"] = serde_json::json!({"prompt_tokens":5,
                        "completion_tokens":tokens,"total_tokens":5 + tokens});
                }
                format!("data: {chunk}\n\n")
            };
            let response = if continuing {
                continuation.clone()
            } else {
                let texts = ["one ", "two ", "and "];
                let parts = texts.iter().zip(counts);
                let parts: String = parts.map(|(text, tokens)| part(text, *tokens)).collect();
                format!("{SSE_HEAD}{parts}")
            };
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    port
}

/// The requests the backends received, as text, in order.
fn received_requests(received: &Received) -> Vec<String> {
    received
        .lock()
        .unwrap()
        .iter()
        .map(|(_, request)| String::from_utf8_lossy(request).into_owned())
        .collect()
}

/// The capped stream request with `header` added by the client.
fn capped_stream_request_with(header: &str) -> BufferedHttpRequest {
    let mut request = capped_stream_request();
    let head = String::from_utf8(request.raw).unwrap();
    request.raw = head
        .replacen("\r\n", &format!("\r\n{header}\r\n"), 1)
        .into_bytes();
    request
}

/// Route a capped stream over two counting backends, each behind a peer host
/// when `behind_peers`. Returns the outcome, what the caller read and what
/// the backends received.
async fn route_over_counting_backends(
    counts: &'static [u64],
    behind_peers: bool,
    request: BufferedHttpRequest,
) -> (RouteDispatchOutcome, String, Vec<String>) {
    let received = Received::default();
    let mut ports = Vec::new();
    for _ in 0..2 {
        let backend =
            counting_backend(counts, continuation_stream("three"), received.clone()).await;
        ports.push(if behind_peers {
            peer_host(backend).await
        } else {
            backend
        });
    }
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let affinity = AffinityRouter::new();
    let (outcome, wire) = route_request_with_resume(&node, &affinity, &ports, request).await;
    (outcome, wire, received_requests(&received))
}

/// The node asks for counts on a capped stream, so one that breaks between two
/// chunks resumes with the cap the count leaves (40 - 4). The counts stay
/// between the nodes: the caller sees only the final usage frame. Holds with
/// the backend behind a peer host too.
#[tokio::test]
async fn a_capped_stream_resumes_from_the_counts_on_its_chunks() {
    for behind_peers in [false, true] {
        let (outcome, wire, received) =
            route_over_counting_backends(&[2, 4], behind_peers, capped_stream_request()).await;
        assert_eq!(received.len(), 2, "{wire}");
        assert!(received[0].contains("x-stream-delta-usage: 1\r\n"));
        let (head, body) = received[1].split_once("\r\n\r\n").unwrap();
        assert!(!head.contains("x-stream-delta-usage"), "{head}");
        let body: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(body["prefill_assistant"], "one two ");
        assert_eq!(body["max_tokens"], 36);

        assert!(wire.contains("one ") && wire.contains("three"), "{wire}");
        assert_eq!(wire.matches("[DONE]").count(), 1, "{wire}");
        assert_eq!(wire.matches("\"usage\"").count(), 1, "{wire}");
        assert!(wire.contains("\"completion_tokens\":7"), "{wire}");
        assert!(
            matches!(outcome, RouteDispatchOutcome::RespondedWithUsage { .. }),
            "{outcome:?}"
        );
    }
}

/// With a stop sequence one token can arrive in two chunks, so there are more
/// chunks than tokens. The count is still good: the stream resumes with the
/// cap it leaves (40 - 2), and the final usage adds the continuation's 3.
#[tokio::test]
async fn a_capped_stream_resumes_after_a_token_split_over_two_chunks() {
    let (_, wire, received) =
        route_over_counting_backends(&[1, 2, 2], false, capped_stream_request()).await;
    assert_eq!(received.len(), 2, "{wire}");
    let (_, body) = received[1].split_once("\r\n\r\n").unwrap();
    let body: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["prefill_assistant"], "one two and ");
    assert_eq!(body["max_tokens"], 38);
    assert!(wire.contains("three") && wire.contains("[DONE]"), "{wire}");
    assert!(wire.contains("\"completion_tokens\":5"), "{wire}");
}

/// A client that asked for the counts itself keeps them, and those of the
/// continuation go on from what it already received.
#[tokio::test]
async fn counts_the_client_asked_for_reach_it() {
    let request = capped_stream_request_with("X-Stream-Delta-Usage: 1");
    let (_, wire, received) = route_over_counting_backends(&[2, 4], false, request).await;
    assert_eq!(received.len(), 2, "{wire}");
    assert_eq!(
        received[0]
            .to_ascii_lowercase()
            .matches("x-stream-delta-usage")
            .count(),
        1
    );
    assert!(wire.contains("\"completion_tokens\":2"), "{wire}");
    assert!(wire.contains("\"completion_tokens\":4"), "{wire}");
    assert!(wire.contains("[DONE]"), "{wire}");
}

/// A count that reaches the cap leaves nothing to generate: no target is asked
/// to continue, and the caller sees that the stream broke.
#[tokio::test]
async fn a_capped_stream_with_a_spent_cap_is_not_continued() {
    let (_, wire, received) =
        route_over_counting_backends(&[2, 40], false, capped_stream_request()).await;
    assert_eq!(received.len(), 1, "{wire}");
    assert!(wire.contains("upstream_stream_incomplete"), "{wire}");
    assert!(!wire.contains("[DONE]"), "{wire}");
}

/// A request resumes at most once. When the continuation breaks too, the
/// caller sees the failure and the third target is not asked, although the
/// client's own header has the continuation state counts as well.
#[tokio::test]
async fn a_capped_stream_that_breaks_again_stays_broken() {
    let received = Received::default();
    let mut ports = Vec::new();
    let mut again = sse_chunk("c2", serde_json::json!({"content":"three"}), None);
    again["usage"] = serde_json::json!({"prompt_tokens":9,"completion_tokens":1,"total_tokens":10});
    for _ in 0..3 {
        let continuation = format!("{SSE_HEAD}data: {again}\n\n");
        ports.push(counting_backend(&[2, 4], continuation, received.clone()).await);
    }
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let request = capped_stream_request_with("X-Stream-Delta-Usage: 1");
    let (_, wire) = route_request_with_resume(&node, &AffinityRouter::new(), &ports, request).await;
    assert_eq!(received_requests(&received).len(), 2, "{wire}");
    assert!(wire.contains("three"), "{wire}");
    // The continuation's count goes on from the delivered one (4 + 1).
    assert!(wire.contains("\"completion_tokens\":5"), "{wire}");
    assert!(wire.contains("upstream_stream_incomplete"), "{wire}");
    assert!(!wire.contains("[DONE]"), "{wire}");
}

/// A backend whose whole answer starts with reasoning. Asked with
/// `x-stream-delta-usage: 1`, it states the tokens so far on every chunk with
/// text, the reasoning included.
async fn reasoning_backend(received: Received) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (request, body_start) = read_request(&mut stream).await;
            let head = String::from_utf8_lossy(&request[..body_start]).to_ascii_lowercase();
            let counted = head.contains("x-stream-delta-usage: 1\r\n");
            received.lock().unwrap().push((port, request));
            let texts = [
                ("reasoning_content", "let me "),
                ("reasoning_content", "think"),
                ("content", "one "),
                ("content", "two"),
            ];
            let mut response = SSE_HEAD.to_owned();
            for (tokens, (field, text)) in (1u64..).zip(texts) {
                let mut chunk = sse_chunk("c1", serde_json::json!({field:text}), None);
                if counted {
                    chunk["usage"] = serde_json::json!({"prompt_tokens":5,
                        "completion_tokens":tokens,"total_tokens":5 + tokens});
                }
                response += &format!("data: {chunk}\n\n");
            }
            let end = sse_chunk("c1", serde_json::json!({}), Some("stop"));
            response += &format!("data: {end}\n\ndata: [DONE]\n\n");
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    port
}

/// Route a capped stream over two reasoning backends. Returns the outcome,
/// what the caller read and what the backends received.
async fn route_over_reasoning_backends(
    request: BufferedHttpRequest,
) -> (RouteDispatchOutcome, String, Vec<String>) {
    let received = Received::default();
    let ports = [
        reasoning_backend(received.clone()).await,
        reasoning_backend(received.clone()).await,
    ];
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client)
        .await
        .unwrap();
    let (outcome, wire) =
        route_request_with_resume(&node, &AffinityRouter::new(), &ports, request).await;
    (outcome, wire, received_requests(&received))
}

/// The counts only this node asked for do not reach the caller on reasoning
/// chunks either, and none of them is recorded as the usage of the answer.
#[tokio::test]
async fn counts_only_the_node_asked_for_stay_off_reasoning_chunks() {
    let (outcome, wire, received) = route_over_reasoning_backends(capped_stream_request()).await;
    assert_eq!(received.len(), 1, "{wire}");
    assert!(received[0].contains("x-stream-delta-usage: 1\r\n"));
    assert!(wire.contains("think") && wire.contains("[DONE]"), "{wire}");
    assert!(!wire.contains("\"usage\""), "{wire}");
    assert!(
        matches!(outcome, RouteDispatchOutcome::RespondedWithDigests { .. }),
        "{outcome:?}"
    );
}

/// A client that asked for the counts itself gets them on reasoning chunks.
#[tokio::test]
async fn counts_the_client_asked_for_reach_it_on_reasoning_chunks() {
    let request = capped_stream_request_with("X-Stream-Delta-Usage: 1");
    let (outcome, wire, _) = route_over_reasoning_backends(request).await;
    for tokens in 1..=4 {
        let count = format!("\"completion_tokens\":{tokens},");
        assert_eq!(wire.matches(&count).count(), 1, "{wire}");
    }
    let RouteDispatchOutcome::RespondedWithUsage { usage, .. } = outcome else {
        panic!("the last count is the usage of the answer, got {outcome:?}");
    };
    assert_eq!(usage.completion_tokens, Some(4));
}
