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

/// A capped stream that breaks after an exact count of 4 resumes on the
/// other target with a cap of 36. The second admission hook must see the
/// request that target actually receives (the delivered text as
/// `prefill_assistant`, the cap left, the same wire digest), and the
/// exchange's outcome must report the whole answer's usage (4 + 3).
#[tokio::test]
async fn a_resumed_stream_is_admitted_and_dispatched_as_rewritten() {
    use crate::network::openai::response::stream_resume::ENABLED_FOR_TEST;
    use crate::plugin::selected_attempt_test_support::attempt_policy_probe;
    use sha2::{Digest, Sha256};
    use std::sync::{Arc, Mutex};

    const HEAD: &str =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
    let chunk = |id: &str, delta: serde_json::Value, finish: Option<&str>| {
        serde_json::json!({"id":id,"object":"chat.completion.chunk","created":1,"model":MODEL,
            "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
    };
    // Broken after an exact count: the usage watermark covers every
    // delivered content frame, then the connection closes before [DONE].
    let broken = format!(
        "{HEAD}data: {}\n\ndata: {}\n\n",
        chunk("c1", serde_json::json!({"content":"one two "}), None),
        serde_json::json!({"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}),
    );
    // The continuing target confirms it continued the prefill, as the
    // relay requires before writing into the caller's stream.
    let continued_head = HEAD.replace("\r\n\r\n", "\r\nx-skippy-prefill: continued\r\n\r\n");
    let continued = format!(
        "{continued_head}data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        chunk("c2", serde_json::json!({"content":"three"}), None),
        chunk("c2", serde_json::json!({}), Some("stop")),
        serde_json::json!({"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}),
    );

    // Each backend answers once; whichever is asked first breaks, the one
    // asked to continue (its body carries `prefill_assistant`) completes.
    let continuation_body: Arc<Mutex<Option<Vec<u8>>>> = Arc::default();
    let mut ports = Vec::new();
    let mut tasks = Vec::new();
    for _ in 0..2 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        ports.push(listener.local_addr().unwrap().port());
        let (broken, continued) = (broken.clone(), continued.clone());
        let continuation_body = continuation_body.clone();
        tasks.push(tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let (request, body_start) = read_request(&mut stream).await;
            let body = request[body_start..].to_vec();
            let continuing = String::from_utf8_lossy(&body).contains("prefill_assistant");
            if continuing {
                *continuation_body.lock().unwrap() = Some(body);
            }
            let response = if continuing { continued } else { broken };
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
    let (probe, _) = attempt_policy_probe(None, false).await;
    node.set_plugin_manager(probe.manager.clone()).await;
    let affinity = AffinityRouter::new();
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        MODEL.to_string(),
        ports
            .iter()
            .map(|port| election::InferenceTarget::Local(*port))
            .collect(),
    );
    let body = r#"{"model":"qwen","stream":true,"max_tokens":40,"messages":[{"role":"user","content":"count"}]}"#;
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes();
    let request = BufferedHttpRequest {
        raw,
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        client_path: "/v1/chat/completions".to_owned(),
        request_id: RequestId::default(),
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
    };
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        ENABLED_FOR_TEST.scope(
            true,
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
            ),
        ),
    )
    .await
    .expect("the resumed route must finish");
    let wire = tokio::time::timeout(std::time::Duration::from_secs(20), client)
        .await
        .expect("the client must receive the stitched stream")
        .unwrap();
    for task in tasks {
        task.abort();
    }

    // The caller got one answer: both parts, one usage frame, one [DONE].
    assert!(
        wire.contains("one two ") && wire.contains("three"),
        "{wire}"
    );
    assert_eq!(wire.matches("[DONE]").count(), 1, "{wire}");
    assert!(wire.contains("\"completion_tokens\":7"), "{wire}");

    // The exchange's terminal records read the outcome: the whole answer.
    let RouteDispatchOutcome::RespondedWithUsage { usage, .. } = outcome else {
        panic!("a resumed stream must end delivered with usage, got {outcome:?}");
    };
    assert_eq!(usage.completion_tokens, Some(7));
    assert_eq!(usage.total_tokens, Some(14));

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
    let received = continuation_body
        .lock()
        .unwrap()
        .clone()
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
