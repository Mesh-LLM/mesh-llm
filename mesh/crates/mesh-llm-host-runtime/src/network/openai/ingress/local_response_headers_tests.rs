//! Every response this node builds itself repeats the request's client nonce
//! and request id, the way a relayed response does.
use super::{affinity, election, handle_api_proxy_connection, mesh};
use crate::plugin::selected_attempt_test_support::{PolicyDeny, denying_policy_manager};
use crate::runtime::proxy::tests as proxy_tests;
use serde_json::json;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub(super) const NONCE_HEADER: &str = "x-capsule-client-nonce";
pub(super) const ORIGIN_HEADER: &str = "x-capsule-nonce-origin";
pub(super) const NONCE: &str = "11111111-1111-4111-8111-111111111111";
pub(super) const REQUEST_ID: &str = "22222222-2222-4222-8222-222222222222";
const UPGRADE: &str = "Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n";

/// A client connected to this node's ingress, which serves the model `m` from
/// `backends`.
pub(super) async fn open_client(
    node: &mesh::Node,
    backends: &[u16],
) -> (TcpStream, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let client = TcpStream::connect(listener.local_addr().unwrap())
        .await
        .unwrap();
    let (stream, _) = listener.accept().await.unwrap();
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        "m".into(),
        backends
            .iter()
            .map(|port| election::InferenceTarget::Local(*port))
            .collect(),
    );
    let ingress = tokio::spawn(handle_api_proxy_connection(
        node.clone(),
        stream.into(),
        targets,
        affinity::AffinityRouter::with_response_store(),
        crate::runtime::IngressType::LocalOpenAi,
        None,
    ));
    (client, ingress)
}

/// Sends a request and reads the head of its answer.
pub(super) async fn ask(client: &mut TcpStream, line: &str, headers: &str, body: &str) -> String {
    let request = format!(
        "{line} HTTP/1.1\r\nHost: localhost\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    client.write_all(request.as_bytes()).await.unwrap();
    let mut answer = Vec::new();
    let head_end = loop {
        if let Some(end) = answer.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
            break end + 2;
        }
        let read = tokio::time::timeout(Duration::from_secs(20), client.read_buf(&mut answer));
        assert_ne!(
            read.await.expect("an answer").unwrap(),
            0,
            "{line}: no head"
        );
    };
    String::from_utf8(answer[..head_end].to_vec()).unwrap()
}

/// The head this node answers `line` with. `backend` serves the model `m`.
async fn answer_head(
    node: &mesh::Node,
    backend: u16,
    line: &str,
    headers: &str,
    body: &str,
) -> String {
    let (mut client, ingress) = open_client(node, &[backend]).await;
    let head = ask(&mut client, line, headers, body).await;
    drop(client);
    ingress.abort();
    head
}

pub(super) fn values<'a>(head: &'a str, name: &str) -> Vec<&'a str> {
    head.lines()
        .filter_map(|line| line.split_once(": "))
        .filter(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value)
        .collect()
}

pub(super) fn repeats_the_request(head: &str) -> bool {
    values(head, NONCE_HEADER) == [NONCE]
        && values(head, ORIGIN_HEADER).is_empty()
        && values(head, "x-request-id") == [REQUEST_ID]
}

pub(super) async fn node_with(manager: crate::plugin::PluginManager) -> mesh::Node {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    node.set_plugin_manager(manager).await;
    node
}

/// A node with the virtual model `virtual`, whose plugin sets the headers that
/// only the host may set, and one of its own.
async fn virtual_model_node() -> mesh::Node {
    let answer = json!({
        "id": "chatcmpl-virtual", "object": "chat.completion", "model": "virtual",
        "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hi"}}],
    });
    let headers = [
        (NONCE_HEADER, "33333333-3333-4333-8333-333333333333"),
        (ORIGIN_HEADER, "frontend"),
        ("x-request-id", "44444444-4444-4444-8444-444444444444"),
        ("x-plugin-route", "worker-a"),
    ]
    .map(|(name, value)| (name.to_owned(), value.to_owned()))
    .to_vec();
    let plugin = proxy_tests::standalone_virtual_model_plugin("virtual", answer, headers);
    node_with(
        proxy_tests::start_in_process_plugin_manager(
            plugin,
            mesh_llm_plugin::MeshVisibility::Private,
        )
        .await,
    )
    .await
}

/// A backend that answers every request with the error `body`.
async fn error_backend(body: String) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let _ = stream.read(&mut [0; 8192]).await;
            let answer = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(answer.as_bytes()).await;
        }
    });
    port
}

pub(super) fn chat(model: &str, stream: bool) -> String {
    json!({"model": model, "stream": stream, "messages": [{"role": "user", "content": "hi"}]})
        .to_string()
}

#[tokio::test]
async fn every_locally_built_response_repeats_the_clients_nonce_and_request_id() {
    const CHAT: &str = "POST /v1/chat/completions";
    let node = virtual_model_node().await;
    let denied = node_with(denying_policy_manager(PolicyDeny::default()).await).await;
    // Too large to relay, so this node words its own.
    let backend = error_backend("x".repeat(300 * 1024)).await;
    // The forged origin must not survive: this node did not mint the nonce.
    let sent = format!(
        "{NONCE_HEADER}: {NONCE}\r\n{ORIGIN_HEADER}: frontend\r\nx-request-id: {REQUEST_ID}\r\n"
    );
    let upgrade = format!("{sent}{UPGRADE}");
    let unusable = format!("{sent}Content-Length: nope\r\n");
    let mut wrong = Vec::new();
    for (case, node, line, headers, body, status) in [
        (
            "model list",
            &node,
            "GET /v1/models",
            &sent,
            String::new(),
            "200",
        ),
        (
            "unreadable request",
            &node,
            "POST /v1/tokenize",
            &sent,
            "{".into(),
            "400",
        ),
        (
            "unusable header",
            &node,
            CHAT,
            &unusable,
            String::new(),
            "400",
        ),
        (
            "unavailable model",
            &node,
            CHAT,
            &sent,
            chat("absent", false),
            "404",
        ),
        (
            "virtual model",
            &node,
            CHAT,
            &sent,
            chat("virtual", false),
            "200",
        ),
        (
            "virtual model stream",
            &node,
            CHAT,
            &sent,
            chat("virtual", true),
            "200",
        ),
        (
            "oversized backend error",
            &node,
            CHAT,
            &sent,
            chat("m", false),
            "400",
        ),
        (
            "denied route",
            &denied,
            CHAT,
            &sent,
            chat("m", false),
            "403",
        ),
        (
            "websocket",
            &node,
            "GET /v1/responses",
            &upgrade,
            String::new(),
            "101",
        ),
    ] {
        let head = answer_head(node, backend, line, headers, &body).await;
        if head.split(' ').nth(1) != Some(status)
            || !repeats_the_request(&head)
            || case.starts_with("virtual") != (values(&head, "x-plugin-route") == ["worker-a"])
        {
            wrong.push(format!("{case}: {head}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A backend error that has nothing to translate for a Messages client.
#[tokio::test]
async fn an_error_worded_for_a_messages_client_repeats_them_too() {
    let node = virtual_model_node().await;
    let sent = format!("{NONCE_HEADER}: {NONCE}\r\nx-request-id: {REQUEST_ID}\r\n");
    let messages = json!({"model": "m", "max_tokens": 5,
        "messages": [{"role": "user", "content": "hi"}]});
    let line = "POST /v1/messages";
    let mut wrong = Vec::new();
    for error in [
        "not JSON",
        "{}",
        r#"{"error":null}"#,
        r#"{"error":{}}"#,
        r#"{"error":"text"}"#,
    ] {
        let backend = error_backend(error.to_owned()).await;
        let head = answer_head(&node, backend, line, &sent, &messages.to_string()).await;
        if !head.starts_with("HTTP/1.1 400 ") || !repeats_the_request(&head) {
            wrong.push(format!("{error}: {head}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    // So does the backend's own message, which didn't.
    let backend = error_backend(r#"{"error":{"message":"too long"}}"#.to_owned()).await;
    let head = answer_head(&node, backend, line, &sent, &messages.to_string()).await;
    assert!(repeats_the_request(&head), "{head}");
}

#[tokio::test]
async fn a_nonce_that_is_not_one_uuidv4_is_replaced_and_never_repeated() {
    let node = virtual_model_node().await;
    for sent in [
        String::new(),
        format!("{NONCE_HEADER}: attacker\tset-cookie: a=b\r\n"),
        format!("{NONCE_HEADER}: {NONCE}\r\n{NONCE_HEADER}: {NONCE}\r\n"),
    ] {
        let head = answer_head(&node, 9, "GET /v1/models", &sent, "").await;
        let nonces = values(&head, NONCE_HEADER);
        assert_eq!(nonces.len(), 1, "sent {sent:?}: {head}");
        assert_eq!(
            uuid::Uuid::parse_str(nonces[0]).unwrap().get_version_num(),
            4
        );
        assert_ne!(nonces[0], NONCE);
        assert_eq!(values(&head, ORIGIN_HEADER), ["frontend"]);
        assert!(!head.contains("attacker"), "{head}");
    }
}

// Pick a host absent from both configured lists without changing process
// state while other tests serve requests.
fn unlisted_authority() -> String {
    let hosts = std::env::var("MESH_LLM_OPENAI_ALLOWED_HOSTS").unwrap_or_default();
    let origins = std::env::var("MESH_LLM_OPENAI_ALLOWED_ORIGINS").unwrap_or_default();
    let configured = format!("{hosts},{origins}").to_ascii_lowercase();
    (0..)
        .map(|i| format!("foreign-{i}.invalid"))
        .find(|host| !configured.contains(host))
        .unwrap()
}

#[tokio::test]
async fn local_openai_ingress_rejects_foreign_host_and_cross_origin_requests() {
    let node = virtual_model_node().await;
    let foreign = unlisted_authority();
    let host = format!("{foreign}:9337");
    let origin = format!("https://{foreign}");
    let http = format!("http://{foreign}:8080");
    for (path, host, origin) in [
        ("/v1/chat/completions", host.as_str(), None),
        (
            "/v1/chat/completions",
            "localhost:9337",
            Some(origin.as_str()),
        ),
        (
            "/v1/chat/completions",
            "127.0.0.1:9337",
            Some(http.as_str()),
        ),
        ("/v1/responses", "localhost", Some(origin.as_str())),
        ("/v1/messages", "localhost", Some(origin.as_str())),
    ] {
        let (mut client, ingress) = open_client(&node, &[9]).await;
        let origin_line = origin
            .map(|o| format!("Origin: {o}\r\n"))
            .unwrap_or_default();
        // Keep the socket open and withhold the body. Headers alone must
        // trigger rejection using the dialect of the requested endpoint.
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host}\r\n{origin_line}Content-Type: application/json\r\nContent-Length: 50\r\n\r\n"
        );
        client.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), client.read_to_end(&mut buf))
            .await
            .expect("rejection needs only headers")
            .unwrap();
        let response = String::from_utf8(buf).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(
            head.starts_with("HTTP/1.1 403 "),
            "expected 403 for host={host} origin={origin:?}, got: {head}"
        );
        let body: serde_json::Value = serde_json::from_str(body).unwrap();
        let error = body["error"].as_object().expect("error object");
        assert!(
            error["message"]
                .as_str()
                .is_some_and(|msg| !msg.trim().is_empty())
        );
        assert!(error["type"].is_string());
        if path == "/v1/messages" {
            assert_eq!(body["type"], "error");
            assert_eq!(body["error"]["type"], "permission_error");
        } else {
            assert!(body.get("type").is_none(), "{body}");
        }
        ingress.await.unwrap();
    }
}
