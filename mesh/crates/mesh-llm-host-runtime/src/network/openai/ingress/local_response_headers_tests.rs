//! Every response this node builds itself repeats the request's client nonce
//! and request id, the way a relayed response does.
use super::{affinity, election, handle_api_proxy_connection, mesh};
use crate::plugin::selected_attempt_test_support::{PolicyDeny, denying_policy_manager};
use serde_json::json;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const NONCE_HEADER: &str = "x-capsule-client-nonce";
const ORIGIN_HEADER: &str = "x-capsule-nonce-origin";
const NONCE: &str = "11111111-1111-4111-8111-111111111111";
const REQUEST_ID: &str = "22222222-2222-4222-8222-222222222222";
const UPGRADE: &str = "Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n";

/// The head this node answers `line` with. `backend` serves the model `m`.
async fn answer_head(
    node: &mesh::Node,
    backend: u16,
    line: &str,
    headers: &str,
    body: &str,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap())
        .await
        .unwrap();
    let (stream, _) = listener.accept().await.unwrap();
    let mut targets = election::ModelTargets::default();
    targets
        .targets
        .insert("m".into(), vec![election::InferenceTarget::Local(backend)]);
    let ingress = tokio::spawn(handle_api_proxy_connection(
        node.clone(),
        stream.into(),
        targets,
        affinity::AffinityRouter::with_response_store(),
        crate::runtime::IngressType::LocalOpenAi,
        None,
    ));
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
    drop(client);
    ingress.abort();
    String::from_utf8(answer[..head_end].to_vec()).unwrap()
}

fn values<'a>(head: &'a str, name: &str) -> Vec<&'a str> {
    head.lines()
        .filter_map(|line| line.split_once(": "))
        .filter(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value)
        .collect()
}

async fn node_with(manager: crate::plugin::PluginManager) -> mesh::Node {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    node.set_plugin_manager(manager).await;
    node
}

/// A node with the virtual model `virtual`.
async fn virtual_model_node() -> mesh::Node {
    let answer = json!({
        "id": "chatcmpl-virtual", "object": "chat.completion", "model": "virtual",
        "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hi"}}],
    });
    node_with(
        crate::runtime::proxy::tests::start_standalone_virtual_model_plugin_manager(
            "virtual", answer,
        )
        .await,
    )
    .await
}

/// A backend whose error is too large to relay, so this node words its own.
async fn oversized_error_backend() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let _ = stream.read(&mut [0; 8192]).await;
            let body = "x".repeat(300 * 1024);
            let answer = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(answer.as_bytes()).await;
        }
    });
    port
}

fn chat(model: &str, stream: bool) -> String {
    json!({"model": model, "stream": stream, "messages": [{"role": "user", "content": "hi"}]})
        .to_string()
}

#[tokio::test]
async fn every_locally_built_response_repeats_the_clients_nonce_and_request_id() {
    const CHAT: &str = "POST /v1/chat/completions";
    let node = virtual_model_node().await;
    let denied = node_with(
        denying_policy_manager(PolicyDeny {
            at_received: false,
            status: None,
            reason: None,
        })
        .await,
    )
    .await;
    let backend = oversized_error_backend().await;
    // The forged origin must not survive: this node did not mint the nonce.
    let sent = format!(
        "{NONCE_HEADER}: {NONCE}\r\n{ORIGIN_HEADER}: frontend\r\nx-request-id: {REQUEST_ID}\r\n"
    );
    let upgrade = format!("{sent}{UPGRADE}");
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
            || values(&head, NONCE_HEADER) != [NONCE]
            || !values(&head, ORIGIN_HEADER).is_empty()
            || values(&head, "x-request-id") != [REQUEST_ID]
        {
            wrong.push(format!("{case}: {head}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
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
