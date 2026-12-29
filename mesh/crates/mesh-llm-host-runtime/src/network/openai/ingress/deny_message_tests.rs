//! A plugin's deny reason reaches the node's own caller and never a mesh peer,
//! on the buffered ingress and the typed frontend.
use super::lifecycle_typed_frontend_live_tests::TypedBackend;
use super::{affinity, election, handle_api_proxy_connection, handle_remote_http_stream, mesh};
use crate::network::openai::client_stream::ClientStream;
use crate::plugin::selected_attempt_test_support::{
    PolicyDeny, denying_policy_manager, denying_policy_manager_through,
};
use serde_json::{Value, json};
use skippy_inference_api::HookedInferenceBackend;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const REASON: &str = "Not paid: over your ceiling.";
const ALPN: &[u8] = b"deny-message-test/0";

async fn denying_node(at_received: bool, status: Option<u16>, reason: Option<&str>) -> mesh::Node {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let deny = PolicyDeny {
        at_received,
        status,
        reason: reason.map(str::to_owned),
        ..Default::default()
    };
    node.set_plugin_manager(denying_policy_manager(deny).await)
        .await;
    node
}

fn raw_request() -> Vec<u8> {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// `request` with `headers` added after its request line.
fn with_headers(request: &[u8], headers: &str) -> Vec<u8> {
    let mut request = request.to_vec();
    let at = request.windows(2).position(|pair| pair == b"\r\n").unwrap() + 2;
    request.splice(at..at, headers.bytes());
    request
}

fn targets() -> election::ModelTargets {
    // The deny comes before dispatch, so nothing listens on this port.
    let mut targets = election::ModelTargets::default();
    targets
        .targets
        .insert("m".into(), vec![election::InferenceTarget::Local(9)]);
    targets
}

fn parse(response: &str) -> (u16, Value) {
    let status = response
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("no status line: {response}"));
    let body = response.split_once("\r\n\r\n").expect("a body").1;
    (status, serde_json::from_str(body).expect("a JSON body"))
}

async fn local_caller(node: &mesh::Node) -> (u16, Value) {
    local_caller_with(node, raw_request(), targets()).await
}

async fn local_caller_with(
    node: &mesh::Node,
    request: Vec<u8>,
    targets: election::ModelTargets,
) -> (u16, Value) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let node = node.clone();
    let ingress = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        handle_api_proxy_connection(
            node,
            stream.into(),
            targets,
            affinity::AffinityRouter::new(),
            crate::runtime::IngressType::LocalOpenAi,
            None,
        )
        .await;
    });
    let mut client = TcpStream::connect(address).await.unwrap();
    client.write_all(&request).await.unwrap();
    let mut response = String::new();
    tokio::time::timeout(
        Duration::from_secs(20),
        client.read_to_string(&mut response),
    )
    .await
    .expect("an answer")
    .unwrap();
    ingress.await.unwrap();
    assert!(response.contains("\r\nX-Exchange-Id: "), "{response}");
    parse(&response)
}

async fn endpoint(alpns: Vec<Vec<u8>>) -> iroh::Endpoint {
    iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
        .secret_key(iroh::SecretKey::generate())
        .alpns(alpns)
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
        .unwrap()
        .bind()
        .await
        .unwrap()
}

/// The same request over an authenticated QUIC stream, as a mesh peer sends it.
async fn peer_caller(node: &mesh::Node) -> (u16, Value) {
    peer_caller_with(node, raw_request(), targets()).await
}

async fn peer_caller_with(
    node: &mesh::Node,
    request: Vec<u8>,
    targets: election::ModelTargets,
) -> (u16, Value) {
    let server = endpoint(vec![ALPN.to_vec()]).await;
    let client = endpoint(Vec::new()).await;
    let accepting = {
        let server = server.clone();
        tokio::spawn(async move {
            let connection = server.accept().await.unwrap().await.unwrap();
            let (send, recv) = connection.accept_bi().await.unwrap();
            (connection, send, recv)
        })
    };
    let connection = client.connect(server.addr(), ALPN).await.unwrap();
    let (mut request_send, mut response_recv) = connection.open_bi().await.unwrap();
    request_send.write_all(b"x").await.unwrap();
    let (_accepted, send, recv) = accepting.await.unwrap();
    let stream = ClientStream::from_quic_with_prefix(recv, send, request);
    let node = node.clone();
    let remote = client.id();
    let ingress = tokio::spawn(async move {
        handle_remote_http_stream(
            node,
            stream,
            targets,
            affinity::AffinityRouter::new(),
            remote,
        )
        .await;
    });
    let response = tokio::time::timeout(
        Duration::from_secs(20),
        response_recv.read_to_end(64 * 1024),
    )
    .await
    .expect("an answer")
    .unwrap();
    ingress.await.unwrap();
    client.close().await;
    server.close().await;
    parse(&String::from_utf8_lossy(&response))
}

fn denial(message: &str) -> Value {
    json!({"error":{"message":message,"type":"permission_error","code":"plugin_policy_denied"}})
}

#[tokio::test]
async fn the_buffered_ingress_tells_its_own_caller_why() {
    for (status, expected) in [(None, 403), (Some(402), 402)] {
        let node = denying_node(true, status, Some(REASON)).await;
        let (code, body) = local_caller(&node).await;
        assert_eq!(
            (code, &body["error"]["message"]),
            (expected, &json!(REASON))
        );
        assert_eq!(body["error"]["type"], "permission_error");
        assert_eq!(body["error"]["code"], "plugin_policy_denied");
        node.endpoint.close().await;
    }
}

#[tokio::test]
async fn the_buffered_ingress_keeps_its_own_text_for_a_peer_or_a_silent_plugin() {
    const FIXED: &str = "OpenAI plugin admission rejected the exchange";
    let node = denying_node(true, None, Some(REASON)).await;
    let (code, body) = peer_caller(&node).await;
    assert_eq!(code, 403);
    assert_eq!(body["error"]["message"], FIXED);
    assert_eq!(body["error"]["code"], "plugin_policy_denied");
    node.endpoint.close().await;

    let node = denying_node(true, None, None).await;
    let (_, body) = local_caller(&node).await;
    assert_eq!(body["error"]["message"], FIXED);
    node.endpoint.close().await;
}

async fn typed_completion(node: &mesh::Node, peer: bool) -> (u16, Value) {
    let hooks = crate::plugin::exchange_policy::compose_node_hooks(node.clone());
    let backend = Arc::new(HookedInferenceBackend::new(
        Arc::new(TypedBackend {
            calls: Arc::new(AtomicUsize::new(0)),
            hooks: hooks.clone(),
        }),
        hooks,
    ));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1/completions", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, skippy_inference_api::router(backend))
            .await
            .unwrap();
    });
    // The builder of a clean test environment may set a proxy.
    let mut request = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(url)
        .json(&json!({"model":"allowed-model","prompt":"hi"}));
    if peer {
        request = request.header("x-mesh-peer-caller", "1");
    }
    let response = request.send().await.unwrap();
    let code = response.status().as_u16();
    let body = response.json().await.unwrap();
    server.abort();
    (code, body)
}

#[tokio::test]
async fn the_typed_frontend_answers_both_phases_the_same_way() {
    for (at_received, fixed) in [
        (true, "OpenAI plugin policy denied the exchange"),
        (false, "OpenAI plugin policy denied the selected backend"),
    ] {
        for (status, expected) in [(None, 403), (Some(402), 402)] {
            let node = denying_node(at_received, status, Some(REASON)).await;
            let (code, body) = typed_completion(&node, false).await;
            assert_eq!(
                (code, &body["error"]["message"]),
                (expected, &json!(REASON))
            );
            assert_eq!(body["error"]["code"], "plugin_policy_denied");
            assert_eq!(body["error"]["type"], denial(REASON)["error"]["type"]);
            let (code, body) = typed_completion(&node, true).await;
            assert_eq!((code, &body["error"]["message"]), (expected, &json!(fixed)));
            node.endpoint.close().await;
        }
    }
}

/// The ingress admits the request and this node's own typed server, reached
/// over loopback, refuses it: the peer marker on that hop keeps the reason.
#[tokio::test]
async fn a_typed_deny_behind_the_ingress_still_keeps_the_reason_from_a_peer() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .unwrap();
    let deny = PolicyDeny {
        reason: Some(REASON.into()),
        ..Default::default()
    };
    node.set_plugin_manager(denying_policy_manager_through(Some(0), deny).await)
        .await;
    let hooks = crate::plugin::exchange_policy::compose_node_hooks(node.clone());
    let backend = Arc::new(HookedInferenceBackend::new(
        Arc::new(TypedBackend {
            calls: Arc::new(AtomicUsize::new(0)),
            hooks: hooks.clone(),
        }),
        hooks,
    ));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        axum::serve(listener, skippy_inference_api::router(backend))
            .await
            .unwrap();
    });
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        "allowed-model".into(),
        vec![election::InferenceTarget::Local(port)],
    );
    let body = r#"{"model":"allowed-model","prompt":"hi"}"#;
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes();

    let (code, answer) = local_caller_with(&node, request.clone(), targets.clone()).await;
    assert_eq!((code, &answer["error"]["message"]), (403, &json!(REASON)));
    // A peer's own marks, whatever they say, are replaced by this node's.
    let spoofed = with_headers(
        &request,
        "x-mesh-peer-caller: no\r\nX-Mesh-Peer-Caller: \r\n",
    );
    for request in [request, spoofed] {
        let (code, answer) = peer_caller_with(&node, request, targets.clone()).await;
        assert_eq!(
            (code, &answer["error"]["message"]),
            (
                403,
                &json!("OpenAI plugin policy denied the selected backend")
            )
        );
    }
    server.abort();
    node.endpoint.close().await;
}

/// An endpoint that leads back into this node's proxy sends the peer marker
/// with the request, so neither admission phase there says why.
#[tokio::test]
async fn a_marked_request_back_into_the_proxy_keeps_the_reason() {
    for (deny_through, at_received, fixed) in [
        (None, true, "OpenAI plugin admission rejected the exchange"),
        (
            Some(u64::MAX),
            false,
            "OpenAI plugin admission rejected the selected route",
        ),
    ] {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .unwrap();
        let deny = PolicyDeny {
            at_received,
            reason: Some(REASON.into()),
            ..Default::default()
        };
        node.set_plugin_manager(denying_policy_manager_through(deny_through, deny).await)
            .await;
        let marked = with_headers(&raw_request(), "x-mesh-peer-caller: 1\r\n");
        let (code, body) = local_caller_with(&node, marked, targets()).await;
        assert_eq!((code, &body["error"]["message"]), (403, &json!(fixed)));
        node.endpoint.close().await;
    }
}

#[test]
fn any_mark_or_unreadable_headers_count_as_a_peer() {
    use crate::network::openai::routing_scope::is_peer_caller;

    let marked = with_headers(&raw_request(), "X-MESH-PEER-CALLER: no\r\n");
    assert!(
        is_peer_caller(&marked),
        "any mark counts, whatever its value"
    );
    assert!(!is_peer_caller(&raw_request()));
    assert!(is_peer_caller(b"not http\r\n"));
}

/// A backend called with no HTTP exchange, as a mesh peer's native chat does,
/// cannot tell who is calling.
#[tokio::test]
async fn a_backend_call_outside_an_http_exchange_keeps_the_reason() {
    let node = denying_node(false, None, Some(REASON)).await;
    let hooks = crate::plugin::exchange_policy::compose_node_hooks(node.clone());
    let request: skippy_inference_api::CompletionRequest =
        serde_json::from_value(json!({"model":"allowed-model","prompt":"hi"})).unwrap();
    let denial = hooks
        .admit_effective_completion(&request, "native-call")
        .await
        .expect_err("the plugin denies the dispatch");
    assert_eq!(
        denial.message(),
        "OpenAI plugin policy denied the selected backend"
    );
    node.endpoint.close().await;
}
