//! How an answer that ended is recorded, on the way from a local backend and
//! from a peer's over real QUIC.
use super::duplicate_alias_repro::duplicate_peer;
use super::receipt_audits::read_request;
use super::*;
use crate::logging::OpenAiRouteObserver;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::openai::transport::{RouteTargetContext, route_to_target};
use crate::network::openai::workload_routing::request_workload_class;
use crate::network::request_trust::RequestTrust;
use skippy_inference_api::responses::{ResponseContinuation, ResponsesTurn};
use skippy_inference_api::wire_bytes::{
    WireBytesCommitment, WireBytesIncomplete, WireBytesObserver,
};
use std::sync::{Arc, Mutex};

const MODEL: &str = "raw-stream-model";
const TEXT: &str = "data: {\"object\":\"text_completion\",\"choices\":[{\"index\":0,\"text\":\"hi\",\"finish_reason\":null}]}\n\n";
const ERROR: &str =
    "data: {\"error\":{\"message\":\"model crashed\",\"type\":\"server_error\"}}\n\n";
const DONE: &str = "data: [DONE]\n\n";
const REPLY: &str = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n";
const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

#[derive(Default)]
struct Recorder(Mutex<Option<WireBytesCommitment>>, Mutex<Option<String>>);

impl WireBytesObserver for Recorder {
    fn execution_outcome(&self, outcome: &str) {
        *self.1.lock().unwrap() = Some(outcome.to_owned());
    }
    fn try_chunk(&self, _offset: u64, _bytes: &[u8]) -> bool {
        true
    }
    fn finish(&self, commitment: WireBytesCommitment) {
        *self.0.lock().unwrap() = Some(commitment);
    }
}

const OK: &str = "HTTP/1.1 200 ";
const STREAM_HEAD: &str =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";

/// One SSE answer that closes its chunked framing properly.
fn stream(events: &str) -> String {
    format!("{}0\r\n\r\n", cut_stream(events))
}

/// The same answer from a backend that dies after `events`.
fn cut_stream(events: &str) -> String {
    format!("{STREAM_HEAD}{:x}\r\n{events}\r\n", events.len())
}

/// A backend that sends `answer` to every request, then closes the connection.
async fn backend(answer: String) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            read_request(&mut stream).await;
            let _ = stream.write_all(answer.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    port
}

/// The path that a node sends on for a request to `path`.
fn forwarded(path: &str) -> &str {
    match path {
        MESSAGES | RESPONSES => CHAT,
        _ => path,
    }
}

/// What `node` records of the answer it relays from `target`, and `client_gets`.
async fn relayed(
    node: &mesh::Node,
    target: election::InferenceTarget,
    path: &str,
    client_gets: &str,
) -> (Option<WireBytesIncomplete>, Option<String>) {
    let body = serde_json::json!({
        "model": MODEL,
        "prompt": "hi",
        "input": "hi",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    })
    .to_string();
    let mut responses = serde_json::json!({"model": MODEL, "input": "hi"});
    let turn = ResponsesTurn::prepare(&mut responses, ResponseContinuation::disabled());
    let turn = Arc::new(turn.unwrap());
    let request = format!(
        "POST {} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        forwarded(path),
        body.len()
    );
    let recorder = Arc::new(Recorder::default());
    let (client, mut received) = ClientStream::capture_pair(64 * 1024);
    route_to_target(
        node.clone(),
        client.with_wire_bytes_observer(recorder.clone()),
        Some(MODEL),
        target,
        request.as_bytes(),
        RouteTargetContext {
            request_id: RequestId::new(),
            response_adapter: match path {
                CHAT => ResponseAdapter::OpenAiChatCompletionsStream,
                MESSAGES => ResponseAdapter::AnthropicMessagesStream,
                RESPONSES => ResponseAdapter::OpenAiResponsesStream,
                _ => ResponseAdapter::None,
            },
            responses_turn: Some(&turn),
            route_observer: OpenAiRouteObserver::default(),
            trust: RequestTrust::UNRESTRICTED,
        },
    )
    .await;
    let mut wire = String::new();
    received.read_to_string(&mut wire).await.unwrap();
    assert!(wire.contains(client_gets), "{path}: {wire}");
    let commitment = recorder.0.lock().unwrap().take().unwrap();
    let outcome = recorder.1.lock().unwrap().take();
    (commitment.incomplete, outcome)
}

/// What a node records of `answer` from its own backend, and what a gateway
/// records of it from a peer that serves it.
async fn local_and_peer(
    path: &str,
    answer: String,
    client_gets: &str,
) -> [(Option<WireBytesIncomplete>, Option<String>); 2] {
    let (gateway, _gateway_channels, _gateway_dir) = start_http_tunnel_test_node().await;
    let (host, channels, _host_dir) = start_http_tunnel_test_node().await;
    let local = election::InferenceTarget::Local(backend(answer).await);
    host.set_hosted_models(vec![MODEL.to_owned()]).await;
    host.set_served_model_descriptors(vec![mesh::ServedModelDescriptor {
        identity: mesh::ServedModelIdentity {
            model_name: MODEL.to_owned(),
            ..Default::default()
        },
        capabilities_known: true,
        metadata: Some(mesh::ServedModelMetadata {
            workload_class: request_workload_class(forwarded(path)),
            ..Default::default()
        }),
        ..Default::default()
    }])
    .await;
    let mut targets = election::ModelTargets::default();
    targets
        .targets
        .insert(MODEL.to_owned(), vec![local.clone()]);
    let (_targets, rx) = watch::channel(targets);
    let tunnel = TunnelManager::start(host.clone(), channels.rpc, channels.http, channels.stage)
        .await
        .unwrap();
    tunnel.set_http_ingress(rx, AffinityRouter::new());
    host.start_accepting();
    gateway
        .connect_to_peer(host.endpoint_addr_for_advertisement())
        .await
        .unwrap();
    gateway
        .insert_test_peer(duplicate_peer(host.id(), MODEL))
        .await;
    host.insert_test_peer(duplicate_peer(gateway.id(), MODEL))
        .await;
    let recorded = [
        relayed(&gateway, local, path, client_gets).await,
        relayed(
            &gateway,
            election::InferenceTarget::Remote(host.id()),
            path,
            client_gets,
        )
        .await,
    ];
    gateway.close_endpoint().await;
    host.close_endpoint().await;
    recorded
}

/// llama.cpp closes the HTTP framing of a stream it stopped early as if it
/// had finished: only the missing `[DONE]` tells.
#[tokio::test]
async fn a_completions_stream_that_ends_without_done_is_a_transport_failure() {
    let cut = (
        Some(WireBytesIncomplete::TransportError),
        Some("transport_error".to_owned()),
    );
    for path in ["/v1/completions", "/v1/completions?trace=1"] {
        let recorded = local_and_peer(path, stream(TEXT), OK).await;
        assert_eq!(recorded, [cut.clone(), cut.clone()], "{path}");
    }
}

#[tokio::test]
async fn a_completions_stream_that_ends_with_done_or_an_error_is_whole() {
    let error = Some("backend_error".to_owned());
    for (events, outcome) in [
        (format!("{TEXT}{DONE}"), None),
        (format!("{TEXT}{ERROR}"), error.clone()),
        (format!("{TEXT}{ERROR}{DONE}"), error),
    ] {
        let recorded = local_and_peer("/v1/completions", stream(&events), OK).await;
        assert_eq!(recorded, [(None, outcome.clone()), (None, outcome)]);
    }
}

/// Speech ends with its own last event, never with `[DONE]`.
#[tokio::test]
async fn a_speech_stream_does_not_need_done() {
    let events = "data: {\"type\":\"speech.audio.done\"}\n\n";
    let recorded = local_and_peer("/v1/audio/speech", stream(events), OK).await;
    assert_eq!(recorded, [(None, None), (None, None)]);
}

/// A gateway has only what the peer sends to tell that the peer's backend died
/// inside its error body.
#[tokio::test]
async fn a_cut_error_body_is_a_transport_failure_at_both_hops() {
    let head = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n";
    let part = "{\"error\":{\"message\":\"model crashed";
    let cut = (
        Some(WireBytesIncomplete::TransportError),
        Some("transport_error".to_owned()),
    );
    for framing in [
        "Content-Length: 90\r\n\r\n",
        "Transfer-Encoding: chunked\r\n\r\n5a\r\n",
    ] {
        for path in ["/v1/completions", CHAT] {
            let recorded =
                local_and_peer(path, format!("{head}{framing}{part}"), "HTTP/1.1 500 ").await;
            assert_eq!(recorded, [cut.clone(), cut.clone()], "{path}: {framing}");
        }
    }
}

/// After an error, only the closing chunk that the host leaves out for a peer
/// tells the gateway about the cut.
#[tokio::test]
async fn a_cut_chat_stream_is_incomplete_at_both_hops() {
    for (event, outcome) in [(TEXT, "transport_error"), (ERROR, "backend_error")] {
        let cut = (
            Some(WireBytesIncomplete::TransportError),
            Some(outcome.to_owned()),
        );
        let recorded = local_and_peer(CHAT, cut_stream(event), OK).await;
        assert_eq!(recorded, [cut.clone(), cut], "{event}");
    }
}

/// Both are relayed from a chat stream. Whether one without `[DONE]` is whole
/// depends on the endpoint that the client used, which only its gateway knows.
#[tokio::test]
async fn a_translated_stream_ends_alike_at_both_hops() {
    let record = |incomplete, outcome: &str| (incomplete, Some(outcome.to_owned()));
    let cut = Some(WireBytesIncomplete::TransportError);
    for (path, answer, client_gets, expected) in [
        (
            MESSAGES,
            stream(REPLY),
            "event: error",
            record(cut, "transport_error"),
        ),
        (
            MESSAGES,
            cut_stream(REPLY),
            "event: error",
            record(cut, "transport_error"),
        ),
        (
            MESSAGES,
            cut_stream(ERROR),
            "event: error",
            record(cut, "backend_error"),
        ),
        (
            RESPONSES,
            stream(REPLY),
            "event: response.completed",
            (None, None),
        ),
        (
            RESPONSES,
            cut_stream(REPLY),
            "event: response.failed",
            record(cut, "transport_error"),
        ),
    ] {
        let recorded = local_and_peer(path, answer, client_gets).await;
        assert_eq!(
            recorded,
            [expected.clone(), expected],
            "{path}: {client_gets}"
        );
    }
}
