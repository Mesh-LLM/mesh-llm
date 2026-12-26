//! One request has one nonce: every relayed response carries the one its
//! client sent, whatever the backend says about it, and every attempt sends it.
use super::local_response_headers_tests::{
    NONCE, NONCE_HEADER, ORIGIN_HEADER, REQUEST_ID, ask, chat, node_with, open_client,
    repeats_the_request, values,
};
use crate::plugin::selected_attempt_test_support::attempt_policy_probe;
use serde_json::json;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// The request heads a backend received, in order.
type Heads = Arc<Mutex<Vec<String>>>;

/// A backend that answers the request with this head as `answer` says.
async fn backend(
    heads: &Heads,
    answer: impl Fn(&str, usize) -> String + Send + 'static,
) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let heads = heads.clone();
    let task = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut request = Vec::new();
            let head = loop {
                if stream.read_buf(&mut request).await.unwrap_or(0) == 0 {
                    break String::new();
                }
                let text = String::from_utf8_lossy(&request);
                let Some((head, body)) = text.split_once("\r\n\r\n") else {
                    continue;
                };
                let length = values(head, "content-length");
                if body.len() >= length.first().map_or(0, |length| length.parse().unwrap()) {
                    break head.to_owned();
                }
            };
            let earlier = {
                let mut heads = heads.lock().unwrap();
                heads.push(head.clone());
                heads.len() - 1
            };
            let answer = answer(&head, earlier);
            let _ = stream.write_all(answer.as_bytes()).await;
        }
    });
    (port, task)
}

fn whole(status: &str, headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

fn streamed(headers: &str, frames: &[&str]) -> String {
    let chunks: String = frames
        .iter()
        .map(|frame| {
            let frame = format!("data: {frame}\n\n");
            format!("{:x}\r\n{frame}\r\n", frame.len())
        })
        .collect();
    format!(
        "HTTP/1.1 200 OK\r\n{headers}Content-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{chunks}0\r\n\r\n"
    )
}

const JSON: &str = "Content-Type: application/json\r\n";
const CHAT_REPLY: &str = r#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
const CHAT_CHUNK: &str = r#"{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#;
const TEXT_REPLY: &str = r#"{"id":"c","object":"text_completion","model":"m","choices":[{"index":0,"finish_reason":"stop","text":"hi"}]}"#;
const ERROR: &str = r#"{"error":{"message":"too long","type":"invalid_request_error"}}"#;

const CHAT: &str = "POST /v1/chat/completions";
const TEXT: &str = "POST /v1/completions";
const RESPONSES: &str = "POST /v1/responses";
const MESSAGES: &str = "POST /v1/messages";

fn text(stream: bool) -> String {
    json!({"model": "m", "prompt": "hi", "stream": stream}).to_string()
}

fn responses(stream: bool) -> String {
    json!({"model": "m", "input": "hi", "stream": stream}).to_string()
}

fn messages(stream: bool) -> String {
    json!({"model": "m", "max_tokens": 5, "stream": stream,
        "messages": [{"role": "user", "content": "hi"}]})
    .to_string()
}

/// What a backend may say about the nonce: nothing, or something wrong.
const CLAIMS: [&str; 3] = [
    "",
    "x-capsule-client-nonce: 33333333-3333-4333-8333-333333333333\r\nx-capsule-nonce-origin: frontend\r\n",
    "X-Capsule-Client-Nonce: 33333333-3333-4333-8333-333333333333\r\nx-capsule-client-nonce: 44444444-4444-4444-8444-444444444444\r\n",
];

#[tokio::test]
async fn every_relayed_response_carries_the_clients_nonce_whatever_the_backend_says() {
    let node = node_with(attempt_policy_probe(None, false).await.0.manager).await;
    let sent = format!(
        "{NONCE_HEADER}: {NONCE}\r\n{ORIGIN_HEADER}: frontend\r\nx-request-id: {REQUEST_ID}\r\n"
    );
    let mut wrong = Vec::new();
    for claim in CLAIMS {
        let json = format!("{claim}{JSON}");
        let ok = |body: &str| whole("200 OK", &json, body);
        let refused = |headers: &str, body: &str| whole("400 Bad Request", headers, body);
        for (case, line, body, answer) in [
            ("chat", CHAT, chat("m", false), ok(CHAT_REPLY)),
            (
                "chat stream",
                CHAT,
                chat("m", true),
                streamed(claim, &[CHAT_CHUNK, "[DONE]"]),
            ),
            ("completions", TEXT, text(false), ok(TEXT_REPLY)),
            (
                "completions stream",
                TEXT,
                text(true),
                streamed(claim, &[TEXT_REPLY, "[DONE]"]),
            ),
            ("responses", RESPONSES, responses(false), ok(CHAT_REPLY)),
            (
                "responses stream",
                RESPONSES,
                responses(true),
                streamed(claim, &[CHAT_CHUNK, "[DONE]"]),
            ),
            ("messages", MESSAGES, messages(false), ok(CHAT_REPLY)),
            (
                "messages stream",
                MESSAGES,
                messages(true),
                streamed(claim, &[CHAT_CHUNK, "[DONE]"]),
            ),
            ("chat error", CHAT, chat("m", false), refused(&json, ERROR)),
            (
                "chat stream error",
                CHAT,
                chat("m", true),
                refused(&json, ERROR),
            ),
            (
                "messages error",
                MESSAGES,
                messages(false),
                refused(&json, ERROR),
            ),
            (
                "empty chat error",
                CHAT,
                chat("m", false),
                refused(claim, ""),
            ),
            ("empty text error", TEXT, text(false), refused(claim, "")),
            (
                "empty responses error",
                RESPONSES,
                responses(false),
                refused(claim, ""),
            ),
            (
                "an error page",
                CHAT,
                chat("m", false),
                refused(claim, "<html>"),
            ),
        ] {
            let status = answer.split(' ').nth(1).unwrap().to_owned();
            let (port, task) = backend(&Heads::default(), move |_, _| answer.clone()).await;
            let (mut client, ingress) = open_client(&node, &[port]).await;
            let head = ask(&mut client, line, &sent, &body).await;
            ingress.abort();
            task.abort();
            if head.split(' ').nth(1) != Some(&status) || !repeats_the_request(&head) {
                wrong.push(format!("{case}, backend sent {claim:?}: {head}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A backend that dies while it answers, or whose answer can't become the
/// client's protocol, takes the nonce neither from the client nor from the
/// final callback.
#[tokio::test]
async fn a_response_that_ends_early_keeps_the_requests_nonce() {
    let (probe, _) = attempt_policy_probe(None, false).await;
    let node = node_with(probe.manager.clone()).await;
    let claim = CLAIMS[1];
    let cut_stream = |frame: &str| {
        let whole = streamed(claim, &[&frame.replace(r#""stop""#, "null")]);
        whole.strip_suffix("0\r\n\r\n").unwrap().to_owned()
    };
    let chat_stream = cut_stream(CHAT_CHUNK);
    let refused = format!("HTTP/1.1 500 Internal Server Error\r\n{claim}{JSON}");
    let chunk = format!("Transfer-Encoding: chunked\r\n\r\n{:x}\r\n", ERROR.len());
    let cut_error = format!("{refused}Content-Length: 90\r\n\r\n{}", &ERROR[..30]);
    let cut_chunk = format!("{refused}{chunk}{}", &ERROR[..30]);
    let chunked_error = format!("{refused}{chunk}{ERROR}\r\n0\r\n\r\n");
    let cut_answer =
        format!("HTTP/1.1 200 OK\r\n{claim}{JSON}Content-Length: 900\r\n\r\n{{\"choices\":[");
    let no_choices = whole("200 OK", &format!("{claim}{JSON}"), r#"{"choices":[]}"#);
    // The last column says whether the client's response is a cut one.
    let cases = [
        (CHAT, chat("m", true), chat_stream.clone(), "200", true),
        (TEXT, text(true), cut_stream(TEXT_REPLY), "200", true),
        (RESPONSES, responses(true), chat_stream.clone(), "200", true),
        (MESSAGES, messages(true), chat_stream, "200", true),
        (CHAT, chat("m", false), cut_error.clone(), "500", true),
        (TEXT, text(false), cut_error, "500", true),
        (CHAT, chat("m", false), cut_chunk, "500", true),
        (CHAT, chat("m", false), chunked_error, "500", false),
        (MESSAGES, messages(true), cut_answer.clone(), "5", false),
        (MESSAGES, messages(false), cut_answer, "5", false),
        (MESSAGES, messages(false), no_choices, "5", false),
    ];
    let mut wrong = Vec::new();
    for sent in [String::new(), format!("{NONCE_HEADER}: {NONCE}\r\n")] {
        for (line, body, answer, status, cut) in &cases {
            probe.terminals.lock().unwrap().clear();
            let backend_sends = answer.clone();
            let (port, task) = backend(&Heads::default(), move |_, _| backend_sends.clone()).await;
            let (mut client, _ingress) = open_client(&node, &[port]).await;
            let head = ask(&mut client, line, &sent, body).await;
            // Leaving now would end the exchange as cancelled.
            let mut rest = Vec::new();
            let read = client.read_to_end(&mut rest);
            let read = tokio::time::timeout(Duration::from_secs(20), read).await;
            read.expect("the response ends").unwrap();
            task.abort();
            let nonce = values(&head, NONCE_HEADER);
            let origin = values(&head, ORIGIN_HEADER);
            let own = if sent.is_empty() {
                origin == ["frontend"] && !nonce.iter().any(|nonce| claim.contains(nonce))
            } else {
                origin.is_empty() && nonce == [NONCE]
            };
            if !head.starts_with(&format!("HTTP/1.1 {status}")) || nonce.len() != 1 || !own {
                wrong.push(format!("{line} {sent:?} {answer:?}\n{head}"));
            }
            // Plugins get no callbacks for `/v1/messages`.
            if *line == MESSAGES {
                continue;
            }
            let terminal = terminal(&probe).await;
            let told = |name| Vec::from_iter(terminal["headers"][name].as_str());
            let ended_right = !cut || terminal["execution_outcome"] == "transport_error";
            if told(NONCE_HEADER) != nonce || told(ORIGIN_HEADER) != origin || !ended_right {
                wrong.push(format!("{line} {sent:?} {answer:?}\n{terminal}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}

/// A backend like Skippy repeats the nonce it was sent, without the marker:
/// this node minted the nonce, so only this node can say so.
#[tokio::test]
async fn a_nonce_this_node_minted_comes_back_marked_as_minted() {
    let node = node_with(attempt_policy_probe(None, false).await.0.manager).await;
    let heads = Heads::default();
    let (port, _backend) = backend(&heads, |head, _| {
        let nonce = values(head, NONCE_HEADER)[0];
        whole(
            "200 OK",
            &format!("{NONCE_HEADER}: {nonce}\r\n{JSON}"),
            CHAT_REPLY,
        )
    })
    .await;
    let (mut client, _ingress) = open_client(&node, &[port]).await;
    let head = ask(
        &mut client,
        "POST /v1/chat/completions",
        "",
        &chat("m", false),
    )
    .await;
    let heads = heads.lock().unwrap();
    assert_eq!(values(&heads[0], ORIGIN_HEADER), ["frontend"]);
    assert_eq!(values(&head, NONCE_HEADER), values(&heads[0], NONCE_HEADER));
    assert_eq!(values(&head, ORIGIN_HEADER), ["frontend"], "{head}");
}

/// Two backends behind one model; whichever is asked first is unavailable.
#[tokio::test]
async fn a_retry_on_another_target_sends_the_same_nonce() {
    let (probe, _) = attempt_policy_probe(None, false).await;
    let node = node_with(probe.manager.clone()).await;
    for sent in [String::new(), format!("{NONCE_HEADER}: {NONCE}\r\n")] {
        let heads = Heads::default();
        let answer = |_: &str, earlier| match earlier {
            0 => whole("503 Service Unavailable", JSON, "{}"),
            _ => whole("200 OK", JSON, CHAT_REPLY),
        };
        let (first, _first) = backend(&heads, answer).await;
        let (second, _second) = backend(&heads, answer).await;
        let (mut client, _ingress) = open_client(&node, &[first, second]).await;
        let head = ask(
            &mut client,
            "POST /v1/chat/completions",
            &sent,
            &chat("m", false),
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        let heads = heads.lock().unwrap().clone();
        assert_eq!(heads.len(), 2, "{heads:?}");
        let nonce = values(&heads[0], NONCE_HEADER);
        assert_eq!(nonce.len(), 1);
        assert!(sent.is_empty() || nonce == [NONCE]);
        assert_eq!(values(&heads[1], NONCE_HEADER), nonce);
        assert_eq!(
            values(&heads[1], ORIGIN_HEADER),
            values(&heads[0], ORIGIN_HEADER)
        );
        assert_eq!(values(&head, NONCE_HEADER), nonce, "{head}");
        let terminal = terminal(&probe).await;
        assert_eq!(terminal["headers"][NONCE_HEADER], nonce[0]);
        probe.terminals.lock().unwrap().clear();
    }
}

/// The first `exchange_finished` event, once there is one.
async fn terminal(
    probe: &crate::plugin::selected_attempt_test_support::AttemptProbe,
) -> serde_json::Value {
    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            if let Some(terminal) = probe.terminals.lock().unwrap().first() {
                return terminal.clone();
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the exchange ends")
}

/// The nonce is read from the request once. Rewriting the buffered bytes
/// afterwards changes neither the answer nor what a plugin is told.
#[tokio::test]
async fn a_rewritten_request_keeps_the_nonce_it_came_with() {
    let (probe, _) = attempt_policy_probe(None, false).await;
    let node = node_with(probe.manager.clone()).await;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut client = tokio::net::TcpStream::connect(listener.local_addr().unwrap())
        .await
        .unwrap();
    let (stream, _) = listener.accept().await.unwrap();
    let ingress = tokio::spawn(async move {
        let mut stream = crate::network::openai::client_stream::ClientStream::from(stream);
        let mut request = super::proxy::read_http_request_with_plugin_manager_with_context(
            &mut stream,
            None,
            super::super::request_parse::RequestTransforms::Apply,
            None,
        )
        .await
        .unwrap_or_else(|_| panic!("a readable request"));
        let raw = String::from_utf8(request.raw).unwrap();
        assert!(raw.contains(NONCE), "{raw}");
        request.raw = raw.replace(NONCE, "junk").into_bytes();
        let trust_decided = super::trust_policy::decide(&node, &mut request, false).await;
        super::handle_buffered_api_request(
            stream,
            request,
            super::ProxyConnectionContext {
                route: super::IngressRouteContext {
                    node: &node,
                    targets: &super::election::ModelTargets::default(),
                    affinity: &super::affinity::AffinityRouter::new(),
                    plugin_manager: node.plugin_manager().await.as_ref(),
                    requested_by_node_id: None,
                    automatic_retry: None,
                    exchange_channel: None,
                },
            },
            None,
            crate::runtime::IngressType::LocalOpenAi,
            trust_decided,
        )
        .await;
    });
    let sent = format!("{NONCE_HEADER}: {NONCE}\r\nx-request-id: {REQUEST_ID}\r\n");
    let line = "POST /v1/chat/completions";
    let head = ask(&mut client, line, &sent, &chat("absent", false)).await;
    ingress.await.unwrap();
    assert!(repeats_the_request(&head), "{head}");
    let terminal = terminal(&probe).await;
    assert_eq!(terminal["headers"][NONCE_HEADER], NONCE);
}
