//! An upstream that stops short leaves the client a prefix, which must not be
//! committed as a whole response.

use super::super::common::{
    CommittedStreamFailureCause, ResponseRetryPolicy, RouteAttemptResult, retry_before_relay,
};
use super::super::dispatch::{RelayAttemptContext, relay_attempted_response};
use super::super::probe::probe_http_response;
use crate::logging::OpenAiRouteObserver;
use crate::network::openai::client_stream::{CapturedResponseStream, ClientStream};
use crate::network::openai::request_normalize::ResponseAdapter;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::responses::{ResponseContinuation, ResponsesTurn};
use skippy_inference_api::wire_bytes::{
    WireBytesCommitment, WireBytesIncomplete, WireBytesObserver,
};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncRead, AsyncReadExt};

const ERROR_BODY: &str =
    r#"{"error":{"message":"model crashed","type":"server_error","param":null,"code":null}}"#;

const TEXT_FRAME: &str = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";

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

struct Relayed {
    wire: String,
    incomplete: Option<WireBytesIncomplete>,
    outcome: Option<String>,
    result: RouteAttemptResult,
}

/// Relays what `upstream` sends before it closes the connection.
async fn relay(adapter: ResponseAdapter, upstream: impl AsyncRead + Unpin) -> Relayed {
    // Holds the longest body here, because it is read only afterwards.
    let (client, mut received) = ClientStream::capture_pair(2 * 1024 * 1024);
    let mut relayed = relay_to(client, adapter, upstream).await;
    received.read_to_string(&mut relayed.wire).await.unwrap();
    relayed
}

async fn relay_to(
    client: ClientStream,
    adapter: ResponseAdapter,
    mut upstream: impl AsyncRead + Unpin,
) -> Relayed {
    let recorder = Arc::new(Recorder::default());
    let mut client = client.with_wire_bytes_observer(recorder.clone());
    let probe = probe_http_response(&mut upstream).await.unwrap();
    let mut request = serde_json::json!({"model": "m", "input": "hi"});
    let turn = ResponsesTurn::prepare(&mut request, ResponseContinuation::disabled());
    let turn = Arc::new(turn.unwrap());
    let context = RelayAttemptContext {
        request_id: RequestId::new(),
        disconnect_message: "test: disconnected",
        commit_message: "test: committed",
        served_by: None,
        route_observer: OpenAiRouteObserver::default(),
        require_sse_done: false,
        responses_turn: Some(&turn),
    };
    let policy = ResponseRetryPolicy::next_target_available(false);
    let result =
        relay_attempted_response(&mut client, &mut upstream, probe, context, policy, adapter).await;
    drop(client);
    let commitment = recorder.0.lock().unwrap().take().unwrap();
    let outcome = recorder.1.lock().unwrap().take();
    Relayed {
        wire: String::new(),
        incomplete: commitment.incomplete,
        outcome,
        result,
    }
}

fn chunk(data: &str) -> String {
    format!("{:x}\r\n{data}\r\n", data.len())
}

/// Fails every read, as a connection the upstream reset does.
struct Reset;

impl AsyncRead for Reset {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
        _buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Err(std::io::ErrorKind::ConnectionReset.into()))
    }
}

/// A backend that dies after its error frame, before the end its framing
/// announced. The backend's error stays the reported cause, and the client,
/// which has that error, still gets a stream that ends properly.
#[tokio::test]
async fn a_chat_stream_cut_after_its_error_frame_is_not_committed_whole() {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n";
    let error = format!("data: {ERROR_BODY}\n\n");
    let chunked = format!("{head}Transfer-Encoding: chunked\r\n\r\n{}", chunk(&error));
    for (upstream, reset) in [
        (chunked.clone(), false),
        (chunked, true),
        (format!("{head}Content-Length: 900\r\n\r\n{error}"), false),
        (format!("{head}\r\n{error}"), true),
    ] {
        let chat = ResponseAdapter::OpenAiChatCompletionsStream;
        let relayed = if reset {
            relay(chat, upstream.as_bytes().chain(Reset)).await
        } else {
            relay(chat, upstream.as_bytes()).await
        };
        assert!(relayed.wire.contains("model crashed"), "{}", relayed.wire);
        assert!(relayed.wire.ends_with("0\r\n\r\n"), "{}", relayed.wire);
        assert_eq!(
            relayed.incomplete,
            Some(WireBytesIncomplete::TransportError)
        );
        assert_eq!(relayed.outcome.as_deref(), Some("backend_error"));
        assert_eq!(
            relayed.result,
            RouteAttemptResult::CommittedStreamFailure {
                status_code: 200,
                cause: CommittedStreamFailureCause::BackendError,
            }
        );
    }
}

#[tokio::test]
async fn a_chat_stream_that_ends_after_its_error_frame_is_committed_whole() {
    let error = format!("data: {ERROR_BODY}\n\n");
    for end in ["", "data: [DONE]\n\n"] {
        let body = format!("{error}{end}");
        let upstream = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{}0\r\n\r\n",
            chunk(&body)
        );
        let relayed = relay(
            ResponseAdapter::OpenAiChatCompletionsStream,
            upstream.as_bytes(),
        )
        .await;
        assert_eq!(relayed.incomplete, None, "{end}");
    }
}

/// A Messages client can't tell a broken stream from a finished one unless it
/// gets an error event, before a proper end.
#[tokio::test]
async fn a_cut_messages_stream_still_ends_with_an_error_event() {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n";
    let error = format!("data: {ERROR_BODY}\n\n");
    for event in [TEXT_FRAME, &error] {
        let chunked = format!("{head}Transfer-Encoding: chunked\r\n\r\n{}", chunk(event));
        for (upstream, reset) in [
            (chunked.clone(), false),
            (chunked, true),
            (format!("{head}Content-Length: 900\r\n\r\n{event}"), false),
            (format!("{head}\r\n{event}"), true),
        ] {
            let messages = ResponseAdapter::AnthropicMessagesStream;
            let Relayed {
                wire, incomplete, ..
            } = if reset {
                relay(messages, upstream.as_bytes().chain(Reset)).await
            } else {
                relay(messages, upstream.as_bytes()).await
            };
            assert_eq!(
                wire.matches("event: error").count(),
                1,
                "{upstream}: {wire}"
            );
            assert!(wire.ends_with("0\r\n\r\n"), "{upstream}: {wire}");
            assert_eq!(incomplete, Some(WireBytesIncomplete::TransportError));
        }
    }
}

/// The client still gets the status and what arrived of the error, but the
/// attempt neither digests that prefix nor counts as delivered.
#[tokio::test]
async fn a_cut_error_body_is_not_committed_whole() {
    let head = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n";
    let part = &ERROR_BODY[..40];
    let length = ERROR_BODY.len();
    for (upstream, reset) in [
        (
            format!("{head}Content-Length: {length}\r\n\r\n{part}"),
            false,
        ),
        (
            format!("{head}Transfer-Encoding: chunked\r\n\r\n{length:x}\r\n{part}"),
            false,
        ),
        (format!("{head}\r\n{part}"), true),
    ] {
        for adapter in [
            ResponseAdapter::None,
            ResponseAdapter::OpenAiChatCompletionsJson,
            ResponseAdapter::OpenAiChatCompletionsStream,
            ResponseAdapter::OpenAiResponsesJson,
        ] {
            let relayed = if reset {
                relay(adapter, upstream.as_bytes().chain(Reset)).await
            } else {
                relay(adapter, upstream.as_bytes()).await
            };
            assert!(relayed.wire.starts_with("HTTP/1.1 500 "), "{adapter:?}");
            assert!(relayed.wire.contains("model crashed"), "{adapter:?}");
            assert_eq!(
                relayed.incomplete,
                Some(WireBytesIncomplete::TransportError),
                "{adapter:?}: {upstream}"
            );
            assert_eq!(relayed.outcome.as_deref(), Some("transport_error"));
            assert_eq!(
                relayed.result,
                RouteAttemptResult::CommittedStreamFailure {
                    status_code: 500,
                    cause: CommittedStreamFailureCause::Truncated,
                }
            );
        }
    }
}

/// A body that only the closing connection delimits has no framing of its own
/// that could show the next hop the cut.
#[tokio::test]
async fn a_cut_error_body_without_framing_is_cut_for_the_next_hop_too() {
    let head = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n\r\n";
    // Framed for the next hop, this one must not grow over the limit there.
    let padding = super::MAX_ERROR_RESPONSE_BYTES - ERROR_BODY.len();
    let longest = format!("{ERROR_BODY}{}", " ".repeat(padding));
    for body in ["", &ERROR_BODY[..40], ERROR_BODY, &longest] {
        let sent = super::cut_error_for_mesh_peer(format!("{head}{body}").into_bytes(), head.len());
        let gateway = relay(ResponseAdapter::None, sent.as_slice()).await;
        assert!(gateway.wire.starts_with("HTTP/1.1 500 "), "{body}");
        assert_eq!(
            gateway.wire.contains("model crashed"),
            !body.is_empty(),
            "{}",
            gateway.wire
        );
        assert_eq!(
            gateway.incomplete,
            Some(WireBytesIncomplete::TransportError),
            "{body}"
        );
        assert_eq!(gateway.outcome.as_deref(), Some("transport_error"));
    }
}

/// The header edits need CRLF line ends. Without them the error goes on as it
/// came, instead of with a broken head and a chunk size in its text.
#[test]
fn a_cut_error_after_a_head_with_bare_line_feeds_is_not_garbled() {
    let head = "HTTP/1.1 500 Internal Server Error\nContent-Type: application/json\n\n";
    let response = format!("{head}{}", &ERROR_BODY[..40]).into_bytes();
    let sent = super::cut_error_for_mesh_peer(response.clone(), head.len());
    assert_eq!(
        String::from_utf8(sent).unwrap(),
        String::from_utf8(response).unwrap()
    );
}

/// What arrived of a cut error can already be a whole OpenAI error, which needs
/// no mapping. The client must not wait for the rest all the same.
#[tokio::test]
async fn a_cut_error_in_openai_shape_gets_the_length_of_what_arrived() {
    let upstream = format!(
        "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nx-terms: pay\r\n\r\n{ERROR_BODY}",
        ERROR_BODY.len() + 2
    );
    let relayed = relay(ResponseAdapter::None, upstream.as_bytes()).await;
    let (head, sent) = relayed.wire.split_once("\r\n\r\n").unwrap();
    assert_eq!(sent, ERROR_BODY);
    let head = head.to_ascii_lowercase();
    let lengths: Vec<_> = head
        .lines()
        .filter_map(|line| line.strip_prefix("content-length: "))
        .collect();
    assert_eq!(lengths, [sent.len().to_string()]);
    assert!(head.contains("\r\nx-terms: pay"), "{head}");
    assert_eq!(
        relayed.incomplete,
        Some(WireBytesIncomplete::TransportError)
    );
    assert_eq!(relayed.outcome.as_deref(), Some("transport_error"));
}

/// A server may reset the connection right after a whole error response, for
/// one because it did not read the rest of the request.
#[tokio::test]
async fn a_whole_error_body_is_committed_whole_even_if_the_connection_resets() {
    let head = "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n";
    for upstream in [
        format!(
            "{head}Content-Length: {}\r\n\r\n{ERROR_BODY}",
            ERROR_BODY.len()
        ),
        format!(
            "{head}Transfer-Encoding: chunked\r\n\r\n{}0\r\n\r\n",
            chunk(ERROR_BODY)
        ),
    ] {
        let relayed = relay(ResponseAdapter::None, upstream.as_bytes().chain(Reset)).await;
        assert_eq!(relayed.incomplete, None, "{upstream}");
        assert!(matches!(
            relayed.result,
            RouteAttemptResult::Delivered {
                status_code: 500,
                ..
            }
        ));
    }
}

/// The same goes for a raw answer. One that only the closing connection ends
/// has no other sign that it is whole.
#[tokio::test]
async fn a_raw_answer_is_cut_by_a_reset_only_before_its_framing_ends() {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n";
    // Longer than what the relay buffers before it answers.
    let audio = "a".repeat(1024 * 1024 + 1);
    let length = audio.len();
    let chunked = format!("{head}Transfer-Encoding: chunked\r\n\r\n{}", chunk("audio"));
    for (upstream, whole) in [
        (format!("{chunked}0\r\n\r\n"), true),
        (chunked, false),
        (
            format!("{head}Content-Length: {length}\r\n\r\n{audio}"),
            true,
        ),
        (
            format!("{head}Content-Length: {}\r\n\r\n{audio}", length + 1),
            false,
        ),
        (format!("{head}\r\naudio"), false),
    ] {
        let relayed = relay(ResponseAdapter::None, upstream.as_bytes().chain(Reset)).await;
        let framing = upstream[head.len()..].lines().next();
        assert_eq!(
            relayed.incomplete,
            (!whole).then_some(WireBytesIncomplete::TransportError),
            "{framing:?}"
        );
        assert_eq!(
            matches!(relayed.result, RouteAttemptResult::Delivered { .. }),
            whole,
            "{framing:?}"
        );
    }
}

/// The chunk sizes of a chunked error body are framing, not its text.
#[tokio::test]
async fn a_chunked_error_body_reaches_the_client_without_its_framing() {
    let head = "HTTP/1.1 500 Internal Server Error\r\nTransfer-Encoding: chunked\r\n";
    for body in [ERROR_BODY, "model crashed", r#"{"error":"model crashed"}"#] {
        let (first, rest) = body.split_at(5);
        let upstream = format!("{head}\r\n{}{}0\r\n\r\n", chunk(first), chunk(rest));
        let relayed = relay(
            ResponseAdapter::OpenAiChatCompletionsStream,
            upstream.as_bytes(),
        )
        .await;
        let (_, sent) = relayed.wire.split_once("\r\n\r\n").unwrap();
        let sent: serde_json::Value = serde_json::from_str(sent).expect(&relayed.wire);
        assert_eq!(
            sent["error"]["message"], "model crashed",
            "{}",
            relayed.wire
        );
        assert_eq!(relayed.incomplete, None);
    }
}

/// Taking the chunk sizes out of an error keeps what its head says: how long a
/// gateway leaves the busy target alone, and the terms of a refusal.
#[tokio::test]
async fn a_chunked_error_keeps_its_headers_but_not_its_framing() {
    for body in [ERROR_BODY, "busy"] {
        let upstream = format!(
            "HTTP/1.1 429 Too Many Requests\r\nTransfer-Encoding: chunked\r\nTrailer: x-sum\r\nretry-after: 17\r\nx-terms: pay\r\n\r\n{}0\r\nx-sum: 1\r\n\r\n",
            chunk(body)
        );
        let relayed = relay(ResponseAdapter::None, upstream.as_bytes()).await;
        let (head, sent) = relayed.wire.split_once("\r\n\r\n").unwrap();
        let head = head.to_ascii_lowercase();
        assert!(
            head.contains(&format!("\r\ncontent-length: {}", sent.len())),
            "{head}"
        );
        assert!(!head.contains("transfer-encoding"), "{head}");
        assert!(!head.contains("trailer"), "{head}");
        // An error reworded for the client gets a new head, with the delay only.
        assert!(
            body != ERROR_BODY || head.contains("\r\nx-terms: pay"),
            "{head}"
        );
        let gateway = probe_http_response(&mut relayed.wire.as_bytes()).await;
        assert_eq!(
            retry_before_relay(
                &gateway.unwrap(),
                ResponseRetryPolicy::next_target_available(true)
            ),
            Some(RouteAttemptResult::RetryableShedding {
                retry_after: std::time::Duration::from_secs(17)
            }),
            "{head}"
        );
    }
}

/// A Messages answer that isn't a stream is only written once the backend's is
/// whole. A cut one must be left to another target, not end the request with an
/// empty reply.
#[tokio::test]
async fn a_cut_body_leaves_a_messages_request_to_another_target() {
    let head = "Content-Type: application/json\r\n";
    let length = ERROR_BODY.len();
    let part = &ERROR_BODY[..40];
    for upstream in [
        format!("HTTP/1.1 500 Error\r\n{head}Content-Length: {length}\r\n\r\n{part}"),
        format!(
            "HTTP/1.1 500 Error\r\n{head}Transfer-Encoding: chunked\r\n\r\n{length:x}\r\n{part}"
        ),
        format!("HTTP/1.1 200 OK\r\n{head}Content-Length: 900\r\n\r\n{{\"choices\":["),
        format!("HTTP/1.1 200 OK\r\n{head}\r\n{{\"choices\":["),
    ] {
        for adapter in [
            ResponseAdapter::AnthropicMessagesStream,
            ResponseAdapter::AnthropicMessagesJson,
        ] {
            let relayed = relay(adapter, upstream.as_bytes()).await;
            assert_eq!(relayed.wire, "", "{adapter:?}: {upstream}");
            assert_eq!(
                relayed.result,
                RouteAttemptResult::RetryableUnavailable,
                "{adapter:?}: {upstream}"
            );
        }
    }
}

/// Nor can a whole answer that isn't a chat completion become a Messages one.
/// Its host would only generate the same again, so it isn't asked twice.
#[tokio::test]
async fn an_answer_without_choices_leaves_a_messages_request_to_another_target() {
    for body in [
        r#"{"object":"chat.completion"}"#,
        r#"{"choices":[]}"#,
        "<html>",
        // Stops early, but the framing says that this is all of it.
        r#"{"choices":["#,
    ] {
        let sized = format!("Content-Length: {}\r\n\r\n{body}", body.len());
        let chunked = format!("Transfer-Encoding: chunked\r\n\r\n{}0\r\n\r\n", chunk(body));
        for framed in [sized, chunked] {
            let upstream = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{framed}");
            for adapter in [
                ResponseAdapter::AnthropicMessagesStream,
                ResponseAdapter::AnthropicMessagesJson,
            ] {
                let relayed = relay(adapter, upstream.as_bytes()).await;
                assert_eq!(relayed.wire, "", "{adapter:?}: {upstream}");
                assert_eq!(
                    relayed.result,
                    RouteAttemptResult::RetryableUpstreamUnavailable,
                    "{adapter:?}: {upstream}"
                );
            }
        }
    }
}

/// Whatever protocol the client speaks, a chat stream its backend cut short
/// failed in transport. Nobody cancelled it, and it isn't whole.
#[tokio::test]
async fn a_cut_chat_stream_is_a_transport_failure() {
    let mut wrong = Vec::new();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n";
    let chunked = format!(
        "{head}Transfer-Encoding: chunked\r\n\r\n{}",
        chunk(TEXT_FRAME)
    );
    for adapter in [
        ResponseAdapter::OpenAiChatCompletionsStream,
        ResponseAdapter::OpenAiResponsesStream,
        ResponseAdapter::AnthropicMessagesStream,
    ] {
        for (upstream, reset) in [
            (chunked.clone(), false),
            (chunked.clone(), true),
            (format!("{chunked}0\r\n\r\n"), false),
            (
                format!("{head}Content-Length: 900\r\n\r\n{TEXT_FRAME}"),
                false,
            ),
            (format!("{head}\r\n{TEXT_FRAME}"), true),
        ] {
            let relayed = if reset {
                relay(adapter, upstream.as_bytes().chain(Reset)).await
            } else {
                relay(adapter, upstream.as_bytes()).await
            };
            let cut = (
                Some(WireBytesIncomplete::TransportError),
                Some("transport_error".to_owned()),
                RouteAttemptResult::CommittedStreamFailure {
                    status_code: 200,
                    cause: CommittedStreamFailureCause::Truncated,
                },
            );
            let recorded = (relayed.incomplete, relayed.outcome, relayed.result);
            if recorded != cut {
                wrong.push(format!(
                    "{adapter:?}, reset {reset}: {recorded:?}: {upstream}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// An error the backend reports before it ends its stream properly stays a
/// backend error, with a whole answer.
#[tokio::test]
async fn a_reported_error_is_not_a_transport_failure() {
    let events = format!("{TEXT_FRAME}data: {ERROR_BODY}\n\n");
    let upstream = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{}0\r\n\r\n",
        chunk(&events)
    );
    for adapter in [
        ResponseAdapter::OpenAiChatCompletionsStream,
        ResponseAdapter::OpenAiResponsesStream,
        ResponseAdapter::AnthropicMessagesStream,
    ] {
        let relayed = relay(adapter, upstream.as_bytes()).await;
        assert_eq!(relayed.incomplete, None, "{adapter:?}");
        assert_eq!(
            relayed.outcome.as_deref(),
            Some("backend_error"),
            "{adapter:?}"
        );
    }
}

/// A backend that says `[DONE]` cut nothing. An answer it gave no finish reason
/// is its own error, and the client is told so.
#[tokio::test]
async fn a_responses_stream_done_without_a_finish_reason_is_a_backend_error() {
    let events = format!("{TEXT_FRAME}data: [DONE]\n\n");
    let upstream = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{}0\r\n\r\n",
        chunk(&events)
    );
    let relayed = relay(ResponseAdapter::OpenAiResponsesStream, upstream.as_bytes()).await;
    assert!(
        relayed.wire.contains("event: response.failed"),
        "{}",
        relayed.wire
    );
    assert_eq!(relayed.incomplete, None);
    assert_eq!(relayed.outcome.as_deref(), Some("backend_error"));
}

/// Takes the client away when the relay reads on, then reads as empty.
struct ClientLeaves(Option<CapturedResponseStream>);

impl AsyncRead for ClientLeaves {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
        _buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        self.0 = None;
        std::task::Poll::Ready(Ok(()))
    }
}

#[tokio::test]
async fn a_client_that_left_is_a_cancellation() {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n";
    let first = format!(
        "{head}Transfer-Encoding: chunked\r\n\r\n{}",
        chunk(TEXT_FRAME)
    );
    let rest = chunk(TEXT_FRAME);
    for adapter in [
        ResponseAdapter::None,
        ResponseAdapter::OpenAiChatCompletionsStream,
        ResponseAdapter::OpenAiResponsesStream,
        ResponseAdapter::AnthropicMessagesStream,
    ] {
        let (client, received) = ClientStream::capture_pair(64 * 1024);
        let upstream = first
            .as_bytes()
            .chain(ClientLeaves(Some(received)))
            .chain(rest.as_bytes());
        let relayed = relay_to(client, adapter, upstream).await;
        assert_eq!(relayed.result, RouteAttemptResult::ClientDisconnected);
        assert_ne!(relayed.outcome.as_deref(), Some("transport_error"));
        assert_eq!(
            relayed.incomplete,
            Some(WireBytesIncomplete::Cancelled),
            "{adapter:?}"
        );
    }
}
