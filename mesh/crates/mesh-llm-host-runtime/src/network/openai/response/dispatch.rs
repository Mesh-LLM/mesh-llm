use super::chat_stream::relay_translated_messages_stream;
use super::common::{
    CommittedStreamFailureCause, RelayIoError, ResponseRetryPolicy, RouteAttemptResult,
    is_client_disconnect_error,
};
use super::json_adaptation::{
    relay_normalized_chat_completion_json, relay_translated_messages_json,
    relay_translated_responses_json,
};
use super::probe::{ResponseProbe, try_parse_response_headers};
use super::raw_stream_inspector::{BodyFraming, RawSseInspector};
use super::relay::{relay_error_response, relay_success_response_with_sse_done};
use super::stream_translation::{
    relay_normalized_chat_completion_stream, relay_translated_responses_stream,
};
use crate::logging::OpenAiRouteObserver;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use anyhow::{Result, anyhow};
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_events::logging::identifiers::RequestId;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

pub(super) fn is_event_stream_content_type(content_type: Option<&str>) -> bool {
    content_type.is_some_and(|ct| {
        ct.split(';')
            .next()
            .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/event-stream"))
    })
}

/// Whether a raw SSE answer on `request_path` is whole only after `[DONE]`.
/// Every supported backend ends a `/v1/completions` stream with it. Other raw
/// streams (speech, transcription) don't, so only their HTTP framing counts.
pub(super) fn raw_stream_ends_with_done(request_path: &str) -> bool {
    request_path.split('?').next() == Some("/v1/completions")
}

#[derive(Debug, Default)]
pub(super) struct UnboundedBodyCopyOutcome {
    pub(super) usage: Option<TokenUsage>,
    /// Response digest folded from a completions SSE stream (all-`None` for
    /// any other body).
    pub(super) output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests,
    pub(super) saw_error: bool,
    pub(super) saw_done: bool,
    pub(super) body_cut: bool,
    /// The collected non-SSE body, for the caller to evaluate with
    /// [`JsonErrorEnvelopeProbe::finish`] once the client has been shut down:
    /// a close-delimited response is only complete for the client at EOF, so
    /// the parse must not run before it.
    pub(super) json_probe: Option<JsonErrorEnvelopeProbe>,
}

/// Whether a response's `Content-Type` allows a JSON body: absent, or a JSON
/// media type (`application/json`, `application/problem+json`, ...).
fn content_type_may_be_json(content_type: Option<&str>) -> bool {
    content_type.is_none_or(|value| {
        value
            .split(';')
            .next()
            .is_some_and(|media| media.trim().to_ascii_lowercase().contains("json"))
    })
}

/// Largest unbuffered non-SSE body inspected for an error envelope. A larger
/// body is relayed untouched and not classed, as before.
const MAX_ERROR_ENVELOPE_INSPECT_BYTES: usize = 1024 * 1024;

/// Collects the entity of an unbuffered JSON body, up to
/// [`MAX_ERROR_ENVELOPE_INSPECT_BYTES`], so the relay can tell afterwards
/// whether it was an error envelope. It only copies bytes the relay has
/// already written; it never delays or alters the stream.
#[derive(Debug, Default)]
pub(super) struct JsonErrorEnvelopeProbe {
    body: Vec<u8>,
    overflowed: bool,
}

impl JsonErrorEnvelopeProbe {
    fn feed(&mut self, entity: &[u8]) {
        if self.overflowed {
            return;
        }
        if self.body.len().saturating_add(entity.len()) > MAX_ERROR_ENVELOPE_INSPECT_BYTES {
            self.overflowed = true;
            self.body = Vec::new();
            return;
        }
        self.body.extend_from_slice(entity);
    }

    /// Same predicate as the buffered relays, so both paths classify a body
    /// the same way.
    pub(super) fn finish(self) -> bool {
        !self.overflowed
            && crate::plugin::openai_exchange::ExchangeOutputDigests::default()
                .with_client_visible_error(&self.body)
                .error_body
    }
}

fn feed_raw_stream_inspectors(
    bytes: &[u8],
    framing: &mut BodyFraming,
    sse_inspector: &mut Option<RawSseInspector>,
    json_probe: &mut Option<JsonErrorEnvelopeProbe>,
    route_observer: OpenAiRouteObserver<'_>,
) {
    framing.feed(bytes, |entity| {
        if let Some(inspector) = sse_inspector.as_mut() {
            inspector.feed(entity, || {
                route_observer.inference_observation_first_output();
            });
        }
        if let Some(probe) = json_probe.as_mut() {
            probe.feed(entity);
        }
    });
}

pub(super) async fn copy_unbounded_response_body<R: AsyncRead + Unpin>(
    reader: &mut R,
    tcp_stream: &mut ClientStream,
    content_type: Option<&str>,
    mut framing: BodyFraming,
    initial_body: &[u8],
    route_observer: OpenAiRouteObserver<'_>,
) -> std::result::Result<UnboundedBodyCopyOutcome, RelayIoError> {
    let mut sse_inspector =
        is_event_stream_content_type(content_type).then(RawSseInspector::default);
    // Only a body that can be an error envelope is copied for inspection: a
    // binary body (audio, an image) is relayed without retaining anything.
    let mut json_probe = (sse_inspector.is_none() && content_type_may_be_json(content_type))
        .then(JsonErrorEnvelopeProbe::default);
    if !initial_body.is_empty() {
        feed_raw_stream_inspectors(
            initial_body,
            &mut framing,
            &mut sse_inspector,
            &mut json_probe,
            route_observer,
        );
    }
    let mut buf = [0u8; 8192];
    loop {
        let n = match reader.read(&mut buf).await {
            Ok(n) => n,
            // The body had already reached the end that its framing announced.
            Err(_) if !framing.is_cut(true) => break,
            Err(err) => return Err(RelayIoError::UpstreamRead(err)),
        };
        if n == 0 {
            break;
        }
        tcp_stream
            .write_all(&buf[..n])
            .await
            .map_err(RelayIoError::DownstreamWrite)?;
        feed_raw_stream_inspectors(
            &buf[..n],
            &mut framing,
            &mut sse_inspector,
            &mut json_probe,
            route_observer,
        );
    }
    let sse_outcome = sse_inspector
        .map(RawSseInspector::finish)
        .unwrap_or_default();
    Ok(UnboundedBodyCopyOutcome {
        usage: sse_outcome.usage,
        output_digests: sse_outcome.output_digests,
        saw_error: sse_outcome.saw_error,
        saw_done: sse_outcome.saw_done,
        body_cut: framing.is_cut(false),
        json_probe,
    })
}

pub(in crate::network::openai::response) struct RelayAttemptContext<'a> {
    pub(in crate::network::openai::response) request_id: RequestId,
    pub(in crate::network::openai::response) disconnect_message: &'a str,
    pub(in crate::network::openai::response) commit_message: &'a str,
    pub(in crate::network::openai::response) served_by: Option<&'a str>,
    pub(in crate::network::openai::response) route_observer: OpenAiRouteObserver<'a>,
    pub(in crate::network::openai::response) require_sse_done: bool,
    pub(in crate::network::openai::response) responses_turn:
        Option<&'a std::sync::Arc<skippy_inference_api::responses::ResponsesTurn>>,
}

/// Relay one probed upstream response through the adapter, error, or success path.
#[allow(clippy::too_many_arguments)]
pub(in crate::network::openai::response) async fn relay_probed_response<R: AsyncRead + Unpin>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    request_id: RequestId,
    retry_policy: ResponseRetryPolicy,
    response_adapter: ResponseAdapter,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    require_sse_done: bool,
    responses_turn: Option<&std::sync::Arc<skippy_inference_api::responses::ResponsesTurn>>,
) -> Result<RouteAttemptResult> {
    if let Some(result) = relay_adapted_response(
        tcp_stream,
        reader,
        probe.clone(),
        request_id,
        retry_policy,
        response_adapter,
        served_by,
        route_observer,
        responses_turn,
    )
    .await?
    {
        return Ok(result);
    }

    if let Some(result) = super::common::retry_before_relay(&probe, retry_policy) {
        return Ok(result);
    }
    if !(200..300).contains(&probe.status_code) {
        if tcp_stream.is_anthropic() {
            return relay_translated_messages_json(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
            )
            .await;
        }
        return relay_error_response(
            tcp_stream,
            reader,
            probe,
            served_by,
            route_observer,
            request_id,
        )
        .await;
    }

    let parsed = try_parse_response_headers(&probe.buffered)?
        .ok_or_else(|| anyhow!("incomplete HTTP response"))?;
    relay_success_response_with_sse_done(
        tcp_stream,
        reader,
        probe,
        parsed,
        retry_policy,
        served_by,
        route_observer,
        request_id,
        require_sse_done,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn relay_adapted_response<R: AsyncRead + Unpin>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    request_id: RequestId,
    retry_policy: ResponseRetryPolicy,
    response_adapter: ResponseAdapter,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    responses_turn: Option<&std::sync::Arc<skippy_inference_api::responses::ResponsesTurn>>,
) -> Result<Option<RouteAttemptResult>> {
    match response_adapter {
        ResponseAdapter::AnthropicMessagesJson => Ok(Some(
            relay_translated_messages_json(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
            )
            .await?,
        )),
        ResponseAdapter::AnthropicMessagesStream => Ok(Some(
            relay_translated_messages_stream(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
            )
            .await?,
        )),
        ResponseAdapter::OpenAiChatCompletionsJson => Ok(Some(
            relay_normalized_chat_completion_json(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
            )
            .await?,
        )),
        ResponseAdapter::OpenAiChatCompletionsStream => Ok(Some(
            relay_normalized_chat_completion_stream(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
            )
            .await?,
        )),
        ResponseAdapter::OpenAiResponsesJson => Ok(Some(
            relay_translated_responses_json(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
                responses_turn.map(std::sync::Arc::as_ref),
            )
            .await?,
        )),
        ResponseAdapter::OpenAiResponsesStream => Ok(Some(
            relay_translated_responses_stream(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
                responses_turn.cloned(),
            )
            .await?,
        )),
        ResponseAdapter::None => Ok(None),
    }
}

pub(in crate::network::openai::response) async fn relay_attempted_response<R: AsyncRead + Unpin>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    context: RelayAttemptContext<'_>,
    retry_policy: ResponseRetryPolicy,
    response_adapter: ResponseAdapter,
) -> RouteAttemptResult {
    let status_code = probe.status_code;
    match relay_probed_response(
        tcp_stream,
        reader,
        probe,
        context.request_id,
        retry_policy,
        response_adapter,
        context.served_by,
        context.route_observer,
        context.require_sse_done,
        context.responses_turn,
    )
    .await
    {
        Ok(result) => result,
        Err(err) => {
            let result = map_relay_attempt_error(status_code, &context, response_adapter, err);
            if matches!(result, RouteAttemptResult::CommittedStreamFailure { .. }) {
                // Dropped unfinished, the stream would read as cancelled by the client.
                tcp_stream.record_exchange_outcome("transport_error");
                tcp_stream.finish_wire_bytes(
                    skippy_inference_api::wire_bytes::WireBytesIncomplete::TransportError,
                );
            }
            result
        }
    }
}

fn map_relay_attempt_error(
    status_code: u16,
    context: &RelayAttemptContext<'_>,
    response_adapter: ResponseAdapter,
    err: anyhow::Error,
) -> RouteAttemptResult {
    if is_streaming_response_adapter(response_adapter) {
        if is_client_disconnect_error(&err) {
            context.route_observer.stream_cancelled();
        } else {
            context.route_observer.stream_error("stream_relay_failed");
        }
    }
    if is_client_disconnect_error(&err) {
        tracing::info!("{}", context.disconnect_message);
        return RouteAttemptResult::ClientDisconnected;
    }
    tracing::debug!("{}: {err}", context.commit_message);
    // Buffered adapters validate and translate the whole body before writing
    // a response head, so a failure before the client write is safe to retry
    // and cannot be called delivered. A failed client write may have sent the
    // head already: that attempt is committed.
    if is_buffered_response_adapter(response_adapter)
        && !super::common::is_downstream_write_error(&err)
    {
        return RouteAttemptResult::RetryableUnavailable;
    }
    RouteAttemptResult::CommittedStreamFailure {
        status_code: if is_streaming_response_adapter(response_adapter) {
            200
        } else {
            status_code
        },
        cause: CommittedStreamFailureCause::Truncated,
    }
}

const fn is_buffered_response_adapter(response_adapter: ResponseAdapter) -> bool {
    matches!(
        response_adapter,
        ResponseAdapter::OpenAiChatCompletionsJson
            | ResponseAdapter::OpenAiResponsesJson
            | ResponseAdapter::AnthropicMessagesJson
    )
}

const fn is_streaming_response_adapter(response_adapter: ResponseAdapter) -> bool {
    matches!(
        response_adapter,
        ResponseAdapter::OpenAiChatCompletionsStream
            | ResponseAdapter::OpenAiResponsesStream
            | ResponseAdapter::AnthropicMessagesStream
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::inference_observation::hub::ObservationHub;
    use crate::plugin::inference_observation::plugin_endpoint::PluginExecutionObservation;
    use mesh_llm_plugin::proto::inference_observation_event::Kind;
    use std::sync::Arc;
    use tokio::net::{TcpListener, TcpStream};

    #[test]
    fn only_json_or_untyped_bodies_are_inspected() {
        for json in [
            None,
            Some("application/json"),
            Some("application/json; charset=utf-8"),
            Some("application/problem+json"),
            Some("Application/JSON"),
        ] {
            assert!(content_type_may_be_json(json), "{json:?}");
        }
        for other in [
            Some("audio/mpeg"),
            Some("image/png"),
            Some("application/octet-stream"),
            Some("text/plain"),
        ] {
            assert!(!content_type_may_be_json(other), "{other:?}");
        }
    }

    #[test]
    fn json_error_envelope_probe_skips_a_body_over_the_bound() {
        let mut probe = JsonErrorEnvelopeProbe::default();
        probe.feed(br#"{"error":"failed","pad":""#);
        probe.feed(&vec![b'x'; MAX_ERROR_ENVELOPE_INSPECT_BYTES]);
        probe.feed(br#""}"#);
        assert!(
            !probe.finish(),
            "an over-bound body is relayed, not classed"
        );

        let mut probe = JsonErrorEnvelopeProbe::default();
        probe.feed(br#"{"error":"fai"#);
        probe.feed(br#"led"}"#);
        assert!(probe.finish(), "an error envelope split across chunks");
    }

    async fn run_copy_case(
        content_type: Option<&str>,
        initial_body: &[u8],
        remaining: &[u8],
    ) -> (Vec<u8>, bool, Option<TokenUsage>) {
        let hub = Arc::new(ObservationHub::new());
        let (sub, _, _) = hub.subscribe();
        let obs = PluginExecutionObservation::start(
            hub.clone(),
            Some("dev/echo"),
            "/v1/completions",
            true,
        )
        .expect("start streaming observation");
        let observer =
            OpenAiRouteObserver::default().with_optional_inference_observation(Some(&obs));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let reader_task = tokio::spawn(async move {
            let mut client = TcpStream::connect(addr).await.unwrap();
            let mut received = Vec::new();
            client.read_to_end(&mut received).await.unwrap();
            received
        });
        let (server_stream, _) = listener.accept().await.unwrap();
        let mut client_stream = ClientStream::from(server_stream);
        let mut cursor = std::io::Cursor::new(remaining.to_vec());

        let outcome = copy_unbounded_response_body(
            &mut cursor,
            &mut client_stream,
            content_type,
            BodyFraming::new(false, None),
            initial_body,
            observer,
        )
        .await
        .unwrap();
        let _ = client_stream.shutdown().await;
        drop(client_stream);
        obs.complete(outcome.usage.as_ref());

        let received = reader_task.await.unwrap();
        let drained = hub.drain(sub, usize::MAX).unwrap();
        let saw_first_output = drained
            .events
            .iter()
            .any(|e| matches!(e.kind.as_ref(), Some(Kind::FirstOutput(_))));
        (received, saw_first_output, outcome.usage)
    }

    #[tokio::test]
    async fn copy_unbounded_response_body_signals_first_output_only_for_generated_sse() {
        let payload = b"data: {\"choices\":[{\"text\":\"hi\"}]}\n\n";
        let (rx, first, _) =
            run_copy_case(Some("text/event-stream"), b"data: {}\n\n", payload).await;
        assert_eq!(rx, payload);
        assert!(first, "SSE with initial_body must signal first_output");

        let (rx, first, _) =
            run_copy_case(Some("text/event-stream; charset=utf-8"), b"", payload).await;
        assert_eq!(rx, payload);
        assert!(first, "SSE first chunk read must signal first_output");

        let (rx, first, _) = run_copy_case(Some("text/event-stream"), b"", b"").await;
        assert!(rx.is_empty());
        assert!(!first, "empty SSE EOF must not signal first_output");

        let (rx, first, _) = run_copy_case(Some("application/octet-stream"), b"", payload).await;
        assert_eq!(rx, payload);
        assert!(!first, "non-SSE body must not signal first_output");

        let (rx, first, _) =
            run_copy_case(Some("text/event-stream"), b": keep-alive\n\n", b"").await;
        assert!(rx.is_empty());
        assert!(
            !first,
            "SSE keep-alive comment must not signal first_output"
        );
    }

    #[tokio::test]
    async fn adapted_stream_upstream_reset_reports_failed_not_dropped() {
        use std::pin::Pin;
        use std::task::{Context, Poll};

        struct ResetAfterPartialReader {
            sent_first: bool,
        }
        impl tokio::io::AsyncRead for ResetAfterPartialReader {
            fn poll_read(
                mut self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
                buf: &mut tokio::io::ReadBuf<'_>,
            ) -> Poll<std::io::Result<()>> {
                if !self.sent_first {
                    self.sent_first = true;
                    buf.put_slice(
                        b"data: {\"id\":\"chatcmpl-r\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
                    );
                    return Poll::Ready(Ok(()));
                }
                Poll::Ready(Err(std::io::Error::new(
                    std::io::ErrorKind::ConnectionReset,
                    "backend connection reset",
                )))
            }
        }

        for adapter in [
            ResponseAdapter::OpenAiChatCompletionsStream,
            ResponseAdapter::OpenAiResponsesStream,
            ResponseAdapter::AnthropicMessagesStream,
        ] {
            let hub = Arc::new(ObservationHub::new());
            let (sub, _, _) = hub.subscribe();
            let obs = PluginExecutionObservation::start(
                hub.clone(),
                Some("dev/echo"),
                "/v1/chat/completions",
                true,
            )
            .expect("start observation");
            let observer =
                OpenAiRouteObserver::default().with_optional_inference_observation(Some(&obs));

            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let client_task = tokio::spawn(async move {
                let mut client = TcpStream::connect(addr).await.unwrap();
                let mut buf = Vec::new();
                let _ = client.read_to_end(&mut buf).await;
                buf
            });
            let (server_stream, _) = listener.accept().await.unwrap();
            let mut client_stream = ClientStream::from(server_stream);
            let header = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            let probe = ResponseProbe {
                buffered: header.to_vec(),
                header_end: header.len(),
                status_code: 200,
                retryable_context_overflow: false,
            };
            let mut upstream = ResetAfterPartialReader { sent_first: false };
            let result = relay_attempted_response(
                &mut client_stream,
                &mut upstream,
                probe,
                RelayAttemptContext {
                    request_id: RequestId::new(),
                    disconnect_message: "client disconnected",
                    commit_message: "stream commit failed",
                    served_by: None,
                    route_observer: observer,
                    require_sse_done: false,
                    responses_turn: None,
                },
                ResponseRetryPolicy::next_target_available(false),
                adapter,
            )
            .await;
            drop(client_stream);
            let _ = client_task.await;

            assert_eq!(
                result,
                RouteAttemptResult::CommittedStreamFailure {
                    status_code: 200,
                    cause: CommittedStreamFailureCause::Truncated,
                },
                "upstream reset on {adapter:?} must report CommittedStreamFailure, not ClientDisconnected"
            );
            match result {
                RouteAttemptResult::ClientDisconnected => obs.dropped(),
                _ => obs.fail(),
            }
            let drained = hub.drain(sub, usize::MAX).unwrap();
            let ended = drained.events.iter().find_map(|e| match e.kind.as_ref() {
                Some(Kind::Ended(end)) => Some(end.outcome()),
                _ => None,
            });
            assert_eq!(
                ended,
                Some(mesh_llm_plugin::proto::InferenceExecutionOutcome::Failed),
                "upstream reset on {adapter:?} must end observation as Failed"
            );
        }
    }

    #[tokio::test]
    async fn invalid_buffered_responses_json_is_retryable_not_delivered() {
        let header =
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 1\r\n\r\n";
        let mut buffered = header.to_vec();
        buffered.push(b'{');
        let mut client = ClientStream::null();
        let mut reader = std::io::Cursor::new(Vec::<u8>::new());
        let result = relay_attempted_response(
            &mut client,
            &mut reader,
            ResponseProbe {
                buffered,
                header_end: header.len(),
                status_code: 200,
                retryable_context_overflow: false,
            },
            RelayAttemptContext {
                request_id: RequestId::new(),
                disconnect_message: "test disconnect",
                commit_message: "test failure",
                served_by: None,
                route_observer: OpenAiRouteObserver::default(),
                require_sse_done: false,
                responses_turn: None,
            },
            ResponseRetryPolicy::next_target_available(false),
            ResponseAdapter::OpenAiResponsesJson,
        )
        .await;
        assert!(matches!(result, RouteAttemptResult::RetryableUnavailable));
    }

    #[tokio::test]
    async fn invalid_buffered_compaction_is_retryable_before_commit_not_delivered() {
        let body = br#"{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let mut request = serde_json::json!({"model":"m","input":"remember"});
        let turn = std::sync::Arc::new(
            skippy_inference_api::responses::ResponsesTurn::prepare_compact(
                &mut request,
                skippy_inference_api::responses::ResponseContinuation::disabled(),
            )
            .unwrap(),
        );
        let mut client = ClientStream::null();
        let mut reader = std::io::Cursor::new(body.to_vec());
        let result = relay_attempted_response(
            &mut client,
            &mut reader,
            ResponseProbe {
                buffered: header.as_bytes().to_vec(),
                header_end: header.len(),
                status_code: 200,
                retryable_context_overflow: false,
            },
            RelayAttemptContext {
                request_id: RequestId::new(),
                disconnect_message: "test disconnect",
                commit_message: "test failure",
                served_by: None,
                route_observer: OpenAiRouteObserver::default(),
                require_sse_done: false,
                responses_turn: Some(&turn),
            },
            ResponseRetryPolicy::next_target_available(false),
            ResponseAdapter::OpenAiResponsesJson,
        )
        .await;
        assert!(matches!(result, RouteAttemptResult::RetryableUnavailable));
    }

    #[test]
    fn a_failed_client_write_on_a_buffered_adapter_is_committed_not_retried() {
        let context = RelayAttemptContext {
            request_id: RequestId::new(),
            disconnect_message: "test disconnect",
            commit_message: "test failure",
            served_by: None,
            route_observer: OpenAiRouteObserver::default(),
            require_sse_done: false,
            responses_turn: None,
        };
        let write_failed = || {
            anyhow::Error::new(super::super::common::RelayIoError::DownstreamWrite(
                std::io::Error::from(std::io::ErrorKind::TimedOut),
            ))
        };
        for adapter in [
            ResponseAdapter::OpenAiChatCompletionsJson,
            ResponseAdapter::OpenAiResponsesJson,
            ResponseAdapter::AnthropicMessagesJson,
        ] {
            let result = map_relay_attempt_error(200, &context, adapter, write_failed());
            assert!(
                matches!(result, RouteAttemptResult::CommittedStreamFailure { .. }),
                "{adapter:?}"
            );
        }
    }
}
