//! Client-facing chat SSE normalization. Billing watermarks remain on the peer transport.
use super::normalized_stream_completion::finish_normalized_chat_stream;
use super::*;
#[path = "normalized_chat_sse.rs"]
mod sse;
use crate::network::openai::response::delivered_count::DeliveredCount;
use crate::network::openai::response::stream_resume;
use serde_json::Value;
use sse::ChatFrames;

fn observe_output_progress(observer: OpenAiRouteObserver<'_>, errored: bool, first: &mut bool) {
    if errored {
        return;
    }
    if *first {
        observer.stream_chunk();
    } else {
        observer.stream_first_token();
        *first = true;
    }
}

fn hold_usage_frame(data: &str, pending: &mut Option<String>) -> bool {
    let usage_only = serde_json::from_str::<serde_json::Value>(data).is_ok_and(|value| {
        value
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .is_some_and(Vec::is_empty)
            && value.get("usage").is_some_and(serde_json::Value::is_object)
            && value["error"].is_null()
    });
    // A usage-only frame between deltas is a billing watermark, not the
    // terminal usage frame OpenAI clients expect. Keep only a trailing one.
    // Without final backend totals, this remains the last partial watermark.
    if usage_only {
        *pending = Some(data.to_owned());
    } else if !data.is_empty() && !is_finish_frame(data) {
        *pending = None;
    }
    usage_only
}

fn is_finish_frame(data: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(data).is_ok_and(|value| {
        value
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|choices| {
                !choices.is_empty()
                    && choices.iter().all(|choice| {
                        choice
                            .get("finish_reason")
                            .is_some_and(serde_json::Value::is_string)
                    })
            })
    })
}

async fn flush_pending_usage(
    client: &mut ClientStream,
    capture: &mut Option<OpenAiStreamArtifactCapture>,
    pending: &mut Option<String>,
) -> Result<()> {
    if let Some(data) = pending.take() {
        write_captured_sse_event(client, capture, None, &data).await?;
    }
    Ok(())
}

type StreamIdentity = (Option<Value>, Option<Value>, Option<Value>);

/// Whether a continuation attempt can write into the caller's open stream:
/// only a successful event stream can, never an error or a plain body. Its
/// first output is checked again before any of it is relayed (see
/// [`stream_resume::continuation_opens_new_turn`]).
fn begin_continuation_relay(probe: &ResponseProbe) -> bool {
    let streams = try_parse_response_headers(&probe.buffered)
        .ok()
        .flatten()
        .is_some_and(|parsed| response_is_event_stream(&parsed));
    (200..300).contains(&probe.status_code) && streams
}

/// While a continuation is `pending`, check its frame: `true` when its first
/// output opens a new turn, so nothing of it may reach the caller; plain
/// text commits it (`pending` turns false). Frames without output wait.
fn continuation_refused(pending: &mut bool, normalized: &str) -> bool {
    if !*pending {
        return false;
    }
    match stream_resume::continuation_opens_new_turn(normalized) {
        Some(true) => {
            tracing::info!(
                "openai continuation target opened a new turn instead of continuing the delivered text; not relayed"
            );
            true
        }
        Some(false) => {
            stream_resume::finish_continuation();
            *pending = false;
            false
        }
        None => false,
    }
}

/// What a continuation attempt that is not a continuation returns. A 5xx is
/// the target failing, so the next target may still continue the stream.
/// Anything else is an answer that is not a continuation: the target is
/// healthy, and the next one would be asked for the same thing, so the
/// resume stops here and the caller's stream ends incomplete.
fn unconfirmed_continuation_result(status_code: u16) -> RouteAttemptResult {
    if (500..600).contains(&status_code) {
        RouteAttemptResult::RetryableUnavailable
    } else {
        RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
        }
    }
}

/// Note the first chunk's identity and count the output it carried.
fn track_stream_identity(
    chunk: &Value,
    identity: &mut Option<StreamIdentity>,
    delivered: &mut DeliveredCount,
) {
    if identity.is_none() && chunk.get("choices").is_some() {
        *identity = Some((
            chunk.get("id").cloned(),
            chunk.get("created").cloned(),
            chunk.get("model").cloned(),
        ));
    }
    delivered.observe(chunk);
}

/// Fold one client-facing frame into the assembly, parsing it once, and,
/// when the stream may be resumed (`tracking`), note its identity and count
/// its output too.
fn ingest_frame(
    normalized: &str,
    assembly: &mut StreamedChatAssembly,
    tracking: Option<(&mut Option<StreamIdentity>, &mut DeliveredCount)>,
) {
    let Ok(chunk) = serde_json::from_str::<Value>(normalized) else {
        return;
    };
    assembly.ingest_value(&chunk);
    if let Some((identity, delivered)) = tracking {
        track_stream_identity(&chunk, identity, delivered);
    }
}

/// The frame as the caller gets it: unchanged, or rewritten into the stream
/// it continues; `None` drops it.
fn continue_chunk(
    normalized: String,
    continuation: Option<&stream_resume::StreamContinuation>,
) -> Option<String> {
    match continuation {
        Some(continuation) => stream_resume::rewrite_continuation_chunk(&normalized, continuation),
        None => Some(normalized),
    }
}

/// Read the next upstream bytes. When another target can resume this stream
/// (`resumable`), a broken read counts as an early end (0), as a lost QUIC
/// connection or a reset stream reaches the relay. Silence never does: a
/// slow host keeps its stream. A stream that cannot be handed over (nothing
/// delivered yet, a spent output cap, a finished choice, resume off) keeps
/// its read errors, so the caller sees the real failure instead of an early
/// end nothing could have continued.
async fn read_resumable<R: AsyncRead + Unpin>(
    reader: &mut R,
    chunk: &mut [u8],
    resumable: bool,
) -> Result<usize> {
    match reader.read(chunk).await {
        Ok(n) => Ok(n),
        Err(_) if resumable => Ok(0),
        Err(error) => {
            Err(crate::network::openai::response::common::RelayIoError::UpstreamRead(error).into())
        }
    }
}

/// A broken read after the backend's error only ends the stream: the client has
/// that error, and nothing resumes a failed stream.
fn end_after_error(
    read: Result<usize>,
    upstream_error_seen: bool,
    read_failed: &mut bool,
) -> Result<usize> {
    *read_failed = upstream_error_seen && read.is_err();
    if *read_failed { Ok(0) } else { read }
}

async fn handle_stream_read(
    read: Result<usize>,
    upstream_error_seen: bool,
    read_failed: &mut bool,
    assembly: &StreamedChatAssembly,
    tcp_stream: &mut ClientStream,
    response_capture: &mut Option<crate::logging::OpenAiStreamArtifactCapture>,
) -> Result<usize> {
    let result = end_after_error(read, upstream_error_seen, read_failed);
    if result.is_err() && (!assembly.finished || assembly.multi_choice) {
        super::close_incomplete_chat(tcp_stream, response_capture).await;
    }
    result
}

/// Whether this attempt's stream can still be handed to another target:
/// resume is on, no choice has finished, the caller already received
/// content, and the request's output budget is established. The budget
/// needs a count the backend stated for all delivered content; frame
/// counting is a lower bound, and a lower bound cannot prove budget
/// remains, so a capped request without a stated count is not handed over.
/// Only a stream that can be may convert a broken read into an early end;
/// any other keeps its read errors so the failure stays visible.
fn can_hand_off_stream(assembly: &StreamedChatAssembly, delivered: &DeliveredCount) -> bool {
    stream_resume::allowed()
        && assembly.resumable()
        && !assembly.content().is_empty()
        && stream_resume::budget_left_after_reliable(delivered.covering_tokens())
}

/// With another target left and content already sent, hand what the caller
/// received to the route loop, which continues the stream elsewhere.
fn hold_for_resume(
    assembly: &StreamedChatAssembly,
    identity: Option<StreamIdentity>,
    delivered: DeliveredCount,
) -> bool {
    if !can_hand_off_stream(assembly, &delivered) {
        return false;
    }
    let completion_tokens = delivered.tokens();
    let (id, created, model) = identity.unwrap_or_default();
    stream_resume::record_delivered(stream_resume::DeliveredStream {
        content: assembly.content().to_string(),
        completion_tokens,
        id,
        created,
        model,
    });
    true
}

/// Send the response head and start the capture, unless this attempt
/// continues a stream the caller already has open.
async fn open_client_stream(
    tcp_stream: &mut ClientStream,
    header: &str,
    continues_open_stream: bool,
    route_observer: OpenAiRouteObserver<'_>,
) -> Result<Option<crate::logging::OpenAiStreamArtifactCapture>> {
    if continues_open_stream {
        return Ok(None);
    }
    tcp_stream
        .write_all(header.as_bytes())
        .await
        .map_err(crate::network::openai::response::common::RelayIoError::DownstreamWrite)?;
    let capture = route_observer.begin_stream_response_capture();
    route_observer.stream_started(None);
    Ok(capture)
}

/// Build the synthetic 200 header, open the caller's stream for the relayed
/// events, and pick the response artifact capture: a continuation writes into
/// the caller's already open stream, so it inherits the capture stashed when
/// that stream was held for resume; a fresh attempt keeps the one it opened.
async fn open_relayed_stream(
    tcp_stream: &mut ClientStream,
    parsed: &crate::network::openai::response::probe::ParsedResponseHeaders,
    served_by: Option<&str>,
    request_id: RequestId,
    continuing: bool,
    route_observer: OpenAiRouteObserver<'_>,
) -> Result<Option<crate::logging::OpenAiStreamArtifactCapture>> {
    let mut header = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\n",
    );
    parsed.served_model.append_to(&mut header);
    append_mesh_served_by_header(&mut header, served_by);
    append_mesh_request_id_header(&mut header, request_id);
    header.push_str("Connection: close\r\n\r\n");
    let capture = open_client_stream(tcp_stream, &header, continuing, route_observer).await?;
    Ok(if continuing {
        stream_resume::take_response_capture()
    } else {
        capture
    })
}

/// The assembly a streaming attempt starts from: a continuation's digest must
/// cover what the caller received from the lost host too, not only this
/// attempt's output.
fn initial_assembly(
    continuation: Option<&stream_resume::StreamContinuation>,
) -> StreamedChatAssembly {
    match continuation {
        Some(continuation) => StreamedChatAssembly::continuing(&continuation.delivered_content),
        None => StreamedChatAssembly::default(),
    }
}

/// Relay a streaming chat-completions upstream response, normalizing tool-call ids.
pub(in crate::network::openai::response) async fn relay_normalized_chat_completion_stream<
    R: AsyncRead + Unpin,
>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    retry_policy: ResponseRetryPolicy,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    request_id: RequestId,
) -> Result<RouteAttemptResult> {
    if let Some(result) =
        crate::network::openai::response::common::retry_before_relay(&probe, retry_policy)
    {
        return Ok(result);
    }

    // A continuation writes into the caller's already open stream, so it can
    // neither relay an error response nor a non-stream body into it.
    let continuation = stream_resume::continuation();
    if continuation.is_some() && !begin_continuation_relay(&probe) {
        return Ok(unconfirmed_continuation_result(probe.status_code));
    }

    if !(200..300).contains(&probe.status_code) {
        route_observer.stream_error("upstream_status");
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
    if !response_is_event_stream(&parsed) {
        return relay_success_response(
            tcp_stream,
            reader,
            probe,
            parsed,
            retry_policy,
            served_by,
            route_observer,
            request_id,
        )
        .await;
    }

    let mut frames = ChatFrames::new(parsed.chunked, parsed.content_length);
    frames.feed(&probe.buffered[parsed.header_end..]);
    let mut read_failed = false;
    let mut state = ChatStreamNormalizationState::default();
    let mut assembly = initial_assembly(continuation.as_ref());
    let mut observed_usage = None;
    let mut pending_usage = None;
    let mut observed_cache_cost = None;
    let mut response_capture = open_relayed_stream(
        tcp_stream,
        &parsed,
        served_by,
        request_id,
        continuation.is_some(),
        route_observer,
    )
    .await?;
    let mut identity: Option<StreamIdentity> = None;
    let mut delivered = DeliveredCount::default();
    // Resume settings hold for the whole request: read them once. A stream
    // that can never be handed over skips the per-frame resume tracking.
    let resume_tracked = stream_resume::allowed();
    // A continuation commits once its first output proves it continues the
    // delivered text; until then nothing of it reaches the caller.
    let mut continuation_pending = continuation.is_some();

    let mut done_seen = false;
    let mut first_chunk_seen = false;
    let mut upstream_error_seen = false;
    loop {
        while let Some(data) = frames.next_data()? {
            if data == "[DONE]" {
                done_seen = true;
                flush_pending_usage(tcp_stream, &mut response_capture, &mut pending_usage).await?;
                write_captured_sse_event(tcp_stream, &mut response_capture, None, "[DONE]").await?;
                break;
            }

            if !upstream_error_seen && sse_data_frame_is_openai_error(&data) {
                // The upstream backend frames failures as OpenAI error bodies
                // inside a 200 stream. Relay the frame untouched, but do not
                // let it count as stream progress or terminal success.
                upstream_error_seen = true;
                flush_pending_usage(tcp_stream, &mut response_capture, &mut pending_usage).await?;
            }
            let normalized = state.normalize_data(&data);
            ingest_frame(
                &normalized,
                &mut assembly,
                resume_tracked.then_some((&mut identity, &mut delivered)),
            );
            let normalized = stream_resume::without_requested_count(normalized);
            // Keep the latest usage report and the first advertised cache cost.
            observed_usage =
                parse_token_usage_from_json_body(normalized.as_bytes()).or(observed_usage);
            observed_cache_cost =
                observed_cache_cost.or_else(|| parse_cache_cost_from_json_body(data.as_bytes()));
            let Some(normalized) = continue_chunk(normalized, continuation.as_ref()) else {
                continue;
            };
            if continuation_refused(&mut continuation_pending, &normalized) {
                stream_resume::stash_response_capture(response_capture.take());
                return Ok(unconfirmed_continuation_result(probe.status_code));
            }
            if hold_usage_frame(&normalized, &mut pending_usage) {
                continue;
            }
            write_captured_sse_event(tcp_stream, &mut response_capture, None, &normalized).await?;
            observe_output_progress(route_observer, upstream_error_seen, &mut first_chunk_seen);
        }

        if done_seen {
            break;
        }

        let mut chunk = [0u8; 8192];
        let resumable = !upstream_error_seen && can_hand_off_stream(&assembly, &delivered);
        let read = read_resumable(reader, &mut chunk, resumable).await;
        let n = handle_stream_read(
            read,
            upstream_error_seen,
            &mut read_failed,
            &assembly,
            tcp_stream,
            &mut response_capture,
        )
        .await?;
        if n == 0 {
            break;
        }
        frames.feed(&chunk[..n]);
    }

    // Truncated with another target left: keep the caller's stream open and
    // hand what it received to the route loop, which continues it elsewhere.
    // No parent stream_error here: the continuation attempt completes the
    // same lifecycle, and a stream_error would reject its StreamCompleted
    // event. The transport emits the parent stream error only when no
    // continuation commits (the exhaustion and admission-rejection close
    // paths).
    // A continuation that ended before any output commits as it is.
    stream_resume::finish_continuation();
    if !done_seen && !upstream_error_seen && hold_for_resume(&assembly, identity, delivered) {
        // Keep the response artifact capture so the stitched answer the
        // continuation produces completes it instead of recording the whole
        // response as never assembled.
        stream_resume::stash_response_capture(response_capture.take());
        return Ok(RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::Truncated,
        });
    }

    flush_pending_usage(tcp_stream, &mut response_capture, &mut pending_usage).await?;
    finish_normalized_chat_stream(
        tcp_stream,
        route_observer,
        (done_seen, upstream_error_seen, frames.is_cut(read_failed)),
        response_capture,
        &assembly,
        observed_usage,
        observed_cache_cost,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::{
        LoggingService, OpenAiLifecycleAttachment, RawMeshLifecycleOwners, RawMeshRequestLifecycle,
    };
    use crate::network::openai::request_normalize::ResponseAdapter;
    use crate::network::openai::response::common::RelayIoError;
    use crate::network::openai::response::stream_resume::with_stream_resume;
    use mesh_llm_events::logging::events::LifecycleEvent;
    use serde_json::json;
    use std::sync::Arc;

    fn frames(watermarks: bool) -> String {
        let mut events = vec![
            json!({"id":"c1","object":"chat.completion.chunk","model":"test","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"shell","arguments":"{"}}]},"finish_reason":null}]}),
        ];
        if watermarks {
            events.push(json!({"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":1,"total_tokens":1}}));
        }
        events.push(json!({"id":"c1","object":"chat.completion.chunk","model":"test","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"command\":\"ls\"}"}}]},"finish_reason":null}]}));
        if watermarks {
            events.push(json!({"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":4,"total_tokens":4}}));
        }
        events.push(json!({"id":"c1","object":"chat.completion.chunk","model":"test","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}));
        events.push(json!({"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":4,"total_tokens":16,"prompt_tokens_details":{"cached_tokens":8}}}));
        events
            .into_iter()
            .map(|v| format!("data: {v}\n\n"))
            .collect::<String>()
            + "data: [DONE]\n\n"
    }

    async fn relay(body: String, request_id: RequestId) -> (String, Result<RouteAttemptResult>) {
        let header =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut client = ClientStream::from(socket);
            let mut reader = std::io::Cursor::new(body.into_bytes());
            relay_normalized_chat_completion_stream(
                &mut client,
                &mut reader,
                ResponseProbe {
                    buffered: header.to_vec(),
                    header_end: header.len(),
                    status_code: 200,
                    retryable_context_overflow: false,
                },
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                request_id,
            )
            .await
        });
        let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut bytes = Vec::new();
        socket.read_to_end(&mut bytes).await.unwrap();
        (String::from_utf8(bytes).unwrap(), task.await.unwrap())
    }

    #[tokio::test]
    async fn billing_watermarks_do_not_interrupt_tool_arguments() {
        // One request id for both runs: the wire comparison below is
        // byte-for-byte, and every response head echoes the canonical id.
        let request_id = RequestId::new();
        let (paid, paid_result) = relay(frames(true), request_id).await;
        let (free, free_result) = relay(frames(false), request_id).await;
        assert_eq!(paid, free);
        assert_eq!(paid.matches("\"usage\"").count(), 1);
        let RouteAttemptResult::Delivered {
            usage,
            output_digests,
            ..
        } = paid_result.unwrap()
        else {
            panic!("paid stream not delivered")
        };
        let RouteAttemptResult::Delivered {
            usage: free_usage,
            output_digests: free_digests,
            ..
        } = free_result.unwrap()
        else {
            panic!("free stream not delivered")
        };
        assert_eq!(usage, free_usage);
        assert_eq!(usage.unwrap().completion_tokens, Some(4));
        assert_eq!(output_digests, free_digests);
        assert!(
            paid.find("\"finish_reason\":\"tool_calls\"").unwrap()
                < paid.find("\"usage\"").unwrap()
        );
        assert!(paid.find("\"usage\"").unwrap() < paid.find("[DONE]").unwrap());
    }

    #[tokio::test]
    async fn billing_watermarks_with_a_null_error_do_not_reach_the_client() {
        let body = frames(true).replace("\"usage\":", "\"error\":null,\"usage\":");
        let (wire, _) = relay(body, RequestId::new()).await;
        assert_eq!(wire.matches("\"usage\"").count(), 1, "{wire}");
    }

    #[tokio::test]
    async fn usage_precedes_upstream_error_without_hiding_error() {
        let usage = json!({"choices":[],"usage":{"completion_tokens":2}});
        let error = json!({"error":{"message":"generation failed","type":"backend_error"}});
        let (wire, _) = relay(
            format!("data: {usage}\n\ndata: {error}\n\ndata: [DONE]\n\n"),
            RequestId::new(),
        )
        .await;
        assert!(
            wire.find("\"completion_tokens\":2").unwrap() < wire.find("generation failed").unwrap()
        );
    }

    #[tokio::test]
    async fn eof_flushes_usage_but_remains_truncated() {
        let body = frames(true).replace("data: [DONE]\n\n", "");
        let (wire, result) = relay(body, RequestId::new()).await;
        assert!(result.is_err());
        assert_eq!(wire.matches("\"usage\"").count(), 1);
        assert!(!wire.contains("upstream_stream_incomplete"));
        assert!(!wire.contains("[DONE]"));
    }

    #[tokio::test]
    async fn totals_before_finish_are_preserved_after_finish() {
        let body = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":4,\"total_tokens\":16}}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n";
        let (wire, result) = relay(body.to_string(), RequestId::new()).await;
        assert!(result.is_ok());
        assert_eq!(wire.matches("\"usage\"").count(), 1);
        assert!(wire.find("tool_calls").unwrap() < wire.find("\"usage\"").unwrap());
    }

    #[tokio::test]
    async fn empty_data_frames_preserve_trailing_usage() {
        let body =
            frames(false).replace("data: [DONE]\n\n", "data:\n\ndata:   \n\ndata: [DONE]\n\n");
        let (wire, result) = relay(body, RequestId::new()).await;
        assert!(matches!(
            result.unwrap(),
            RouteAttemptResult::Delivered { .. }
        ));
        assert_eq!(wire.matches("\"usage\"").count(), 1);
        assert!(wire.contains("\"prompt_tokens\":12"));
        assert!(wire.find("\"usage\"").unwrap() < wire.find("[DONE]").unwrap());
    }

    #[test]
    fn only_usage_only_frames_are_deferred() {
        let mut pending = None;
        assert!(hold_usage_frame(
            r#"{"choices":[],"usage":{"completion_tokens":1}}"#,
            &mut pending
        ));
        assert!(hold_usage_frame(
            r#"{"choices":[],"usage":{"completion_tokens":2}}"#,
            &mut pending
        ));
        assert!(pending.as_ref().unwrap().contains(":2"));
        for data in [
            r#"{"choices":[{"delta":{"content":"x"}}],"usage":{"completion_tokens":2}}"#,
            r#"{"choices":[],"usage":null}"#,
            "not-json",
        ] {
            assert!(!hold_usage_frame(data, &mut pending));
            assert!(pending.is_none());
        }
    }

    fn chunk(content: &str) -> Value {
        json!({"id":"c","choices":[{"index":0,"delta":{"content":content},"finish_reason":null}]})
    }

    #[test]
    fn a_continuation_digest_covers_the_delivered_prefix() {
        let mut whole = StreamedChatAssembly::default();
        whole.ingest_chunk(&chunk("1\n2\n").to_string());
        whole.ingest_chunk(&chunk("3\n").to_string());
        let mut continued = StreamedChatAssembly::continuing("1\n2\n");
        continued.ingest_chunk(&chunk("3\n").to_string());
        assert_eq!(continued.content(), "1\n2\n3\n");
        assert_eq!(continued.output_digests(), whole.output_digests());
    }

    #[test]
    fn a_choice_that_sent_its_finish_frame_is_not_resumed() {
        let mut assembly = StreamedChatAssembly::default();
        assembly.ingest_chunk(&chunk("done").to_string());
        assert!(assembly.resumable());
        assembly.ingest_chunk(
            &json!({"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})
                .to_string(),
        );
        assert!(!assembly.resumable());
    }

    struct BrokenRead;

    impl AsyncRead for BrokenRead {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            _: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Err(std::io::Error::from(
                std::io::ErrorKind::ConnectionReset,
            )))
        }
    }

    #[tokio::test]
    async fn a_stream_that_cannot_resume_keeps_its_read_error() {
        let mut buffer = [0u8; 16];
        assert!(
            read_resumable(&mut BrokenRead, &mut buffer, false)
                .await
                .is_err()
        );
        assert_eq!(
            read_resumable(&mut BrokenRead, &mut buffer, true)
                .await
                .unwrap(),
            0
        );
    }

    /// A slow but healthy host (long prefill, slow split stage, a model
    /// between phases) is never cut: only a broken read ends a resumable
    /// stream early.
    #[tokio::test(start_paused = true)]
    async fn a_silent_but_live_stream_is_never_cut() {
        use std::time::Duration;
        let (mut silent, _keep_open) = tokio::io::duplex(16);
        let mut buffer = [0u8; 16];
        let waiting = read_resumable(&mut silent, &mut buffer, true);
        assert!(
            tokio::time::timeout(Duration::from_secs(600), waiting)
                .await
                .is_err(),
            "a resumable stream still waits for its host"
        );
    }

    fn resume_request(max_tokens: u64) -> Vec<u8> {
        resume_request_with("max_tokens", max_tokens)
    }

    fn resume_request_with(field: &str, cap: u64) -> Vec<u8> {
        let mut body = json!({
            "stream": true,
            "messages": [{"role": "user", "content": "Count."}]
        });
        body[field] = json!(cap);
        let body = body.to_string();
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    /// An upstream that serves its bytes, then breaks the connection.
    struct PrefixThenBroken(Vec<u8>);

    impl AsyncRead for PrefixThenBroken {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
            buf: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            let this = self.get_mut();
            if this.0.is_empty() {
                return std::task::Poll::Ready(Err(std::io::Error::from(
                    std::io::ErrorKind::ConnectionReset,
                )));
            }
            let n = this.0.len().min(buf.remaining());
            let bytes: Vec<u8> = this.0.drain(..n).collect();
            buf.put_slice(&bytes);
            std::task::Poll::Ready(Ok(()))
        }
    }

    /// Relay `reader` as a streamed chat response with stream-resume armed
    /// from `resume_raw`, so tests can pin the hand-off eligibility without
    /// depending on the process environment.
    async fn relay_stream<R: AsyncRead + Unpin + Send + 'static>(
        reader: R,
        resume_raw: Option<Vec<u8>>,
    ) -> (String, Result<RouteAttemptResult>) {
        let header =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            with_stream_resume(async move {
                if let Some(raw) = resume_raw {
                    stream_resume::set_allowed_when(true, &raw);
                }
                let (socket, _) = listener.accept().await.unwrap();
                let mut client = ClientStream::from(socket);
                let mut reader = reader;
                relay_normalized_chat_completion_stream(
                    &mut client,
                    &mut reader,
                    ResponseProbe {
                        buffered: header.to_vec(),
                        header_end: header.len(),
                        status_code: 200,
                        retryable_context_overflow: false,
                    },
                    ResponseRetryPolicy::next_target_available(false),
                    None,
                    OpenAiRouteObserver::default(),
                    RequestId::new(),
                )
                .await
            })
            .await
        });
        let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut bytes = Vec::new();
        let _ = socket.read_to_end(&mut bytes).await;
        (
            String::from_utf8_lossy(&bytes).into_owned(),
            task.await.unwrap(),
        )
    }

    #[tokio::test]
    async fn sse_limit_applies_to_one_frame_and_excludes_its_delimiter() {
        let limit = 8 * 1024 * 1024;
        let mut body = String::from(":");
        body.push_str(&"x".repeat(limit - 1));
        let (_, result) = relay(format!("{body}\n\ndata: [DONE]\n\n"), RequestId::new()).await;
        assert!(result.is_ok());
        let (_, result) = relay(format!("{body}x\n\ndata: [DONE]\n\n"), RequestId::new()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn a_character_split_between_reads_reaches_the_client_intact() {
        let text = "déjà 你好 🎉";
        let event = json!({"id":"c1","object":"chat.completion.chunk","model":"test","choices":[{"index":0,"delta":{"content":text},"finish_reason":null}]});
        let body = format!("data: {event}\n\ndata: [DONE]\n\n").into_bytes();
        for split in 1..body.len() {
            let (first, second) = body.split_at(split);
            let reader =
                std::io::Cursor::new(first.to_vec()).chain(std::io::Cursor::new(second.to_vec()));
            let (wire, result) = relay_stream(reader, None).await;
            result.unwrap();
            assert!(wire.contains(text), "split at byte {split}: {wire}");
        }
    }

    fn result_is_upstream_read_error(result: Result<RouteAttemptResult>) -> bool {
        let Some(error) = result.err() else {
            return false;
        };
        let Some(relay_error) =
            error.downcast_ref::<crate::network::openai::response::common::RelayIoError>()
        else {
            return false;
        };
        matches!(relay_error, RelayIoError::UpstreamRead(_))
    }

    #[tokio::test]
    async fn a_broken_read_before_first_content_keeps_its_error() {
        let (wire, result) = relay_stream(PrefixThenBroken(vec![]), Some(resume_request(40))).await;
        assert!(
            result_is_upstream_read_error(result),
            "a broken read before the first content must surface as an upstream read error"
        );
        assert!(!wire.contains("[DONE]"));
    }

    #[tokio::test]
    async fn a_broken_read_after_the_cap_keeps_its_error() {
        // Two content frames with `max_tokens: 2`: the frame count is only a
        // lower bound (a frame can carry several tokens), so it cannot prove
        // budget remains — and it already reaches the cap. The broken read
        // must surface as an upstream read error instead of a quiet early
        // end.
        let body = format!("data: {}\n\ndata: {}\n\n", chunk("one"), chunk("two"));
        let (wire, result) =
            relay_stream(PrefixThenBroken(body.into_bytes()), Some(resume_request(2))).await;
        assert!(
            result_is_upstream_read_error(result),
            "a broken read on a spent cap must surface as an upstream read error"
        );
        assert_eq!(wire.matches("upstream_stream_incomplete").count(), 1);
        assert!(wire.contains("one") && wire.contains("two"));
        assert!(!wire.contains("[DONE]"));
    }

    #[tokio::test]
    async fn a_single_multi_token_frame_without_a_watermark_keeps_its_error() {
        // One frame can carry several tokens: with `max_tokens: 2` and a
        // single two-token frame, the frame count (1) is only a lower bound
        // and cannot establish that budget remains. Resuming on it could
        // grant the continuation a third token, so the broken read must
        // surface as an upstream read error instead of a hand-off.
        let body = format!("data: {}\n\n", chunk("one two"));
        let (wire, result) =
            relay_stream(PrefixThenBroken(body.into_bytes()), Some(resume_request(2))).await;
        assert!(
            result_is_upstream_read_error(result),
            "a capped stream without an exact delivered count must keep its read error"
        );
        assert!(wire.contains("one two"));
        assert!(!wire.contains("[DONE]"));
    }

    #[tokio::test]
    async fn a_multi_token_frame_after_a_partial_watermark_keeps_its_error() {
        // A watermark followed by more content does not cover that content,
        // so with `max_completion_tokens: 2` no exact count exists and the
        // broken read must keep its error instead of a hand-off.
        let body = format!(
            "data: {}\n\ndata: {}\n\n",
            json!({"choices": [], "usage": {"completion_tokens": 1}}),
            chunk("two tokens")
        );
        let (wire, result) = relay_stream(
            PrefixThenBroken(body.into_bytes()),
            Some(resume_request_with("max_completion_tokens", 2)),
        )
        .await;
        assert!(
            result_is_upstream_read_error(result),
            "a capped stream whose watermark predates delivered content must keep its read error"
        );
        assert!(wire.contains("two tokens"));
        assert!(!wire.contains("[DONE]"));
    }

    #[tokio::test]
    async fn a_broken_read_after_an_error_frame_still_ends_the_stream() {
        // The same stream without the error frame is held for a continuation.
        // Nothing continues a failed one, and its client has the error already.
        let body = format!(
            "data: {}\n\ndata: {}\n\ndata: {}\n\n",
            chunk("partial"),
            json!({"choices": [], "usage": {"completion_tokens": 1}}),
            json!({"error": {"message": "model crashed", "type": "server_error"}})
        );
        let (wire, result) = relay_stream(
            PrefixThenBroken(body.into_bytes()),
            Some(resume_request(40)),
        )
        .await;
        assert!(wire.contains("model crashed"));
        assert!(wire.ends_with("0\r\n\r\n"), "{wire}");
        assert_eq!(
            result.unwrap(),
            RouteAttemptResult::CommittedStreamFailure {
                status_code: 200,
                cause: CommittedStreamFailureCause::BackendError,
            }
        );
    }

    #[tokio::test]
    async fn a_committed_stream_with_budget_left_is_still_held_for_resume() {
        // The usage watermark is the last frame, so it covers all delivered
        // content: the exact count (1) stands in for the budget check, cap
        // 40 leaves room, and the silent end is held for a continuation.
        let body = format!(
            "data: {}\n\ndata: {}\n\n",
            chunk("partial"),
            json!({"choices": [], "usage": {"completion_tokens": 1}})
        );
        let (wire, result) = relay_stream(
            std::io::Cursor::new(body.into_bytes()),
            Some(resume_request(40)),
        )
        .await;
        assert!(matches!(
            result.unwrap(),
            RouteAttemptResult::CommittedStreamFailure {
                cause: CommittedStreamFailureCause::Truncated,
                ..
            }
        ));
        assert!(wire.contains("partial"));
        assert!(!wire.contains("[DONE]"));
    }

    /// Relay a complete answer whose content chunk states a count, sent for
    /// `client_request` as this node forwards it. Returns what the caller
    /// received and the usage the attempt recorded.
    async fn relay_counted_answer(
        client_request: &Value,
        final_usage: Option<Value>,
    ) -> (String, Option<TokenUsage>) {
        let client_request = client_request.to_string();
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{client_request}",
            client_request.len()
        );
        let mut counted = chunk("one two");
        counted["usage"] = json!({"prompt_tokens":5,"completion_tokens":2,"total_tokens":7});
        let finish = json!({"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]});
        let body = [Some(counted), Some(finish), final_usage]
            .into_iter()
            .flatten()
            .map(|event| format!("data: {event}\n\n"))
            .collect::<String>()
            + "data: [DONE]\n\n";
        let (mut client, mut caller) = {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let caller = tokio::net::TcpStream::connect(listener.local_addr().unwrap());
            let (caller, accepted) = tokio::join!(caller, listener.accept());
            (ClientStream::from(accepted.unwrap().0), caller.unwrap())
        };
        let result = with_stream_resume(async {
            stream_resume::set_allowed_when(true, raw.as_bytes());
            stream_resume::with_counts_requested(
                raw.as_bytes(),
                ResponseAdapter::OpenAiChatCompletionsStream,
            );
            relay_normalized_chat_completion_stream(
                &mut client,
                &mut std::io::Cursor::new(body.into_bytes()),
                probe_of("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"),
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
        })
        .await;
        drop(client);
        let RouteAttemptResult::Delivered { usage, .. } = result.unwrap() else {
            panic!("the answer was not delivered")
        };
        let mut wire = String::new();
        caller.read_to_string(&mut wire).await.unwrap();
        (wire, usage)
    }

    /// The count on a chunk covers part of the answer: it is neither shown to
    /// a caller that did not ask for it nor recorded as the answer's usage.
    #[tokio::test]
    async fn a_requested_count_is_not_the_usage_of_the_answer() {
        let capped = json!({"stream":true,"max_tokens":40,"messages":[]});
        let (wire, usage) = relay_counted_answer(&capped, None).await;
        assert!(
            wire.contains("one two") && wire.contains("[DONE]"),
            "{wire}"
        );
        assert!(!wire.contains("usage"), "{wire}");
        assert_eq!(usage, None);

        let total = json!({"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}});
        let (wire, usage) = relay_counted_answer(&capped, Some(total)).await;
        assert_eq!(wire.matches("\"usage\"").count(), 1, "{wire}");
        assert_eq!(usage.unwrap().completion_tokens, Some(3));
    }

    fn probe_of(head: &str) -> ResponseProbe {
        ResponseProbe {
            buffered: head.as_bytes().to_vec(),
            header_end: head.len(),
            status_code: 200,
            retryable_context_overflow: false,
        }
    }

    /// Only a successful event stream can write into the caller's open
    /// stream; no backend header is needed.
    #[test]
    fn a_continuation_is_relayed_only_from_an_event_stream() {
        assert!(begin_continuation_relay(&probe_of(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
        )));
        assert!(!begin_continuation_relay(&probe_of(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n"
        )));
    }

    /// Relay one continuation attempt whose upstream sends `body`, and
    /// return the result, what the caller received, and whether the
    /// continuation is still pending (so the route loop closes the stream).
    async fn relay_continuation(body: String) -> (RouteAttemptResult, String, bool) {
        let header =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut caller = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (result, pending) = with_stream_resume(async move {
            stream_resume::begin_continuation(stream_resume::StreamContinuation {
                id: Some(json!("chatcmpl-first")),
                created: Some(json!(100)),
                model: Some(json!("m")),
                prior_completion_tokens: 2,
                delivered_content: "1\n2\n".into(),
            });
            let (socket, _) = listener.accept().await.unwrap();
            let mut client = ClientStream::from(socket);
            let mut reader = std::io::Cursor::new(body.into_bytes());
            let result = relay_normalized_chat_completion_stream(
                &mut client,
                &mut reader,
                probe_of(header),
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap();
            (result, stream_resume::continuation().is_some())
        })
        .await;
        let mut bytes = Vec::new();
        let _ = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            caller.read_to_end(&mut bytes),
        )
        .await;
        (
            result,
            String::from_utf8_lossy(&bytes).into_owned(),
            pending,
        )
    }

    /// A target that rendered the prefill as a closed turn answers afresh
    /// (here with a thinking block); relaying that would put a second answer
    /// under the caller's id, so nothing of it reaches the caller and the
    /// held stream is left for the route loop to close.
    #[tokio::test]
    async fn a_continuation_that_opens_a_new_turn_is_not_relayed() {
        let role = json!({"choices":[{"index":0,"delta":{"role":"assistant"}}]});
        let (result, wire, pending) = relay_continuation(format!(
            "data: {role}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            chunk("<think>"),
            chunk("fresh answer")
        ))
        .await;
        assert_eq!(
            result,
            RouteAttemptResult::CommittedStreamFailure {
                status_code: 200,
                cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
            }
        );
        assert!(!wire.contains("fresh answer"), "{wire}");
        assert!(pending, "the held stream stays for the route loop to close");
    }

    #[tokio::test]
    async fn a_continuation_of_the_delivered_text_is_relayed() {
        let (result, wire, pending) =
            relay_continuation(format!("data: {}\n\ndata: [DONE]\n\n", chunk("3\n"))).await;
        assert!(matches!(result, RouteAttemptResult::Delivered { .. }));
        assert!(wire.contains("chatcmpl-first"), "{wire}");
        assert!(wire.contains("[DONE]"), "{wire}");
        assert!(!pending);
    }

    /// A target whose answer is not a continuation ends the resume without a
    /// mark against its health; only a failing target (5xx) passes the
    /// continuation on to the next one.
    #[test]
    fn an_unconfirmed_continuation_is_not_an_unavailable_target() {
        for status_code in [200, 400, 404] {
            let result = unconfirmed_continuation_result(status_code);
            assert_eq!(
                result,
                RouteAttemptResult::CommittedStreamFailure {
                    status_code: 200,
                    cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
                },
                "{status_code}"
            );
            assert_eq!(
                crate::network::openai::response::target_health_outcome_for_attempt(&result),
                crate::network::target_health::TargetHealthOutcome::Rejected
            );
        }
        assert_eq!(
            unconfirmed_continuation_result(500),
            RouteAttemptResult::RetryableUnavailable
        );
    }

    #[tokio::test]
    async fn a_continuation_reports_stitched_usage_to_the_parent_event() {
        // The caller's terminal usage frame stitches the prior delivery onto
        // the continuation's raw count (5 + 3 = 8), and takes it out of the
        // continuation's prompt, which read it as prefill (7 - 5 = 2). The
        // parent completion
        // event must report the same stitched numbers, while the per-attempt
        // Delivered result keeps the continuation's raw count for route
        // accounting.
        let service = Arc::new(LoggingService::new_disabled(Default::default()));
        let owners = Arc::new(RawMeshLifecycleOwners::default());
        let parent = RawMeshRequestLifecycle::register(
            Arc::clone(&service),
            Arc::clone(&owners),
            RequestId::new(),
        )
        .expect("lifecycle should register");
        let attachment = OpenAiLifecycleAttachment::new(Some(parent));
        let header =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut caller = tokio::net::TcpStream::connect(addr).await.unwrap();
        let body = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            chunk("more"),
            json!({"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}})
        );
        let continuation = stream_resume::StreamContinuation {
            id: Some(json!("chatcmpl-first")),
            created: Some(json!(100)),
            model: Some(json!("m")),
            prior_completion_tokens: 5,
            delivered_content: String::new(),
        };
        let result = with_stream_resume(async move {
            stream_resume::begin_continuation(continuation);
            // The parent stream was started by the first attempt before it
            // broke; only the continuation runs here, so replay that started
            // state the way the production attempt would have.
            attachment.route_observer().stream_started(None);
            let (socket, _) = listener.accept().await.unwrap();
            let mut client = ClientStream::from(socket);
            let mut reader = std::io::Cursor::new(body.into_bytes());
            relay_normalized_chat_completion_stream(
                &mut client,
                &mut reader,
                ResponseProbe {
                    buffered: header.to_vec(),
                    header_end: header.len(),
                    status_code: 200,
                    retryable_context_overflow: false,
                },
                ResponseRetryPolicy::next_target_available(false),
                None,
                attachment.route_observer(),
                RequestId::new(),
            )
            .await
        })
        .await;
        let RouteAttemptResult::Delivered { usage, .. } = result.unwrap() else {
            panic!("continuation stream not delivered")
        };
        let usage = usage.expect("the continuation's usage frame is observed");
        assert_eq!(usage.completion_tokens, Some(3));
        assert_eq!(usage.total_tokens, Some(10));
        let mut bytes = Vec::new();
        let _ = caller.read_to_end(&mut bytes).await;
        let wire = String::from_utf8_lossy(&bytes).into_owned();
        assert_eq!(wire.matches("\"usage\"").count(), 1);
        assert!(wire.contains("\"prompt_tokens\":2"));
        assert!(wire.contains("\"completion_tokens\":8"));
        assert!(wire.contains("\"total_tokens\":10"));
        let events: Vec<LifecycleEvent> = service
            .bus_ref()
            .replay_window()
            .records
            .into_iter()
            .filter_map(|record| {
                let envelope =
                    serde_json::from_str::<serde_json::Value>(&record.entry.payload).ok()?;
                let payload = envelope.get("payload")?.as_str()?;
                serde_json::from_str::<LifecycleEvent>(payload).ok()
            })
            .collect();
        let completed = events
            .into_iter()
            .find_map(|event| match event {
                LifecycleEvent::StreamCompleted { usage, .. } => usage,
                _ => None,
            })
            .expect("parent completion event");
        assert_eq!(completed.prompt_tokens, Some(2));
        assert_eq!(completed.completion_tokens, Some(8));
        assert_eq!(completed.total_tokens, Some(10));
    }
}
