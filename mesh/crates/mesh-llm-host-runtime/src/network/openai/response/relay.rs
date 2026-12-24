use super::cache_cost::parse_cache_cost_from_json_body;
use super::common::{
    ResponseRetryPolicy, RouteAttemptResult, parse_token_usage_from_json_body,
    retryable_quality_result, retryable_route_result_from_error,
};
use super::probe::MESH_SERVED_BY_HEADER;
use super::probe::{
    ParsedResponseHeaders, REQUEST_ID_HEADER, RESPONSE_BODY_IDLE_TIMEOUT, ResponseProbe,
    append_capsule_nonce_headers, insert_header_before_body, peer_response_header_value,
    read_response_chunk_with_timeout, remove_existing_header, try_parse_response_headers,
};
use super::raw_stream_inspector::BodyFraming;
use crate::logging::{ArtifactUnavailableReason, OpenAiRouteObserver};
use crate::network::openai::client_stream::ClientStream;
use anyhow::Result;
use mesh_llm_events::logging::identifiers::RequestId;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

const MAX_ERROR_RESPONSE_BYTES: usize = 256 * 1024;

fn http_body(response: &[u8]) -> &[u8] {
    response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map_or(&[][..], |header_end| &response[header_end + 4..])
}

fn reason_phrase(status_code: u16) -> &'static str {
    match status_code {
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        406 => "Not Acceptable",
        409 => "Conflict",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

pub(in crate::network::openai::response) fn remap_error_http_response(
    status_code: u16,
    header_end: usize,
    full_response: &[u8],
) -> Option<Vec<u8>> {
    if status_code < 400 || header_end > full_response.len() {
        return None;
    }
    let upstream = try_parse_response_headers(full_response).ok().flatten();
    let chunked = upstream.as_ref().is_some_and(|parsed| parsed.chunked);
    let declared = upstream.as_ref().and_then(|parsed| parsed.content_length);
    let mut body = Vec::new();
    BodyFraming::new(chunked, None).feed(&full_response[header_end..], |entity| {
        body.extend_from_slice(entity);
    });
    let Some(mapped_body) = skippy_inference_api::map_upstream_error_body(status_code, &body)
    else {
        // An error already in OpenAI's shape needs no mapping, but the callers read
        // what they relay as the body, so its chunk sizes have to go. A cut one
        // may not promise the client more than arrived.
        return if chunked || declared.is_some_and(|length| length > body.len()) {
            with_content_length(&full_response[..header_end], &body)
        } else {
            None
        };
    };
    // The upstream frontend echoes the capsule nonce on its error responses too;
    // rebuilding the header from scratch would drop it, so re-append whatever the
    // upstream sent. This keeps the nonce contract intact even when a llama.cpp
    // error body is remapped into an OpenAI-shaped one.
    let mut header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        status_code,
        reason_phrase(status_code),
        mapped_body.len()
    );
    if let Some(parsed) = &upstream {
        append_capsule_nonce_headers(
            &mut header,
            parsed.client_nonce.as_deref(),
            parsed.nonce_origin.as_deref(),
        );
        parsed.served_model.append_to(&mut header);
    }
    // A gateway cools the target down for this long, and a client waits for it.
    if let Some(value) = peer_response_header_value(full_response, header_end, "retry-after") {
        header.push_str(&format!("Retry-After: {value}\r\n"));
    }
    header.push_str("\r\n");
    let mut response = header.into_bytes();
    response.extend_from_slice(&mapped_body);
    Some(response)
}

fn oversized_error_http_response(status_code: u16, response_headers: &str) -> Vec<u8> {
    let body = serde_json::json!({
        "error": {
            "message": "upstream error response exceeded proxy limit",
            "type": "server_error",
            "param": serde_json::Value::Null,
            "code": "upstream_error_too_large",
        }
    })
    .to_string();
    format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{response_headers}Connection: close\r\n\r\n{}",
        status_code,
        reason_phrase(status_code),
        body.len(),
        body
    )
    .into_bytes()
}

/// Byte offset just past the terminating `\r\n\r\n` of a freshly-built
/// response, for splicing an extra header into a buffer whose header block
/// wasn't tracked through the branch that produced it (oversized / remapped /
/// passthrough error bodies each build `outgoing` differently).
///
/// `None` when no `\r\n\r\n` terminator is found (e.g. an upstream that ends
/// its header block with a bare LF) -- returning `response.len()` here used
/// to look like a valid offset to `insert_header_before_body`, which would
/// then splice two bytes before the end of an already-complete response,
/// corrupting it silently instead of skipping the insert.
fn response_header_end(response: &[u8]) -> Option<usize> {
    response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|pos| pos + 4)
}

/// Splice `x-mesh-served-by` into an already-built error response, when set.
fn append_served_by_to_error_response(outgoing: &mut Vec<u8>, served_by: Option<&str>) {
    let Some(served_by) = served_by else { return };
    let Some(header_end) = response_header_end(outgoing) else {
        tracing::debug!(
            "no header terminator found while echoing x-mesh-served-by on an error response; skipping insert"
        );
        return;
    };
    insert_header_before_body(outgoing, header_end, MESH_SERVED_BY_HEADER, served_by);
}

/// Splice the canonical `x-request-id` into an already-built error response,
/// so an error body carries the same trace correlation as a success body
/// (issue #2352, papercut 4).
fn append_request_id_to_error_response(outgoing: &mut Vec<u8>, request_id: RequestId) {
    let Some(header_end) = response_header_end(outgoing) else {
        tracing::debug!(
            "no header terminator found while echoing x-request-id on an error response; skipping insert"
        );
        return;
    };
    insert_header_before_body(
        outgoing,
        header_end,
        REQUEST_ID_HEADER,
        &request_id.as_uuid().to_string(),
    );
}

fn error_body_is_cut(response: &[u8], read_failed: bool) -> bool {
    let Ok(Some(parsed)) = try_parse_response_headers(response) else {
        return read_failed;
    };
    let mut framing = BodyFraming::new(parsed.chunked, parsed.content_length);
    framing.feed(&response[parsed.header_end..], |_| {});
    framing.is_cut(read_failed)
}

/// A cut error body as a mesh peer gets it: framed as it came, so that the peer
/// sees the cut too. The stream to the peer ends properly, so a body that only
/// the closing connection delimits goes out as a chunked one without its end,
/// except after a head with bare LF line ends, which the header edits here
/// can't handle.
fn cut_error_for_mesh_peer(mut response: Vec<u8>, header_end: usize) -> Vec<u8> {
    let unframed = try_parse_response_headers(&response)
        .ok()
        .flatten()
        .is_some_and(|parsed| parsed.body_ends_with_connection());
    if unframed && response[..header_end].ends_with(b"\r\n\r\n") {
        let size = format!("{:x}\r\n", response.len() - header_end);
        // The peer counts that line too, and replaces an error over the limit with
        // a whole one. A cut body can spare a few more bytes.
        response.truncate(header_end + MAX_ERROR_RESPONSE_BYTES - size.len());
        response.splice(header_end..header_end, size.into_bytes());
        insert_header_before_body(&mut response, header_end, "Transfer-Encoding", "chunked");
    }
    response
}

/// A chunked response with its body as `body`, already without the chunk sizes.
/// Every other header stays: a refusal's terms travel there. `None` for a head
/// with bare LF line ends, which the header edits here can't handle.
fn with_content_length(head: &[u8], body: &[u8]) -> Option<Vec<u8>> {
    if !head.ends_with(b"\r\n\r\n") {
        return None;
    }
    let mut response = head.to_vec();
    for name in ["Transfer-Encoding", "Trailer"] {
        let header_end = response.len();
        remove_existing_header(&mut response, header_end, name);
    }
    let header_end = response.len();
    let length = body.len().to_string();
    insert_header_before_body(&mut response, header_end, "Content-Length", &length);
    response.extend_from_slice(body);
    Some(response)
}

/// Ends a response whose upstream stopped short: what the client got is a
/// prefix, so it is not committed or reported as delivered.
async fn end_truncated_response(
    tcp_stream: &mut ClientStream,
    status_code: u16,
) -> RouteAttemptResult {
    tcp_stream.record_exchange_outcome("transport_error");
    tcp_stream
        .finish_wire_bytes(skippy_inference_api::wire_bytes::WireBytesIncomplete::TransportError);
    let _ = tcp_stream.shutdown().await;
    RouteAttemptResult::CommittedStreamFailure {
        status_code,
        cause: super::common::CommittedStreamFailureCause::Truncated,
    }
}

/// Relay a non-2xx upstream response, echoing `x-mesh-served-by` when set.
pub(in crate::network::openai::response) async fn relay_error_response<R: AsyncRead + Unpin>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    request_id: RequestId,
) -> Result<RouteAttemptResult> {
    let status_code = probe.status_code;
    let header_end = probe.header_end;
    let mut buffered = probe.buffered;
    let mut limited = reader.take((MAX_ERROR_RESPONSE_BYTES + 1) as u64);
    let read_failed = limited
        .read_to_end(&mut buffered)
        .await
        .inspect_err(|err| tracing::debug!("error response relay read ended before EOF: {err}"))
        .is_err();
    let oversized = buffered.len().saturating_sub(header_end) > MAX_ERROR_RESPONSE_BYTES;
    let cut = !oversized && error_body_is_cut(&buffered, read_failed);
    let mut outgoing = if oversized {
        tracing::warn!(
            "upstream error body exceeded {} bytes for status {}",
            MAX_ERROR_RESPONSE_BYTES,
            status_code
        );
        oversized_error_http_response(status_code, tcp_stream.response_headers())
    } else if cut && tcp_stream.is_mesh_peer() {
        cut_error_for_mesh_peer(buffered, header_end)
    } else {
        remap_error_http_response(status_code, header_end, &buffered).unwrap_or(buffered)
    };
    append_served_by_to_error_response(&mut outgoing, served_by);
    append_request_id_to_error_response(&mut outgoing, request_id);
    tcp_stream
        .write_all(&outgoing)
        .await
        .map_err(super::common::RelayIoError::DownstreamWrite)?;
    let media_kind = try_parse_response_headers(&outgoing)
        .ok()
        .flatten()
        .and_then(|headers| headers.content_type);
    route_observer.capture_response_body(http_body(&outgoing), media_kind.as_deref());
    if cut {
        return Ok(end_truncated_response(tcp_stream, status_code).await);
    }
    let _ = tcp_stream.shutdown().await;
    // An error body is still a response body: a JSON one (typically
    // `{"error": {...}}`) digests to the same construction a success body
    // does, and the plugin observing this exchange should see it. A non-JSON
    // error page yields an all-`None` bundle, adding nothing.
    let output_digests = crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_body(
        http_body(&outgoing),
    );
    Ok(RouteAttemptResult::Delivered {
        status_code,
        usage: None,
        cache_cost: None,
        output_digests,
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::network::openai::response) async fn relay_success_response<R: AsyncRead + Unpin>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    parsed: ParsedResponseHeaders,
    retry_policy: ResponseRetryPolicy,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    request_id: RequestId,
) -> Result<RouteAttemptResult> {
    relay_success_response_with_sse_done(
        tcp_stream,
        reader,
        probe,
        parsed,
        retry_policy,
        served_by,
        route_observer,
        request_id,
        false,
    )
    .await
}

/// Reads until `buffered` holds `end` bytes. The error tells an upstream that
/// closed before that from one that went silent.
async fn buffer_until<R>(reader: &mut R, buffered: &mut Vec<u8>, end: usize) -> Result<()>
where
    R: AsyncRead + Unpin,
{
    while buffered.len() < end {
        read_response_chunk_with_timeout(reader, buffered, RESPONSE_BODY_IDLE_TIMEOUT)
            .await
            .inspect_err(|err| tracing::debug!("upstream response body is incomplete: {err}"))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::network::openai::response) async fn relay_success_response_with_sse_done<
    R: AsyncRead + Unpin,
>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    parsed: ParsedResponseHeaders,
    retry_policy: ResponseRetryPolicy,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    request_id: RequestId,
    require_sse_done: bool,
) -> Result<RouteAttemptResult> {
    let is_event_stream =
        super::dispatch::is_event_stream_content_type(parsed.content_type.as_deref());
    if !parsed.chunked
        && let Some(content_length) = parsed.content_length
    {
        const MAX_SUCCESS_METRICS_BODY_BYTES: usize = 1024 * 1024;
        if content_length <= MAX_SUCCESS_METRICS_BODY_BYTES {
            let mut buffered = probe.buffered;
            let body_end = parsed
                .header_end
                .checked_add(content_length)
                .ok_or_else(|| anyhow::anyhow!("upstream Content-Length overflow"))?;
            // Nothing has reached the client yet, so another target can still
            // answer the request in full.
            if let Err(err) = buffer_until(reader, &mut buffered, body_end).await {
                return Ok(retryable_route_result_from_error(&err));
            }
            let body = &buffered[parsed.header_end..body_end];
            if let Some(result) = retryable_quality_result(body, retry_policy) {
                return Ok(result);
            }
            let mut usage = parse_token_usage_from_json_body(body);
            let cache_cost = parse_cache_cost_from_json_body(body);
            // The whole bounded body is in hand here too — the generic
            // direct-proxy success path a host-served backend can also take.
            // `from_response_body` yields an all-`None` bundle for a non-JSON
            // body, so a non-chat response adds nothing.
            let mut output_digests =
                crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_body(body);
            let body_len = body.len();
            let mut outgoing_end = body_end;
            let mut header_end = parsed.header_end;
            if let Some(served_by) = served_by {
                let delta = insert_header_before_body(
                    &mut buffered,
                    header_end,
                    MESH_SERVED_BY_HEADER,
                    served_by,
                );
                header_end = header_end.saturating_add_signed(delta);
                outgoing_end = outgoing_end.saturating_add_signed(delta);
            }
            // The canonical request id rides every relayed response head,
            // bounded and unbounded alike (issue #2352, papercut 4).
            let delta = insert_header_before_body(
                &mut buffered,
                header_end,
                REQUEST_ID_HEADER,
                &request_id.as_uuid().to_string(),
            );
            outgoing_end = outgoing_end.saturating_add_signed(delta);
            // Reads may include bytes beyond the declared HTTP body. Only the
            // declared response is client-visible and capturable.
            tcp_stream
                .write_all(&buffered[..outgoing_end])
                .await
                .map_err(super::common::RelayIoError::DownstreamWrite)?;
            let relayed_body = &buffered[outgoing_end - body_len..outgoing_end];
            route_observer.capture_response_body(relayed_body, parsed.content_type.as_deref());
            if is_event_stream {
                let mut inspector = super::raw_stream_inspector::RawSseInspector::default();
                inspector.feed(relayed_body, || {
                    route_observer.inference_observation_first_output();
                });
                let sse_outcome = inspector.finish();
                usage = sse_outcome.usage.or(usage);
                if sse_outcome.output_digests.response.is_some() {
                    output_digests = sse_outcome.output_digests;
                }
                if sse_outcome.saw_error {
                    tcp_stream.record_exchange_outcome("backend_error");
                    let _ = tcp_stream.shutdown().await;
                    return Ok(RouteAttemptResult::CommittedStreamFailure {
                        status_code: probe.status_code,
                        cause: super::common::CommittedStreamFailureCause::BackendError,
                    });
                }
                if require_sse_done && !sse_outcome.saw_done {
                    return Ok(end_truncated_response(tcp_stream, probe.status_code).await);
                }
            }
            let _ = tcp_stream.shutdown().await;
            return Ok(RouteAttemptResult::Delivered {
                status_code: probe.status_code,
                usage,
                cache_cost,
                output_digests,
            });
        }
    }

    let mut buffered = probe.buffered;
    let mut header_end = parsed.header_end;
    if let Some(served_by) = served_by {
        let delta =
            insert_header_before_body(&mut buffered, header_end, MESH_SERVED_BY_HEADER, served_by);
        header_end = header_end.saturating_add_signed(delta);
    }
    let delta = insert_header_before_body(
        &mut buffered,
        header_end,
        REQUEST_ID_HEADER,
        &request_id.as_uuid().to_string(),
    );
    header_end = header_end.saturating_add_signed(delta);
    let initial_body = &buffered[header_end..];
    tcp_stream
        .write_all(&buffered)
        .await
        .map_err(super::common::RelayIoError::DownstreamWrite)?;
    route_observer.capture_response_unavailable(ArtifactUnavailableReason::ResponseBodyNotBounded);
    let copy_outcome = match super::dispatch::copy_unbounded_response_body(
        reader,
        tcp_stream,
        parsed.content_type.as_deref(),
        BodyFraming::new(parsed.chunked, parsed.content_length),
        initial_body,
        route_observer,
    )
    .await
    {
        Ok(outcome) => outcome,
        Err(err) => {
            let result = handle_unbounded_body_copy_error(tcp_stream, probe.status_code, err);
            let _ = tcp_stream.shutdown().await;
            return Ok(result);
        }
    };
    if copy_outcome.saw_error {
        tcp_stream.record_exchange_outcome("backend_error");
        if copy_outcome.body_cut {
            tcp_stream.finish_wire_bytes(
                skippy_inference_api::wire_bytes::WireBytesIncomplete::TransportError,
            );
        }
        let _ = tcp_stream.shutdown().await;
        return Ok(RouteAttemptResult::CommittedStreamFailure {
            status_code: probe.status_code,
            cause: super::common::CommittedStreamFailureCause::BackendError,
        });
    }
    if copy_outcome.body_cut || (require_sse_done && is_event_stream && !copy_outcome.saw_done) {
        return Ok(end_truncated_response(tcp_stream, probe.status_code).await);
    }
    let _ = tcp_stream.shutdown().await;
    // After the shutdown: for a close-delimited body EOF is the client's
    // completion signal, so the JSON parse must not delay it.
    let error_body = copy_outcome
        .json_probe
        .is_some_and(super::dispatch::JsonErrorEnvelopeProbe::finish);
    Ok(RouteAttemptResult::Delivered {
        status_code: probe.status_code,
        usage: copy_outcome.usage,
        cache_cost: None,
        // An SSE completions stream is digested as it was relayed; any other
        // body was not buffered, so only whether it was an error envelope
        // under 2xx is known (bounded inspection).
        output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests {
            error_body,
            ..copy_outcome.output_digests
        },
    })
}

fn handle_unbounded_body_copy_error(
    tcp_stream: &mut ClientStream,
    status_code: u16,
    err: super::common::RelayIoError,
) -> RouteAttemptResult {
    tracing::debug!("response relay ended after headers were committed: {err}");
    let anyhow_err = anyhow::Error::new(err);
    if super::common::is_client_disconnect_error(&anyhow_err) {
        tcp_stream.record_exchange_outcome("client_cancelled");
        return RouteAttemptResult::ClientDisconnected;
    }
    tcp_stream.record_exchange_outcome("transport_error");
    tcp_stream
        .finish_wire_bytes(skippy_inference_api::wire_bytes::WireBytesIncomplete::TransportError);
    RouteAttemptResult::CommittedStreamFailure {
        status_code,
        cause: super::common::CommittedStreamFailureCause::Truncated,
    }
}

#[cfg(test)]
mod cut_upstream_tests;
#[cfg(test)]
mod header_replacement_tests;
#[cfg(test)]
mod unbounded_copy_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_header_end_finds_the_terminator() {
        let response = b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n";
        assert_eq!(response_header_end(response), Some(response.len()));
    }

    /// Regression: a response whose header block
    /// ends in a bare LF (no `\r\n\r\n`) must report `None`, not
    /// `response.len()` -- the old fallback looked like a valid offset to
    /// `insert_header_before_body` and caused it to splice two bytes before
    /// the end of an already-complete response.
    #[test]
    fn response_header_end_is_none_without_a_terminator() {
        let response = b"HTTP/1.1 500 Internal Server Error\nContent-Length: 0\n\n{}";
        assert_eq!(response_header_end(response), None);
    }

    /// Regression: with no terminator found,
    /// `append_served_by_to_error_response` must be a no-op -- never splice
    /// at `buf.len() - 2`, which would corrupt whatever bytes are there
    /// (here, the tail of the body) instead of skipping the insert.
    #[test]
    fn append_served_by_to_error_response_skips_insert_without_a_terminator() {
        let original = b"HTTP/1.1 500 Internal Server Error\nContent-Length: 2\n\n{}".to_vec();
        let mut outgoing = original.clone();
        append_served_by_to_error_response(&mut outgoing, Some("ab12cd34"));
        assert_eq!(
            outgoing, original,
            "no header terminator means the served-by insert must be skipped entirely"
        );
    }

    use crate::logging::{OpenAiArtifactCapture, OpenAiRouteObserver};
    use mesh_llm_events::logging::identifiers::RequestId;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    type CaptureRecord = (String, Vec<u8>, Option<String>);

    #[derive(Default)]
    struct Captures(Mutex<Vec<CaptureRecord>>);

    impl OpenAiArtifactCapture for Captures {
        fn capture_body(
            &self,
            _request_id: RequestId,
            kind: &'static str,
            content: &[u8],
            media_kind: Option<&str>,
        ) {
            self.0.lock().unwrap().push((
                kind.to_string(),
                content.to_vec(),
                media_kind.map(str::to_owned),
            ));
        }

        fn capture_unavailable(
            &self,
            _request_id: RequestId,
            _kind: &'static str,
            _reason: ArtifactUnavailableReason,
        ) {
        }
    }

    #[test]
    fn test_remap_error_http_response_rewrites_llama_error_body() {
        let upstream = b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: 52\r\n\r\n{\"type\":\"not_found_error\",\"message\":\"model missing\"}";
        let header_end = upstream
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|idx| idx + 4)
            .unwrap();
        let remapped = remap_error_http_response(404, header_end, upstream)
            .expect("llama error should be remapped");
        let remapped_text = String::from_utf8(remapped).unwrap();

        assert!(remapped_text.starts_with("HTTP/1.1 404 Not Found\r\n"));
        assert!(remapped_text.contains("\r\nContent-Type: application/json\r\n"));
        assert!(remapped_text.contains("\"type\":\"invalid_request_error\""));
        assert!(remapped_text.contains("\"code\":\"model_not_found\""));
        assert!(remapped_text.contains("\"message\":\"model missing\""));
    }

    #[test]
    fn test_remap_error_http_response_preserves_upstream_nonce_headers() {
        let nonce_header = skippy_inference_api::lifecycle::CLIENT_NONCE_HEADER.as_str();
        let origin_header = skippy_inference_api::lifecycle::CLIENT_NONCE_ORIGIN_HEADER.as_str();
        let upstream = format!(
            "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n{nonce_header}: 11111111-1111-4111-8111-111111111111\r\n{origin_header}: frontend\r\nContent-Length: 52\r\n\r\n{{\"type\":\"not_found_error\",\"message\":\"model missing\"}}"
        );
        let upstream = upstream.into_bytes();
        let header_end = upstream
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|idx| idx + 4)
            .unwrap();
        let remapped = remap_error_http_response(404, header_end, &upstream)
            .expect("llama error should be remapped");
        let remapped_text = String::from_utf8(remapped).unwrap();

        assert!(
            remapped_text.contains(&format!(
                "{nonce_header}: 11111111-1111-4111-8111-111111111111\r\n"
            )),
            "the upstream-echoed nonce must survive an error remap: {remapped_text}"
        );
        assert!(
            remapped_text.contains(&format!("{origin_header}: frontend\r\n")),
            "the upstream-echoed origin marker must survive an error remap: {remapped_text}"
        );
        // The body is still remapped to the OpenAI shape.
        assert!(remapped_text.contains("\"code\":\"model_not_found\""));
    }

    #[test]
    fn test_remap_error_http_response_keeps_a_negotiation_refusal_a_client_error() {
        // A task provider answers `406` when the caller asked for a body the
        // route cannot produce. The status is forwarded untouched, but the
        // body must not call it a server error: that tells the caller to retry
        // a request only it can fix.
        let upstream = b"HTTP/1.1 406 Not Acceptable\r\nContent-Type: application/json\r\nContent-Length: 74\r\n\r\n{\"error\":{\"message\":\"no supported response representation is acceptable\"}}";
        let header_end = upstream
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|idx| idx + 4)
            .unwrap();
        let remapped = remap_error_http_response(406, header_end, upstream)
            .expect("a provider error envelope should be remapped");
        let remapped_text = String::from_utf8(remapped).unwrap();

        assert!(remapped_text.starts_with("HTTP/1.1 406 Not Acceptable\r\n"));
        assert!(remapped_text.contains("\"type\":\"invalid_request_error\""));
        assert!(!remapped_text.contains("\"type\":\"server_error\""));
    }

    #[test]
    fn test_remap_error_http_response_keeps_openai_error_passthrough() {
        let upstream = b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 102\r\n\r\n{\"error\":{\"message\":\"bad request\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_value\"}}";
        let header_end = upstream
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|idx| idx + 4)
            .unwrap();
        assert!(remap_error_http_response(400, header_end, upstream).is_none());
    }

    #[tokio::test]
    async fn relay_success_captures_client_visible_non_stream_body() {
        let body = br#"{"id":"chatcmpl-safe","usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}"#;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let captured = Arc::new(Captures::default());
        let captures: Arc<dyn OpenAiArtifactCapture> = captured.clone();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            let observer = OpenAiRouteObserver::capture_test_observer(RequestId::new(), &captures);
            relay_success_response(
                &mut client,
                &mut upstream_reader,
                ResponseProbe {
                    buffered: header.clone().into_bytes(),
                    header_end: header.len(),
                    status_code: 200,
                    retryable_context_overflow: false,
                },
                ParsedResponseHeaders {
                    chunked: false,
                    header_end: header.len(),
                    status_code: 200,
                    content_length: Some(body.len()),
                    content_type: Some("application/json".to_owned()),
                    client_nonce: None,
                    nonce_origin: None,
                    served_model: Default::default(),
                },
                ResponseRetryPolicy::next_target_available(false),
                None,
                observer,
                RequestId::new(),
            )
            .await
            .unwrap();
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut client_response = Vec::new();
        socket.read_to_end(&mut client_response).await.unwrap();
        task.await.unwrap();

        let captures = captured.0.lock().unwrap();
        assert_eq!(captures.len(), 1);
        assert_eq!(captures[0].0, "response");
        assert_eq!(captures[0].1, body);
        assert_eq!(captures[0].2.as_deref(), Some("application/json"));
        assert!(client_response.ends_with(body));
    }

    /// A backend can answer HTTP 200 with an OpenAI error envelope. The client
    /// still gets exactly those bytes and that status, and the delivered result
    /// marks the body as an error so the terminal event is not a success.
    #[tokio::test]
    async fn relay_success_marks_an_error_body_under_http_200_and_forwards_it_unchanged() {
        let body = br#"{"error":{"message":"model crashed","type":"server_error"}}"#;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let captured = Arc::new(Captures::default());
        let captures: Arc<dyn OpenAiArtifactCapture> = captured.clone();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            let observer = OpenAiRouteObserver::capture_test_observer(RequestId::new(), &captures);
            relay_success_response(
                &mut client,
                &mut upstream_reader,
                ResponseProbe {
                    buffered: header.clone().into_bytes(),
                    header_end: header.len(),
                    status_code: 200,
                    retryable_context_overflow: false,
                },
                ParsedResponseHeaders {
                    chunked: false,
                    header_end: header.len(),
                    status_code: 200,
                    content_length: Some(body.len()),
                    content_type: Some("application/json".to_owned()),
                    client_nonce: None,
                    nonce_origin: None,
                    served_model: Default::default(),
                },
                ResponseRetryPolicy::next_target_available(false),
                None,
                observer,
                RequestId::new(),
            )
            .await
            .unwrap()
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut client_response = Vec::new();
        socket.read_to_end(&mut client_response).await.unwrap();
        let result = task.await.unwrap();

        assert!(client_response.starts_with(b"HTTP/1.1 200"));
        assert!(client_response.ends_with(body));
        let RouteAttemptResult::Delivered {
            status_code,
            output_digests,
            ..
        } = result
        else {
            panic!("expected a delivered result");
        };
        assert_eq!(status_code, 200);
        assert!(output_digests.error_body);
    }

    /// Relays one unbuffered (no `Content-Length`) 2xx response whose entity
    /// is `body`, chunked as two chunks or close-delimited, and returns the
    /// delivery result with the bytes the client received.
    async fn relay_unbuffered_json_success(
        body: &[u8],
        content_type: &str,
        chunked: bool,
    ) -> (RouteAttemptResult, Vec<u8>) {
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let framing = if chunked {
            "Transfer-Encoding: chunked\r\n"
        } else {
            ""
        };
        let header = format!("HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n{framing}\r\n");
        let content_type_owned = content_type.to_owned();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_success_response(
                &mut client,
                &mut upstream_reader,
                ResponseProbe {
                    buffered: header.clone().into_bytes(),
                    header_end: header.len(),
                    status_code: 200,
                    retryable_context_overflow: false,
                },
                ParsedResponseHeaders {
                    chunked,
                    header_end: header.len(),
                    status_code: 200,
                    content_length: None,
                    content_type: Some(content_type_owned),
                    client_nonce: None,
                    nonce_origin: None,
                    served_model: Default::default(),
                },
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap()
        });
        if chunked {
            let split = body.len() / 2;
            for part in [&body[..split], &body[split..]] {
                upstream_writer
                    .write_all(format!("{:x}\r\n", part.len()).as_bytes())
                    .await
                    .unwrap();
                upstream_writer.write_all(part).await.unwrap();
                upstream_writer.write_all(b"\r\n").await.unwrap();
            }
            upstream_writer.write_all(b"0\r\n\r\n").await.unwrap();
        } else {
            upstream_writer.write_all(body).await.unwrap();
        }
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut client_response = Vec::new();
        socket.read_to_end(&mut client_response).await.unwrap();
        (task.await.unwrap(), client_response)
    }

    fn delivered_error_body(result: RouteAttemptResult) -> bool {
        let RouteAttemptResult::Delivered {
            status_code,
            output_digests,
            ..
        } = result
        else {
            panic!("expected a delivered result");
        };
        assert_eq!(status_code, 200);
        output_digests.error_body
    }

    #[tokio::test]
    async fn unbuffered_chunked_2xx_error_envelope_is_marked() {
        for body in [
            &br#"{"error":"failed"}"#[..],
            &br#"{"error":{"message":"model crashed","type":"server_error"}}"#[..],
        ] {
            let (result, _) = relay_unbuffered_json_success(body, "application/json", true).await;
            assert!(
                delivered_error_body(result),
                "body {:?} must be marked",
                String::from_utf8_lossy(body)
            );
        }
    }

    #[tokio::test]
    async fn close_delimited_2xx_error_envelope_is_marked_and_delivered_unchanged() {
        let body = br#"{"error":{"message":"model crashed","type":"server_error"}}"#;
        let (result, client_response) =
            relay_unbuffered_json_success(body, "application/json", false).await;

        assert!(
            client_response.ends_with(body),
            "the body reaches the client intact"
        );
        assert!(delivered_error_body(result));

        let (result, client_response) =
            relay_unbuffered_json_success(br#"{"id":"chatcmpl-ok"}"#, "application/json", false)
                .await;
        assert!(client_response.ends_with(br#"{"id":"chatcmpl-ok"}"#));
        assert!(!delivered_error_body(result));
    }

    #[tokio::test]
    async fn a_binary_unbuffered_2xx_body_is_relayed_without_inspection() {
        let body = br#"{"error":"looks like an envelope but is audio bytes"}"#;
        let (result, client_response) =
            relay_unbuffered_json_success(body, "audio/mpeg", true).await;
        assert!(!client_response.is_empty());
        assert!(!delivered_error_body(result));
    }

    #[tokio::test]
    async fn unbuffered_chunked_2xx_without_an_error_envelope_is_not_marked() {
        for body in [
            &br#"{"error":null,"id":"chatcmpl-ok"}"#[..],
            &br#"{"id":"chatcmpl-ok","choices":[{"message":{"content":"the error is fixed"}}]}"#[..],
            &b"not json at all"[..],
        ] {
            let (result, _) = relay_unbuffered_json_success(body, "application/json", true).await;
            assert!(
                !delivered_error_body(result),
                "body {:?} must not be marked",
                String::from_utf8_lossy(body)
            );
        }
    }

    #[tokio::test]
    async fn relay_success_echoes_served_by_header_only_when_set() {
        let body = br#"{"id":"chatcmpl-safe"}"#;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let parsed = ParsedResponseHeaders {
            header_end: header.len(),
            status_code: 200,
            content_length: Some(body.len()),
            content_type: Some("application/json".to_owned()),
            chunked: false,
            client_nonce: None,
            nonce_origin: None,
            served_model: Default::default(),
        };
        let probe_for = |header: &str| ResponseProbe {
            buffered: header.as_bytes().to_vec(),
            header_end: header.len(),
            status_code: 200,
            retryable_context_overflow: false,
        };

        // `x-mesh-target` was used: the resolved peer must be echoed back.
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task_header = header.clone();
        let task_parsed = ParsedResponseHeaders {
            header_end: parsed.header_end,
            status_code: parsed.status_code,
            content_length: parsed.content_length,
            content_type: parsed.content_type.clone(),
            chunked: parsed.chunked,
            client_nonce: None,
            nonce_origin: None,
            served_model: Default::default(),
        };
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_success_response(
                &mut client,
                &mut upstream_reader,
                probe_for(&task_header),
                task_parsed,
                ResponseRetryPolicy::next_target_available(false),
                Some("ab12cd34"),
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap();
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut with_target_response = Vec::new();
        socket.read_to_end(&mut with_target_response).await.unwrap();
        task.await.unwrap();
        let with_target_text = String::from_utf8_lossy(&with_target_response);
        assert!(
            with_target_text.contains("x-mesh-served-by: ab12cd34\r\n"),
            "x-mesh-target dispatch must echo the resolved peer: {with_target_text}"
        );
        assert!(with_target_response.ends_with(body));

        // Absent `x-mesh-target`: the upstream response byte-for-byte plus
        // the canonical x-request-id head line -- no `x-mesh-served-by` line
        // added.
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task_header = header.clone();
        let request_id = RequestId::new();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_success_response(
                &mut client,
                &mut upstream_reader,
                probe_for(&task_header),
                parsed,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                request_id,
            )
            .await
            .unwrap();
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut without_target_response = Vec::new();
        socket
            .read_to_end(&mut without_target_response)
            .await
            .unwrap();
        task.await.unwrap();
        assert!(!String::from_utf8_lossy(&without_target_response).contains("x-mesh-served-by"));
        let mut expected = header.into_bytes();
        let line = format!("x-request-id: {}\r\n", request_id.as_uuid()).into_bytes();
        expected.splice(expected.len() - 2..expected.len() - 2, line);
        expected.extend_from_slice(body);
        assert_eq!(
            without_target_response, expected,
            "absent x-mesh-target must relay the upstream response plus the canonical \
             x-request-id, nothing else"
        );
    }

    /// A JSON error body is a response body: the plugin observing this
    /// exchange must see its response digest, not an all-`None` bundle. A
    /// non-JSON error page still yields `None` — nothing is fabricated.
    #[tokio::test]
    async fn relay_error_response_digests_a_json_body() {
        let json_body =
            br#"{"error":{"message":"context length exceeded","type":"invalid_request_error","code":null}}"#;
        let probe_for = |header: &str| ResponseProbe {
            buffered: header.as_bytes().to_vec(),
            header_end: header.len(),
            status_code: 400,
            retryable_context_overflow: false,
        };
        let header = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            json_body.len()
        );
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_error_response(
                &mut client,
                &mut upstream_reader,
                probe_for(&header),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap()
        });
        upstream_writer.write_all(json_body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut relayed = Vec::new();
        socket.read_to_end(&mut relayed).await.unwrap();
        let result = task.await.unwrap();

        let RouteAttemptResult::Delivered { output_digests, .. } = result else {
            panic!("an error response is still a delivered attempt");
        };
        // HEX(SHA-256(JCS(body))). The upstream body already has the OpenAI
        // error shape, so it is relayed unsorted and JCS reorders the *inner*
        // object's keys (message/type/code -> code/message/type) before
        // hashing.
        assert_eq!(
            output_digests.response.map(hex::encode).as_deref(),
            Some("381ae8bb04478842ee1ab2a5f549e211575f66780fd48ee60be2ddba09d8fab1")
        );
        // The model called no tools and emitted no reasoning here.
        assert!(output_digests.tool_calls.is_none());
        assert!(output_digests.reasoning.is_none());

        // A non-JSON (HTML) upstream error page is remapped into an
        // OpenAI-shaped error body before it is relayed, so the digest is over
        // that remapped body — whatever the client actually received — and the
        // model-side digests stay absent.
        let html_body = b"<html><body>Bad Gateway</body></html>";
        let html_header = format!(
            "HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/html\r\nContent-Length: {}\r\n\r\n",
            html_body.len()
        );
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_error_response(
                &mut client,
                &mut upstream_reader,
                probe_for(&html_header),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap()
        });
        upstream_writer.write_all(html_body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut relayed = Vec::new();
        socket.read_to_end(&mut relayed).await.unwrap();
        let result = task.await.unwrap();
        let RouteAttemptResult::Delivered { output_digests, .. } = result else {
            panic!("an error response is still a delivered attempt");
        };
        assert!(
            output_digests.response.is_some(),
            "the remapped error body is JSON, so it digests"
        );
        assert!(output_digests.tool_calls.is_none());
        assert!(output_digests.reasoning.is_none());
    }

    /// The three framings a completions SSE stream can arrive in.
    #[derive(Clone, Copy)]
    enum SseFraming {
        Chunked,
        CloseDelimited,
        ContentLength,
    }

    /// Relays one completions SSE body through `relay_success_response` and
    /// returns the delivery result.
    async fn relay_completions_sse(frames: &[u8], framing: SseFraming) -> RouteAttemptResult {
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let framing_header = match framing {
            SseFraming::Chunked => "Transfer-Encoding: chunked\r\n".to_owned(),
            SseFraming::CloseDelimited => String::new(),
            SseFraming::ContentLength => format!("Content-Length: {}\r\n", frames.len()),
        };
        let header =
            format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{framing_header}\r\n");
        let content_length = matches!(framing, SseFraming::ContentLength).then_some(frames.len());
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_success_response(
                &mut client,
                &mut upstream_reader,
                ResponseProbe {
                    buffered: header.clone().into_bytes(),
                    header_end: header.len(),
                    status_code: 200,
                    retryable_context_overflow: false,
                },
                ParsedResponseHeaders {
                    chunked: matches!(framing, SseFraming::Chunked),
                    header_end: header.len(),
                    status_code: 200,
                    content_length,
                    content_type: Some("text/event-stream".to_owned()),
                    client_nonce: None,
                    nonce_origin: None,
                    served_model: Default::default(),
                },
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap()
        });
        if matches!(framing, SseFraming::Chunked) {
            let split = frames.len() / 2;
            for part in [&frames[..split], &frames[split..]] {
                upstream_writer
                    .write_all(format!("{:x}\r\n", part.len()).as_bytes())
                    .await
                    .unwrap();
                upstream_writer.write_all(part).await.unwrap();
                upstream_writer.write_all(b"\r\n").await.unwrap();
            }
            upstream_writer.write_all(b"0\r\n\r\n").await.unwrap();
        } else {
            upstream_writer.write_all(frames).await.unwrap();
        }
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut client_response = Vec::new();
        socket.read_to_end(&mut client_response).await.unwrap();
        task.await.unwrap()
    }

    /// A streamed `/v1/completions` response carries a response digest in every
    /// framing, over the joined `choices[0].text`, so both hosts of one
    /// exchange seal the same value.
    #[tokio::test]
    async fn streamed_completions_carry_a_response_digest_in_every_framing() {
        let frames = b"data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"hel\"}]}\n\n\
                       data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"lo\",\"finish_reason\":\"stop\"}]}\n\n\
                       data: [DONE]\n\n";
        let expected = crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_value(
            &serde_json::json!({"choices":[{"index":0,"text":"hello"}]}),
        );
        assert!(expected.response.is_some());
        for framing in [
            SseFraming::Chunked,
            SseFraming::CloseDelimited,
            SseFraming::ContentLength,
        ] {
            let RouteAttemptResult::Delivered { output_digests, .. } =
                relay_completions_sse(frames, framing).await
            else {
                panic!("expected a delivered result");
            };
            assert_eq!(output_digests.response, expected.response);
            assert!(output_digests.tool_calls.is_none());
        }
    }

    /// A completions stream that ends without `[DONE]` was cut short: it is
    /// delivered under the relay's policy, but its partial text is not digested.
    #[tokio::test]
    async fn a_completions_stream_without_done_carries_no_digest() {
        let frames = b"data: {\"choices\":[{\"index\":0,\"text\":\"hel\"}]}\n\n";
        for framing in [
            SseFraming::Chunked,
            SseFraming::CloseDelimited,
            SseFraming::ContentLength,
        ] {
            let RouteAttemptResult::Delivered { output_digests, .. } =
                relay_completions_sse(frames, framing).await
            else {
                panic!("expected a delivered result");
            };
            assert!(output_digests.response.is_none());
        }
    }

    /// A completions stream that carried no generated text has nothing to
    /// digest: the terminal event omits the digest rather than inventing one.
    #[tokio::test]
    async fn a_textless_completions_stream_carries_no_digest() {
        let frames =
            b"data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":0}}\n\ndata: [DONE]\n\n";
        for framing in [SseFraming::Chunked, SseFraming::ContentLength] {
            let RouteAttemptResult::Delivered { output_digests, .. } =
                relay_completions_sse(frames, framing).await
            else {
                panic!("expected a delivered result");
            };
            assert!(output_digests.response.is_none());
        }
    }

    #[tokio::test]
    async fn relay_error_echoes_served_by_header_only_when_set() {
        let body = br#"{"error":{"message":"boom","type":"server_error","param":null,"code":"upstream_failed"}}"#;
        let header = format!(
            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let probe_for = |header: &str| ResponseProbe {
            buffered: header.as_bytes().to_vec(),
            header_end: header.len(),
            status_code: 500,
            retryable_context_overflow: false,
        };

        // A non-2xx response from a resolved `x-mesh-target` peer must still
        // echo `x-mesh-served-by` -- the client asked to reach that peer
        // specifically and needs to know the error came from there.
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task_header = header.clone();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_error_response(
                &mut client,
                &mut upstream_reader,
                probe_for(&task_header),
                Some("ab12cd34"),
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap();
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut with_served_by = Vec::new();
        socket.read_to_end(&mut with_served_by).await.unwrap();
        task.await.unwrap();
        let with_served_by_text = String::from_utf8_lossy(&with_served_by);
        assert!(
            with_served_by_text.contains("x-mesh-served-by: ab12cd34\r\n"),
            "a non-2xx response from a resolved peer must echo x-mesh-served-by: {with_served_by_text}"
        );
        assert!(with_served_by.ends_with(body));

        // Absent `served_by`: no header line added.
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task_header = header.clone();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_error_response(
                &mut client,
                &mut upstream_reader,
                probe_for(&task_header),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .unwrap();
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut without_served_by = Vec::new();
        socket.read_to_end(&mut without_served_by).await.unwrap();
        task.await.unwrap();
        assert!(!String::from_utf8_lossy(&without_served_by).contains("x-mesh-served-by"));
    }

    #[tokio::test]
    async fn relay_success_excludes_bytes_read_past_declared_content_length() {
        let body = br#"{"id":"chatcmpl-safe"}"#;
        let overread = b"NEXT-RESPONSE-MUST-NOT-BE-CAPTURED";
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let mut buffered = header.clone().into_bytes();
        buffered.extend_from_slice(body);
        buffered.extend_from_slice(overread);
        let captured = Arc::new(Captures::default());
        let captures: Arc<dyn OpenAiArtifactCapture> = captured.clone();
        let task_header = header.clone();
        let request_id = RequestId::new();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            let observer = OpenAiRouteObserver::capture_test_observer(request_id, &captures);
            let mut empty_reader = tokio::io::empty();
            relay_success_response(
                &mut client,
                &mut empty_reader,
                ResponseProbe {
                    buffered,
                    header_end: task_header.len(),
                    status_code: 200,
                    retryable_context_overflow: false,
                },
                ParsedResponseHeaders {
                    chunked: false,
                    header_end: task_header.len(),
                    status_code: 200,
                    content_length: Some(body.len()),
                    content_type: Some("application/json; charset=utf-8".to_owned()),
                    client_nonce: None,
                    nonce_origin: None,
                    served_model: Default::default(),
                },
                ResponseRetryPolicy::next_target_available(false),
                None,
                observer,
                request_id,
            )
            .await
            .unwrap();
        });
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut client_response = Vec::new();
        socket.read_to_end(&mut client_response).await.unwrap();
        task.await.unwrap();

        let mut expected = header.as_bytes().to_vec();
        let line = format!("x-request-id: {}\r\n", request_id.as_uuid()).into_bytes();
        expected.splice(expected.len() - 2..expected.len() - 2, line);
        expected.extend_from_slice(body);
        assert_eq!(client_response, expected);
        let captures = captured.0.lock().unwrap();
        assert_eq!(captures[0].1, body);
        assert!(
            !captures[0]
                .1
                .windows(overread.len())
                .any(|part| part == overread)
        );
    }

    // issue #2352, papercut 4: the node assigns a canonical id to every
    // request; the OpenAI response must echo it like the management API.
    #[tokio::test]
    async fn relay_error_response_echoes_the_canonical_request_id() {
        use tokio::io::AsyncWriteExt;

        let body = br#"{"error":{"message":"context overflow"}}"#;
        let request_id = RequestId::new();
        let header = format!(
            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let probe = ResponseProbe {
            buffered: header.as_bytes().to_vec(),
            header_end: header.len(),
            status_code: 400,
            retryable_context_overflow: false,
        };

        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_error_response(
                &mut client,
                &mut upstream_reader,
                probe,
                None,
                OpenAiRouteObserver::default(),
                request_id,
            )
            .await
            .unwrap();
        });

        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut response = Vec::new();
        socket.read_to_end(&mut response).await.unwrap();
        task.await.unwrap();

        let response_text = String::from_utf8_lossy(&response);
        assert!(
            response_text.contains(&format!("x-request-id: {}", request_id.as_uuid())),
            "an error response must echo the canonical request id: {response_text}"
        );
    }

    // issue #2352, papercut 4: plain /v1/chat/completions answers take this
    // passthrough path (streamed or not); the response head must carry the
    // canonical request id.
    #[tokio::test]
    async fn relay_success_response_echoes_the_canonical_request_id() {
        let body = br#"{"id":"chatcmpl-safe"}"#;
        let request_id = RequestId::new();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let parsed = ParsedResponseHeaders {
            header_end: header.len(),
            status_code: 200,
            content_length: Some(body.len()),
            content_type: Some("application/json".to_owned()),
            chunked: false,
            client_nonce: None,
            nonce_origin: None,
            served_model: Default::default(),
        };
        let probe = ResponseProbe {
            buffered: header.as_bytes().to_vec(),
            header_end: header.len(),
            status_code: 200,
            retryable_context_overflow: false,
        };
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            let (client, _) = listener.accept().await.unwrap();
            let mut client: ClientStream = client.into();
            relay_success_response(
                &mut client,
                &mut upstream_reader,
                probe,
                parsed,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                request_id,
            )
            .await
            .unwrap();
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut socket = ClientStream::connect(address).await.unwrap();
        let mut response = Vec::new();
        socket.read_to_end(&mut response).await.unwrap();
        task.await.unwrap();

        let response_text = String::from_utf8_lossy(&response);
        assert!(
            response_text.contains(&format!("x-request-id: {}", request_id.as_uuid())),
            "the OpenAI response must echo the canonical request id: {response_text}"
        );
    }
}
