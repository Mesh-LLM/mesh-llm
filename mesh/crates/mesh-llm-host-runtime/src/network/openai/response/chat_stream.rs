use super::cache_cost::{CacheCostObservation, parse_cache_cost_from_json_body};
use super::common::{
    CommittedStreamFailureCause, ResponseRetryPolicy, RouteAttemptResult,
    parse_token_usage_from_json_body, sse_data_frame_is_openai_error,
};
use super::probe::{
    ResponseProbe, append_mesh_request_id_header, append_mesh_served_by_header,
    response_is_event_stream, try_parse_response_headers,
};
use super::relay::{relay_error_response, relay_success_response};
use super::sse_frames::{frame_data, is_keep_alive};
use super::stream_translation::{StreamedChatAssembly, relay_keep_alive, write_captured_sse_event};
use crate::logging::{OpenAiRouteObserver, OpenAiStreamArtifactCapture};
use crate::network::openai::client_stream::ClientStream;
use anyhow::{Result, anyhow};
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::chat::identifiers::ChatStreamNormalizationState;
use tokio::io::{AsyncRead, AsyncWriteExt};

pub(in crate::network::openai::response) async fn relay_translated_messages_stream<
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
    relay_chat_protocol_stream(
        tcp_stream,
        reader,
        probe,
        retry_policy,
        served_by,
        route_observer,
        true,
        request_id,
    )
    .await
}

async fn write_chat_protocol_event(
    tcp_stream: &mut ClientStream,
    capture: &mut Option<OpenAiStreamArtifactCapture>,
    messages: &mut Option<skippy_inference_api::anthropic::MessagesWireStream>,
    data: &str,
) -> Result<()> {
    if let Some(messages) = messages {
        for event in messages.push(data)? {
            write_captured_sse_event(
                tcp_stream,
                capture,
                Some(event.event_name()),
                &serde_json::to_string(&event)?,
            )
            .await?;
        }
    } else {
        write_captured_sse_event(tcp_stream, capture, None, data).await?;
    }
    Ok(())
}

struct ChatProtocolRelayState {
    normalization: ChatStreamNormalizationState,
    messages: Option<skippy_inference_api::anthropic::MessagesWireStream>,
    /// Folds the same normalized chat frames the serving host assembled, so a
    /// translated Messages stream seals the response digest on this half too.
    assembly: StreamedChatAssembly,
    observed_usage: Option<TokenUsage>,
    observed_cache_cost: Option<CacheCostObservation>,
    done_seen: bool,
    first_chunk_seen: bool,
    upstream_error_seen: bool,
}

impl ChatProtocolRelayState {
    fn new(anthropic: bool) -> Self {
        Self {
            normalization: ChatStreamNormalizationState::default(),
            messages: anthropic.then(skippy_inference_api::anthropic::MessagesWireStream::new),
            assembly: StreamedChatAssembly::default(),
            observed_usage: None,
            observed_cache_cost: None,
            done_seen: false,
            first_chunk_seen: false,
            upstream_error_seen: false,
        }
    }

    async fn relay_frame(
        &mut self,
        tcp_stream: &mut ClientStream,
        response_capture: &mut Option<OpenAiStreamArtifactCapture>,
        route_observer: &OpenAiRouteObserver<'_>,
        frame: &str,
    ) -> Result<()> {
        match frame_data(frame) {
            Some(data) => {
                self.relay_data(tcp_stream, response_capture, route_observer, &data)
                    .await
            }
            None => relay_keep_alive(tcp_stream, is_keep_alive(frame)).await,
        }
    }

    async fn relay_data(
        &mut self,
        tcp_stream: &mut ClientStream,
        response_capture: &mut Option<OpenAiStreamArtifactCapture>,
        route_observer: &OpenAiRouteObserver<'_>,
        data: &str,
    ) -> Result<()> {
        if data == "[DONE]" {
            self.done_seen = true;
            return write_chat_protocol_event(
                tcp_stream,
                response_capture,
                &mut self.messages,
                "[DONE]",
            )
            .await;
        }

        if !self.upstream_error_seen && sse_data_frame_is_openai_error(data) {
            // The upstream backend frames failures as OpenAI error bodies
            // inside a 200 stream. Relay the frame untouched, but do not
            // let it count as stream progress or terminal success.
            self.upstream_error_seen = true;
        }
        if let Some(usage) = parse_token_usage_from_json_body(data.as_bytes()) {
            self.observed_usage = Some(usage);
        }
        self.observed_cache_cost = self
            .observed_cache_cost
            .or_else(|| parse_cache_cost_from_json_body(data.as_bytes()));
        let normalized = self.normalization.normalize_data(data);
        self.assembly.ingest_chunk(&normalized);
        write_chat_protocol_event(
            tcp_stream,
            response_capture,
            &mut self.messages,
            &normalized,
        )
        .await?;
        if self.upstream_error_seen {
            return Ok(());
        }
        if self.first_chunk_seen {
            route_observer.stream_chunk();
        } else {
            route_observer.stream_first_token();
            self.first_chunk_seen = true;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::network::openai::response) async fn relay_chat_protocol_stream<
    R: AsyncRead + Unpin,
>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    retry_policy: ResponseRetryPolicy,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    anthropic: bool,
    request_id: RequestId,
) -> Result<RouteAttemptResult> {
    if let Some(result) = super::common::retry_before_relay(&probe, retry_policy) {
        return Ok(result);
    }

    if !(200..300).contains(&probe.status_code) {
        route_observer.stream_error("upstream_status");
        if anthropic {
            return super::json_adaptation::relay_translated_messages_json(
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
    if !response_is_event_stream(&parsed) {
        return if anthropic {
            super::json_adaptation::relay_translated_messages_json(
                tcp_stream,
                reader,
                probe,
                retry_policy,
                served_by,
                route_observer,
                request_id,
            )
            .await
        } else {
            relay_success_response(
                tcp_stream,
                reader,
                probe,
                parsed,
                retry_policy,
                served_by,
                route_observer,
                request_id,
            )
            .await
        };
    }

    let mut body_reader = super::body_reader::BodyReader::new(
        reader,
        probe.buffered[parsed.header_end..].to_vec(),
        parsed.chunked,
        parsed.content_length,
    );
    let mut body_cut = false;
    let mut carry = Vec::new();
    let mut state = ChatProtocolRelayState::new(anthropic);
    let mut header = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\n",
    );
    parsed.served_model.append_to(&mut header);
    append_mesh_served_by_header(&mut header, served_by);
    append_mesh_request_id_header(&mut header, request_id);
    header.push_str("Connection: close\r\n\r\n");
    tcp_stream
        .write_all(header.as_bytes())
        .await
        .map_err(super::common::RelayIoError::DownstreamWrite)?;
    let mut response_capture = route_observer.begin_stream_response_capture();
    route_observer.stream_started(None);

    loop {
        let mut processed = 0usize;
        while let Some((frame_end_rel, delimiter)) = carry[processed..]
            .windows(2)
            .position(|bytes| bytes == b"\n\n")
            .map(|offset| (offset, 2))
            .into_iter()
            .chain(
                carry[processed..]
                    .windows(4)
                    .position(|bytes| bytes == b"\r\n\r\n")
                    .map(|offset| (offset, 4)),
            )
            .min_by_key(|(offset, _)| *offset)
        {
            let frame_end = processed + frame_end_rel;
            let frame = std::str::from_utf8(&carry[processed..frame_end])?;
            processed = frame_end + delimiter;
            state
                .relay_frame(tcp_stream, &mut response_capture, &route_observer, frame)
                .await?;
            if state.done_seen {
                break;
            }
        }
        if processed > 0 {
            carry.drain(..processed);
        }

        if state.done_seen {
            break;
        }

        let bytes = match body_reader.next().await {
            Ok(Some(bytes)) => bytes,
            // The client's stream still ends properly, with an error event.
            ended => {
                body_cut = ended.is_err();
                break;
            }
        };
        carry.extend(bytes);
        if carry.len() > 8 * 1024 * 1024 {
            return Err(anyhow!("upstream SSE frame exceeds 8 MiB"));
        }
    }

    write_truncated_message(
        tcp_stream,
        &mut response_capture,
        state.messages.as_mut(),
        state.done_seen,
    )
    .await?;
    if state.upstream_error_seen {
        tcp_stream.record_exchange_outcome("backend_error");
    }
    if body_cut || !(state.done_seen || state.upstream_error_seen) {
        tcp_stream.finish_wire_bytes(
            skippy_inference_api::wire_bytes::WireBytesIncomplete::TransportError,
        );
    }
    let terminator = tcp_stream.write_all(b"0\r\n\r\n").await;
    let _ = tcp_stream.shutdown().await;
    if state.upstream_error_seen {
        // An embedded upstream error frame is terminal even when the upstream
        // never sent [DONE]: report the failure reason it carried rather than
        // a generic incomplete-stream truncation.
        route_observer.stream_error("upstream_stream_error");
        return Ok(RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::BackendError,
        });
    }
    if !state.done_seen {
        route_observer.stream_error("upstream_stream_incomplete");
        return Err(anyhow!("upstream chat stream ended before [DONE]"));
    }
    // A chunked body whose closing frame was not written is not a delivered
    // response, so it carries no response evidence.
    terminator
        .map_err(|err| anyhow::Error::new(super::common::RelayIoError::DownstreamWrite(err)))?;
    route_observer.complete_stream_response_capture(response_capture);
    route_observer.stream_completed(state.observed_usage);
    Ok(RouteAttemptResult::Delivered {
        status_code: 200,
        usage: state.observed_usage,
        cache_cost: state.observed_cache_cost,
        output_digests: state.assembly.output_digests(),
    })
}

async fn write_truncated_message(
    tcp_stream: &mut ClientStream,
    response_capture: &mut Option<OpenAiStreamArtifactCapture>,
    messages: Option<&mut skippy_inference_api::anthropic::MessagesWireStream>,
    done_seen: bool,
) -> Result<()> {
    if !done_seen && let Some(messages) = messages {
        for event in messages.truncated() {
            write_captured_sse_event(
                tcp_stream,
                response_capture,
                Some(event.event_name()),
                &serde_json::to_string(&event)?,
            )
            .await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::common::ResponseRetryPolicy;
    use super::super::probe::ResponseProbe;
    use super::relay_chat_protocol_stream;
    use crate::logging::OpenAiRouteObserver;
    use crate::network::openai::client_stream::ClientStream;
    use mesh_llm_events::logging::identifiers::RequestId;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// The Messages half that translates a chat stream seals the response
    /// digest over the same assembled chat response the serving host folded.
    #[tokio::test]
    async fn translated_messages_stream_carries_the_assembled_response_digest() {
        use super::super::common::RouteAttemptResult;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.to_vec(),
                header_end: header.len(),
                status_code: 200,
                retryable_context_overflow: false,
            };
            relay_chat_protocol_stream(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                true,
                RequestId::new(),
            )
            .await
        });
        let chunk = |delta: &str, finish: &str| {
            format!(
                "data: {{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]}}\n\n"
            )
        };
        for frame in [
            chunk("{\"role\":\"assistant\",\"content\":\"hel\"}", "null"),
            chunk("{\"content\":\"lo\"}", "\"stop\""),
            "data: [DONE]\n\n".to_owned(),
        ] {
            upstream_writer.write_all(frame.as_bytes()).await.unwrap();
        }
        upstream_writer.shutdown().await.unwrap();
        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        client.read_to_end(&mut output).await.unwrap();

        let result = server_task.await.expect("server task").unwrap();
        let RouteAttemptResult::Delivered { output_digests, .. } = result else {
            panic!("expected a delivered result");
        };
        let expected = crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_value(
            &serde_json::json!({"choices":[{"index":0,"message":{"role":"assistant","content":"hello"}}]}),
        );
        assert!(expected.response.is_some());
        assert_eq!(output_digests.response, expected.response);
    }

    // issue #2352, papercut 4: the Anthropic-Messages SSE head must echo the
    // canonical request id. The head is written before body processing, so a
    // minimal (non-completing) upstream stream is enough to capture it.
    #[tokio::test]
    async fn relay_chat_protocol_stream_echoes_the_canonical_request_id() {
        let request_id = RequestId::new();
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.to_vec(),
                header_end: header.len(),
                status_code: 200,
                retryable_context_overflow: false,
            };
            relay_chat_protocol_stream(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                true,
                request_id,
            )
            .await
        });

        upstream_writer
            .write_all(b"data: {\"type\":\"message_delta\"}\n\n")
            .await
            .unwrap();
        upstream_writer.shutdown().await.unwrap();

        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        client.read_to_end(&mut output).await.unwrap();
        let _ = server_task.await.expect("server task");

        let head = String::from_utf8_lossy(&output);
        assert!(
            head.contains(&format!("x-request-id: {}", request_id.as_uuid())),
            "the Anthropic-Messages SSE head must echo the canonical request id: {head}"
        );
    }
}
