use super::cache_cost::parse_cache_cost_from_json_body;
use super::common::{
    ResponseRetryPolicy, RouteAttemptResult, parse_token_usage_from_json_body,
    retryable_quality_result, retryable_route_result_from_error,
};
use super::probe::{
    ParsedResponseHeaders, RESPONSE_BODY_IDLE_TIMEOUT, ResponseBodyReadLimits, ResponseProbe,
    append_capsule_nonce_headers, append_mesh_request_id_header, append_mesh_served_by_header,
    read_transformed_response_body, try_parse_response_headers,
};
use super::relay::relay_error_response;
use crate::logging::OpenAiRouteObserver;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::response_adapter;
use anyhow::{Context, Result, anyhow};
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::chat::identifiers::normalize_chat_completion_json_body;
use tokio::io::{AsyncRead, AsyncWriteExt};

const MAX_TRANSFORMED_RESPONSE_BODY_BYTES: usize = 8 * 1024 * 1024;
const TRANSFORMED_RESPONSE_READ_LIMITS: ResponseBodyReadLimits = ResponseBodyReadLimits {
    max_body_bytes: MAX_TRANSFORMED_RESPONSE_BODY_BYTES,
    idle_timeout: RESPONSE_BODY_IDLE_TIMEOUT,
};

/// Read the whole upstream body for a relay that rebuilds the response,
/// decoding chunked transfer coding so only the payload is kept.
async fn read_whole_response_body<R: AsyncRead + Unpin>(
    reader: &mut R,
    buffered: &mut Vec<u8>,
    parsed: &ParsedResponseHeaders,
) -> Result<Vec<u8>> {
    if !parsed.chunked {
        let body_end = read_transformed_response_body(
            reader,
            buffered,
            parsed.header_end,
            parsed.content_length,
            TRANSFORMED_RESPONSE_READ_LIMITS,
        )
        .await?;
        return Ok(buffered[parsed.header_end..body_end].to_vec());
    }
    let mut framed = super::body_reader::BodyReader::new(
        reader,
        buffered[parsed.header_end..].to_vec(),
        true,
        None,
    );
    let mut output = Vec::new();
    while let Some(bytes) =
        tokio::time::timeout(TRANSFORMED_RESPONSE_READ_LIMITS.idle_timeout, framed.next()).await??
    {
        if output.len().saturating_add(bytes.len())
            > TRANSFORMED_RESPONSE_READ_LIMITS.max_body_bytes
        {
            return Err(anyhow!("upstream response exceeds body limit"));
        }
        output.extend(bytes);
    }
    Ok(output)
}

/// Relay a chat-completions upstream response translated into Responses-API JSON.
// Keep this wrapper's transport arguments aligned with the sibling protocol
// relays; the final argument is the ingress-owned Responses state.
#[allow(clippy::too_many_arguments)]
pub(in crate::network::openai::response) async fn relay_translated_responses_json<
    R: AsyncRead + Unpin,
>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    retry_policy: ResponseRetryPolicy,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    request_id: RequestId,
    responses_turn: Option<&skippy_inference_api::responses::ResponsesTurn>,
) -> Result<RouteAttemptResult> {
    relay_translated_json(
        tcp_stream,
        reader,
        probe,
        retry_policy,
        served_by,
        route_observer,
        request_id,
        false,
        responses_turn,
    )
    .await
}

pub(in crate::network::openai::response) async fn relay_translated_messages_json<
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
    relay_translated_json(
        tcp_stream,
        reader,
        probe,
        retry_policy,
        served_by,
        route_observer,
        request_id,
        true,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(in crate::network::openai::response) async fn relay_translated_json<R: AsyncRead + Unpin>(
    tcp_stream: &mut ClientStream,
    reader: &mut R,
    probe: ResponseProbe,
    retry_policy: ResponseRetryPolicy,
    served_by: Option<&str>,
    route_observer: OpenAiRouteObserver<'_>,
    request_id: RequestId,
    anthropic: bool,
    responses_turn: Option<&skippy_inference_api::responses::ResponsesTurn>,
) -> Result<RouteAttemptResult> {
    if let Some(result) = super::common::retry_before_relay(&probe, retry_policy) {
        return Ok(result);
    }

    if !anthropic && !(200..300).contains(&probe.status_code) {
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
    let status_code = if anthropic { probe.status_code } else { 200 };
    let mut buffered = probe.buffered;
    let parsed = try_parse_response_headers(&buffered)?
        .ok_or_else(|| anyhow!("incomplete HTTP response"))?;
    let body = match read_whole_response_body(reader, &mut buffered, &parsed).await {
        Ok(body) => body,
        // Nothing has reached the client yet, so another target can still
        // answer, also when the client asked for a stream.
        Err(err) => return Ok(retryable_route_result_from_error(&err)),
    };
    let body = body.as_slice();
    if let Some(result) = retryable_quality_result(body, retry_policy) {
        return Ok(result);
    }
    // This node words the error itself when the backend sent none it can relay.
    let mut own_error = false;
    let translated_body = if anthropic {
        let value = match serde_json::from_slice::<serde_json::Value>(body) {
            Ok(value) if (200..300).contains(&status_code) => value,
            Ok(value) if !value["error"].is_null() => {
                // Without a message to relay, the translator words one.
                own_error = !value["error"]["message"].is_string();
                value
            }
            Ok(_) => {
                own_error = true;
                serde_json::json!({"error":{"type":"server_error","message":format!("upstream returned HTTP {status_code} without an error envelope")}})
            }
            Err(_) if !(200..300).contains(&status_code) => {
                own_error = true;
                serde_json::json!({"error":{"type":"server_error","message":format!("upstream returned HTTP {status_code} without a JSON error body")}})
            }
            // JSON that stops early may be a cut body, unless its framing says it is whole.
            Err(error) if error.is_eof() && parsed.body_ends_with_connection() => {
                return Ok(RouteAttemptResult::RetryableUnavailable);
            }
            Err(_) => return Ok(RouteAttemptResult::RetryableUpstreamUnavailable),
        };
        match skippy_inference_api::anthropic::translate_chat_value(&value) {
            Ok(message) => serde_json::to_vec(&message)?,
            // The host answered in full: asking it again only pays for the same answer twice.
            Err(_) => return Ok(RouteAttemptResult::RetryableUpstreamUnavailable),
        }
    } else {
        match responses_turn {
            Some(turn) => {
                let chat: serde_json::Value = serde_json::from_slice(body)
                    .context("parse chat completion for Responses translation")?;
                serde_json::to_vec(&turn.try_finish_chat_completion(&chat)?)?
            }
            None => response_adapter::translate_chat_completion_to_responses(body)?,
        }
    };
    let usage = parse_token_usage_from_json_body(body);
    let cache_cost = parse_cache_cost_from_json_body(body);
    let status = http::StatusCode::from_u16(status_code)
        .ok()
        .and_then(|status| status.canonical_reason())
        .unwrap_or("Response");
    // Digest the chat.completion body the serving node served, normalized as
    // `relay_normalized_chat_completion_json` normalizes it, never the
    // Responses/Anthropic reshape sent on to the client: the serving node
    // digests the chat.completion it served, so a digest of the reshape never
    // matches it and every translated exchange reads as a disagreement.
    let served_chat_body =
        normalize_chat_completion_json_body(body).unwrap_or_else(|| body.to_vec());
    // The digests stay those of the served body, but the exchange is failed
    // when the reshape the client receives is an error (a failed Responses
    // object, an Anthropic error) even though the backend's 200 looked fine.
    let output_digests = crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_body(
        &served_chat_body,
    )
    .with_client_visible_error(&translated_body);
    let mut header = format!(
        "HTTP/1.1 {status_code} {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        translated_body.len()
    );
    if own_error {
        header.push_str(tcp_stream.response_headers());
    } else {
        append_capsule_nonce_headers(
            &mut header,
            parsed.client_nonce.as_deref(),
            parsed.nonce_origin.as_deref(),
        );
        append_mesh_request_id_header(&mut header, request_id);
    }
    parsed.served_model.append_to(&mut header);
    append_mesh_served_by_header(&mut header, served_by);
    header.push_str("Connection: close\r\n\r\n");
    tcp_stream
        .write_all(header.as_bytes())
        .await
        .map_err(super::common::RelayIoError::DownstreamWrite)?;
    tcp_stream
        .write_all(&translated_body)
        .await
        .map_err(super::common::RelayIoError::DownstreamWrite)?;
    route_observer.capture_response_body(&translated_body, Some("application/json"));
    let _ = tcp_stream.shutdown().await;
    Ok(RouteAttemptResult::Delivered {
        status_code,
        usage,
        cache_cost,
        output_digests,
    })
}

/// Relay a chat-completions upstream response through JSON body normalization.
pub(in crate::network::openai::response) async fn relay_normalized_chat_completion_json<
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
    if let Some(result) = super::common::retry_before_relay(&probe, retry_policy) {
        return Ok(result);
    }

    if !(200..300).contains(&probe.status_code) {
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
    let mut buffered = probe.buffered;
    let parsed = try_parse_response_headers(&buffered)?
        .ok_or_else(|| anyhow!("incomplete HTTP response"))?;
    // The response goes out with a fresh Content-Length, so a chunked
    // upstream body must be decoded first or its framing reaches the client.
    let body = read_whole_response_body(reader, &mut buffered, &parsed).await?;
    let body = body.as_slice();
    let normalized_body =
        normalize_chat_completion_json_body(body).unwrap_or_else(|| body.to_vec());
    if let Some(result) = retryable_quality_result(&normalized_body, retry_policy) {
        return Ok(result);
    }
    let usage = parse_token_usage_from_json_body(&normalized_body);
    let cache_cost = parse_cache_cost_from_json_body(&normalized_body);
    // The whole (non-streamed) chat.completion body is in hand here — the
    // point the host can digest the REAL response and lift the model's
    // `tool_calls` / `reasoning_content` for the terminal event. This branch
    // preserves the chat.completion shape (tool_calls under
    // `choices[].message.tool_calls`), so a real `tool_calls_digest` /
    // `reasoning_digest` becomes available whenever the model emitted either.
    let output_digests =
        crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_body(&normalized_body);
    let mut header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        normalized_body.len()
    );
    append_capsule_nonce_headers(
        &mut header,
        parsed.client_nonce.as_deref(),
        parsed.nonce_origin.as_deref(),
    );
    parsed.served_model.append_to(&mut header);
    append_mesh_served_by_header(&mut header, served_by);
    append_mesh_request_id_header(&mut header, request_id);
    header.push_str("Connection: close\r\n\r\n");
    tcp_stream
        .write_all(header.as_bytes())
        .await
        .map_err(super::common::RelayIoError::DownstreamWrite)?;
    tcp_stream
        .write_all(&normalized_body)
        .await
        .map_err(super::common::RelayIoError::DownstreamWrite)?;
    route_observer.capture_response_body(&normalized_body, Some("application/json"));
    let _ = tcp_stream.shutdown().await;
    Ok(RouteAttemptResult::Delivered {
        status_code: 200,
        usage,
        cache_cost,
        output_digests,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::net::TcpListener;

    #[test]
    fn test_translate_chat_completion_to_responses_json() {
        let translated = response_adapter::translate_chat_completion_to_responses(
            serde_json::json!({
                "id": "chatcmpl_123",
                "object": "chat.completion",
                "created": 1234,
                "model": "test-model",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "hello from mesh"},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8
                }
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        let response: serde_json::Value = serde_json::from_slice(&translated).unwrap();

        assert_eq!(response["object"], "response");
        assert_eq!(response["model"], "test-model");
        assert_eq!(response["output_text"], "hello from mesh");
        assert_eq!(response["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(response["usage"]["input_tokens"], 5);
        assert_eq!(response["usage"]["output_tokens"], 3);
        assert_eq!(response["usage"]["total_tokens"], 8);
    }

    #[test]
    fn shared_responses_adapter_emits_compaction_for_virtual_and_plugin_paths() {
        let mut request = serde_json::json!({
            "model":"qwen",
            "input":[{"type":"message","role":"user","content":"remember slate"}]
        });
        let turn = skippy_inference_api::responses::ResponsesTurn::prepare_compact(
            &mut request,
            skippy_inference_api::responses::ResponseContinuation::disabled(),
        )
        .unwrap();
        let chat = serde_json::json!({
            "choices":[{"message":{"content":"The code word is slate."},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":7,"completion_tokens":6,"total_tokens":13}
        });
        let response = crate::network::openai::virtual_model::translated_json_body(
            &chat,
            crate::network::openai::request_normalize::ResponseAdapter::OpenAiResponsesJson,
            200,
            Some(&turn),
        )
        .unwrap();
        assert_eq!(response["object"], "response.compaction");
        assert_eq!(response["usage"]["total_tokens"], 13);
        assert_eq!(response["output"][1]["type"], "compaction");
    }

    #[test]
    fn shared_responses_adapter_rejects_truncated_compaction() {
        let mut request = serde_json::json!({"model":"qwen","input":"remember slate"});
        let turn = skippy_inference_api::responses::ResponsesTurn::prepare_compact(
            &mut request,
            skippy_inference_api::responses::ResponseContinuation::disabled(),
        )
        .unwrap();
        let error = crate::network::openai::virtual_model::translated_json_body(
            &serde_json::json!({
                "choices":[{"message":{"content":"partial"},"finish_reason":"length"}],
                "usage":{"prompt_tokens":7,"completion_tokens":6,"total_tokens":13}
            }),
            crate::network::openai::request_normalize::ResponseAdapter::OpenAiResponsesJson,
            200,
            Some(&turn),
        )
        .unwrap_err();
        assert_eq!(error.status().as_u16(), 502);
    }

    #[test]
    fn shared_responses_adapter_enforces_ingress_max_tool_calls() {
        let mut request = serde_json::json!({
            "model":"qwen", "input":"one call only", "max_tool_calls":1,
            "tools":[{"type":"function","name":"same"}]
        });
        let turn = skippy_inference_api::responses::ResponsesTurn::prepare(
            &mut request,
            skippy_inference_api::responses::ResponseContinuation::disabled(),
        )
        .unwrap();
        let chat = serde_json::json!({
            "choices":[{"message":{"role":"assistant","content":null,"tool_calls":[
                {"id":"call_a","type":"function","function":{"name":"same","arguments":"{}"}},
                {"id":"call_b","type":"function","function":{"name":"same","arguments":"{}"}}
            ]},"finish_reason":"tool_calls"}]
        });
        let response = crate::network::openai::virtual_model::translated_json_body(
            &chat,
            crate::network::openai::request_normalize::ResponseAdapter::OpenAiResponsesJson,
            200,
            Some(&turn),
        )
        .unwrap();
        assert_eq!(response["status"], "failed");
        assert_eq!(response["error"]["code"], "tool_call_limit_exceeded");
        assert_eq!(response["output"], serde_json::json!([]));
        assert_eq!(response["store"], false);
    }

    #[test]
    fn shared_responses_adapter_enforces_ingress_parallel_tool_calls() {
        let mut request = serde_json::json!({
            "model":"qwen", "input":"one call only", "parallel_tool_calls":false,
            "tools":[{"type":"function","name":"same"}]
        });
        let turn = skippy_inference_api::responses::ResponsesTurn::prepare(
            &mut request,
            skippy_inference_api::responses::ResponseContinuation::disabled(),
        )
        .unwrap();
        let chat = serde_json::json!({
            "choices":[{"message":{"role":"assistant","content":null,"tool_calls":[
                {"id":"call_a","type":"function","function":{"name":"same","arguments":"{}"}},
                {"id":"call_b","type":"function","function":{"name":"same","arguments":"{}"}}
            ]},"finish_reason":"tool_calls"}]
        });
        let response = crate::network::openai::virtual_model::translated_json_body(
            &chat,
            crate::network::openai::request_normalize::ResponseAdapter::OpenAiResponsesJson,
            200,
            Some(&turn),
        )
        .unwrap();
        assert_eq!(response["status"], "failed");
        assert_eq!(response["error"]["code"], "tool_call_limit_exceeded");
        assert_eq!(response["output"], serde_json::json!([]));
        assert_eq!(response["store"], false);
        assert_eq!(response["parallel_tool_calls"], false);
    }

    #[tokio::test]
    async fn relay_normalized_chat_completion_json_adds_missing_tool_call_id() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let body = br#"{"id":"chatcmpl-a","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"lookup_fixture_fact","arguments":"{\"key\":\"codeword\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":2,"completion_tokens":4,"total_tokens":6}}"#;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 201,
                retryable_context_overflow: false,
            };
            relay_normalized_chat_completion_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .expect("relay")
        });

        upstream_writer.write_all(body).await.unwrap();
        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        tokio::time::timeout(Duration::from_secs(1), client.read_to_end(&mut output))
            .await
            .expect("relay should not wait for upstream keep-alive close")
            .unwrap();
        drop(upstream_writer);
        let route_result = server_task.await.expect("server task");
        let body_start = output
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|index| index + 4)
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&output[body_start..]).unwrap();

        assert!(output.starts_with(b"HTTP/1.1 200 OK\r\n"));

        // Destructure rather than compare the whole `Delivered` literal: this
        // relay now also carries real `output_digests` over the served body,
        // so assert the status/usage as before AND that the tool_calls digest
        // is present (the body carried a tool call) and matches the same
        // construction applied directly to the served (id-normalized) body.
        let RouteAttemptResult::Delivered {
            status_code,
            usage,
            cache_cost,
            output_digests,
        } = route_result
        else {
            panic!("expected Delivered, got {route_result:?}");
        };
        assert_eq!(status_code, 200);
        assert_eq!(
            usage,
            Some(mesh_llm_events::logging::events::TokenUsage {
                prompt_tokens: Some(2),
                cached_prompt_tokens: None,
                completion_tokens: Some(4),
                total_tokens: Some(6),
            })
        );
        assert_eq!(cache_cost, None);
        assert_eq!(
            output_digests.tool_calls.map(hex::encode),
            crate::plugin::openai_exchange::request_body_digest(
                &parsed["choices"][0]["message"]["tool_calls"].clone(),
                None
            )
        );
        assert!(output_digests.response.is_some());
        assert_eq!(
            parsed["choices"][0]["message"]["tool_calls"][0]["id"],
            "call_mesh_chatcmpl_a_0_0"
        );
        assert_eq!(
            parsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "lookup_fixture_fact"
        );
    }

    #[tokio::test]
    async fn relay_normalized_chat_completion_json_echoes_capsule_nonce_headers() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let body = br#"{"id":"chatcmpl-a","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nx-capsule-client-nonce: nonce-under-test\r\nx-capsule-nonce-origin: frontend\r\n\r\n",
            body.len()
        );
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 200,
                retryable_context_overflow: false,
            };
            relay_normalized_chat_completion_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .expect("relay")
        });

        upstream_writer.write_all(body).await.unwrap();
        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        tokio::time::timeout(Duration::from_secs(1), client.read_to_end(&mut output))
            .await
            .expect("relay should not wait for upstream keep-alive close")
            .unwrap();
        drop(upstream_writer);
        server_task.await.expect("server task");

        let output_text = String::from_utf8_lossy(&output);
        assert!(
            output_text.contains("x-capsule-client-nonce: nonce-under-test\r\n"),
            "public-proxy JSON response must echo the client nonce header: {output_text}"
        );
        assert!(
            output_text.contains("x-capsule-nonce-origin: frontend\r\n"),
            "public-proxy JSON response must echo the nonce origin marker: {output_text}"
        );
    }

    /// A backend can answer HTTP 200 with an OpenAI error envelope. The
    /// normalizing relay (the one the plugin endpoint's chat completions take)
    /// still hands the client that error body, and marks it so the terminal
    /// event classes the exchange as failed.
    #[tokio::test]
    async fn relay_normalized_chat_completion_json_marks_an_error_body_under_http_200() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let body = br#"{"error":{"message":"model crashed","type":"server_error"}}"#;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 200,
                retryable_context_overflow: false,
            };
            relay_normalized_chat_completion_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .expect("relay")
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        client.read_to_end(&mut output).await.unwrap();
        let route_result = server_task.await.expect("server task");

        assert!(output.starts_with(b"HTTP/1.1 200"));
        let body_start = output
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|index| index + 4)
            .unwrap();
        let sent: serde_json::Value = serde_json::from_slice(&output[body_start..]).unwrap();
        assert_eq!(sent["error"]["message"], "model crashed");
        let RouteAttemptResult::Delivered {
            status_code,
            output_digests,
            ..
        } = route_result
        else {
            panic!("expected Delivered, got {route_result:?}");
        };
        assert_eq!(status_code, 200);
        assert!(output_digests.error_body);
    }

    /// A plausible 200 chat completion can still become a failed Responses
    /// object (here the turn's `max_tool_calls` is exceeded). The client gets
    /// that object under 200, the digests stay those of the served body, and
    /// the delivered result is marked so the terminal event is not a success.
    #[tokio::test]
    async fn relay_translated_responses_json_marks_a_failed_translation() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut request = serde_json::json!({
            "model":"qwen", "input":"one call only", "max_tool_calls":1,
            "tools":[{"type":"function","name":"same"}]
        });
        let turn = skippy_inference_api::responses::ResponsesTurn::prepare(
            &mut request,
            skippy_inference_api::responses::ResponseContinuation::disabled(),
        )
        .unwrap();
        let body = br#"{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_a","type":"function","function":{"name":"same","arguments":"{}"}},{"id":"call_b","type":"function","function":{"name":"same","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 200,
                retryable_context_overflow: false,
            };
            relay_translated_responses_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
                Some(&turn),
            )
            .await
            .expect("relay")
        });
        upstream_writer.write_all(body).await.unwrap();
        drop(upstream_writer);
        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        client.read_to_end(&mut output).await.unwrap();
        let route_result = server_task.await.expect("server task");

        assert!(output.starts_with(b"HTTP/1.1 200"));
        let body_start = output
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|index| index + 4)
            .unwrap();
        let sent: serde_json::Value = serde_json::from_slice(&output[body_start..]).unwrap();
        assert_eq!(sent["status"], "failed");
        let RouteAttemptResult::Delivered { output_digests, .. } = route_result else {
            panic!("expected Delivered, got {route_result:?}");
        };
        assert!(output_digests.error_body);
        assert_eq!(
            output_digests.response.map(hex::encode),
            crate::plugin::openai_exchange::request_body_digest(
                &serde_json::from_slice::<serde_json::Value>(body).unwrap(),
                Some(body),
            ),
            "the digest stays that of the served chat completion"
        );
    }

    #[tokio::test]
    async fn relay_normalized_chat_completion_json_decodes_chunked_upstream_body() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // An OpenAI-compatible endpoint may answer a non-streamed completion
        // with `Transfer-Encoding: chunked`. The relay sends the body on with
        // its own Content-Length, so the chunk framing must not reach the client.
        let body = br#"{"id":"chatcmpl-a","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
        let (first, second) = body.split_at(body.len() / 2);
        let mut chunked = Vec::new();
        for part in [first, second] {
            chunked.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            chunked.extend_from_slice(part);
            chunked.extend_from_slice(b"\r\n");
        }
        chunked.extend_from_slice(b"0\r\n\r\n");
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n".to_string();
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 200,
                retryable_context_overflow: false,
            };
            relay_normalized_chat_completion_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .expect("relay")
        });

        upstream_writer.write_all(&chunked).await.unwrap();
        drop(upstream_writer);
        let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        tokio::time::timeout(Duration::from_secs(1), client.read_to_end(&mut output))
            .await
            .expect("relay should finish once the upstream body ends")
            .unwrap();
        let route_result = server_task.await.expect("server task");

        let body_start = output
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .map(|index| index + 4)
            .unwrap();
        let headers = String::from_utf8_lossy(&output[..body_start]).to_ascii_lowercase();
        let response_body = &output[body_start..];
        assert!(
            headers.contains(&format!("content-length: {}\r\n", response_body.len())),
            "Content-Length must count the decoded body: {headers}"
        );
        assert!(!headers.contains("transfer-encoding"), "{headers}");
        let parsed: serde_json::Value =
            serde_json::from_slice(response_body).unwrap_or_else(|error| {
                panic!(
                    "client must receive the JSON without chunk framing ({error}): {}",
                    String::from_utf8_lossy(response_body)
                )
            });
        assert_eq!(parsed["choices"][0]["message"]["content"], "hi");
        let RouteAttemptResult::Delivered { usage, .. } = route_result else {
            panic!("expected Delivered, got {route_result:?}");
        };
        assert_eq!(
            usage,
            Some(mesh_llm_events::logging::events::TokenUsage {
                prompt_tokens: Some(1),
                cached_prompt_tokens: None,
                completion_tokens: Some(1),
                total_tokens: Some(2),
            })
        );
    }

    #[tokio::test]
    async fn translated_responses_json_reports_client_visible_status_and_usage() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let body = br#"{"id":"chatcmpl-a","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":4,"total_tokens":6}}"#;
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 201,
                retryable_context_overflow: false,
            };
            relay_translated_responses_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
                None,
            )
            .await
            .expect("relay")
        });

        upstream_writer.write_all(body).await.unwrap();
        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        tokio::time::timeout(Duration::from_secs(1), client.read_to_end(&mut output))
            .await
            .expect("relay should not wait for upstream keep-alive close")
            .unwrap();
        drop(upstream_writer);
        let route_result = server_task.await.expect("server task");

        assert!(output.starts_with(b"HTTP/1.1 200 OK\r\n"));
        let RouteAttemptResult::Delivered {
            status_code,
            usage,
            cache_cost,
            output_digests,
        } = route_result
        else {
            panic!("expected Delivered, got {route_result:?}");
        };
        assert_eq!(status_code, 200);
        assert_eq!(
            usage,
            Some(mesh_llm_events::logging::events::TokenUsage {
                prompt_tokens: Some(2),
                cached_prompt_tokens: None,
                completion_tokens: Some(4),
                total_tokens: Some(6),
            })
        );
        assert_eq!(cache_cost, None);
        // This response had no tool call, so the tool_calls digest stays
        // absent (honest null); the response digest is still real.
        assert!(output_digests.tool_calls.is_none());
        assert!(output_digests.response.is_some());
    }

    /// Which relay a non-streamed upstream chat.completion goes through.
    #[derive(Clone, Copy)]
    enum Relay {
        Chat,
        Responses,
        Anthropic,
    }

    /// Relays one non-streamed upstream chat.completion body and returns the
    /// response digest the requester's terminal event carries for it.
    async fn response_digest_via(relay: Relay, body: &'static [u8]) -> Option<String> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 200,
                retryable_context_overflow: false,
            };
            let policy = ResponseRetryPolicy::next_target_available(false);
            let observer = OpenAiRouteObserver::default();
            match relay {
                Relay::Chat => {
                    relay_normalized_chat_completion_json(
                        &mut client_socket,
                        &mut upstream_reader,
                        probe,
                        policy,
                        None,
                        observer,
                        RequestId::new(),
                    )
                    .await
                }
                Relay::Responses | Relay::Anthropic => {
                    relay_translated_json(
                        &mut client_socket,
                        &mut upstream_reader,
                        probe,
                        policy,
                        None,
                        observer,
                        RequestId::new(),
                        matches!(relay, Relay::Anthropic),
                        None,
                    )
                    .await
                }
            }
            .expect("relay")
        });
        upstream_writer.write_all(body).await.unwrap();
        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        tokio::time::timeout(Duration::from_secs(1), client.read_to_end(&mut output))
            .await
            .expect("relay closes the client")
            .unwrap();
        drop(upstream_writer);
        let RouteAttemptResult::Delivered { output_digests, .. } = server_task.await.unwrap()
        else {
            panic!("expected Delivered");
        };
        output_digests.response.map(hex::encode)
    }

    const SERVED_CHAT_COMPLETION: &[u8] = br#"{"id":"chatcmpl-r","object":"chat.completion","created":1,"model":"qwen","choices":[{"index":0,"message":{"role":"assistant","content":"Blue"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}"#;

    /// A requester asking through /v1/responses gets the
    /// same response digest as one asking through /v1/chat/completions for
    /// the same served answer -- the digest on the serving node's event -- so
    /// the two events agree instead of reading as a disagreement.
    #[tokio::test]
    async fn a_responses_request_digests_the_served_chat_completion() {
        let chat = response_digest_via(Relay::Chat, SERVED_CHAT_COMPLETION).await;
        assert!(chat.is_some());
        assert_eq!(
            response_digest_via(Relay::Responses, SERVED_CHAT_COMPLETION).await,
            chat
        );
    }

    #[tokio::test]
    async fn an_anthropic_request_digests_the_served_chat_completion() {
        let chat = response_digest_via(Relay::Chat, SERVED_CHAT_COMPLETION).await;
        assert!(chat.is_some());
        assert_eq!(
            response_digest_via(Relay::Anthropic, SERVED_CHAT_COMPLETION).await,
            chat
        );
    }

    // issue #2352, papercut 4: the translated JSON head (Responses-API and
    // Anthropic-Messages JSON) must echo the canonical request id.
    #[tokio::test]
    async fn relay_translated_json_echoes_the_canonical_request_id() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let body = br#"{"id":"chatcmpl-a","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":4,"total_tokens":6}}"#;
        let request_id = RequestId::new();
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let header = format!(
            "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let header_end = header.len();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            let probe = ResponseProbe {
                buffered: header.into_bytes(),
                header_end,
                status_code: 201,
                retryable_context_overflow: false,
            };
            relay_translated_responses_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                request_id,
                None,
            )
            .await
            .expect("relay")
        });

        upstream_writer.write_all(body).await.unwrap();
        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        tokio::time::timeout(Duration::from_secs(1), client.read_to_end(&mut output))
            .await
            .expect("relay should not wait for upstream keep-alive close")
            .unwrap();
        drop(upstream_writer);
        server_task.await.expect("server task");

        let head = String::from_utf8_lossy(&output);
        assert!(
            head.contains(&format!("x-request-id: {}", request_id.as_uuid())),
            "the translated JSON head must echo the canonical request id: {head}"
        );
    }

    // issue #2352, papercut 4: the normalized chat-completions JSON head must
    // echo the canonical request id.
    #[tokio::test]
    async fn relay_normalized_chat_completion_json_echoes_the_canonical_request_id() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let body = br#"{"id":"chatcmpl-rid","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":4,"total_tokens":6}}"#;
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let probe = ResponseProbe {
            buffered: header.as_bytes().to_vec(),
            header_end: header.len(),
            status_code: 200,
            retryable_context_overflow: false,
        };
        let (mut upstream_writer, mut upstream_reader) = tokio::io::duplex(64 * 1024);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let (client_socket, _) = listener.accept().await.unwrap();
            let mut client_socket: ClientStream = client_socket.into();
            relay_normalized_chat_completion_json(
                &mut client_socket,
                &mut upstream_reader,
                probe,
                ResponseRetryPolicy::next_target_available(false),
                None,
                OpenAiRouteObserver::default(),
                RequestId::new(),
            )
            .await
            .expect("relay")
        });

        upstream_writer.write_all(body).await.unwrap();
        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        client.read_to_end(&mut output).await.unwrap();
        drop(upstream_writer);
        server_task.await.expect("server task");

        let head = String::from_utf8_lossy(&output);
        assert!(
            head.contains("x-request-id: "),
            "the normalized chat JSON head must echo the canonical request id: {head}"
        );
    }
}
