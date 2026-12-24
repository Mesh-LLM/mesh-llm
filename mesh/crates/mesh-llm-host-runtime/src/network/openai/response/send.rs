use crate::logging::OpenAiRouteObserver;
use crate::network::openai::client_stream::ClientStream;
use tokio::io::AsyncWriteExt;

/// RFC 7230 tchar set for header field names: ASCII alphanumeric plus
/// `!#$%&'*+-.^_`|~`. We additionally forbid `:` because it terminates
/// the field-name in the wire grammar. Used to reject caller-provided
/// header names that could carry CR/LF or other injection bytes.
pub(crate) fn is_valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

/// Append a single `name: value` header line if `name` is a valid HTTP
/// header field name. CR/LF in `value` is stripped defensively. Used by
/// the `*_with_headers` writers below so a malformed header from a
/// future caller can't inject extra headers / smuggle a response.
pub(crate) fn append_safe_header(headers: &mut String, name: &str, value: &str) {
    if !is_valid_header_name(name) {
        tracing::warn!(
            "openai transport: dropping header with invalid name `{name}` (RFC 7230 tchar required)"
        );
        return;
    }
    let safe_value: String = value.chars().filter(|c| *c != '\r' && *c != '\n').collect();
    headers.push_str(name);
    headers.push_str(": ");
    headers.push_str(&safe_value);
    headers.push_str("\r\n");
}

/// Send a bounded JSON error and record it only after the exact client-visible
/// body has been written successfully.
pub(crate) async fn send_json_with_status_and_headers_observed(
    stream: ClientStream,
    code: u16,
    data: &serde_json::Value,
    extra_headers: &[(&str, String)],
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    send_json_with_status_and_headers_inner(stream, code, data, extra_headers, Some(route_observer))
        .await
}

async fn send_json_with_status_and_headers_inner(
    mut stream: ClientStream,
    code: u16,
    data: &serde_json::Value,
    extra_headers: &[(&str, String)],
    route_observer: Option<OpenAiRouteObserver<'_>>,
) -> std::io::Result<()> {
    let status = match code {
        200 => "OK",
        400 => "Bad Request",
        402 => "Payment Required",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        410 => "Gone",
        409 => "Conflict",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    };
    let body = data.to_string();
    let mut headers = format!("HTTP/1.1 {code} {status}\r\nContent-Type: application/json\r\n");
    for (name, value) in extra_headers {
        append_safe_header(&mut headers, name, value);
    }
    headers.push_str(stream.response_headers());
    headers.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    stream.write_all(headers.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.shutdown().await?;
    if let Some(route_observer) = route_observer {
        route_observer.capture_response_body(body.as_bytes(), Some("application/json"));
    }
    Ok(())
}

/// Write a locally generated OpenAI JSON error with any status.
pub(crate) async fn send_error(stream: ClientStream, code: u16, msg: &str) -> std::io::Result<()> {
    send_openai_error(stream, code, msg, None).await
}

pub async fn send_400(stream: ClientStream, msg: &str) -> std::io::Result<()> {
    send_openai_error(stream, 400, msg, None).await
}

/// Write a locally generated bounded OpenAI JSON error and record the exact
/// body only after the client write succeeds. The observer remains the narrow
/// logging boundary: it receives no request headers or arbitrary media type.
pub(crate) async fn send_error_observed(
    stream: ClientStream,
    code: u16,
    msg: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    send_openai_error(stream, code, msg, Some(route_observer)).await
}

/// A plugin's deny: the status it asked for, as `plugin_policy_denied`. A
/// status that is not a deny (a required hook that failed) is a plain error.
pub(crate) async fn send_plugin_denial_observed(
    stream: ClientStream,
    code: u16,
    msg: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    if !matches!(code, 402 | 403) {
        return send_error_observed(stream, code, msg, route_observer).await;
    }
    send_openai_error_with(
        stream,
        code,
        msg,
        Some("plugin_policy_denied"),
        None,
        Some(route_observer),
    )
    .await
}

pub(crate) async fn send_400_observed(
    stream: ClientStream,
    msg: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    send_error_observed(stream, 400, msg, route_observer).await
}

pub(crate) async fn send_409_observed(
    stream: ClientStream,
    msg: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    send_error_observed(stream, 409, msg, route_observer).await
}

pub(crate) async fn send_503_observed(
    stream: ClientStream,
    reason: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    tracing::warn!("503 → client: {reason}");
    send_error_observed(stream, 503, reason, route_observer).await
}

pub(crate) async fn send_503_with_code_observed(
    stream: ClientStream,
    reason: &str,
    error_code: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    tracing::warn!("503 → client ({error_code}): {reason}");
    send_openai_error_with(
        stream,
        503,
        reason,
        Some(error_code),
        None,
        Some(route_observer),
    )
    .await
}

/// Seconds a client is told to wait (`Retry-After`) before retrying a model
/// that is not ready here yet.
const MODEL_NOT_READY_RETRY_AFTER_SECS: u32 = 5;

/// Stable OpenAI error `code` for a model that is not ready here yet: the
/// startup models still resolving, a first load or reload, a drain, or `auto`
/// with no model ready. Other 503s keep `service_unavailable`.
const MODEL_NOT_READY_ERROR_CODE: &str = "model_not_ready";

/// 503 for a model that is not ready here yet, with `Retry-After` and the
/// stable `model_not_ready` code so clients can tell it from other outages.
pub(crate) async fn send_model_not_ready_observed(
    stream: ClientStream,
    reason: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    tracing::warn!("503 → client: {reason}");
    send_openai_error_with(
        stream,
        503,
        reason,
        Some(MODEL_NOT_READY_ERROR_CODE),
        Some(MODEL_NOT_READY_RETRY_AFTER_SECS),
        Some(route_observer),
    )
    .await
}

pub(crate) async fn send_route_not_found_observed(
    stream: ClientStream,
    reason: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    send_openai_error_with(
        stream,
        404,
        reason,
        Some("not_found"),
        None,
        Some(route_observer),
    )
    .await
}

async fn send_openai_error(
    stream: ClientStream,
    code: u16,
    msg: &str,
    route_observer: Option<OpenAiRouteObserver<'_>>,
) -> std::io::Result<()> {
    let retry_after_secs = (code == 429).then_some(5);
    send_openai_error_with(stream, code, msg, None, retry_after_secs, route_observer).await
}

/// `error_code` replaces the status's default OpenAI `code`; the Anthropic
/// shape has no code field and keeps only the header.
async fn send_openai_error_with(
    mut stream: ClientStream,
    code: u16,
    msg: &str,
    error_code: Option<&str>,
    retry_after_secs: Option<u32>,
    route_observer: Option<OpenAiRouteObserver<'_>>,
) -> std::io::Result<()> {
    let status = match code {
        200 => "OK",
        401 => "Unauthorized",
        402 => "Payment Required",
        403 => "Forbidden",
        404 => "Not Found",
        410 => "Gone",
        409 => "Conflict",
        413 => "Payload Too Large",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Bad Request",
    };
    let body = if stream.is_anthropic() {
        let kind = match code {
            400 | 422 => "invalid_request_error",
            401 => "authentication_error",
            402 | 403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            503 | 529 => "overloaded_error",
            _ => "api_error",
        };
        serde_json::to_vec(
            &serde_json::json!({"type":"error", "error":{"type":kind,"message":msg}}),
        )?
    } else {
        openai_error_body(
            code,
            msg,
            error_code.unwrap_or(openai_error_code_for_status(code)),
        )
    };
    let retry_after = retry_after_secs
        .map(|secs| format!("Retry-After: {secs}\r\n"))
        .unwrap_or_default();
    let resp = format!(
        "HTTP/1.1 {code} {status}\r\nContent-Type: application/json\r\n{retry_after}{}Content-Length: {}\r\n\r\n{}",
        stream.response_headers(),
        body.len(),
        String::from_utf8_lossy(&body)
    );
    stream.write_all(resp.as_bytes()).await?;
    stream.shutdown().await?;
    if let Some(route_observer) = route_observer {
        route_observer.capture_response_body(&body, Some("application/json"));
    }
    Ok(())
}

pub async fn send_503(stream: ClientStream, reason: &str) -> std::io::Result<()> {
    tracing::warn!("503 → client: {reason}");
    send_openai_error(stream, 503, reason, None).await
}

fn openai_error_body(status_code: u16, message: &str, error_code: &str) -> Vec<u8> {
    let status =
        http::StatusCode::from_u16(status_code).unwrap_or(http::StatusCode::INTERNAL_SERVER_ERROR);
    let kind = openai_error_kind_for_status(status_code);
    let error = skippy_inference_api::InferenceError::from_kind(status, kind, message)
        .with_code(error_code);
    serde_json::to_vec(&error.body()).expect("serializing JSON error response should not fail")
}

const fn openai_error_kind_for_status(
    status_code: u16,
) -> skippy_inference_api::InferenceErrorKind {
    match status_code {
        401 => skippy_inference_api::InferenceErrorKind::Authentication,
        402 | 403 => skippy_inference_api::InferenceErrorKind::Permission,
        404 | 410 => skippy_inference_api::InferenceErrorKind::NotFound,
        413 => skippy_inference_api::InferenceErrorKind::PayloadTooLarge,
        429 => skippy_inference_api::InferenceErrorKind::RateLimit,
        500 => skippy_inference_api::InferenceErrorKind::Internal,
        502 => skippy_inference_api::InferenceErrorKind::ServiceUnavailable,
        503 => skippy_inference_api::InferenceErrorKind::ServiceUnavailable,
        504 => skippy_inference_api::InferenceErrorKind::Timeout,
        _ => skippy_inference_api::InferenceErrorKind::InvalidRequest,
    }
}

const fn openai_error_code_for_status(status_code: u16) -> &'static str {
    match status_code {
        400 => "bad_request",
        401 => "invalid_api_key",
        403 => "permission_denied",
        404 => "model_not_found",
        410 => "legacy_route_gone",
        409 => "conflict",
        413 => "payload_too_large",
        422 => "unprocessable_content",
        429 => "rate_limit_exceeded",
        500 => "internal_server_error",
        502 => "service_unavailable",
        503 => "service_unavailable",
        504 => "timeout",
        _ => "invalid_request",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::{OpenAiArtifactCapture, OpenAiRouteObserver};
    use mesh_llm_events::logging::identifiers::RequestId;
    use std::future::Future;
    use std::sync::{Arc, Mutex};
    use tokio::net::TcpListener;

    #[test]
    fn is_valid_header_name_accepts_normal_observability_headers() {
        assert!(is_valid_header_name("x-moa-elapsed-ms"));
        assert!(is_valid_header_name("X-MoA-Workers"));
        assert!(is_valid_header_name("Content-Type"));
        assert!(is_valid_header_name("x-request-id"));
    }

    #[test]
    fn is_valid_header_name_rejects_injection_attempts() {
        // Regression: header NAMES were not
        // sanitized, only values. A name carrying CR/LF or a colon would
        // smuggle extra headers / split the response.
        assert!(!is_valid_header_name("x-evil\r\nSet-Cookie"));
        assert!(!is_valid_header_name("x-evil\nSet-Cookie"));
        assert!(!is_valid_header_name("x-evil: hijacked"));
        assert!(!is_valid_header_name("x evil")); // space inside name
        assert!(!is_valid_header_name(""));
    }

    #[test]
    fn append_safe_header_drops_invalid_name() {
        let mut buf = String::new();
        append_safe_header(&mut buf, "x-evil\r\nSet-Cookie", "bad");
        assert!(buf.is_empty(), "invalid name must be dropped, got {buf:?}");
    }

    #[test]
    fn append_safe_header_strips_crlf_from_value() {
        let mut buf = String::new();
        append_safe_header(&mut buf, "x-ok", "ok\r\nSet-Cookie: hijack");
        assert!(
            buf.starts_with("x-ok: okSet-Cookie: hijack\r\n"),
            "value CRLF must be stripped; got {buf:?}"
        );
        assert_eq!(buf.matches("\r\n").count(), 1);
    }

    #[tokio::test]
    async fn test_send_503_uses_openai_error_shape() {
        let response = capture_proxy_error_response(|stream| async move {
            super::send_503(stream, "skippy ABI call failed: Unsupported").await
        })
        .await;
        let body = response_json_body(&response);

        assert!(response.starts_with("HTTP/1.1 503 Service Unavailable\r\n"));
        assert!(!response.contains("Retry-After"));
        assert_eq!(
            body["error"]["message"],
            "skippy ABI call failed: Unsupported"
        );
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["code"], "service_unavailable");
    }

    type CapturedArtifact = (String, Vec<u8>, Option<String>);

    #[derive(Default)]
    struct Captures(Mutex<Vec<CapturedArtifact>>);

    impl OpenAiArtifactCapture for Captures {
        fn capture_body(
            &self,
            _request_id: RequestId,
            kind: &'static str,
            content: &[u8],
            media_kind: Option<&str>,
        ) {
            self.0.lock().unwrap().push((
                kind.to_owned(),
                content.to_vec(),
                media_kind.map(str::to_owned),
            ));
        }

        fn capture_unavailable(
            &self,
            _request_id: RequestId,
            _kind: &'static str,
            _reason: crate::logging::ArtifactUnavailableReason,
        ) {
        }
    }

    #[tokio::test]
    async fn observed_error_captures_exact_json_only_after_a_successful_write() {
        let captures = Arc::new(Captures::default());
        let capture: Arc<dyn OpenAiArtifactCapture> = captures.clone();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let capture = capture.clone();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let stream: ClientStream = stream.into();
            super::send_error_observed(
                stream,
                404,
                "model missing",
                OpenAiRouteObserver::capture_test_observer(RequestId::new(), &capture),
            )
            .await
            .unwrap();
        });

        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        tokio::io::AsyncReadExt::read_to_end(&mut client, &mut output)
            .await
            .unwrap();
        server.await.unwrap();
        let body = response_json_body(std::str::from_utf8(&output).unwrap());
        let body_bytes = &output[output
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .unwrap()
            + 4..];
        assert_eq!(body["error"]["message"], "model missing");
        let recorded = captures.0.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0, "response");
        assert_eq!(recorded[0].1, body_bytes);
        assert_eq!(recorded[0].2.as_deref(), Some("application/json"));
    }
    async fn capture_proxy_error_response<F, Fut>(send: F) -> String
    where
        F: FnOnce(ClientStream) -> Fut + Send + 'static,
        Fut: Future<Output = std::io::Result<()>> + Send + 'static,
    {
        use tokio::io::AsyncReadExt;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let stream: ClientStream = stream.into();
            send(stream).await.unwrap();
        });

        let mut client = ClientStream::connect(addr).await.unwrap();
        let mut output = Vec::new();
        client.read_to_end(&mut output).await.unwrap();
        server.await.unwrap();
        String::from_utf8(output).unwrap()
    }

    fn response_json_body(response: &str) -> serde_json::Value {
        let body_start = response
            .find("\r\n\r\n")
            .map(|index| index + 4)
            .expect("response contains header terminator");
        serde_json::from_str(&response[body_start..]).unwrap()
    }
}
