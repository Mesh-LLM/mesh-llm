use super::LocalChatInput;
use super::http1_sink::is_header_value_safe;
use crate::network::openai::request_parse::MAX_HEADERS;
use http::header::{HeaderMap, HeaderName, HeaderValue};
use skippy_inference_api::ChatCompletionRequest;
use skippy_inference_api::lifecycle::{
    CLIENT_NONCE_HEADER, CLIENT_NONCE_ORIGIN_HEADER, client_nonce_from_headers_or_generate,
};
use skippy_inference_api::receipts::{
    RECEIPT_CLIENT_KEY_HEADER, RECEIPT_ID_HEADER, RECEIPT_PARENT_HEADER, RECEIPT_SEED_HEADER,
};
use skippy_inference_api::router::InferenceFrontendConfig;

const AGENT_SESSION_HEADER_ENV: &str = "SKIPPY_AGENT_SESSION_HEADER";
const DEFAULT_AGENT_SESSION_HEADER: &str = "x-agent-session";

fn is_json_content_type(value: &str) -> bool {
    value
        .split(';')
        .next()
        .map(str::trim)
        .is_some_and(|media_type| media_type.eq_ignore_ascii_case("application/json"))
}

fn parse_agent_session_header_name(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || HeaderName::from_bytes(trimmed.as_bytes()).is_err() {
        return None;
    }
    Some(trimmed)
}

#[cfg(test)]
tokio::task_local! {
    pub(super) static TEST_AGENT_SESSION_HEADER: Option<String>;
}

fn configured_agent_session_header() -> Option<std::borrow::Cow<'static, str>> {
    #[cfg(test)]
    if let Ok(overridden) = TEST_AGENT_SESSION_HEADER.try_with(|value| value.clone()) {
        return overridden.map(std::borrow::Cow::Owned);
    }

    static CACHED: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    CACHED
        .get_or_init(|| {
            let raw = std::env::var(AGENT_SESSION_HEADER_ENV).ok()?;
            parse_agent_session_header_name(&raw).map(str::to_owned)
        })
        .as_deref()
        .map(std::borrow::Cow::Borrowed)
}

fn is_fallback_header(name: &str, custom_agent_session: Option<&str>) -> bool {
    name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case(RECEIPT_CLIENT_KEY_HEADER.as_str())
        || name.eq_ignore_ascii_case(RECEIPT_PARENT_HEADER.as_str())
        || name.eq_ignore_ascii_case(RECEIPT_SEED_HEADER.as_str())
        || name.eq_ignore_ascii_case(RECEIPT_ID_HEADER.as_str())
        || name.eq_ignore_ascii_case(DEFAULT_AGENT_SESSION_HEADER)
        || custom_agent_session.is_some_and(|custom| name.eq_ignore_ascii_case(custom))
}

fn parse_strict_content_length(value: &str) -> Option<usize> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    value.parse::<usize>().ok()
}

struct ParsedHeaders {
    content_length: usize,
    client_nonce: String,
    nonce_origin: Option<String>,
}

fn inspect_headers(
    headers: &[httparse::Header<'_>],
    custom_agent_session: Option<&str>,
) -> Option<ParsedHeaders> {
    let nonce_header = CLIENT_NONCE_HEADER.as_str();
    let nonce_origin_header = CLIENT_NONCE_ORIGIN_HEADER.as_str();

    let mut content_length: Option<usize> = None;
    let mut is_json = false;
    let mut nonce_headers = HeaderMap::new();
    let mut forwarded_nonce_origin: Option<String> = None;

    for header in headers {
        if is_fallback_header(header.name, custom_agent_session) {
            return None;
        }
        if header.name.eq_ignore_ascii_case("content-type") {
            let value = std::str::from_utf8(header.value).ok()?.trim();
            if !is_json_content_type(value) {
                return None;
            }
            is_json = true;
        } else if header.name.eq_ignore_ascii_case("content-length") {
            let value = std::str::from_utf8(header.value).ok()?.trim();
            let parsed = parse_strict_content_length(value)?;
            if content_length.replace(parsed).is_some() {
                return None;
            }
        } else if header.name.eq_ignore_ascii_case(nonce_header) {
            let value = HeaderValue::from_bytes(header.value)
                .unwrap_or_else(|_| HeaderValue::from_static("invalid"));
            nonce_headers.append(CLIENT_NONCE_HEADER.clone(), value);
        } else if header.name.eq_ignore_ascii_case(nonce_origin_header)
            && forwarded_nonce_origin.is_none()
            && let Ok(value) = std::str::from_utf8(header.value)
        {
            let trimmed = value.trim();
            if is_header_value_safe(trimmed) {
                forwarded_nonce_origin = Some(trimmed.to_owned());
            }
        }
    }

    let content_length = content_length.filter(|_| is_json)?;
    let (nonce_value, generated_origin) = client_nonce_from_headers_or_generate(&nonce_headers);
    let client_nonce = nonce_value.to_str().ok()?.to_owned();
    let nonce_origin = generated_origin
        .and_then(|value| value.to_str().ok().map(str::to_owned))
        .or(forwarded_nonce_origin);

    Some(ParsedHeaders {
        content_length,
        client_nonce,
        nonce_origin,
    })
}

/// Strictly parse a prefetched HTTP/1.1 `POST /v1/chat/completions` request
/// into a transport-neutral [`LocalChatInput`]. Returns `None` on any syntax,
/// framing, smuggling, size, header, or schema condition that must fall back
/// to the loopback HTTP frontend.
pub(super) fn parse_http1_chat_request(
    prefetched: &[u8],
    effective_model: Option<&str>,
) -> Option<LocalChatInput> {
    let custom_agent_session = configured_agent_session_header();
    parse_http1_chat_request_with_agent_session_header(
        prefetched,
        effective_model,
        custom_agent_session.as_deref(),
    )
}

pub(super) fn parse_http1_chat_request_with_agent_session_header(
    prefetched: &[u8],
    effective_model: Option<&str>,
    custom_agent_session: Option<&str>,
) -> Option<LocalChatInput> {
    let mut headers_buf = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut request = httparse::Request::new(&mut headers_buf);
    let httparse::Status::Complete(header_end) = request.parse(prefetched).ok()? else {
        return None;
    };
    if request.method != Some("POST")
        || request.version != Some(1)
        || request.path != Some("/v1/chat/completions")
    {
        return None;
    }

    let normalized_agent_session = custom_agent_session.and_then(parse_agent_session_header_name);
    let parsed_headers = inspect_headers(request.headers, normalized_agent_session)?;
    let body = &prefetched[header_end..];
    if parsed_headers.content_length != body.len()
        || body.len() > InferenceFrontendConfig::DEFAULT_MAX_REQUEST_BODY_BYTES
    {
        return None;
    }

    let mut chat: ChatCompletionRequest = serde_json::from_slice(body).ok()?;
    if chat.n.unwrap_or(1) > 1
        || skippy_inference_api::chat::validate_chat_thinking(chat.extra.get("thinking")).is_err()
        || chat.validate().is_err()
    {
        return None;
    }
    if let Some(model) = effective_model {
        model.clone_into(&mut chat.model);
    }

    let obfuscate = chat
        .stream_options
        .as_ref()
        .map(|options| options.include_obfuscation())
        .unwrap_or(true);

    Some(LocalChatInput {
        chat,
        obfuscate,
        client_nonce: parsed_headers.client_nonce,
        nonce_origin: parsed_headers.nonce_origin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::openai::response::local_stream::tests::http_chat_request;
    use serde_json::json;

    #[test]
    fn request_parser_rejects_smuggling_size_receipts_and_agent_session_headers() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let cases: Vec<Vec<u8>> = vec![
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nTransfer-Encoding : chunked\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nMalformedHeaderLine\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: +{}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body.len(),
                body
            )
            .into_bytes(),
            format!(
                "POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
            format!(
                "POST /v1/chat/completions?foo=bar HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes(),
            http_chat_request(&[("x-receipt-client-key", "aa")], &json!({"model":"m","messages":[{"role":"user","content":"hi"}]})),
            http_chat_request(&[("x-receipt-parent", "bb")], &json!({"model":"m","messages":[{"role":"user","content":"hi"}]})),
            http_chat_request(&[("x-receipt-seed", "42")], &json!({"model":"m","messages":[{"role":"user","content":"hi"}]})),
            http_chat_request(&[("x-receipt-id", "0b0e7c1e-58a5-4b3f-9c36-0d2f6f1f8a10")], &json!({"model":"m","messages":[{"role":"user","content":"hi"}]})),
            http_chat_request(&[("x-agent-session", "sess-1")], &json!({"model":"m","messages":[{"role":"user","content":"hi"}]})),
        ];

        for raw in cases {
            assert!(
                parse_http1_chat_request_with_agent_session_header(&raw, None, None).is_none(),
                "request must fall back: {}",
                String::from_utf8_lossy(&raw)
            );
        }

        let oversized_body =
            vec![b'a'; InferenceFrontendConfig::DEFAULT_MAX_REQUEST_BODY_BYTES + 1];
        let mut oversized = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            oversized_body.len()
        )
        .into_bytes();
        oversized.extend_from_slice(&oversized_body);
        assert!(
            parse_http1_chat_request_with_agent_session_header(&oversized, None, None).is_none()
        );

        let valid = http_chat_request(
            &[],
            &json!({"model": "alias", "messages": [{"role": "user", "content": "hi"}]}),
        );
        let parsed = parse_http1_chat_request_with_agent_session_header(
            &valid,
            Some("effective-model"),
            None,
        )
        .expect("valid request");
        assert_eq!(parsed.chat.model, "effective-model");
        assert_eq!(parsed.nonce_origin.as_deref(), Some("frontend"));
        assert!(uuid::Uuid::parse_str(&parsed.client_nonce).is_ok());

        let client_nonce = "6d7d8d2e-3f4a-4b5c-8d9e-0a1b2c3d4e5f";
        let with_nonce = http_chat_request(
            &[("x-capsule-client-nonce", client_nonce)],
            &json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        );
        let parsed_nonce =
            parse_http1_chat_request_with_agent_session_header(&with_nonce, None, None)
                .expect("valid nonce");
        assert_eq!(parsed_nonce.client_nonce, client_nonce);
        assert_eq!(parsed_nonce.nonce_origin, None);
    }

    #[test]
    fn request_parser_falls_back_on_custom_agent_session_header() {
        let raw = http_chat_request(
            &[("X-Custom-Agent", "agent-7")],
            &json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        );
        assert!(
            parse_http1_chat_request_with_agent_session_header(
                &raw,
                None,
                Some(" x-custom-agent ")
            )
            .is_none()
        );
        assert!(parse_http1_chat_request_with_agent_session_header(&raw, None, None).is_some());
        assert!(
            parse_http1_chat_request_with_agent_session_header(&raw, None, Some("   ")).is_some()
        );
        assert!(
            parse_http1_chat_request_with_agent_session_header(&raw, None, Some("bad header"))
                .is_some()
        );
    }
}
