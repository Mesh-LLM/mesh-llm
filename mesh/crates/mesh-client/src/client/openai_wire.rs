//! OpenAI requests and buffered responses carried by direct mesh and HTTP transports.
use super::builder::OpenAiResponse;

pub(super) fn http_post_request(path: &str, host: &str, user_agent: &str, body: String) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: {user_agent}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
}

fn validate_openai_path(path: &str) -> Result<(), String> {
    if !path.starts_with("/v1/") {
        return Err("OpenAI request path must start with /v1/".to_string());
    }
    if path.contains("..")
        || path
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte == b' ')
    {
        return Err("OpenAI request path contains invalid characters".to_string());
    }
    Ok(())
}

pub(super) fn prepare_openai_request(
    path: &str,
    body_json: &str,
    stream: bool,
) -> Result<String, String> {
    validate_openai_path(path)?;
    let mut body = serde_json::from_str::<serde_json::Value>(body_json)
        .map_err(|error| format!("invalid JSON request body: {error}"))?;
    let object = body
        .as_object_mut()
        .ok_or_else(|| "OpenAI request body must be a JSON object".to_string())?;
    object.insert("stream".to_string(), serde_json::Value::Bool(stream));
    serde_json::to_string(&body).map_err(|error| format!("serialize JSON request body: {error}"))
}

pub(super) fn parse_openai_response(response: &[u8]) -> Result<OpenAiResponse, String> {
    let header_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut parsed = httparse::Response::new(&mut headers);
    let status = parsed
        .parse(&response[..header_end + 4])
        .map_err(|error| format!("parse HTTP response: {error}"))?;
    if !status.is_complete() {
        return Err("incomplete HTTP response headers".to_string());
    }
    let status_code = parsed
        .code
        .ok_or_else(|| "HTTP response is missing a status code".to_string())?;
    let content_type = parsed
        .headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case("content-type"))
        .map(|header| String::from_utf8_lossy(header.value).trim().to_string());
    let is_chunked = parsed.headers.iter().any(|header| {
        header.name.eq_ignore_ascii_case("transfer-encoding")
            && String::from_utf8_lossy(header.value)
                .split(',')
                .any(|value| value.trim().eq_ignore_ascii_case("chunked"))
    });
    let body_bytes = &response[header_end + 4..];
    let body_bytes = if is_chunked {
        decode_chunked_body(body_bytes)?
    } else {
        body_bytes.to_vec()
    };
    let body = String::from_utf8(body_bytes)
        .map_err(|error| format!("OpenAI response body is not UTF-8: {error}"))?;
    Ok(OpenAiResponse {
        status_code,
        content_type,
        body,
    })
}

fn decode_chunked_body(mut input: &[u8]) -> Result<Vec<u8>, String> {
    let mut output = Vec::new();
    loop {
        let line_end = input
            .windows(2)
            .position(|window| window == b"\r\n")
            .ok_or_else(|| "malformed chunked response: missing size terminator".to_string())?;
        let size_text = std::str::from_utf8(&input[..line_end])
            .map_err(|error| format!("invalid chunk size: {error}"))?;
        let size_text = size_text.split(';').next().unwrap_or(size_text).trim();
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|error| format!("invalid chunk size '{size_text}': {error}"))?;
        input = &input[line_end + 2..];
        if size == 0 {
            break;
        }
        let chunk_end = size
            .checked_add(2)
            .ok_or_else(|| "malformed chunked response: chunk size overflows usize".to_string())?;
        if input.len() < chunk_end || &input[size..chunk_end] != b"\r\n" {
            return Err("malformed chunked response: incomplete chunk".to_string());
        }
        output.extend_from_slice(&input[..size]);
        input = &input[chunk_end..];
    }
    Ok(output)
}

#[cfg(test)]
mod openai_response_tests {
    use super::{
        decode_chunked_body, parse_openai_response, prepare_openai_request, validate_openai_path,
    };

    #[test]
    fn parses_json_response_without_projecting_agent_fields() {
        let body = r#"{"choices":[{"message":{"tool_calls":[{"id":"call_1","function":{"name":"search","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"total_tokens":12}}"#;
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );

        let response = parse_openai_response(wire.as_bytes()).expect("response parses");

        assert_eq!(response.status_code, 200);
        assert_eq!(response.content_type.as_deref(), Some("application/json"));
        assert_eq!(response.body, body);
    }

    #[test]
    fn decodes_chunked_sse_without_losing_tool_call_deltas() {
        let chunk = b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\"}]}}]}\n\n";
        let mut encoded = format!("{:X}\r\n", chunk.len()).into_bytes();
        encoded.extend_from_slice(chunk);
        encoded.extend_from_slice(b"\r\n0\r\n\r\n");

        assert_eq!(decode_chunked_body(&encoded).expect("chunks decode"), chunk);
    }

    #[test]
    fn rejects_chunk_size_that_overflows_platform_usize() {
        let encoded = format!("{:X}\r\n", usize::MAX);

        let error = decode_chunked_body(encoded.as_bytes()).expect_err("oversized chunk fails");

        assert!(error.contains("overflows usize"));
    }

    #[test]
    fn rejects_paths_that_can_escape_or_inject_headers() {
        assert!(validate_openai_path("/v1/chat/completions").is_ok());
        assert!(validate_openai_path("/v1/responses").is_ok());
        assert!(validate_openai_path("/admin").is_err());
        assert!(validate_openai_path("/v1/../admin").is_err());
        assert!(validate_openai_path("/v1/models\r\nX-Evil: yes").is_err());
    }

    #[test]
    fn streaming_requests_force_the_protocol_stream_flag() {
        let body = prepare_openai_request(
            "/v1/chat/completions",
            r#"{"model":"test","stream":false,"tools":[{"type":"function"}]}"#,
            true,
        )
        .expect("streaming body is valid");
        let value: serde_json::Value = serde_json::from_str(&body).expect("body remains JSON");

        assert_eq!(value["stream"], true);
        assert_eq!(value["tools"][0]["type"], "function");
    }

    #[test]
    fn buffered_requests_disable_the_protocol_stream_flag() {
        let body = prepare_openai_request(
            "/v1/responses",
            r#"{"model":"test","stream":true,"input":"hello"}"#,
            false,
        )
        .expect("buffered body is valid");
        let value: serde_json::Value = serde_json::from_str(&body).expect("body remains JSON");

        assert_eq!(value["stream"], false);
        assert_eq!(value["input"], "hello");
    }
}
