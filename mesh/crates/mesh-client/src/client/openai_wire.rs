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
    let body = prepare_openai_body(path, body_json, stream)?;
    serde_json::to_string(&body).map_err(|error| format!("serialize JSON request body: {error}"))
}

pub(super) fn prepare_openai_body(
    path: &str,
    body_json: &str,
    stream: bool,
) -> Result<serde_json::Value, String> {
    validate_openai_path(path)?;
    let mut body = serde_json::from_str::<serde_json::Value>(body_json)
        .map_err(|error| format!("invalid JSON request body: {error}"))?;
    let object = body
        .as_object_mut()
        .ok_or_else(|| "OpenAI request body must be a JSON object".to_string())?;
    object.insert("stream".to_string(), serde_json::Value::Bool(stream));
    Ok(body)
}

pub(super) fn parse_openai_response(response: &[u8]) -> Result<OpenAiResponse, String> {
    Ok(decode_response(response)?.response)
}

pub(super) struct DecodedResponse {
    pub response: OpenAiResponse,
    /// Only a complete body can establish an explicit pre-execution refusal.
    pub complete: bool,
}

pub(super) fn decode_response(response: &[u8]) -> Result<DecodedResponse, String> {
    let header_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let head = parse_response_head(&response[..header_end + 4])?;
    let mut decoder = BodyDecoder::new(head.chunked, head.content_length);
    let mut body_bytes = Vec::new();
    for chunk in response[header_end + 4..].chunks(16 * 1024) {
        body_bytes.extend(decoder.push(chunk)?);
    }
    decoder.finish_response(head, body_bytes)
}

pub(super) const MAX_RESPONSE_HEADER_BYTES: usize = 64 * 1024;
pub(super) const MAX_CHUNK_LINE_BYTES: usize = 4 * 1024;

pub(super) struct ResponseHead {
    pub(super) status_code: u16,
    pub(super) content_type: Option<String>,
    pub(super) chunked: bool,
    pub(super) content_length: Option<usize>,
}

pub(super) fn parse_response_head(bytes: &[u8]) -> Result<ResponseHead, String> {
    if bytes.len() > MAX_RESPONSE_HEADER_BYTES {
        return Err("OpenAI response headers exceed 64 KiB".into());
    }
    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut parsed = httparse::Response::new(&mut headers);
    let status = parsed
        .parse(bytes)
        .map_err(|error| format!("parse HTTP response: {error}"))?;
    if !status.is_complete() {
        return Err("incomplete HTTP response headers".to_string());
    }
    let status_code = parsed
        .code
        .ok_or_else(|| "HTTP response is missing a status code".to_string())?;
    let content_type = header(&parsed, "content-type")
        .map(|value| String::from_utf8_lossy(value).trim().to_string());
    let chunked = parsed
        .headers
        .iter()
        .filter(|h| h.name.eq_ignore_ascii_case("transfer-encoding"))
        .any(|header| {
            String::from_utf8_lossy(header.value)
                .split(',')
                .any(|part| part.trim().eq_ignore_ascii_case("chunked"))
        });
    let content_length = response_content_length(parsed.headers)?;
    Ok(ResponseHead {
        status_code,
        content_type,
        chunked,
        content_length,
    })
}

fn response_content_length(headers: &[httparse::Header<'_>]) -> Result<Option<usize>, String> {
    let mut length = None;
    for header in headers
        .iter()
        .filter(|h| h.name.eq_ignore_ascii_case("content-length"))
    {
        let value = std::str::from_utf8(header.value).map_err(|_| "invalid Content-Length")?;
        for field in value
            .split(',')
            .map(|field| field.trim_matches([' ', '\t']))
        {
            if field.is_empty() || !field.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err("invalid Content-Length".into());
            }
            let value = field
                .parse::<usize>()
                .map_err(|_| "invalid Content-Length")?;
            if length.is_some_and(|previous| previous != value) {
                return Err("conflicting Content-Length values".into());
            }
            length = Some(value);
        }
    }
    Ok(length)
}

fn header<'a>(response: &'a httparse::Response<'a, 'a>, name: &str) -> Option<&'a [u8]> {
    response
        .headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case(name))
        .map(|header| header.value)
}

pub(super) enum BodyDecoder {
    Identity { remaining: Option<usize> },
    Chunked(ChunkedDecoder),
}

impl BodyDecoder {
    /// Keep a known HTTP error even when the body ends mid-character. Successful
    /// responses still require complete framing and valid UTF-8.
    pub(super) fn finish_response(
        self,
        head: ResponseHead,
        bytes: Vec<u8>,
    ) -> Result<DecodedResponse, String> {
        let success = (200..300).contains(&head.status_code);
        let framing = self.finish();
        let mut complete = framing.is_ok();
        if success {
            framing?;
        }
        let body = match String::from_utf8(bytes) {
            Ok(body) => body,
            Err(error) if !success => {
                complete = false;
                String::from_utf8_lossy(error.as_bytes()).into_owned()
            }
            Err(error) => return Err(format!("OpenAI response body is not UTF-8: {error}")),
        };
        Ok(DecodedResponse {
            response: OpenAiResponse {
                status_code: head.status_code,
                content_type: head.content_type,
                body,
            },
            complete,
        })
    }

    pub(super) fn new(chunked: bool, content_length: Option<usize>) -> Self {
        if chunked {
            Self::Chunked(ChunkedDecoder::default())
        } else {
            Self::Identity {
                remaining: content_length,
            }
        }
    }

    pub(super) fn push(&mut self, input: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            Self::Identity { remaining } => {
                let count = remaining.map_or(input.len(), |value| value.min(input.len()));
                if let Some(value) = remaining {
                    *value -= count;
                }
                Ok(input[..count].to_vec())
            }
            Self::Chunked(decoder) => decoder.push(input),
        }
    }

    pub(super) fn is_done(&self) -> bool {
        match self {
            Self::Identity { remaining } => remaining.is_some_and(|value| value == 0),
            Self::Chunked(decoder) => decoder.finished,
        }
    }

    pub(super) fn finish(&self) -> Result<(), String> {
        match self {
            Self::Identity {
                remaining: Some(remaining),
            } if *remaining != 0 => Err(format!(
                "OpenAI response ended with {remaining} body bytes missing"
            )),
            Self::Chunked(decoder) if !decoder.finished => {
                Err("OpenAI chunked response ended before the terminating chunk".to_string())
            }
            _ => Ok(()),
        }
    }
}

#[derive(Default)]
pub(super) struct ChunkedDecoder {
    buffer: Vec<u8>,
    remaining: Option<usize>,
    reading_trailers: bool,
    finished: bool,
}

impl ChunkedDecoder {
    fn push(&mut self, input: &[u8]) -> Result<Vec<u8>, String> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.buffer.extend_from_slice(input);
        let mut output = Vec::new();
        loop {
            if self.reading_trailers {
                if self.buffer.starts_with(b"\r\n") {
                    self.buffer.drain(..2);
                    self.finished = true;
                    break;
                }
                if let Some(trailer_end) = self
                    .buffer
                    .windows(4)
                    .position(|window| window == b"\r\n\r\n")
                {
                    if trailer_end + 4 > MAX_RESPONSE_HEADER_BYTES {
                        return Err(
                            "malformed chunked response: trailers exceed 64 KiB".to_string()
                        );
                    }
                    self.buffer.drain(..trailer_end + 4);
                    self.finished = true;
                }
                if !self.finished && self.buffer.len() > MAX_RESPONSE_HEADER_BYTES {
                    return Err("malformed chunked response: trailers exceed 64 KiB".to_string());
                }
                break;
            }

            if let Some(remaining) = self.remaining {
                if remaining > 0 {
                    let count = remaining.min(self.buffer.len());
                    output.extend_from_slice(&self.buffer[..count]);
                    self.buffer.drain(..count);
                    self.remaining = Some(remaining - count);
                    if count == 0 || count < remaining {
                        break;
                    }
                    continue;
                }
                if self.buffer.len() < 2 {
                    break;
                }
                if !self.buffer.starts_with(b"\r\n") {
                    return Err("malformed chunked response: missing chunk terminator".to_string());
                }
                self.buffer.drain(..2);
                self.remaining = None;
                continue;
            }

            let Some(line_end) = self.buffer.windows(2).position(|window| window == b"\r\n") else {
                if self
                    .buffer
                    .strip_suffix(b"\r")
                    .unwrap_or(&self.buffer)
                    .len()
                    > MAX_CHUNK_LINE_BYTES
                {
                    return Err(
                        "malformed chunked response: chunk size line exceeds 4 KiB".to_string()
                    );
                }
                break;
            };
            if line_end > MAX_CHUNK_LINE_BYTES {
                return Err("malformed chunked response: chunk size line exceeds 4 KiB".to_string());
            }
            let size_text = std::str::from_utf8(&self.buffer[..line_end])
                .map_err(|error| format!("invalid chunk size: {error}"))?;
            let size_text = size_text.split(';').next().unwrap_or(size_text).trim();
            let size = usize::from_str_radix(size_text, 16)
                .map_err(|error| format!("invalid chunk size: {error}"))?;
            // The payload and trailing CRLF must fit even on an error response.
            size.checked_add(2)
                .ok_or("malformed chunked response: chunk size overflows usize")?;
            self.buffer.drain(..line_end + 2);
            if size == 0 {
                self.reading_trailers = true;
                continue;
            }
            self.remaining = Some(size);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod openai_response_tests {
    use super::{parse_openai_response, prepare_openai_request, validate_openai_path};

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

        let mut wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        wire.extend_from_slice(&encoded);
        assert_eq!(parse_openai_response(&wire).unwrap().body.as_bytes(), chunk);
    }

    #[test]
    fn header_limit_counts_the_header_and_its_delimiter_only() {
        let prefix = "HTTP/1.1 200 OK\r\nX-Pad: ";
        let pad = "a".repeat(super::MAX_RESPONSE_HEADER_BYTES - prefix.len() - 4);
        let wire = format!("{prefix}{pad}\r\n\r\nbody");
        assert_eq!(parse_openai_response(wire.as_bytes()).unwrap().body, "body");
        let oversized = format!("{prefix}{pad}a\r\n\r\n");
        assert!(parse_openai_response(oversized.as_bytes()).is_err());
    }

    #[test]
    fn repeated_content_lengths_must_all_be_valid_and_equal() {
        for (lengths, valid) in [
            ("2\r\nContent-Length: 02", true),
            ("2, 2", true),
            ("2\r\nContent-Length: 3", false),
            ("2, 3", false),
            ("2,", false),
            ("+2", false),
            ("2, x", false),
        ] {
            let response = format!("HTTP/1.1 200 OK\r\nContent-Length: {lengths}\r\n\r\nOK");
            assert_eq!(
                parse_openai_response(response.as_bytes()).is_ok(),
                valid,
                "{lengths}"
            );
        }
    }

    #[test]
    fn chunk_size_line_at_limit_can_end_between_reads() {
        let mut body = super::BodyDecoder::new(true, None);
        let extension = "x".repeat(super::MAX_CHUNK_LINE_BYTES - 2);
        assert!(
            body.push(format!("1;{extension}\r").as_bytes())
                .unwrap()
                .is_empty()
        );
        assert_eq!(body.push(b"\nx\r\n0\r\n\r\n").unwrap(), b"x");
        body.finish().unwrap();
        let mut body = super::BodyDecoder::new(true, None);
        assert!(body.push(format!("1;{extension}x\r").as_bytes()).is_err());
    }

    #[test]
    fn validates_buffered_response_framing() {
        fn parse(headers: &str, body: &str) -> Result<String, String> {
            parse_openai_response(format!("HTTP/1.1 200 OK\r\n{headers}\r\n{body}").as_bytes())
                .map(|r| r.body)
        }
        assert_eq!(
            parse(
                "Transfer-Encoding: identity\r\nTransfer-Encoding: chunked\r\n",
                "2\r\nok\r\n0\r\n\r\n"
            )
            .unwrap(),
            "ok"
        );
        assert_eq!(parse("", "{}").unwrap(), "{}");
        assert!(parse("Content-Length: 10\r\n", "{}").is_err());
        let chunked = "Transfer-Encoding: chunked\r\n";
        assert!(parse(chunked, "2\r\n{}\r\n0\r\n").is_err());
        assert_eq!(
            parse(chunked, "2\r\n{}\r\n0\r\nX-Test: ok\r\n\r\n").unwrap(),
            "{}"
        );
        for size in [
            "bogus".to_owned(),
            "g".repeat(super::MAX_CHUNK_LINE_BYTES + 1),
        ] {
            let error = parse(chunked, &format!("{size}\r\n")).unwrap_err();
            assert!(!error.contains(&size));
            assert!(error.len() < 100);
        }
    }

    #[test]
    fn a_cut_body_keeps_an_error_status_but_fails_a_success() {
        // The last body stops inside a character.
        let cut: [&[u8]; 4] = [b"", b"5", b"5a\r\n{\"error\"", b"5a\r\n{\"error\"\xc3"];
        for (body, received) in cut
            .into_iter()
            .zip(["", "", "{\"error\"", "{\"error\"\u{fffd}"])
        {
            let head = |status| {
                let head = format!("HTTP/1.1 {status} X\r\nTransfer-Encoding: chunked\r\n\r\n");
                [head.as_bytes(), body].concat()
            };
            let response = parse_openai_response(&head(500)).expect("the status is known");
            assert_eq!(
                (response.status_code, response.body.as_str()),
                (500, received)
            );
            assert!(parse_openai_response(&head(200)).is_err());
        }
    }

    #[test]
    fn truncated_content_length_preserves_only_error_responses() {
        for status in [200, 503] {
            let mut wire =
                format!("HTTP/1.1 {status} X\r\nContent-Length: 8\r\n\r\ncut").into_bytes();
            wire.push(0xc3);
            let result = parse_openai_response(&wire);
            if status == 503 {
                let response = result.unwrap();
                assert_eq!(response.status_code, 503);
                assert_eq!(response.body, "cut\u{fffd}");
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn rejects_chunk_size_that_overflows_platform_usize() {
        let wire = format!(
            "HTTP/1.1 500 X\r\nTransfer-Encoding: chunked\r\n\r\n{:X}\r\n",
            usize::MAX
        );
        let error = parse_openai_response(wire.as_bytes()).expect_err("oversized chunk fails");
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
