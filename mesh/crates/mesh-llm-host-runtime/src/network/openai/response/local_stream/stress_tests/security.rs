use super::super::{
    http1_sink::{
        ChatResponseHead, ChatStreamTrailers, CommittedChatStreamSink, Http1SseSink,
        ResponseExchangeSink, is_header_value_safe,
    },
    request_parse::parse_http1_chat_request_with_agent_session_header,
    tests::http_chat_request,
};
use crate::network::openai::{
    client_stream::ClientStream,
    response::probe::MESH_SERVED_BY_HEADER,
    response::served_model_headers::{
        SERVED_MODEL_CANONICAL_REF_HEADER, SERVED_WEIGHTS_DIGEST_HEADER, ServedModelHeaders,
    },
};
use bytes::Bytes;
use mesh_llm_events::logging::identifiers::RequestId;
use serde_json::json;
use skippy_inference_api::lifecycle::{CLIENT_NONCE_HEADER, CLIENT_NONCE_ORIGIN_HEADER};
use skippy_inference_api::{ChatCompletionChunk, router::InferenceFrontendConfig};
use tokio::io::AsyncReadExt;

fn build_sized_chat_request(body_len: usize) -> Vec<u8> {
    const P: &str = r#"{"model":"m","messages":[{"role":"user","content":""#;
    const S: &str = r#""}]}"#;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {body_len}\r\n\r\n{P}"
    );
    let mut raw = head.into_bytes();
    raw.resize(raw.len() + (body_len - P.len() - S.len()), b'a');
    raw.extend_from_slice(S.as_bytes());
    raw
}

fn assert_wire_head_safe(raw: &[u8], label: &str) {
    let end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = std::str::from_utf8(&raw[..end]).unwrap();
    assert!(
        !head.contains("X-Injected") && !head.contains("pwned"),
        "{label}"
    );
    let mut lines = head.split("\r\n");
    assert!(lines.next().unwrap().starts_with("HTTP/1.1 200 "));
    let forbidden = [
        CLIENT_NONCE_HEADER.as_str(),
        CLIENT_NONCE_ORIGIN_HEADER.as_str(),
        MESH_SERVED_BY_HEADER,
        SERVED_WEIGHTS_DIGEST_HEADER,
        SERVED_MODEL_CANONICAL_REF_HEADER,
        "x-capsule-id",
        "x-exchange-id",
    ];
    let mut saw_req_id = false;
    for line in lines {
        let (name, val) = line.split_once(": ").unwrap();
        assert!(is_header_value_safe(val), "unsafe {name} ({label})");
        assert!(
            !forbidden.iter().any(|f| name.eq_ignore_ascii_case(f)),
            "leaked {name} ({label})"
        );
        saw_req_id |= name.eq_ignore_ascii_case("x-request-id");
    }
    assert!(saw_req_id);
}

fn assert_adversarial_request_corpus() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let ct = "Content-Type: application/json\r\n";
    let cl = format!("{ct}Content-Length: {}\r\n", body.len());
    let chat = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});

    for (label, extra) in [
        ("te-space", "Transfer-Encoding : chunked\r\n"),
        ("te-tab", "Transfer-Encoding\t: chunked\r\n"),
        ("colonless", "ColonlessHeader\r\n"),
        ("obs-fold", "X-Fold: a\r\n b\r\n"),
    ] {
        let r = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{extra}{cl}\r\n{body}"
        );
        assert!(
            parse_http1_chat_request_with_agent_session_header(r.as_bytes(), None, None).is_none(),
            "{label}"
        );
    }
    for (label, hdr) in [
        ("dup-cl", format!("{cl}Content-Length: {}\r\n", body.len())),
        ("plus-cl", format!("{ct}Content-Length: +42\r\n")),
        ("neg-cl", format!("{ct}Content-Length: -1\r\n")),
        (
            "overflow-cl",
            format!("{ct}Content-Length: 99999999999999999999999999999999\r\n"),
        ),
    ] {
        let r = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{hdr}\r\n{body}");
        assert!(
            parse_http1_chat_request_with_agent_session_header(r.as_bytes(), None, None).is_none(),
            "{label}"
        );
    }
    for ver in ["HTTP/1.0", "HTTP/2.0"] {
        let r = format!("POST /v1/chat/completions {ver}\r\nHost: localhost\r\n{cl}\r\n{body}");
        assert!(
            parse_http1_chat_request_with_agent_session_header(r.as_bytes(), None, None).is_none(),
            "{ver}"
        );
    }
    for (k, v) in [
        ("x-ReCeIpT-cLiEnT-kEy", "aa"),
        ("X-Receipt-PARENT", "bb"),
        ("x-ReCeIpT-SeEd", "42"),
        ("X-rEcEiPt-Id", "0b0e7c1e-58a5-4b3f-9c36-0d2f6f1f8a10"),
    ] {
        assert!(
            parse_http1_chat_request_with_agent_session_header(
                &http_chat_request(&[(k, v)], &chat),
                None,
                None
            )
            .is_none()
        );
    }

    let max = InferenceFrontendConfig::DEFAULT_MAX_REQUEST_BODY_BYTES;
    assert!(
        parse_http1_chat_request_with_agent_session_header(
            &build_sized_chat_request(max),
            None,
            None
        )
        .is_some()
    );
    assert!(
        parse_http1_chat_request_with_agent_session_header(
            &build_sized_chat_request(max + 1),
            None,
            None
        )
        .is_none()
    );

    let custom = http_chat_request(&[("x-TeNaNt-AgEnT-SeSsIoN", "sess-99")], &chat);
    assert!(
        parse_http1_chat_request_with_agent_session_header(
            &custom,
            None,
            Some("X-Tenant-Agent-Session")
        )
        .is_none()
    );
    assert!(parse_http1_chat_request_with_agent_session_header(&custom, None, None).is_some());

    for (label, bytes) in [
        ("crlf", &b"abc\r\nX-Injected: pwned"[..]),
        ("nul", b"abc\x00def"),
        ("del", b"abc\x7fdef"),
        ("hi-80", b"abc\x80def"),
        ("hi-ff", b"abc\xffdef"),
    ] {
        let mut raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{cl}x-capsule-client-nonce: "
        )
        .into_bytes();
        raw.extend_from_slice(bytes);
        raw.extend_from_slice(b"\r\n\r\n");
        raw.extend_from_slice(body.as_bytes());
        if let Some(p) = parse_http1_chat_request_with_agent_session_header(&raw, None, None) {
            assert!(is_header_value_safe(&p.client_nonce), "{label}");
            assert!(uuid::Uuid::parse_str(&p.client_nonce).is_ok(), "{label}");
        }
    }
}

async fn emit_wire_head(head: ChatResponseHead<'_>, is_stream: bool) -> Vec<u8> {
    let (mut w, mut r) = ClientStream::capture_pair(16 * 1024);
    if is_stream {
        let mut cap = None;
        let role = [ChatCompletionChunk::role("m")];
        let s = Http1SseSink::new(&mut w)
            .begin_stream(head, "chatcmpl-sec", &role, false, &mut cap)
            .await
            .unwrap();
        s.finish_ok(&ChatStreamTrailers, &mut cap).await.unwrap();
    } else {
        Http1SseSink::new(&mut w)
            .send_unary_json(head, Bytes::from_static(b"{}"))
            .await
            .unwrap();
    }
    drop(w);
    let mut raw = Vec::new();
    r.read_to_end(&mut raw).await.unwrap();
    raw
}

#[tokio::test]
async fn adversarial_http1_and_response_header_security_corpus() {
    assert_adversarial_request_corpus();
    for (label, p) in [
        ("crlf", "ok\r\nX-Injected: pwned"),
        ("lf", "ok\nX-Injected: pwned"),
        ("cr", "ok\rX-Injected: pwned"),
        ("nul", "ok\0tail"),
        ("del-0x7f", "ok\x7ftail"),
        ("non-ascii-0x80", "ok\u{0080}tail"),
        ("non-ascii-0xff", "ok\u{00ff}tail"),
    ] {
        let sm = ServedModelHeaders {
            weights_digest: Some(p.into()),
            canonical_ref: Some(p.into()),
        };
        let head = ChatResponseHead {
            status_code: 200,
            reason: "OK",
            request_id: RequestId::new(),
            served_by: Some(p),
            served_model: Some(&sm),
            client_nonce: p,
            nonce_origin: Some(p),
            capsule_id: Some(p),
            exchange_id: Some(p),
            retry_after_secs: None,
        };
        assert_wire_head_safe(&emit_wire_head(head, false).await, label);
        assert_wire_head_safe(&emit_wire_head(head, true).await, label);
    }
}
