use super::super::{request_budget_tokens_from_parts, request_context_budget};
use super::*;
use crate::network::openai::request_parse::read_http_request;
use serde_json::Value;
use serde_json::json;
use tokio::io::AsyncWriteExt;

const CHAT: &str = "/v1/chat/completions";

/// Budget of `body` once the real request parser has read it.
async fn budget(path: &str, body: &str) -> u32 {
    let raw = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let (mut client, mut server) = tokio::io::duplex(raw.len());
    client.write_all(raw.as_bytes()).await.unwrap();
    let mut request = read_http_request(&mut server).await.unwrap();
    request_context_budget(&mut request).expect("a generation request has a budget")
}

/// Budget of a body whose `bytes` are all counted as text.
fn text_budget(bytes: usize) -> u32 {
    request_budget_tokens_from_parts(bytes, None).unwrap()
}

fn chat(content: Value) -> String {
    json!({"model": "test", "messages": [{"role": "user", "content": content}]}).to_string()
}

fn image_part(url: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

/// The same image in every request shape a backend reads.
fn image_requests(payload: &str) -> Vec<(&'static str, String)> {
    let url = format!("data:image/jpeg;base64,{payload}");
    vec![
        (CHAT, chat(json!([image_part(&url)]))),
        (CHAT, chat(json!([image_part(payload)]))),
        (CHAT, chat(json!([{"type": "image_url", "image_url": url}]))),
        (CHAT, chat(json!([{"type": "image_url", "url": url}]))),
        (
            CHAT,
            chat(json!([{"type": "input_image", "input_image": {"data": payload}}])),
        ),
        (
            CHAT,
            chat(json!([{"type": "image", "image": {"url": url}}])),
        ),
        (
            "/v1/responses",
            json!({"model": "test", "input": [{
                "role": "user",
                "content": [{"type": "input_image", "image_url": url}],
            }]})
            .to_string(),
        ),
        (
            "/v1/messages",
            json!({"model": "test", "max_tokens": 64, "messages": [{
                "role": "user",
                "content": [{"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": payload,
                }}],
            }]})
            .to_string(),
        ),
    ]
}

#[tokio::test]
async fn inline_image_budget_does_not_grow_with_its_encoded_size() {
    let small = image_requests(&"A".repeat(40_000));
    let large = image_requests(&"A".repeat(400_000));
    for (index, ((path, small), (_, large))) in small.iter().zip(&large).enumerate() {
        let tokens = budget(path, large).await;
        assert_eq!(tokens, budget(path, small).await, "shape {index} on {path}");
        assert!(
            (256..1_024).contains(&tokens),
            "shape {index} on {path}: {tokens}"
        );
    }
}

#[tokio::test]
async fn each_inline_image_adds_one_allowance() {
    let url = format!("data:image/jpeg;base64,{}", "A".repeat(100_000));
    // No comma, no base64 and characters of several bytes: still not text.
    let malformed = format!("data:{}", "é".repeat(50_000));
    for url in [url, malformed] {
        for images in [1, 3] {
            let body = chat(vec![image_part(&url); images].into());
            let counted = body.len() - images * (url.len() - 256 * 4);
            assert_eq!(budget(CHAT, &body).await, text_budget(counted));
        }
    }
}

#[tokio::test]
async fn small_inline_image_costs_no_more_than_its_encoded_size() {
    let body = chat(json!([image_part("data:image/png;base64,iVBORw0KGgo=")]));
    assert_eq!(budget(CHAT, &body).await, text_budget(body.len()));
}

#[tokio::test]
async fn inline_audio_and_file_bytes_are_not_counted() {
    let payload = "A".repeat(100_000);
    let url = format!("data:application/octet-stream;base64,{payload}");
    for part in [
        json!({"type": "input_audio", "input_audio": {"data": payload, "format": "wav"}}),
        json!({"type": "audio_url", "audio_url": {"url": url}}),
        json!({"type": "file", "file": {"file_data": url, "filename": "a.pdf"}}),
        json!({"type": "input_file", "input_file": {"file_data": url}}),
        json!({"type": "input_file", "file_data": url}),
    ] {
        let tokens = budget(CHAT, &chat(json!([part]))).await;
        assert!(tokens < 128, "{}: {tokens}", part["type"]);
    }
}

#[tokio::test]
async fn text_that_looks_like_media_is_still_counted() {
    let url = format!("data:image/jpeg;base64,{}", "A".repeat(100_000));
    let tool_call = json!({"model": "test", "messages": [{
        "role": "assistant",
        "content": null,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "show",
            "arguments": json!([image_part(&url)]).to_string(),
        }}],
    }]});
    for body in [
        chat(json!(url)),
        chat(json!([{"type": "text", "text": url}])),
        tool_call.to_string(),
    ] {
        assert_eq!(budget(CHAT, &body).await, text_budget(body.len()));
    }
}

#[tokio::test]
async fn remote_image_url_keeps_its_estimate() {
    let long_query = "a".repeat(8_000);
    for url in [
        "https://example.com/cat.png".to_string(),
        format!("https://example.com/cat.png?signature={long_query}"),
        format!("http://example.com/cat.png?signature={long_query}"),
    ] {
        let body = chat(json!([image_part(&url)]));
        assert_eq!(budget(CHAT, &body).await, text_budget(body.len()));
    }
}

#[tokio::test]
async fn escaped_slashes_in_a_payload_are_not_counted() {
    let url = format!("data:image/jpeg;base64,{}", "/".repeat(100_000));
    let body = chat(json!([image_part(&url)]));
    let escaped = body.replace('/', "\\/");
    assert!(escaped.len() > body.len() + 100_000);
    assert_eq!(budget(CHAT, &escaped).await, budget(CHAT, &body).await);
}

#[tokio::test]
async fn malformed_media_falls_back_to_the_body_size() {
    let mut bodies: Vec<String> = [
        json!(null),
        json!(7),
        json!([null, 7, "data:"]),
        json!([{"type": 7, "image_url": {"url": "data:"}}]),
        json!([{"type": "image_url"}]),
        json!([{"type": "image_url", "image_url": null}]),
        json!([{"type": "image_url", "image_url": {"url": ["data:"]}}]),
        json!([{"type": "input_audio", "input_audio": {"data": 7}}]),
        json!([image_part("")]),
        json!([image_part("data:")]),
        json!([image_part("data:image/png;base64")]),
        json!([image_part("é")]),
    ]
    .into_iter()
    .map(chat)
    .collect();
    bodies.push(r#"{"model":"test","messages":{"content":[]}}"#.into());
    bodies.push(r#"{"model":"test","messages":[null,7,{}]}"#.into());
    bodies.push(r#"{"model":"test","messages":["#.into());
    for body in bodies {
        assert_eq!(budget(CHAT, &body).await, text_budget(body.len()), "{body}");
    }
}

#[test]
fn only_inline_images_and_audio_get_an_allowance() {
    let payload = "A".repeat(100_000);
    let image = image_part(&format!("data:image/png;base64,{payload}"));
    let clip = |bytes| json!({"type": "input_audio", "input_audio": {"data": "A".repeat(bytes)}});
    for (content, allowance) in [
        (json!([image, image]), 2 * 4_096),
        // One minute at 1,333 bytes and 25 tokens per second.
        (json!([clip(80_000)]), 1_509),
        (json!([clip(80_000), image]), 1_509 + 4_096),
        (json!([clip(8_000_000)]), 90_000),
        (json!([image_part("https://example.com/cat.png")]), 0),
        (json!([{"type": "input_file", "file_data": payload}]), 0),
        (json!([{"type": "text", "text": payload}]), 0),
        (json!(payload), 0),
    ] {
        let body = json!({"messages": [{"role": "user", "content": content}]});
        assert_eq!(
            media::preferred_context_budget(Some(1), message_content_parts(&body)),
            (allowance > 0).then_some(1 + allowance),
        );
    }
}
