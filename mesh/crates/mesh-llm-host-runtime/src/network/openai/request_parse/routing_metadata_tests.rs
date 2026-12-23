use super::*;

#[tokio::test]
async fn negative_prediction_limit_preserves_chat_routing_metadata() {
    for (limit, expected_limit) in [(16, Some(16)), (-1, None)] {
        let body = serde_json::json!({
            "model": "requested-model",
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}],
            "n_predict": limit
        })
        .to_string();
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let request = read_request_from_parts(vec![raw.into_bytes()]).await;
        assert_eq!(request.model_name.as_deref(), Some("requested-model"));
        assert_eq!(request.stream, Some(true));
        assert_eq!(request.completion_tokens, expected_limit);
        assert_eq!(
            parse_json_body_from_http_request(&request.raw).unwrap()["n_predict"],
            serde_json::json!(limit)
        );
    }
}

#[tokio::test]
async fn explicit_responses_limit_keeps_routing_metadata_with_negative_prediction_extension() {
    let body = serde_json::json!({
        "model": "requested-model",
        "stream": true,
        "input": "hello",
        "max_output_tokens": 16,
        "n_predict": -1
    })
    .to_string();
    let raw = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let request = read_request_from_parts(vec![raw.into_bytes()]).await;
    assert_eq!(request.model_name.as_deref(), Some("requested-model"));
    assert_eq!(request.stream, Some(true));
    assert_eq!(request.completion_tokens, Some(16));
    assert_eq!(request.client_path, "/v1/responses");
}
