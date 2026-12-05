use mesh_client::network::http_parse::{is_models_list_request, read_http_request};
use mesh_client::network::transport::MockTransportIo;

#[tokio::test]
async fn parse_models_request() {
    let data = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n".to_vec();
    let mut mock = MockTransportIo::new(data);
    let req = read_http_request(&mut mock).await.unwrap();
    assert!(is_models_list_request(&req.method, &req.path));
}

#[tokio::test]
async fn parse_chat_request() {
    let body = r#"{"model":"test","messages":[]}"#;
    let data = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
    .into_bytes();
    let mut mock = MockTransportIo::new(data);
    let req = read_http_request(&mut mock).await.unwrap();
    assert!(!is_models_list_request(&req.method, &req.path));
}

#[tokio::test]
async fn parse_chat_request_extracts_model_name() {
    let body = r#"{"model":"llama3","messages":[]}"#;
    let data = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    )
    .into_bytes();
    let mut mock = MockTransportIo::new(data);
    let req = read_http_request(&mut mock).await.unwrap();
    assert_eq!(req.model_name.as_deref(), Some("llama3"));
}

#[tokio::test]
async fn models_list_request_rejects_non_get() {
    assert!(!is_models_list_request("POST", "/v1/models"));
    assert!(is_models_list_request("GET", "/v1/models"));
    assert!(is_models_list_request("GET", "/models"));
}

async fn parsed_body(path: &str, body: &str) -> serde_json::Value {
    let data = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes();
    let mut mock = MockTransportIo::new(data);
    let req = read_http_request(&mut mock).await.unwrap();
    let raw = String::from_utf8(req.raw).unwrap();
    let (_, sent) = raw.split_once("\r\n\r\n").unwrap();
    serde_json::from_str(sent).unwrap()
}

#[tokio::test]
async fn responses_bodies_keep_max_output_tokens() {
    let body = r#"{"model":"m","input":"hi","max_output_tokens":64,"max_tokens":128}"#;
    for path in [
        "/v1/responses",
        "/v1/responses/compact",
        "/v1/responses?x=1",
    ] {
        let sent = parsed_body(path, body).await;
        assert_eq!(sent["max_output_tokens"], 64, "{path}");
        assert_eq!(sent["max_tokens"], 128, "{path}");
    }
    let chat = r#"{"model":"m","messages":[],"max_completion_tokens":64}"#;
    let sent = parsed_body("/v1/chat/completions", chat).await;
    assert_eq!(sent["max_tokens"], 64);
    assert!(sent.get("max_completion_tokens").is_none());
}
