//! Context a request needs from a target, estimated before routing.

use super::request_parse::BufferedHttpRequest;
use super::routing_rank::request_budget_tokens_from_parts;
use serde_json::Value;

mod media;

/// Generation context cannot be estimated from every request body's byte size.
/// Tokenizer requests use no target KV context, and multipart audio bodies
/// contain encoded media rather than text tokens. The audio backend performs
/// the authoritative media/context validation after routing. A System One read
/// fits `state` into each question's bounded sequence (Laya truncates it to its
/// `max_len`; DiffusionGemma refuses a prompt its context cannot hold), so the
/// backend is the authority there too.
///
/// Embedding and rerank batches are evaluated one item at a time by the model,
/// so their budget comes from the largest item rather than the whole body.
/// Media inlined in any other JSON body is not text either: see `media`.
pub(crate) fn request_context_budget(request: &mut BufferedHttpRequest) -> Option<u32> {
    if request.is_tokenize_request()
        || request.is_anthropic_count_tokens_request()
        || request.is_audio_upload_request()
        || request.is_document_ocr_request()
        || request.is_system_one_request()
    {
        return None;
    }
    let body_bytes =
        batch_item_bytes(request).unwrap_or_else(|| media::counted_body_bytes(request));
    request_budget_tokens_from_parts(body_bytes, request.completion_tokens)
}

/// Largest item bytes for batch routes, or None when the body uses another shape.
fn batch_item_bytes(request: &mut BufferedHttpRequest) -> Option<usize> {
    if request.method != "POST" {
        return None;
    }
    let path = request.client_path.split('?').next()?;
    let embeddings = path == "/v1/embeddings";
    let rerank = path == "/v1/rerank";
    if !embeddings && !rerank {
        return None;
    }
    request.ensure_body_json();
    let body = request.body_json.as_ref()?;
    if embeddings {
        embedding_bytes(body)
    } else {
        rerank_bytes(body)
    }
}

/// Bytes for an embeddings `input`: strings use their UTF-8 length, while token
/// arrays use four bytes per token so the shared byte estimator yields tokens.
fn embedding_bytes(body: &Value) -> Option<usize> {
    match body.get("input")? {
        Value::String(text) => positive_bytes(text.len()),
        Value::Array(items) => embedding_array_bytes(items),
        _ => None,
    }
}

fn embedding_array_bytes(items: &[Value]) -> Option<usize> {
    if items.is_empty() {
        return None;
    }
    if items.iter().all(Value::is_string) {
        return positive_bytes(longest_string_bytes(items)?);
    }
    if items.iter().all(|item| item.as_u64().is_some()) {
        return positive_bytes(items.len().saturating_mul(4));
    }
    let mut longest_tokens = 0usize;
    for item in items {
        let tokens = item.as_array()?;
        if !tokens.iter().all(|token| token.as_u64().is_some()) {
            return None;
        }
        longest_tokens = longest_tokens.max(tokens.len());
    }
    positive_bytes(longest_tokens.saturating_mul(4))
}

fn rerank_bytes(body: &Value) -> Option<usize> {
    let query = body.get("query")?.as_str()?;
    let documents = body.get("documents")?.as_array()?;
    let document = longest_document_bytes(documents)?;
    positive_bytes(query.len().saturating_add(document))
}

fn longest_string_bytes(items: &[Value]) -> Option<usize> {
    let mut longest = 0usize;
    for item in items {
        longest = longest.max(item.as_str()?.len());
    }
    Some(longest)
}

fn longest_document_bytes(documents: &[Value]) -> Option<usize> {
    let mut longest = 0usize;
    for document in documents {
        let text = document
            .as_str()
            .or_else(|| document.get("text")?.as_str())?;
        longest = longest.max(text.len());
    }
    Some(longest)
}

fn positive_bytes(bytes: usize) -> Option<usize> {
    (bytes > 0).then_some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::openai::request_parse::read_http_request;
    use serde_json::json;
    use tokio::io::AsyncWriteExt;

    async fn read_request(path: &str, body: &str) -> BufferedHttpRequest {
        let raw = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let (mut client, mut server) = tokio::io::duplex(raw.len());
        client.write_all(raw.as_bytes()).await.unwrap();
        read_http_request(&mut server).await.unwrap()
    }

    fn text_budget(bytes: usize) -> Option<u32> {
        request_budget_tokens_from_parts(bytes, None)
    }

    #[tokio::test]
    async fn embeddings_context_budget_uses_longest_input() {
        let longest = "y".repeat(2_000);
        let batch = json!({"model": "test", "input": ["short", longest.clone()]}).to_string();
        let mut request = read_request("/v1/embeddings?trace=1", &batch).await;
        assert_eq!(
            request_context_budget(&mut request),
            text_budget(longest.len())
        );

        let single = json!({"model": "test", "input": longest}).to_string();
        let mut request = read_request("/v1/embeddings", &single).await;
        assert_eq!(
            request_context_budget(&mut request),
            text_budget(longest.len())
        );
    }

    #[tokio::test]
    async fn embeddings_token_arrays_use_longest_sequence() {
        let single = json!({"model": "test", "input": [1, 2, 3, 4, 5]}).to_string();
        let mut request = read_request("/v1/embeddings", &single).await;
        assert_eq!(request_context_budget(&mut request), text_budget(5 * 4));

        let batch = json!({"model": "test", "input": [[1, 2], [3, 4, 5, 6]]}).to_string();
        let mut request = read_request("/v1/embeddings", &batch).await;
        assert_eq!(request_context_budget(&mut request), text_budget(4 * 4));
    }

    #[tokio::test]
    async fn rerank_context_budget_uses_query_plus_longest_document() {
        let query = "q".repeat(20);
        let longest = "d".repeat(2_000);
        let body =
            json!({"model": "test", "query": query.clone(), "documents": ["short", longest.clone()]})
                .to_string();
        let mut request = read_request("/v1/rerank?trace=1", &body).await;
        assert_eq!(
            request_context_budget(&mut request),
            text_budget(query.len() + longest.len())
        );

        for documents in [
            json!([{"text": "short"}, {"text": longest.clone()}]),
            json!(["short", {"text": longest.clone()}]),
        ] {
            let body = json!({"model": "test", "query": query.clone(), "documents": documents})
                .to_string();
            let mut request = read_request("/v1/rerank", &body).await;
            assert_eq!(
                request_context_budget(&mut request),
                text_budget(query.len() + longest.len())
            );
        }

        let query = "q".repeat(1_000);
        for documents in [json!([""]), json!([])] {
            let body = json!({"model": "test", "query": query.clone(), "documents": documents})
                .to_string();
            let mut request = read_request("/v1/rerank", &body).await;
            assert_eq!(
                request_context_budget(&mut request),
                text_budget(query.len())
            );
        }
    }

    #[tokio::test]
    async fn unrecognized_batch_shapes_keep_body_budget() {
        let mut bodies = vec![
            ("/v1/embeddings", json!({"input": []}).to_string()),
            ("/v1/embeddings", json!({"input": ["text", 7]}).to_string()),
            (
                "/v1/embeddings",
                json!({"input": [[1, 2], ["text"]]}).to_string(),
            ),
            (
                "/v1/rerank",
                json!({"query": "q", "documents": ["text", 7]}).to_string(),
            ),
            (
                "/v1/rerank",
                json!({"query": "q", "documents": [{"text": 7}]}).to_string(),
            ),
        ];
        bodies.push(("/v1/embeddings", "{not json".to_string()));
        for (path, body) in bodies {
            let mut request = read_request(path, &body).await;
            assert_eq!(
                request_context_budget(&mut request),
                request_budget_tokens_from_parts(body.len(), None),
                "{path}: {body}"
            );
        }
    }
}
