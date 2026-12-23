//! Context a request needs from a target, estimated before routing.

use super::request_parse::BufferedHttpRequest;
use super::routing_rank::request_budget_tokens_from_parts;
use serde_json::Value;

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
pub(crate) fn request_context_budget(request: &mut BufferedHttpRequest) -> Option<u32> {
    if request.is_tokenize_request()
        || request.is_anthropic_count_tokens_request()
        || request.is_audio_upload_request()
        || request.is_document_ocr_request()
        || request.is_system_one_request()
    {
        return None;
    }
    let body_bytes = batch_item_bytes(request).unwrap_or(request.body_len_bytes);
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

fn embedding_bytes(body: &Value) -> Option<usize> {
    match body.get("input")? {
        Value::String(text) => positive_bytes(text.len()),
        Value::Array(items) => longest_string_bytes(items),
        _ => None,
    }
}

fn rerank_bytes(body: &Value) -> Option<usize> {
    let query = body.get("query")?.as_str()?;
    let documents = body.get("documents")?.as_array()?;
    let document = longest_string_bytes(documents)?;
    positive_bytes(query.len().saturating_add(document))
}

fn longest_string_bytes(items: &[Value]) -> Option<usize> {
    let mut longest = 0usize;
    for item in items {
        longest = longest.max(item.as_str()?.len());
    }
    positive_bytes(longest)
}

fn positive_bytes(bytes: usize) -> Option<usize> {
    (bytes > 0).then_some(bytes)
}
