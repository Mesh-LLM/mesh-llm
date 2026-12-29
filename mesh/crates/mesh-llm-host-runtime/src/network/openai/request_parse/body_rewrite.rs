//! Body transformations operate on decoded payloads, never HTTP chunk framing.

use super::audio_multipart::multipart_model_value_range;
use super::buffered_headers::buffered_head_header_capacity;
use super::{BufferedHttpRequest, MAX_BODY_BYTES, try_decode_chunked_body};

#[cfg(test)]
mod tests;

struct BodyHeaders<'a> {
    end: usize,
    path: &'a str,
    content_type: Option<&'a str>,
    chunked: bool,
}

impl BodyHeaders<'_> {
    fn body<'a>(&self, raw: &'a [u8]) -> Option<std::borrow::Cow<'a, [u8]>> {
        let body = &raw[self.end..];
        if self.chunked {
            let (_, decoded) = try_decode_chunked_body(body, MAX_BODY_BYTES).ok()??;
            Some(decoded.into())
        } else {
            Some(body.into())
        }
    }

    /// Allow JSON rewriting only for an absent or application/json media type.
    fn permits_json(&self) -> bool {
        self.content_type.is_none_or(|value| {
            value.split(';').next().is_some_and(|media_type| {
                media_type.trim().eq_ignore_ascii_case("application/json")
            })
        })
    }
}

/// Extract framing and media type from complete HTTP request headers.
///
/// The request is one ingress kept, with the headers it added, so the head is
/// parsed with room for all of them rather than for a client's 64: a request
/// that arrived with 64 would otherwise not parse here, and its body would
/// silently go out unrewritten.
fn body_headers(raw: &[u8]) -> Option<BodyHeaders<'_>> {
    let (head_end, _) = super::http_header_terminator(raw)?;
    let mut headers = vec![httparse::EMPTY_HEADER; buffered_head_header_capacity(&raw[..head_end])];
    let mut parsed = httparse::Request::new(&mut headers);
    let httparse::Status::Complete(end) = parsed.parse(raw).ok()? else {
        return None;
    };
    let content_type = parsed
        .headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case("content-type"))
        .map(|header| std::str::from_utf8(header.value))
        .transpose()
        .ok()?;
    let chunked = parsed
        .headers
        .iter()
        .any(|header| header.name.eq_ignore_ascii_case("transfer-encoding"));
    Some(BodyHeaders {
        path: parsed.path?,
        end,
        content_type,
        chunked,
    })
}

/// Replace framing with one Content-Length, preserving all other header bytes.
fn with_body(head: &[u8], body: &[u8]) -> Vec<u8> {
    let mut rebuilt = Vec::with_capacity(head.len() + body.len());
    for line in head.split_inclusive(|byte| *byte == b'\n') {
        let name = line.split(|byte| *byte == b':').next().unwrap_or_default();
        if line == b"\r\n"
            || line == b"\n"
            || name.eq_ignore_ascii_case(b"content-length")
            || name.eq_ignore_ascii_case(b"transfer-encoding")
            || name.eq_ignore_ascii_case(b"trailer")
        {
            continue;
        }
        rebuilt.extend_from_slice(line);
    }
    rebuilt.extend_from_slice(format!("Content-Length: {}\r\n\r\n", body.len()).as_bytes());
    rebuilt.extend_from_slice(body);
    rebuilt
}

/// Set the hook flag only on an actual JSON object. Multipart and binary
/// requests remain byte-identical, even when their media contains `{`.
pub fn inject_skippy_hooks_flag(raw: &mut Vec<u8>, enabled: bool) {
    let Some(headers) = body_headers(raw) else {
        return;
    };
    if !headers.permits_json() {
        return;
    }
    let Some(body) = headers.body(raw) else {
        return;
    };
    let Ok(mut json) = serde_json::from_slice::<serde_json::Value>(&body) else {
        return;
    };
    let Some(object) = json.as_object_mut() else {
        return;
    };
    object.insert("skippy_hooks".into(), enabled.into());
    // Keep the old field for peers that have not yet learned `skippy_hooks`.
    object.insert("mesh_hooks".into(), enabled.into());
    let Ok(body) = serde_json::to_vec(&json) else {
        return;
    };
    *raw = with_body(&raw[..headers.end], &body);
}

/// Replace request framing and parsed body state together after a JSON rewrite.
fn rebuild_request_body(
    request: &mut BufferedHttpRequest,
    header_end: usize,
    body: Vec<u8>,
    json: Option<serde_json::Value>,
    model: &str,
) {
    request.raw = with_body(&request.raw[..header_end], &body);
    request.body_len_bytes = body.len();
    request.body_bytes = Some(body);
    request.body_json = json;
    request.body_json_attempted = true;
    request.model_name = Some(model.to_string());
}

/// Rewrite the JSON or multipart model field using the reader's decoded body
/// for chunked uploads. Only the model part changes; binary media stays intact.
pub fn rewrite_model_field(request: &mut BufferedHttpRequest, model: &str) {
    let Some(headers) = body_headers(&request.raw) else {
        return;
    };
    let original = if headers.chunked {
        let Some(body) = request.body_bytes.as_deref() else {
            return;
        };
        body
    } else {
        &request.raw[headers.end..]
    };
    if let Some((body, json)) = model_body(&headers, original, model) {
        rebuild_request_body(request, headers.end, body, json, model);
    }
}

fn model_body(
    headers: &BodyHeaders<'_>,
    original: &[u8],
    model: &str,
) -> Option<(Vec<u8>, Option<serde_json::Value>)> {
    if headers.permits_json() {
        let mut json: serde_json::Value = serde_json::from_slice(original).ok()?;
        json.as_object_mut()?.insert("model".into(), model.into());
        return Some((serde_json::to_vec(&json).ok()?, Some(json)));
    }
    let range = multipart_model_value_range(headers.content_type?, original).ok()??;
    let mut body = Vec::with_capacity(original.len() - range.len() + model.len());
    body.extend_from_slice(&original[..range.start]);
    body.extend_from_slice(model.as_bytes());
    body.extend_from_slice(&original[range.end..]);
    Some((body, None))
}

/// Build one peer's wire request without changing the request used for retries.
pub(in crate::network::openai) async fn request_for_peer(
    node: &crate::mesh::Node,
    peer: iroh::EndpointId,
    model: &str,
    raw: &[u8],
) -> Option<Vec<u8>> {
    if !mesh_llm_types::mesh::model_names::is_artifact_id(model) {
        return None;
    }
    let headers = body_headers(raw)?;
    let runtime =
        super::super::model_names::peer_wire_model(node, peer, model, headers.path).await?;
    peer_model_request(raw, &headers, &runtime)
}

fn peer_model_request(raw: &[u8], headers: &BodyHeaders<'_>, model: &str) -> Option<Vec<u8>> {
    let (body, _) = model_body(headers, &headers.body(raw)?, model)?;
    Some(with_body(&raw[..headers.end], &body))
}
