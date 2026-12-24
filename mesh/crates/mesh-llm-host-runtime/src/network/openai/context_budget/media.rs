//! Read inline media from the host's normalized chat messages.

use super::super::request_parse::BufferedHttpRequest;
use mesh_llm_routing::context::media;
use mesh_llm_types::router::message_content_parts;

#[cfg(test)]
mod tests;

/// Routing reuses the parsed body for cache affinity immediately after this.
pub(super) fn counted_body_bytes(request: &mut BufferedHttpRequest) -> usize {
    request.ensure_body_json();
    let wire_bytes = request.body_len_bytes;
    let Some(body) = request.body_json.as_ref() else {
        return wire_bytes;
    };
    media::counted_body_bytes(wire_bytes, body, message_content_parts(body))
}
