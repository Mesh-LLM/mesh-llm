//! How much context a request needs from a target, estimated before routing.

use super::request_parse::BufferedHttpRequest;
use super::routing_rank::request_budget_tokens_from_parts;
use serde_json::Value;

#[cfg(test)]
mod tests;

/// Most bytes one inline image adds to the estimate: 256 tokens, at the four
/// bytes per token used for text.
///
/// The real cost depends on the projector, which routing does not know. In the
/// llama.cpp revision Skippy pins, Gemma 3 spends 256 tokens on an image, and
/// the default caps of other projectors go from 256 (LFM2-VL) to 4,096
/// (Qwen-VL) and more. The low end is the safe one: when the real image does
/// not fit, the backend fails that attempt and routing tries the next host,
/// while an estimate that is too high refuses a request that fits.
const MAX_COUNTED_IMAGE_BYTES: usize = 256 * 4;

/// Content part fields that hold a media payload.
const MEDIA_CONTAINERS: [&str; 8] = [
    "image_url",
    "input_image",
    "image",
    "input_audio",
    "audio",
    "audio_url",
    "input_file",
    "file",
];

/// Generation context cannot be estimated from every request body's byte size.
/// Tokenizer requests use no target KV context, and multipart audio bodies
/// contain encoded media rather than text tokens. The audio backend performs
/// the authoritative media/context validation after routing. A System One read
/// fits `state` into each question's bounded sequence (Laya truncates it to its
/// `max_len`; DiffusionGemma refuses a prompt its context cannot hold), so the
/// backend is the authority there too.
///
/// Media inlined in a JSON body is not text either, so this reads the body.
/// Routing needs the same parsed body right after for cache affinity, and the
/// request keeps it, so the parse only happens earlier.
pub(crate) fn request_context_budget(request: &mut BufferedHttpRequest) -> Option<u32> {
    if request.is_tokenize_request()
        || request.is_anthropic_count_tokens_request()
        || request.is_audio_upload_request()
        || request.is_document_ocr_request()
        || request.is_system_one_request()
    {
        return None;
    }
    request.ensure_body_json();
    request_budget_tokens_from_parts(counted_body_bytes(request), request.completion_tokens)
}

/// The body size without the inline media bytes that are not prompt text.
fn counted_body_bytes(request: &BufferedHttpRequest) -> usize {
    let wire_bytes = request.body_len_bytes;
    let Some(body) = request.body_json.as_ref() else {
        return wire_bytes;
    };
    let uncounted = uncounted_media_bytes(body);
    if uncounted == 0 {
        return wire_bytes;
    }
    // A client may escape every `/` of a base64 payload. The parsed payload is
    // then shorter than what it took on the wire, so measure the parsed body.
    wire_bytes
        .min(serialized_len(body))
        .saturating_sub(uncounted)
}

/// Only typed content parts are media. Text or tool arguments that contain a
/// data URL do reach the model as text. `/v1/responses` and `/v1/messages`
/// bodies are already rewritten to chat messages here.
fn uncounted_media_bytes(body: &Value) -> usize {
    body.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
        .map(uncounted_part_bytes)
        .sum()
}

fn uncounted_part_bytes(part: &Value) -> usize {
    let counted = match part.get("type").and_then(Value::as_str) {
        Some("image_url" | "input_image" | "image") => MAX_COUNTED_IMAGE_BYTES,
        // The size of an audio clip or a file says nothing about its tokens.
        Some("input_audio" | "audio" | "audio_url" | "input_file" | "file") => 0,
        _ => return 0,
    };
    let payload: usize = MEDIA_CONTAINERS
        .iter()
        .filter_map(|key| part.get(*key))
        .chain(std::iter::once(part))
        .map(inline_payload_bytes)
        .sum();
    payload.saturating_sub(counted)
}

/// Inline payload held by a media container, or flat in the part itself.
fn inline_payload_bytes(container: &Value) -> usize {
    let url = container
        .as_str()
        .or_else(|| container.get("url")?.as_str())
        .filter(|url| !is_remote_url(url));
    let data = container.get("data").and_then(Value::as_str);
    let file_data = container.get("file_data").and_then(Value::as_str);
    [url, data, file_data]
        .into_iter()
        .flatten()
        .map(str::len)
        .sum()
}

/// Skippy decodes any other `url` as an inline payload, data URL or bare base64.
fn is_remote_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

/// Length of `body` as compact JSON, counted without building the string.
fn serialized_len(body: &Value) -> usize {
    struct ByteCount(usize);

    impl std::io::Write for ByteCount {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut count = ByteCount(0);
    match serde_json::to_writer(&mut count, body) {
        Ok(()) => count.0,
        Err(_) => usize::MAX,
    }
}
