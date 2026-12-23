//! Bytes of a JSON body that are inline media rather than prompt text.

use super::super::request_parse::BufferedHttpRequest;
use serde_json::Value;

#[cfg(test)]
mod tests;

/// Most bytes one inline image adds to the estimate: 256 tokens, at the four
/// bytes per token used for text.
///
/// The real cost depends on the projector, which routing does not know. This
/// estimate can refuse a request, so it takes the low end: Gemma 3 spends 256
/// tokens on an image. [`allowance_tokens`] takes the high end.
const MAX_COUNTED_IMAGE_BYTES: usize = 256 * 4;

/// Default cap of the Qwen-VL, GLM-4V and Kimi K2.5 projectors in the llama.cpp
/// revision Skippy pins. A few go higher, such as HunyuanVL (16,384).
const IMAGE_ALLOWANCE_TOKENS: usize = 4_096;

/// 25 tokens per second is the highest fixed audio rate in that revision, and
/// one second is at least 1,333 base64 bytes (MP3 at 8 kbit/s).
const AUDIO_BYTES_PER_TOKEN: usize = 53;

/// One hour at that rate: Skippy refuses a longer clip.
const MAX_AUDIO_ALLOWANCE_TOKENS: usize = 90_000;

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

/// The body size without the inline media bytes that are not prompt text.
///
/// This reads the parsed body. Routing needs it right after for cache affinity,
/// and the request keeps it, so the parse only happens earlier.
pub(super) fn counted_body_bytes(request: &mut BufferedHttpRequest) -> usize {
    request.ensure_body_json();
    let wire_bytes = request.body_len_bytes;
    let Some(body) = request.body_json.as_ref() else {
        return wire_bytes;
    };
    let uncounted: usize = content_parts(body).map(uncounted_part_bytes).sum();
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
fn content_parts(body: &Value) -> impl Iterator<Item = &Value> {
    body.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
}

/// Tokens the inline media of `body` may take at the high end. Only good to
/// prefer a host: many images cost far less.
pub(super) fn allowance_tokens(body: &Value) -> usize {
    content_parts(body)
        .map(|part| match part.get("type").and_then(Value::as_str) {
            Some("image_url" | "input_image" | "image") if part_payload_bytes(part) > 0 => {
                IMAGE_ALLOWANCE_TOKENS
            }
            Some("input_audio" | "audio" | "audio_url") => {
                (part_payload_bytes(part) / AUDIO_BYTES_PER_TOKEN).min(MAX_AUDIO_ALLOWANCE_TOKENS)
            }
            _ => 0,
        })
        .sum()
}

fn uncounted_part_bytes(part: &Value) -> usize {
    let counted = match part.get("type").and_then(Value::as_str) {
        Some("image_url" | "input_image" | "image") => MAX_COUNTED_IMAGE_BYTES,
        // The size of an audio clip or a file says nothing about its tokens.
        Some("input_audio" | "audio" | "audio_url" | "input_file" | "file") => 0,
        _ => return 0,
    };
    part_payload_bytes(part).saturating_sub(counted)
}

fn part_payload_bytes(part: &Value) -> usize {
    MEDIA_CONTAINERS
        .iter()
        .filter_map(|key| part.get(*key))
        .chain(std::iter::once(part))
        .map(inline_payload_bytes)
        .sum()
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
