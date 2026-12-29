use crate::mesh;
use crate::plugin;
use anyhow::{Result, bail};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseAdapter {
    None,
    OpenAiChatCompletionsJson,
    OpenAiChatCompletionsStream,
    OpenAiResponsesJson,
    OpenAiResponsesStream,
    AnthropicMessagesJson,
    AnthropicMessagesStream,
}

#[derive(Debug)]
pub(super) struct RequestNormalization {
    pub(super) changed: bool,
    pub(super) rewritten_path: Option<String>,
    pub(super) response_adapter: ResponseAdapter,
}

pub(super) fn normalize_openai_compat_request(
    path: &str,
    body: &mut serde_json::Value,
) -> Result<RequestNormalization> {
    let normalized = skippy_inference_api::normalize_openai_compat_request(path, body)?;
    let mut normalization = map_normalization(normalized);
    // The Anthropic translation returns before the chat-completions
    // normalization (it leaves `max_completion_tokens`), but the host that
    // serves the forwarded chat body applies that normalization when it reads
    // it. Apply it here too, so the body this node digests and forwards is the
    // one the serving node ends up holding: both sides of one exchange then
    // seal the same request digest.
    if let Some(chat_path) = normalization
        .rewritten_path
        .as_deref()
        .filter(|_| path.split('?').next() == Some("/v1/messages"))
    {
        let chat = skippy_inference_api::normalize_openai_compat_request(chat_path, body)?;
        normalization.changed |= chat.changed;
    }
    Ok(normalization)
}

pub(super) fn normalize_prepared_responses_request(
    turn: &skippy_inference_api::responses::ResponsesTurn,
    path: &str,
    body: &mut serde_json::Value,
) -> Result<RequestNormalization> {
    let normalized = turn.normalize_backend_request(path, body)?;
    Ok(map_normalization(normalized))
}

fn map_normalization(
    normalized: skippy_inference_api::NormalizationOutcome,
) -> RequestNormalization {
    let response_adapter = match normalized.response_adapter {
        skippy_inference_api::ResponseAdapterMode::AnthropicMessagesJson => {
            ResponseAdapter::AnthropicMessagesJson
        }
        skippy_inference_api::ResponseAdapterMode::AnthropicMessagesStream => {
            ResponseAdapter::AnthropicMessagesStream
        }
        skippy_inference_api::ResponseAdapterMode::None => ResponseAdapter::None,
        skippy_inference_api::ResponseAdapterMode::OpenAiResponsesJson => {
            ResponseAdapter::OpenAiResponsesJson
        }
        skippy_inference_api::ResponseAdapterMode::OpenAiResponsesStream => {
            ResponseAdapter::OpenAiResponsesStream
        }
    };
    RequestNormalization {
        changed: normalized.changed,
        rewritten_path: normalized.rewritten_path,
        response_adapter,
    }
}

fn request_id_from_body(body: &serde_json::Value) -> Option<String> {
    body.get("request_id")
        .and_then(|value| value.as_str())
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn mesh_blob_token_from_url(url: &str) -> Option<String> {
    let path = url.strip_prefix("mesh://blob/")?;
    let mut parts = path.split('/').filter(|part| !part.trim().is_empty());
    let _client_id = parts.next()?;
    let token = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    Some(token.to_string())
}

fn blob_token_from_container(container: &serde_json::Value) -> Option<String> {
    container
        .get("url")
        .and_then(|value| value.as_str())
        .and_then(mesh_blob_token_from_url)
        .or_else(|| {
            ["mesh_token", "blob_token", "token"]
                .into_iter()
                .find_map(|key| {
                    container
                        .get(key)
                        .and_then(|value| value.as_str())
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(ToString::to_string)
                })
        })
}

fn data_url(mime_type: &str, bytes_base64: &str) -> String {
    format!("data:{mime_type};base64,{bytes_base64}")
}

fn audio_format_from_mime_type(mime_type: &str) -> Option<&'static str> {
    match mime_type {
        "audio/wav" | "audio/x-wav" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/flac" => Some("flac"),
        "audio/ogg" | "audio/opus" => Some("ogg"),
        "audio/webm" => Some("webm"),
        _ => None,
    }
}

enum MediaRefAction {
    DataUrlContainer { container_key: &'static str },
    InputAudio,
}

/// Content-block keys whose object value is a media container.
const MEDIA_CONTAINER_KEYS: &[&str] = &[
    "image_url",
    "audio_url",
    "image",
    "audio",
    "input_image",
    "file",
    "input_file",
    "input_audio",
];

fn block_media_ref_action(block: &serde_json::Value) -> Option<(MediaRefAction, String)> {
    for key in [
        "image_url",
        "audio_url",
        "image",
        "audio",
        "input_image",
        "file",
        "input_file",
    ] {
        let Some(container) = block.get(key) else {
            continue;
        };
        let Some(token) = blob_token_from_container(container) else {
            continue;
        };
        return Some((
            MediaRefAction::DataUrlContainer { container_key: key },
            token,
        ));
    }

    let input_audio = block.get("input_audio")?;
    let token = blob_token_from_container(input_audio)?;
    Some((MediaRefAction::InputAudio, token))
}

/// Inline the `mesh://blob` references in a Responses body's `input`, before
/// the turn is prepared, returning the request ids that hold them. A stored
/// turn keeps its input for later continuations, but the request-scoped
/// objects are released when this request ends; a reference kept in the
/// store would no longer resolve. On error the ids acquired so far are
/// released.
pub(super) async fn inline_responses_input_objects(
    body: &mut serde_json::Value,
    plugin_manager: &plugin::PluginManager,
) -> Result<Vec<String>> {
    let mut request_ids = Vec::new();
    match inline_responses_input(body, plugin_manager, &mut request_ids).await {
        Ok(()) => Ok(request_ids),
        Err(error) => {
            release_request_objects_with(plugin_manager, &request_ids).await;
            Err(error)
        }
    }
}

async fn inline_responses_input(
    body: &mut serde_json::Value,
    plugin_manager: &plugin::PluginManager,
    request_ids: &mut Vec<String>,
) -> Result<()> {
    let request_id = request_id_from_body(body);
    // Inlined data counts against the body budget, with the body it goes
    // into, as it is written: not only once the whole body is rewritten.
    let mut body_bytes = serde_json::to_vec(body).map_or(0, |bytes| bytes.len());
    let Some(input) = responses_input_mut(body) else {
        return Ok(());
    };
    let blocks = responses_input_blocks(input);
    let mut blob_cache = HashMap::new();
    // Plain loops: an iterator adaptor's closure held across the `.await`
    // below makes the future fail the `Send` bound the ingress needs.
    for block in blocks {
        let keys: Vec<String> = block.keys().cloned().collect();
        for key in keys {
            // A bare URL string in a media field (`"image_url":
            // "mesh://blob/..."`, or a flat `"url"`), or a media container
            // holding one (`"image_url": {"url": ...}`). Text is left alone.
            // An earlier rewrite in this block may have removed the key.
            let media_key = MEDIA_CONTAINER_KEYS.contains(&key.as_str());
            let token = match block.get(&key) {
                // A typed audio or file part can carry its token flat, beside
                // `type`; Skippy moves it into the part's container.
                Some(serde_json::Value::String(token))
                    if is_flat_token_key(&key) && is_audio_or_file_part(block) =>
                {
                    Some(token.trim().to_string()).filter(|token| !token.is_empty())
                }
                Some(serde_json::Value::String(url))
                    if media_key || matches!(key.as_str(), "url" | "file_url") =>
                {
                    mesh_blob_token_from_url(url)
                }
                Some(value @ serde_json::Value::Object(_)) if media_key => {
                    blob_token_from_container(value)
                }
                _ => None,
            };
            let Some(token) = token else {
                continue;
            };
            let blob = fetch_request_object(
                plugin_manager,
                &token,
                &request_id,
                &mut blob_cache,
                request_ids,
            )
            .await?;
            body_bytes = body_bytes.saturating_add(blob.bytes_base64.len() + blob.mime_type.len());
            if body_bytes > super::request_parse::MAX_BODY_BYTES {
                bail!(
                    "request with inlined objects exceeds {} bytes",
                    super::request_parse::MAX_BODY_BYTES
                );
            }
            inline_blob(block, &key, &blob);
        }
    }
    Ok(())
}

fn is_flat_token_key(key: &str) -> bool {
    matches!(key, "mesh_token" | "blob_token" | "token")
}

fn is_audio_or_file_part(block: &serde_json::Map<String, serde_json::Value>) -> bool {
    matches!(
        block.get("type").and_then(|value| value.as_str()),
        Some("input_audio" | "audio" | "audio_url" | "input_file" | "file")
    )
}

/// The `input` of a Responses body, or `messages` when it has no `input`:
/// the field Skippy reads the turn's items from.
fn responses_input_mut(body: &mut serde_json::Value) -> Option<&mut serde_json::Value> {
    let object = body.as_object_mut()?;
    if object.contains_key("input") {
        object.get_mut("input")
    } else {
        object.get_mut("messages")
    }
}

/// The content parts of a Responses `input`, in every shape Skippy accepts:
/// a list of conversation items, a bare list of content parts, a single
/// item or a single part. Message parts live in `content`; a tool result's
/// parts live in a `function_call_output`'s `output` array.
fn responses_input_blocks(
    input: &mut serde_json::Value,
) -> Vec<&mut serde_json::Map<String, serde_json::Value>> {
    let entries: Vec<&mut serde_json::Value> = match input {
        serde_json::Value::Array(items) => items.iter_mut().collect(),
        value @ serde_json::Value::Object(_) => vec![value],
        _ => Vec::new(),
    };
    let mut blocks = Vec::new();
    for entry in entries {
        let Some(object) = entry.as_object_mut() else {
            continue;
        };
        let kind = object.get("type").and_then(|value| value.as_str());
        let is_item = object.contains_key("role")
            || matches!(
                kind,
                Some(
                    "message"
                        | "function_call"
                        | "function_call_output"
                        | "reasoning"
                        | "compaction"
                )
            );
        if !is_item {
            blocks.push(object);
            continue;
        }
        let field = if kind == Some("function_call_output") {
            "output"
        } else {
            "content"
        };
        match object.get_mut(field) {
            Some(serde_json::Value::Array(parts)) => {
                for part in parts.iter_mut() {
                    if let Some(part) = part.as_object_mut() {
                        blocks.push(part);
                    }
                }
            }
            // A single part in place of the list, which Skippy also accepts.
            Some(serde_json::Value::Object(part)) => blocks.push(part),
            _ => {}
        }
    }
    blocks
}

/// Put `blob` in place of the reference at `block[key]`. Audio becomes
/// inline `data` with its `format`, the shape the chat path produces, so
/// backends that do not read data URLs for audio still get it; anything
/// else becomes a data URL.
fn inline_blob(
    block: &mut serde_json::Map<String, serde_json::Value>,
    key: &str,
    blob: &crate::plugins::blobstore::GetRequestObjectResponse,
) {
    let audio = matches!(key, "audio_url" | "input_audio" | "audio")
        || ((key == "url" || is_flat_token_key(key))
            && matches!(
                block.get("type").and_then(|value| value.as_str()),
                Some("input_audio" | "audio" | "audio_url")
            ));
    // A flat token on a file part becomes flat `file_data`, OpenAI's own
    // form: the part stays flat, so it still needs a transform plugin to
    // convert it, as it did with the token. A `url` would make it look
    // nested and skip that check.
    if !audio && is_flat_token_key(key) {
        for stale in ["mesh_token", "blob_token", "token"] {
            block.remove(stale);
        }
        block.insert(
            "file_data".into(),
            serde_json::Value::String(data_url(&blob.mime_type, &blob.bytes_base64)),
        );
        return;
    }
    let target = match block.get_mut(key) {
        Some(serde_json::Value::Object(container)) => container,
        // A bare string: audio moves to the block, where Responses
        // translation picks up `data` and `format`.
        _ if audio => {
            block.remove(key);
            block
        }
        Some(value) => {
            *value = serde_json::Value::String(data_url(&blob.mime_type, &blob.bytes_base64));
            return;
        }
        None => return,
    };
    for stale in ["mesh_token", "blob_token", "token"] {
        target.remove(stale);
    }
    if audio {
        target.remove("url");
        target.insert(
            "data".into(),
            serde_json::Value::String(blob.bytes_base64.clone()),
        );
        if let Some(format) = audio_format_from_mime_type(&blob.mime_type) {
            target
                .entry("format")
                .or_insert_with(|| serde_json::Value::String(format.to_string()));
        }
        target.insert(
            "mime_type".into(),
            serde_json::Value::String(blob.mime_type.clone()),
        );
    } else {
        target.insert(
            "url".into(),
            serde_json::Value::String(data_url(&blob.mime_type, &blob.bytes_base64)),
        );
    }
}

async fn fetch_request_object(
    plugin_manager: &plugin::PluginManager,
    token: &str,
    request_id: &Option<String>,
    cache: &mut HashMap<String, crate::plugins::blobstore::GetRequestObjectResponse>,
    request_ids: &mut Vec<String>,
) -> Result<crate::plugins::blobstore::GetRequestObjectResponse> {
    if let Some(cached) = cache.get(token) {
        return Ok(cached.clone());
    }
    let blob = crate::plugins::blobstore::get_request_object(
        plugin_manager,
        crate::plugins::blobstore::GetRequestObjectRequest {
            token: token.to_string(),
            request_id: request_id.clone(),
        },
    )
    .await?;
    if !request_ids.contains(&blob.request_id) {
        request_ids.push(blob.request_id.clone());
    }
    cache.insert(token.to_string(), blob.clone());
    Ok(blob)
}

/// Inline every request-object reference, returning the request ids that
/// hold them. On error the ids acquired so far are released.
pub(super) async fn resolve_request_object_references(
    path: &str,
    body: &mut serde_json::Value,
    plugin_manager: &plugin::PluginManager,
) -> Result<Vec<String>> {
    let mut request_ids = Vec::new();
    match inline_request_objects(path, body, plugin_manager, &mut request_ids).await {
        Ok(()) => Ok(request_ids),
        Err(error) => {
            release_request_objects_with(plugin_manager, &request_ids).await;
            Err(error)
        }
    }
}

async fn inline_request_objects(
    path: &str,
    body: &mut serde_json::Value,
    plugin_manager: &plugin::PluginManager,
    request_ids: &mut Vec<String>,
) -> Result<()> {
    let path_only = path.split('?').next().unwrap_or(path);
    if path_only != "/v1/chat/completions" {
        return Ok(());
    }
    let request_id = request_id_from_body(body);
    let Some(messages) = body
        .get_mut("messages")
        .and_then(|value| value.as_array_mut())
    else {
        return Ok(());
    };

    let mut blob_cache: HashMap<String, crate::plugins::blobstore::GetRequestObjectResponse> =
        HashMap::new();
    for message in messages.iter_mut() {
        let Some(blocks) = message
            .get_mut("content")
            .and_then(|value| value.as_array_mut())
        else {
            continue;
        };
        for block in blocks.iter_mut() {
            let Some((action, token)) = block_media_ref_action(block) else {
                continue;
            };
            let blob = if let Some(cached) = blob_cache.get(&token) {
                cached.clone()
            } else {
                let fetched = crate::plugins::blobstore::get_request_object(
                    plugin_manager,
                    crate::plugins::blobstore::GetRequestObjectRequest {
                        token: token.clone(),
                        request_id: request_id.clone(),
                    },
                )
                .await?;
                blob_cache.insert(token.clone(), fetched.clone());
                fetched
            };
            if !request_ids
                .iter()
                .any(|existing| existing == &blob.request_id)
            {
                request_ids.push(blob.request_id.clone());
            }
            match action {
                MediaRefAction::DataUrlContainer { container_key } => {
                    if let Some(container) = block
                        .get_mut(container_key)
                        .and_then(|value| value.as_object_mut())
                    {
                        container.insert(
                            "url".into(),
                            serde_json::Value::String(data_url(
                                &blob.mime_type,
                                &blob.bytes_base64,
                            )),
                        );
                        container.remove("mesh_token");
                        container.remove("blob_token");
                        container.remove("token");
                    }
                }
                MediaRefAction::InputAudio => {
                    if let Some(container) = block
                        .get_mut("input_audio")
                        .and_then(|value| value.as_object_mut())
                    {
                        container.insert(
                            "data".into(),
                            serde_json::Value::String(blob.bytes_base64.clone()),
                        );
                        if let Some(format) = audio_format_from_mime_type(&blob.mime_type) {
                            container
                                .entry("format")
                                .or_insert_with(|| serde_json::Value::String(format.to_string()));
                        }
                        container.insert(
                            "mime_type".into(),
                            serde_json::Value::String(blob.mime_type.clone()),
                        );
                        container.remove("url");
                        container.remove("mesh_token");
                        container.remove("blob_token");
                        container.remove("token");
                    }
                }
            }
        }
    }

    Ok(())
}

pub async fn release_request_objects(node: &mesh::Node, request_ids: &[String]) {
    if request_ids.is_empty() {
        return;
    }
    let Some(plugin_manager) = node.plugin_manager().await else {
        return;
    };
    release_request_objects_with(&plugin_manager, request_ids).await;
}

/// Release each request id; a failure is logged and the rest still released.
pub(super) async fn release_request_objects_with(
    plugin_manager: &plugin::PluginManager,
    request_ids: &[String],
) {
    for request_id in request_ids {
        if let Err(err) = crate::plugins::blobstore::complete_request(
            plugin_manager,
            crate::plugins::blobstore::FinishRequestRequest {
                request_id: request_id.clone(),
            },
        )
        .await
        {
            tracing::warn!(
                request_id,
                error = %err,
                "blobstore: failed to release request-scoped objects"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_file_token_is_inlined_as_flat_file_data() {
        let blob = crate::plugins::blobstore::GetRequestObjectResponse {
            token: "t".into(),
            request_id: "r".into(),
            mime_type: "application/pdf".into(),
            file_name: None,
            bytes_base64: "JVBERg==".into(),
            size_bytes: 4,
            sha256_hex: String::new(),
            created_at: 0,
            expires_at: 0,
            uses_remaining: 0,
        };
        let mut part = serde_json::json!({"type": "input_file", "blob_token": "t"});
        inline_blob(part.as_object_mut().unwrap(), "blob_token", &blob);
        assert_eq!(
            part,
            serde_json::json!({"type": "input_file", "file_data": "data:application/pdf;base64,JVBERg=="})
        );
    }

    /// Both hosts of a mesh-routed `/v1/messages` exchange digest the chat
    /// body they hold, so the requester's forwarded body must already be the
    /// form the serving host's own normalization leaves unchanged.
    #[test]
    fn a_messages_request_is_forwarded_in_its_fixed_point_chat_form() {
        for stream in [false, true] {
            let mut requester_body = serde_json::json!({
                "model": "qwen",
                "max_tokens": 64,
                "stream": stream,
                "messages": [{"role": "user", "content": "hello"}],
            });
            let normalization =
                normalize_openai_compat_request("/v1/messages", &mut requester_body).unwrap();
            let forwarded_path = normalization.rewritten_path.expect("rewritten to chat");
            assert_eq!(forwarded_path, "/v1/chat/completions");
            assert_eq!(requester_body["max_tokens"], 64);
            assert!(requester_body.get("max_completion_tokens").is_none());

            // The serving host reads the forwarded body and normalizes it again.
            let mut provider_body = requester_body.clone();
            let again =
                normalize_openai_compat_request(&forwarded_path, &mut provider_body).unwrap();
            assert!(
                !again.changed,
                "a second chat pass must not change the body"
            );
            assert_eq!(provider_body, requester_body);
            assert_eq!(
                crate::plugin::openai_exchange::request_body_digest(&requester_body, None),
                crate::plugin::openai_exchange::request_body_digest(&provider_body, None),
            );
        }
    }

    #[test]
    fn test_normalize_openai_compat_request_translates_responses_input() {
        let mut body = serde_json::json!({
            "model": "test",
            "instructions": "be concise",
            "max_output_tokens": 256,
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "describe this"},
                    {"type": "input_image", "image_url": "mesh://blob/client-1/token-1"},
                    {"type": "input_audio", "audio_url": "mesh://blob/client-1/token-2"}
                ]
            }]
        });

        let normalization = normalize_openai_compat_request("/v1/responses", &mut body).unwrap();

        assert!(normalization.changed);
        assert_eq!(
            normalization.rewritten_path.as_deref(),
            Some("/v1/chat/completions")
        );
        assert_eq!(
            normalization.response_adapter,
            ResponseAdapter::OpenAiResponsesJson
        );
        assert_eq!(body["max_tokens"], 256);
        assert!(body.get("max_output_tokens").is_none());
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "be concise");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"][0]["type"], "text");
        assert_eq!(body["messages"][1]["content"][1]["type"], "image_url");
        assert_eq!(
            body["messages"][1]["content"][1]["image_url"]["url"],
            "mesh://blob/client-1/token-1"
        );
        assert_eq!(body["messages"][1]["content"][2]["type"], "input_audio");
        assert_eq!(
            body["messages"][1]["content"][2]["input_audio"]["url"],
            "mesh://blob/client-1/token-2"
        );
    }

    #[test]
    fn test_normalize_openai_compat_request_marks_streaming_responses_adapter() {
        let mut body = serde_json::json!({
            "model": "test",
            "stream": true,
            "input": "hello",
        });
        let normalization = normalize_openai_compat_request("/v1/responses", &mut body).unwrap();
        assert_eq!(
            normalization.response_adapter,
            ResponseAdapter::OpenAiResponsesStream
        );
        assert_eq!(
            normalization.rewritten_path.as_deref(),
            Some("/v1/chat/completions")
        );
        assert_eq!(body["messages"][0]["content"], "hello");
    }
    #[test]
    fn test_mesh_blob_token_from_url_requires_client_id_segment() {
        assert_eq!(
            mesh_blob_token_from_url("mesh://blob/client-1/token-123"),
            Some("token-123".to_string())
        );
        assert_eq!(mesh_blob_token_from_url("mesh://blob/token-123"), None);
        assert_eq!(
            mesh_blob_token_from_url("mesh://blob/client-1/token-123/extra"),
            None
        );
    }
}
