//! Peer consultation — ask another model in the mesh for help.
//!
//! This is the core mechanism behind the virtual LLM engine. When a hook
//! fires and decides to consult another model, it calls into this module
//! to find a suitable peer and send it a request over the mesh's QUIC
//! transport.
//!
//! Three consultation patterns:
//!
//! - **Caption** — send an image to a vision-capable peer, get a text description
//! - **Audio rescue** — send audio to an audio-capable peer, get concise text context
//! - **Summarize** — send conversation history, get a condensed summary
//! - **Second opinion** — send the same question to a different model, get its answer

use crate::mesh;
use anyhow::Result;
use iroh::EndpointId;
use serde_json::Value;
use skippy_guardrails::{
    extract_tool_name_and_arguments, normalize_tool_arguments, strip_thinking_blocks,
};

// ---------------------------------------------------------------------------
// Peer discovery
// ---------------------------------------------------------------------------

/// Find a peer that can handle vision (images).
/// Returns None if no vision-capable peer exists in the mesh.
pub async fn find_vision_peer(node: &mesh::Node, exclude_model: &str) -> Option<EndpointId> {
    // Consulting a peer sends it the user's content: never a blocked one.
    let peers = node.routable_peers().await;
    // rtt_ms is the best-seen (minimum) RTT, stable for routing decisions.
    peers
        .iter()
        .filter(|p| {
            p.served_model_descriptors.iter().any(|d| {
                d.capabilities.supports_vision_runtime() && d.identity.model_name != exclude_model
            })
        })
        .min_by_key(|p| p.rtt_ms.unwrap_or(u32::MAX))
        .map(|p| p.id)
}

/// Find a peer that can handle audio.
/// Returns None if no audio-capable peer exists in the mesh.
pub async fn find_audio_peer(node: &mesh::Node, exclude_model: &str) -> Option<EndpointId> {
    // Consulting a peer sends it the user's content: never a blocked one.
    let peers = node.routable_peers().await;
    // rtt_ms is the best-seen (minimum) RTT, stable for routing decisions.
    peers
        .iter()
        .filter(|p| {
            p.served_model_descriptors.iter().any(|d| {
                d.capabilities.supports_audio_runtime() && d.identity.model_name != exclude_model
            })
        })
        .min_by_key(|p| p.rtt_ms.unwrap_or(u32::MAX))
        .map(|p| p.id)
}

/// Find up to `n` peers serving a *different* model from the current one,
/// ranked by score (best first).
///
/// Picks peers running a different model for diversity. Prefers reasoning-capable
/// models, then lower RTT. Deduplicates by model name — two nodes running the
/// same model don't give diversity, just redundancy.
pub async fn find_different_model_peers(
    node: &mesh::Node,
    current_model: &str,
    n: usize,
) -> Vec<(EndpointId, String)> {
    use crate::models::CapabilityLevel;

    // Consulting a peer sends it the user's content: never a blocked one.
    let peers = node.routable_peers().await;

    let mut candidates: Vec<_> = peers
        .iter()
        .filter_map(|p| {
            let different = p.served_model_descriptors.iter().find(|d| {
                d.identity.model_name != current_model && !d.identity.model_name.is_empty()
            });
            different.map(|d| {
                // rtt_ms is the best-seen (minimum) RTT, stable for routing decisions.
                let rtt = p.rtt_ms.unwrap_or(500);
                let has_reasoning = d.capabilities.reasoning != CapabilityLevel::None;
                // Sort key: reasoning models first (0), then non-reasoning (1), then RTT
                let score = if has_reasoning { rtt } else { 10_000 + rtt };
                (p.id, d.identity.model_name.clone(), score)
            })
        })
        .collect();

    candidates.sort_by_key(|(_, _, score)| *score);
    // Deduplicate by model name — keep the best-scored peer for each model.
    let mut seen_models = std::collections::HashSet::new();
    candidates.retain(|(_, model, _)| seen_models.insert(model.clone()));
    candidates.truncate(n);
    candidates.into_iter().map(|(id, m, _)| (id, m)).collect()
}

// ---------------------------------------------------------------------------
// Consultation requests
// ---------------------------------------------------------------------------

/// Consultation timeout — 20s for all hooks. Triggers are rare enough that
/// a pause is acceptable, and mesh peers often need 6-10s to respond.
pub const TIMEOUT_CONSULTATION: std::time::Duration = std::time::Duration::from_secs(20);

/// Send a chat completion request to a peer over the mesh QUIC tunnel.
/// Returns the assistant message content, or an error.
pub async fn chat_completion(
    node: &mesh::Node,
    peer_id: EndpointId,
    model: &str,
    messages: Vec<Value>,
    max_tokens: u32,
    timeout: std::time::Duration,
) -> Result<String> {
    match tokio::time::timeout(
        timeout,
        chat_completion_inner(node, peer_id, model, messages, max_tokens),
    )
    .await
    {
        Ok(result) => result,
        Err(_) => anyhow::bail!("consultation timed out after {}s", timeout.as_secs()),
    }
}

async fn chat_completion_inner(
    node: &mesh::Node,
    peer_id: EndpointId,
    model: &str,
    messages: Vec<Value>,
    max_tokens: u32,
) -> Result<String> {
    let request_body = consultation_request_body(model, messages, max_tokens);
    let body_bytes = serde_json::to_vec(&request_body)?;

    // Build a minimal HTTP request
    let http_request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         \r\n",
        body_bytes.len()
    );

    let mut raw = http_request.into_bytes();
    raw.extend_from_slice(&body_bytes);
    // The peer serves a consultation no higher than the request it is for.
    mesh::request_tier::insert_request_tier_header(
        &mut raw,
        mesh::request_tier::current_request_tier(),
    );

    let (mut send, mut recv) = node.open_inference_http_tunnel(peer_id).await?;
    send.write_all(&raw).await?;
    send.finish()?;

    let response = recv.read_to_end(64 * 1024).await?;

    parse_chat_completion_response(&response)
}

fn consultation_request_body(model: &str, messages: Vec<Value>, max_tokens: u32) -> Value {
    serde_json::json!({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "stream": false,
        // Disable hooks on the peer — prevent recursive consultation loops.
        // Without this, the peer could consult another peer about our request,
        // which could consult another, etc.
        "skippy_hooks": false,
        "mesh_hooks": false,
    })
}

fn parse_chat_completion_response(response: &[u8]) -> Result<String> {
    let response_str = String::from_utf8_lossy(response);

    // Parse HTTP status line
    let header_end = response_str
        .find("\r\n\r\n")
        .ok_or_else(|| anyhow::anyhow!("malformed HTTP response: no header terminator"))?;
    let headers = &response_str[..header_end];
    let status_line = headers.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if status_code != 200 {
        anyhow::bail!(
            "peer returned HTTP {status_code}: {}",
            &response_str[..response_str.len().min(200)]
        );
    }

    let body = &response_str[header_end + 4..];
    let parsed: Value = serde_json::from_str(body).map_err(|e| {
        anyhow::anyhow!(
            "failed to parse peer response body: {e}\nraw: {}",
            &body[..body.len().min(200)]
        )
    })?;

    let message = &parsed["choices"][0]["message"];
    let content = message["content"].as_str().unwrap_or("");
    let content = strip_thinking_blocks(content);

    if content.is_empty() {
        return tool_calls_as_consultation_text(message)
            .ok_or_else(|| anyhow::anyhow!("peer returned empty response"));
    }

    Ok(content)
}

fn tool_calls_as_consultation_text(message: &Value) -> Option<String> {
    let first = message.get("tool_calls")?.as_array()?.first()?;
    let name = first
        .pointer("/function/name")
        .and_then(Value::as_str)
        .or_else(|| first.get("name").and_then(Value::as_str))?;
    let arguments = extract_tool_name_and_arguments(first)
        .and_then(|(_, raw_arguments)| normalize_tool_arguments(raw_arguments))
        .unwrap_or_default();
    let arguments = serde_json::to_string(&arguments).ok()?;
    Some(format!("{name}({arguments})"))
}

// ---------------------------------------------------------------------------
// High-level consultation patterns
// ---------------------------------------------------------------------------

/// Ask a vision peer to caption an image.
/// `image_url` should be the full data URL (data:image/png;base64,...).
pub async fn caption_image(
    node: &mesh::Node,
    peer_id: EndpointId,
    model: &str,
    image_url: &str,
    user_text: &str,
) -> Result<String> {
    let prompt = if user_text.is_empty() {
        "Describe this image concisely in one paragraph.".to_string()
    } else {
        format!(
            "The user asked: \"{user_text}\"\n\nDescribe this image concisely, focusing on details relevant to the user's question."
        )
    };

    let messages = vec![serde_json::json!({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}}
        ]
    })];

    chat_completion(node, peer_id, model, messages, 256, TIMEOUT_CONSULTATION).await
}

/// Ask an audio-capable peer to extract useful text context from audio.
/// `audio_url` should be a URL or a data URL accepted by the peer's OpenAI
/// chat surface.
pub async fn transcribe_audio(
    node: &mesh::Node,
    peer_id: EndpointId,
    model: &str,
    audio_url: &str,
    user_text: &str,
) -> Result<String> {
    chat_completion(
        node,
        peer_id,
        model,
        audio_rescue_messages(audio_url, user_text),
        512,
        TIMEOUT_CONSULTATION,
    )
    .await
}

fn audio_rescue_messages(audio_url: &str, user_text: &str) -> Vec<Value> {
    let prompt = if user_text.is_empty() {
        "Extract concise text context from this audio. If it contains speech, transcribe the speech. If it contains non-speech audio, describe the audible events. Return only the useful context."
            .to_string()
    } else {
        format!(
            "The user asked: \"{user_text}\"\n\nExtract concise text context from this audio for a text-only model. If it contains speech, transcribe the relevant speech. If it contains non-speech audio, describe the audible events relevant to the user's request. Return only the useful context."
        )
    };

    vec![serde_json::json!({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"url": audio_url}}
        ]
    })]
}

/// Ask a peer for a second opinion on the user's question.
///
/// Sends only the last user message (not the full conversation) and asks
/// for a short, direct answer. The result is injected into the uncertain
/// model's KV cache as context — it should be concise (a fact, a key point,
/// a starting direction), not a full essay.
pub async fn second_opinion(
    node: &mesh::Node,
    peer_id: EndpointId,
    model: &str,
    messages: &[Value],
    timeout: std::time::Duration,
) -> Result<String> {
    // Extract just the last user message text
    let last_user_text = messages
        .iter()
        .rev()
        .find(|m| m["role"].as_str() == Some("user"))
        .and_then(|m| {
            // Handle both string content and multimodal array content
            if let Some(s) = m["content"].as_str() {
                Some(s.to_string())
            } else if let Some(parts) = m["content"].as_array() {
                parts
                    .iter()
                    .find(|p| p["type"].as_str() == Some("text"))
                    .and_then(|p| p["text"].as_str())
                    .map(|s| s.to_string())
            } else {
                None
            }
        })
        .unwrap_or_default();

    if last_user_text.is_empty() {
        anyhow::bail!("no user message found for second opinion");
    }

    // Truncate very long user messages — we want a fast answer
    let user_text = if last_user_text.len() > 2000 {
        let end = last_user_text
            .char_indices()
            .take_while(|(i, _)| *i < 2000)
            .last()
            .map_or(0, |(i, c)| i + c.len_utf8());
        format!("{}...", &last_user_text[..end])
    } else {
        last_user_text
    };

    let ask_messages = vec![serde_json::json!({
        "role": "user",
        "content": format!(
            "Answer this briefly and directly in 2-3 sentences:\n\n{user_text}"
        )
    })];

    chat_completion(node, peer_id, model, ask_messages, 192, timeout).await
}

/// Fan out a second-opinion request to up to 2 peers, return the first
/// response. If only one peer is available, falls back to a single call.
pub async fn race_second_opinion(
    node: &mesh::Node,
    peers: &[(EndpointId, String)],
    messages: &[Value],
    timeout: std::time::Duration,
) -> Option<(String, EndpointId, String)> {
    if peers.is_empty() {
        return None;
    }

    if peers.len() == 1 {
        return single_second_opinion(node, &peers[0], messages, timeout).await;
    }

    let mut set = spawn_second_opinion_race(node, peers, messages, timeout);
    await_first_second_opinion(&mut set).await
}

async fn single_second_opinion(
    node: &mesh::Node,
    peer: &(EndpointId, String),
    messages: &[Value],
    timeout: std::time::Duration,
) -> Option<(String, EndpointId, String)> {
    let (id, model) = peer;
    match second_opinion(node, *id, model, messages, timeout).await {
        Ok(text) => Some((text, *id, model.clone())),
        Err(e) => {
            tracing::warn!(
                "virtual: second opinion from {} failed: {e}",
                id.fmt_short()
            );
            None
        }
    }
}

fn spawn_second_opinion_race(
    node: &mesh::Node,
    peers: &[(EndpointId, String)],
    messages: &[Value],
    timeout: std::time::Duration,
) -> tokio::task::JoinSet<anyhow::Result<(String, EndpointId, String)>> {
    // Race two peers — fire both via JoinSet, take first Ok, abort the rest.
    let mut set = tokio::task::JoinSet::new();

    for peer in peers.iter().skip(1).take(1) {
        spawn_second_opinion_call(&mut set, node, peer, messages, timeout);
    }

    // Spawn the best peer last so it appears in the set too.
    spawn_second_opinion_call(&mut set, node, &peers[0], messages, timeout);
    set
}

fn spawn_second_opinion_call(
    set: &mut tokio::task::JoinSet<anyhow::Result<(String, EndpointId, String)>>,
    node: &mesh::Node,
    peer: &(EndpointId, String),
    messages: &[Value],
    timeout: std::time::Duration,
) {
    let node = node.clone();
    let msgs = messages.to_vec();
    let id = peer.0;
    let model = peer.1.clone();
    // A spawned task does not inherit the request's private scope or tier;
    // carry them.
    let scope = mesh::current_private_scope();
    let tier = mesh::request_tier::current_request_tier();
    set.spawn(mesh::with_private_scope(
        scope,
        mesh::request_tier::with_request_tier(tier, async move {
            second_opinion(&node, id, &model, &msgs, timeout)
                .await
                .map(|text| (text, id, model))
        }),
    ));
}

async fn await_first_second_opinion(
    set: &mut tokio::task::JoinSet<anyhow::Result<(String, EndpointId, String)>>,
) -> Option<(String, EndpointId, String)> {
    while let Some(result) = set.join_next().await {
        if let Ok(Ok((text, id, model))) = result {
            tracing::info!("virtual: peer {} ({model}) won the race", id.fmt_short());
            set.abort_all();
            return Some((text, id, model));
        }
    }

    tracing::warn!("virtual: all peers failed");
    None
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn consultation_request_body_disables_recursive_skippy_hooks() {
        let body = consultation_request_body(
            "vision-model",
            vec![json!({"role": "user", "content": "describe"})],
            256,
        );

        assert_eq!(body["mesh_hooks"], false);
        assert_eq!(body["skippy_hooks"], false);
        assert_eq!(body["model"], "vision-model");
        assert_eq!(body["stream"], false);
    }

    #[test]
    fn audio_rescue_messages_attach_audio_and_user_prompt() {
        let messages = audio_rescue_messages("data:audio/wav;base64,abc", "please transcribe this");
        let body = consultation_request_body("audio-model", messages, 512);

        assert_eq!(body["mesh_hooks"], false);
        assert_eq!(body["skippy_hooks"], false);
        assert_eq!(body["model"], "audio-model");
        assert_eq!(
            body["messages"][0]["content"][1]["input_audio"]["url"],
            "data:audio/wav;base64,abc"
        );
        assert!(
            body["messages"][0]["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("please transcribe this")
        );
    }

    #[test]
    fn parse_chat_completion_response_extracts_assistant_content() {
        let response = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"choices\":[{\"message\":{\"content\":\"hello\"}}]}";

        let content = parse_chat_completion_response(response).unwrap();

        assert_eq!(content, "hello");
    }

    #[test]
    fn parse_chat_completion_response_strips_thinking_blocks() {
        let response = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"choices\":[{\"message\":{\"content\":\"<think>scratch</think>hello\"}}]}";

        let content = parse_chat_completion_response(response).unwrap();

        assert_eq!(content, "hello");
    }

    #[test]
    fn parse_chat_completion_response_uses_native_tool_calls_when_content_is_empty() {
        let response = concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n",
            "{\"choices\":[{\"message\":{\"content\":\"\",\"tool_calls\":[",
            "{\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}",
            "]}}]}"
        )
        .as_bytes();

        let content = parse_chat_completion_response(response).unwrap();

        assert_eq!(content, "read_file({\"path\":\"README.md\"})");
    }

    #[test]
    fn parse_chat_completion_response_uses_native_tool_calls_after_thinking_stripping() {
        let response = concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n",
            "{\"choices\":[{\"message\":{\"content\":\"<think>scratch</think>\",\"tool_calls\":[",
            "{\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}",
            "]}}]}"
        )
        .as_bytes();

        let content = parse_chat_completion_response(response).unwrap();

        assert_eq!(content, "read_file({\"path\":\"README.md\"})");
    }
}
