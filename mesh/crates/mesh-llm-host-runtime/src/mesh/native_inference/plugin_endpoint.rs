//! Native chat for a model a local plugin inference endpoint serves.
//!
//! A plugin model is a native target like any other: it is listed by
//! `native_models`, admitted under the same activity policy and slots, and
//! answered over the same in-process and QUIC paths. Only the last hop
//! differs: the OpenAI request is forwarded to the plugin's loopback endpoint
//! instead of an in-process backend.
use super::*;
use futures_util::{Stream, StreamExt};
use serde_json::Value;

const CHAT_PATH: &str = "/v1/chat/completions";

/// An admitted plugin chat; holds its slot until the call ends.
pub(super) struct PluginChat {
    url: String,
    _slot: tokio::sync::OwnedSemaphorePermit,
    _inflight: InflightRequestGuard,
}

impl Node {
    /// The plugin endpoint that answers `call`, when no native backend serves
    /// its model on this node and a local plugin does.
    pub(super) async fn prepare_plugin_chat(
        &self,
        call: &mut NativeChatRequest,
        requester: Option<EndpointId>,
    ) -> Result<Option<PluginChat>> {
        normalize_target(call)?;
        if call.target.provider_node_id != self.endpoint.id().to_string()
            || self
                .native_inference
                .backends
                .read()
                .await
                .contains_key(&call.target.serving_id)
        {
            return Ok(None);
        }
        let Some(manager) = self.plugin_manager.lock().await.clone() else {
            return Ok(None);
        };
        let Some(endpoint) = manager
            .inference_endpoint_for_request(&call.target.serving_id, CHAT_PATH)
            .await?
        else {
            return Ok(None);
        };
        let ingress = if requester.is_some() {
            IngressType::RemoteQuicHttp
        } else {
            IngressType::PluginDispatch
        };
        if let AdmissionResult::Paused { reason, .. } =
            self.activity_policy_guard.check_admission(ingress)
        {
            anyhow::bail!("native inference paused: {reason}");
        }
        let slot = self
            .native_inference
            .slots
            .clone()
            .try_acquire_owned()
            .context("native inference capacity exhausted")?;
        Ok(Some(PluginChat {
            url: crate::network::openai::endpoint_url(&endpoint.address, CHAT_PATH)?,
            _slot: slot,
            _inflight: self.begin_inflight_request(),
        }))
    }
}

impl Node {
    /// Refresh the lane capacity of local plugin chat models from each
    /// endpoint's OpenAI model listing. The listing's `context_length` (or
    /// vLLM's `max_model_len`) is the lane context; an endpoint that names no
    /// concurrency is counted as one lane, the most it is known to serve.
    pub(super) async fn refresh_plugin_capacity(&self, models: &[String]) {
        let manager = self.plugin_manager.lock().await.clone();
        let mut observed = HashMap::new();
        if let Some(manager) = manager {
            for model in models {
                let Ok(Some(endpoint)) = manager
                    .inference_endpoint_for_request(model, CHAT_PATH)
                    .await
                else {
                    continue;
                };
                if let Some(capacity) = endpoint_capacity(&endpoint.address, model).await {
                    observed.insert(model.clone(), capacity);
                }
            }
        }
        *self
            .native_inference
            .plugin_capacity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = observed;
    }

    /// The last observed capacity of a local plugin chat model.
    pub(crate) fn plugin_capacity(
        &self,
        model: &str,
    ) -> Option<crate::sdk::capacity::LaneCapacity> {
        self.native_inference
            .plugin_capacity
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(model)
            .copied()
    }
}

async fn endpoint_capacity(
    address: &str,
    model: &str,
) -> Option<crate::sdk::capacity::LaneCapacity> {
    let url = crate::network::openai::endpoint_url(address, "/v1/models").ok()?;
    let listing: Value = reqwest::Client::new()
        .get(url)
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    capacity_from_listing(&listing, model, now_unix_ms())
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis() as u64)
}

fn capacity_from_listing(
    listing: &Value,
    model: &str,
    captured_at_unix_ms: u64,
) -> Option<crate::sdk::capacity::LaneCapacity> {
    let entry = listing["data"]
        .as_array()?
        .iter()
        .find(|entry| entry["id"] == model)?;
    let context = ["context_length", "max_model_len"]
        .iter()
        .find_map(|key| entry[key].as_u64())
        .filter(|context| *context > 0)?;
    let lanes = ["max_concurrent_requests", "parallel"]
        .iter()
        .find_map(|key| entry[key].as_u64())
        .filter(|lanes| *lanes > 0)
        .unwrap_or(1);
    Some(crate::sdk::capacity::LaneCapacity {
        execution_lanes: lanes,
        context_tokens_per_lane: context,
        context_pool_tokens: context.checked_mul(lanes)?,
        captured_at_unix_ms,
    })
}

impl PluginChat {
    pub(super) async fn complete(&self, mut request: ChatCompletionRequest) -> Result<Value> {
        request.stream = false;
        let response = post(&self.url, &request).await?;
        response.json().await.context("decode plugin chat response")
    }

    /// Chunks of a streamed chat, each one `chat.completion.chunk` object.
    pub(super) async fn stream(
        &self,
        mut request: ChatCompletionRequest,
    ) -> Result<impl Stream<Item = Result<Value>> + Unpin + use<>> {
        request.stream = true;
        let response = post(&self.url, &request).await?;
        Ok(Box::pin(sse_chunks(response.bytes_stream())))
    }
}

async fn post(url: &str, request: &ChatCompletionRequest) -> Result<reqwest::Response> {
    let response = reqwest::Client::new()
        .post(url)
        .json(request)
        .send()
        .await
        .context("plugin inference endpoint is unreachable")?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        anyhow::bail!("plugin inference endpoint returned {status}: {body}");
    }
    Ok(response)
}

/// Decode OpenAI server-sent events into chunk objects, ending at `[DONE]`.
fn sse_chunks<B: AsRef<[u8]>>(
    bytes: impl Stream<Item = reqwest::Result<B>> + Unpin,
) -> impl Stream<Item = Result<Value>> {
    futures_util::stream::unfold(
        (bytes, Vec::<u8>::new(), false),
        |(mut bytes, mut buffer, done)| async move {
            if done {
                return None;
            }
            loop {
                if let Some(end) = buffer.windows(2).position(|w| w == b"\n\n") {
                    let event: Vec<u8> = buffer.drain(..end + 2).collect();
                    let data = String::from_utf8_lossy(&event)
                        .lines()
                        .filter_map(|line| line.trim_end_matches('\r').strip_prefix("data:"))
                        .map(str::trim_start)
                        .collect::<Vec<_>>()
                        .join("\n");
                    if data.is_empty() {
                        continue;
                    }
                    if data == "[DONE]" {
                        return None;
                    }
                    let chunk = serde_json::from_str::<Value>(&data)
                        .context("decode plugin chat chunk")
                        .and_then(|chunk| match chunk.get("error") {
                            Some(error) => Err(anyhow::anyhow!("plugin inference: {error}")),
                            None => Ok(chunk),
                        });
                    let failed = chunk.is_err();
                    return Some((chunk, (bytes, buffer, failed)));
                }
                match bytes.next().await {
                    Some(Ok(part)) => {
                        buffer.extend_from_slice(part.as_ref());
                        // Normalise CRLF event separators.
                        if buffer.windows(4).any(|w| w == b"\r\n\r\n") {
                            buffer = String::from_utf8_lossy(&buffer)
                                .replace("\r\n", "\n")
                                .into_bytes();
                        }
                    }
                    Some(Err(error)) => {
                        let error = anyhow::Error::new(error).context("plugin chat stream failed");
                        return Some((Err(error), (bytes, buffer, true)));
                    }
                    None => {
                        let error = anyhow::anyhow!("plugin chat stream ended before [DONE]");
                        return Some((Err(error), (bytes, buffer, true)));
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(parts: &[&'static str]) -> Vec<Result<Value>> {
        let stream = futures_util::stream::iter(parts.iter().map(|p| Ok::<_, reqwest::Error>(*p)));
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(sse_chunks(stream).collect())
    }

    #[test]
    fn capacity_comes_from_the_endpoint_listing() {
        let listing = serde_json::json!({"data":[
            {"id":"other","context_length":8},
            {"id":"m","context_length":4096,"max_concurrent_requests":4}
        ]});
        let capacity = capacity_from_listing(&listing, "m", 7).unwrap();
        assert_eq!(capacity.execution_lanes, 4);
        assert_eq!(capacity.context_tokens_per_lane, 4096);
        assert_eq!(capacity.context_pool_tokens, 16384);
        let vllm = serde_json::json!({"data":[{"id":"m","max_model_len":2048}]});
        assert_eq!(
            capacity_from_listing(&vllm, "m", 7)
                .unwrap()
                .execution_lanes,
            1
        );
        let unknown = serde_json::json!({"data":[{"id":"m"}]});
        assert!(capacity_from_listing(&unknown, "m", 7).is_none());
    }

    #[test]
    fn decodes_split_events_until_done() {
        let chunks = decode(&[
            "data: {\"a\":1}\n",
            "\ndata: {\"a\"",
            ":2}\r\n\r\n: keepalive\n\ndata: [DONE]\n\n",
        ]);
        let values: Vec<Value> = chunks.into_iter().map(Result::unwrap).collect();
        assert_eq!(
            values,
            vec![serde_json::json!({"a":1}), serde_json::json!({"a":2})]
        );
    }

    #[test]
    fn a_stream_cut_before_done_is_an_error() {
        let chunks = decode(&["data: {\"a\":1}\n\n"]);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[1].is_err());
    }

    #[test]
    fn an_error_event_ends_the_stream() {
        let chunks = decode(&["data: {\"error\":{\"message\":\"x\"}}\n\ndata: {}\n\n"]);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].is_err());
    }
}
