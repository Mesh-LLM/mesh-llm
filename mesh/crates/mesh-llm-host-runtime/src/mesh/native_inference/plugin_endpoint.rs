//! Native chat selected on this provider, with an HTTP last hop to the plugin.
use super::*;
use crate::network::openai::ingress::plugin_gpu_handoff;
use crate::plugin::{
    inference_routing::ChatWorker, private_invocations::PrivateInvocationGuard,
    tiered_invocations::TieredInvocationGuard,
};
use crate::sdk::embedded_openai::SseDecoder;
use futures_util::{Stream, StreamExt, TryStreamExt, stream::BoxStream};
use serde_json::Value;

const CHAT_PATH: &str = "/v1/chat/completions";

pub(super) struct PluginChat {
    replies: Option<BoxStream<'static, Result<Value>>>,
    drain_on_drop: bool,
    started: bool,
}

// Keep the admission guards together so asynchronous cleanup can take
// ownership of the entire request, including the exclusive GPU lease.
struct PendingChat(Option<PluginGuards>);

struct PluginGuards {
    binding: Option<WorkerBinding>,
    _gpu: Option<plugin_gpu_handoff::PluginGpuHandoffLease>,
    _slot: tokio::sync::OwnedSemaphorePermit,
    _inflight: InflightRequestGuard,
}

struct WorkerBinding {
    manager: crate::plugin::PluginManager,
    name: String,
    worker: ChatWorker,
    tier: Option<TieredInvocationGuard>,
    private: Option<PrivateInvocationGuard>,
}

impl WorkerBinding {
    fn finish(self) {
        if let Some(guard) = self.tier {
            guard.finish();
        }
        if let Some(guard) = self.private {
            guard.finish();
        }
    }
}

impl PendingChat {
    fn finish(mut self) {
        if let Some(guards) = self.0.take()
            && let Some(binding) = guards.binding
        {
            binding.finish();
        }
    }
}

impl Drop for PendingChat {
    fn drop(&mut self) {
        // No terminal reply, even after draining. A broken HTTP connection
        // does not stop nested calls over the plugin's separate control link.
        if let Some(mut guards) = self.0.take()
            && let Some(mut binding) = guards.binding.take()
        {
            tokio::spawn(async move {
                binding
                    .manager
                    .stop_abandoned_chat(&binding.name, binding.worker.generation)
                    .await;
                binding.worker.wait_stopped().await;
                binding.finish();
                drop(guards);
            });
        }
    }
}

impl Node {
    /// Record the actual bound port even before a plugin claims the host role.
    pub(crate) fn record_native_api_listener(&self, listener: &tokio::net::TcpListener, port: u16) {
        self.native_inference.api_port.store(
            listener.local_addr().map_or(port, |addr| addr.port()),
            Ordering::Relaxed,
        );
    }

    pub(crate) fn plugin_capacity(
        &self,
        model: &str,
    ) -> Option<crate::sdk::capacity::LaneCapacity> {
        if self
            .native_inference
            .backends
            .try_read()
            .ok()?
            .contains_key(model)
        {
            return None;
        }
        let manager = self.plugin_manager.try_lock().ok()?.clone()?;
        manager.chat_capacity(model)
    }

    pub(super) async fn prepare_plugin_chat(
        &self,
        call: &mut NativeChatRequest,
        requester: Option<EndpointId>,
    ) -> Result<Option<PluginChat>> {
        normalize_target(call)?;
        let model = &call.target.serving_id;
        if call.target.provider_node_id != self.endpoint.id().to_string()
            || self
                .native_inference
                .backends
                .read()
                .await
                .contains_key(model)
        {
            return Ok(None);
        }
        let Some(manager) = self.plugin_manager().await else {
            return Ok(None);
        };
        let Some(endpoint) = manager
            .inference_endpoint_for_request(model, CHAT_PATH)
            .await?
        else {
            return Ok(None);
        };
        let url = crate::network::openai::endpoint_url(&endpoint.address, CHAT_PATH)?;
        let port = url
            .port_or_known_default()
            .context("missing plugin endpoint port")?;
        anyhow::ensure!(
            port != self.native_inference.api_port.load(Ordering::Relaxed)
                && !matches!(self.role().await, NodeRole::Host { http_port } if http_port == port),
            "plugin endpoint points at the Mesh API port"
        );
        let scope = super::current_private_scope();
        anyhow::ensure!(
            scope.is_none()
                || crate::plugin::inference_observation::plugin_endpoint::is_loopback_http_address(
                    url.as_str()
                ),
            "private inference requires a local plugin endpoint"
        );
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
        let inflight = self.begin_inflight_request();
        let name = &endpoint.plugin_name;
        // A Rust caller can populate flattened extra fields directly.
        anyhow::ensure!(
            !call.request.extra.contains_key("model") && !call.request.extra.contains_key("stream"),
            "plugin request duplicates model or stream"
        );
        let body = serde_json::to_vec(&call.request)?;
        crate::plugin::exchange_policy::admit_plugin_chat(&manager, name, &url, &body, requester)
            .await?;
        let builder = match url.scheme() {
            "http" => mesh_llm_system::local_http::local_http_client_builder(),
            "https" => reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none()),
            _ => anyhow::bail!("unsupported plugin endpoint scheme"),
        };
        // Pin the admitted target before handoff can wait for native models.
        let worker = manager
            .chat_worker(&endpoint)
            .await
            .context("plugin endpoint changed before handoff")?;
        let gpu = Box::pin(plugin_gpu_handoff::acquire_lease(self, name, Some(model)))
            .await
            .map_err(anyhow::Error::msg)?;
        let tier = super::request_tier::current_request_tier();
        let drain_on_drop = gpu.is_some()
            || scope.is_some()
            || tier != super::request_tier::InferenceRequestTier::Local;
        let name = name.clone();
        let builder = bind_connection(builder, manager.clone(), endpoint, worker.generation);
        let request = builder
            .build()
            .context("build plugin HTTP client")?
            .post(url)
            .header("content-type", "application/json")
            .body(body);
        let streaming = call.request.stream;
        let replies = futures_util::stream::once(async move {
            // Bind at dispatch, so cancelling an unpolled request never stops a worker.
            let binding = drain_on_drop.then(|| WorkerBinding {
                worker,
                tier: manager.begin_tiered_invocation(&name, tier),
                private: scope.map(|nodes| manager.begin_private_invocation(&name, Some(nodes))),
                name,
                manager,
            });
            let guards = PluginGuards {
                binding,
                _gpu: gpu,
                _slot: slot,
                _inflight: inflight,
            };
            dispatch(request, streaming, PendingChat(Some(guards))).await
        })
        .try_flatten()
        .boxed();
        Ok(Some(PluginChat {
            replies: Some(replies),
            drain_on_drop,
            started: false,
        }))
    }
}

/// A restarted plugin can reuse the same address. Check the generation
/// after connecting but before handing the socket to HTTP, so a stale
/// request cannot reach a worker that its cleanup would leave running.
fn bind_connection(
    builder: reqwest::ClientBuilder,
    manager: crate::plugin::PluginManager,
    endpoint: crate::plugin::InferenceEndpointRoute,
    generation: u64,
) -> reqwest::ClientBuilder {
    let endpoint = Arc::new(endpoint);
    builder.connector_layer(tower::ServiceBuilder::new().and_then(move |connection| {
        let manager = manager.clone();
        let endpoint = endpoint.clone();
        async move {
            if manager
                .chat_worker(&endpoint)
                .await
                .map(|worker| worker.generation)
                != Some(generation)
            {
                return Err(tower::BoxError::from("plugin restarted before dispatch"));
            }
            Ok(connection)
        }
    }))
}

async fn dispatch(
    request: reqwest::RequestBuilder,
    streaming: bool,
    guards: PendingChat,
) -> Result<BoxStream<'static, Result<Value>>> {
    let response = match request.send().await {
        Ok(response) => response,
        Err(error) => {
            if error.is_connect() {
                guards.finish();
            }
            return Err(error).context("plugin inference endpoint is unreachable");
        }
    };
    let status = response.status();
    if !status.is_success() {
        guards.finish();
        anyhow::bail!("plugin inference endpoint returned {status}");
    }
    if streaming {
        return Ok(sse_chunks(response.bytes_stream(), guards).boxed());
    }
    let bytes = response
        .bytes()
        .await
        .context("read plugin chat response")?;
    guards.finish();
    let value = serde_json::from_slice(&bytes).context("decode plugin chat response")?;
    Ok(futures_util::stream::iter([check_response(value)]).boxed())
}

impl PluginChat {
    pub(super) async fn complete(mut self) -> Result<Value> {
        let response = self.next().await.context("missing plugin chat response")?;
        self.replies = None;
        response
    }

    pub(super) async fn next(&mut self) -> Option<Result<Value>> {
        self.started = true;
        let next = self.replies.as_mut()?.next().await;
        if matches!(next, None | Some(Err(_))) {
            self.replies = None;
        }
        next
    }
}

impl Drop for PluginChat {
    fn drop(&mut self) {
        if self.started
            && self.drain_on_drop
            && let Some(mut replies) = self.replies.take()
        {
            // Continue the same HTTP request, including a pending send. Keep
            // backpressure and the admission limits until the worker replies.
            tokio::spawn(async move {
                let drain = async { while let Some(Ok(_)) = replies.next().await {} };
                let _ = tokio::time::timeout(
                    crate::plugin::private_invocations::ABANDONED_LINGER,
                    drain,
                )
                .await;
            });
        }
    }
}

fn check_response(value: Value) -> Result<Value> {
    anyhow::ensure!(
        value.is_object() && value["error"].is_null(),
        "plugin inference failed"
    );
    Ok(value)
}

fn sse_chunks<B: AsRef<[u8]>>(
    bytes: impl Stream<Item = reqwest::Result<B>> + Unpin,
    guards: PendingChat,
) -> impl Stream<Item = Result<Value>> {
    futures_util::stream::try_unfold(
        (bytes, SseDecoder::default(), guards),
        |(mut bytes, mut decoder, guards)| async move {
            loop {
                if let Some(event) = decoder.pop() {
                    let error = event.event_type.as_deref() == Some("error");
                    if error || event.data.trim() == "[DONE]" {
                        guards.finish();
                        anyhow::ensure!(!error, "plugin inference failed");
                        return Ok(None);
                    }
                    if event.data.is_empty() {
                        continue;
                    }
                    let value =
                        serde_json::from_str(&event.data).context("decode plugin chat chunk")?;
                    match check_response(value) {
                        Ok(chunk) => return Ok(Some((chunk, (bytes, decoder, guards)))),
                        Err(error) => {
                            guards.finish();
                            return Err(error);
                        }
                    }
                }
                let part = bytes
                    .next()
                    .await
                    .context("plugin chat stream ended before [DONE]")?
                    .context("plugin chat stream failed")?;
                decoder
                    .push(part.as_ref())
                    .context("invalid plugin event stream")?;
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn decode(parts: &[&[u8]]) -> Vec<Result<Value>> {
        let stream = futures_util::stream::iter(parts.iter().map(|p| Ok::<_, reqwest::Error>(*p)));
        sse_chunks(stream, PendingChat(None)).collect().await
    }

    #[tokio::test]
    async fn decodes_every_byte_split_including_utf8_and_done_delimiters() {
        let data = "data: {\"a\":1}\r\n\r\ndata: {\"c\":\"é中\"}\r\n\r\n: keepalive\n\ndata: [DONE]\r\n\r\n".as_bytes();
        for split in 0..=data.len() {
            let chunks = decode(&[&data[..split], &data[split..]]).await;
            let values: Vec<Value> = chunks.into_iter().map(Result::unwrap).collect();
            assert_eq!(
                values,
                [serde_json::json!({"a":1}), serde_json::json!({"c":"é中"})],
                "split {split}"
            );
        }
    }

    #[tokio::test]
    async fn a_stream_cut_before_done_is_an_error() {
        let chunks = decode(&[b"data: {\"a\":1}\n\n"]).await;
        assert_eq!(chunks.len(), 2);
        assert!(chunks[1].is_err());
    }

    #[tokio::test]
    async fn an_error_event_ends_the_stream_without_publishing_the_error_body() {
        let chunks = decode(&[b"data: {\"error\":{\"message\":\"secret\"}}\n\ndata: {}\n\n"]).await;
        assert_eq!(chunks.len(), 1);
        assert!(
            !chunks[0]
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("secret")
        );
    }
}
