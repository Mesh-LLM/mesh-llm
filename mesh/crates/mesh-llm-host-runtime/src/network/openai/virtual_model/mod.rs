use crate::logging::OpenAiRouteObserver;
use crate::mesh;
use crate::network::openai::client_nonce::ClientNonce;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::context_budget::preferred_context_budget;
use crate::network::openai::transport as proxy;
use crate::plugin::nested_exchanges::ParentTurn;
use crate::plugin::{BridgeFuture, PluginManager, PluginRpcBridge, RpcResult, proto};
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_plugin::{
    HostDecisionRequest, HostDecisionResponse, HostInferenceRequest, HostInferenceResponse,
};
use mesh_llm_plugin::{VirtualModelCandidate, VirtualModelInvocation, VirtualModelSpecialty};
use std::sync::Arc;

mod exchange_admission;
mod progress;
mod reply_digests;
mod stream_adapters;
pub(crate) use reply_digests::ReplyDigestSink;

#[cfg(test)]
mod private_bridge_tests;
#[cfg(test)]
mod workload_admission_tests;

#[derive(Clone)]
pub(crate) struct InferenceRpcBridge {
    api_port: u16,
    plugins: PluginManager,
    client: reqwest::Client,
}

impl InferenceRpcBridge {
    pub(crate) fn new(api_port: u16, plugins: PluginManager) -> Self {
        Self {
            api_port,
            plugins,
            client: crate::network::local_http::local_http_client(),
        }
    }

    #[cfg(test)]
    pub(crate) async fn infer(
        &self,
        plugin_name: &str,
        params_json: &str,
    ) -> Result<RpcResult, proto::ErrorResponse> {
        self.infer_under(plugin_name, params_json, None).await
    }

    /// Run a plugin's nested inference call. `parent` is the virtual-model
    /// turn that made it, when known.
    async fn infer_under(
        &self,
        plugin_name: &str,
        params_json: &str,
        parent: Option<ParentTurn>,
    ) -> Result<RpcResult, proto::ErrorResponse> {
        let mut request: HostInferenceRequest = serde_json::from_str(params_json)
            .map_err(|error| invalid_params(format!("invalid inference request: {error}")))?;
        let model_id = request.model_id.trim().to_string();
        if model_id.is_empty() {
            return Err(invalid_params("model_id is required"));
        }
        if (super::automatic::is_directive(&model_id) && !request.single_model_only)
            || (!super::automatic::is_directive(&model_id)
                && self
                    .plugins
                    .virtual_model_for_model(&model_id)
                    .await
                    .map_err(internal)?
                    .is_some())
        {
            return Err(invalid_params(format!(
                "nested inference cannot target virtual model '{}'",
                model_id
            )));
        }
        let object = request
            .request
            .as_object_mut()
            .ok_or_else(|| invalid_params("request must be a JSON object"))?;
        object.insert("model".into(), model_id.into());
        object.insert("stream".into(), false.into());
        let timeout = std::time::Duration::from_millis(
            request.timeout_ms.unwrap_or(60_000).clamp(1, 300_000),
        );
        let capability = request
            .single_model_only
            .then(super::nested_inference::SingleModelCapability::new);
        let exclusive_gpu_caller = self
            .plugins
            .has_active_exclusive_gpu_handoff(plugin_name)
            .then(|| {
                let id = capability
                    .as_ref()
                    .map(|cap| cap.request_id())
                    .unwrap_or_else(mesh_llm_events::logging::identifiers::RequestId::new);
                (
                    id,
                    super::nested_inference::ExclusiveGpuCallerCapability::new(id),
                )
            });
        let host_request_id = capability
            .as_ref()
            .map(super::nested_inference::SingleModelCapability::request_id)
            .or_else(|| exclusive_gpu_caller.as_ref().map(|(id, _)| *id));
        let parent_exchange = parent.map(|turn| {
            let id = host_request_id
                .unwrap_or_else(mesh_llm_events::logging::identifiers::RequestId::new);
            super::nested_inference::ParentExchange::new(id, turn)
        });
        let mut request_builder = self
            .client
            .post(format!(
                "http://127.0.0.1:{}/v1/chat/completions",
                self.api_port
            ))
            .timeout(timeout)
            .json(&request.request);
        if let Some(request_id) = host_request_id.or_else(|| {
            parent_exchange
                .as_ref()
                .map(super::nested_inference::ParentExchange::request_id)
        }) {
            request_builder =
                request_builder.header("x-request-id", request_id.as_uuid().to_string());
        }
        let tier = self.plugins.nested_request_tier(plugin_name);
        if tier != crate::mesh::request_tier::InferenceRequestTier::Local {
            request_builder = request_builder.header(
                crate::mesh::request_tier::REQUEST_TIER_HEADER,
                tier.as_str(),
            );
        }
        if let Some(scope) = self.plugins.private_nested_scope(plugin_name) {
            request_builder = request_builder.header(
                super::routing_scope::MESH_SCOPE_HEADER,
                super::routing_scope::PRIVATE_SCOPE,
            );
            if let crate::plugin::private_invocations::NestedScope::Nodes(nodes) = scope {
                request_builder = request_builder.header(
                    super::routing_scope::MESH_SCOPE_NODES_HEADER,
                    nodes.node_ids().join(","),
                );
            }
        }
        if let Some(target_node_id) = request.target_node_id {
            request_builder =
                request_builder.header(super::request_parse::MESH_TARGET_HEADER, target_node_id);
        }
        let response = request_builder.send().await.map_err(internal)?;
        let status_code = response.status().as_u16();
        let served_by = response
            .headers()
            .get("x-mesh-served-by")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let body = response.json().await.map_err(internal)?;
        let result = HostInferenceResponse {
            status_code,
            body,
            served_by,
        };
        Ok(RpcResult {
            result_json: serde_json::to_string(&result).map_err(internal)?,
        })
    }

    /// Run a plugin's nested System One `/v1/decisions` read.
    async fn decide_under(
        &self,
        plugin_name: &str,
        params_json: &str,
        parent: Option<ParentTurn>,
    ) -> Result<RpcResult, proto::ErrorResponse> {
        let mut request: HostDecisionRequest = serde_json::from_str(params_json)
            .map_err(|error| invalid_params(format!("invalid decision request: {error}")))?;
        let model_id = request
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .unwrap_or(super::automatic::DIRECTIVE)
            .to_string();
        if !super::automatic::is_directive(&model_id)
            && self
                .plugins
                .virtual_model_for_model(&model_id)
                .await
                .map_err(internal)?
                .is_some()
        {
            return Err(invalid_params(format!(
                "nested decision read cannot target virtual model '{model_id}'"
            )));
        }
        let object = request
            .request
            .as_object_mut()
            .ok_or_else(|| invalid_params("request must be a JSON object"))?;
        object.insert("model".into(), model_id.clone().into());
        let timeout = std::time::Duration::from_millis(
            request.timeout_ms.unwrap_or(15_000).clamp(1, 300_000),
        );
        let capability = super::automatic::is_directive(&model_id)
            .then(super::nested_inference::SingleModelCapability::new);
        let exclusive_gpu_caller = self
            .plugins
            .has_active_exclusive_gpu_handoff(plugin_name)
            .then(|| {
                let id = capability
                    .as_ref()
                    .map(|cap| cap.request_id())
                    .unwrap_or_else(mesh_llm_events::logging::identifiers::RequestId::new);
                (
                    id,
                    super::nested_inference::ExclusiveGpuCallerCapability::new(id),
                )
            });
        let host_request_id = capability
            .as_ref()
            .map(super::nested_inference::SingleModelCapability::request_id)
            .or_else(|| exclusive_gpu_caller.as_ref().map(|(id, _)| *id));
        let parent_exchange = parent.map(|turn| {
            let id = host_request_id
                .unwrap_or_else(mesh_llm_events::logging::identifiers::RequestId::new);
            super::nested_inference::ParentExchange::new(id, turn)
        });
        let mut request_builder = self
            .client
            .post(format!("http://127.0.0.1:{}/v1/decisions", self.api_port))
            .timeout(timeout)
            .json(&request.request);
        if let Some(request_id) = host_request_id.or_else(|| {
            parent_exchange
                .as_ref()
                .map(super::nested_inference::ParentExchange::request_id)
        }) {
            request_builder =
                request_builder.header("x-request-id", request_id.as_uuid().to_string());
        }
        let tier = self.plugins.nested_request_tier(plugin_name);
        if tier != crate::mesh::request_tier::InferenceRequestTier::Local {
            request_builder = request_builder.header(
                crate::mesh::request_tier::REQUEST_TIER_HEADER,
                tier.as_str(),
            );
        }
        if let Some(scope) = self.plugins.private_nested_scope(plugin_name) {
            request_builder = request_builder.header(
                super::routing_scope::MESH_SCOPE_HEADER,
                super::routing_scope::PRIVATE_SCOPE,
            );
            if let crate::plugin::private_invocations::NestedScope::Nodes(nodes) = scope {
                request_builder = request_builder.header(
                    super::routing_scope::MESH_SCOPE_NODES_HEADER,
                    nodes.node_ids().join(","),
                );
            }
        }
        if let Some(target_node_id) = request.target_node_id {
            request_builder =
                request_builder.header(super::request_parse::MESH_TARGET_HEADER, target_node_id);
        }
        let response = request_builder.send().await.map_err(internal)?;
        let status_code = response.status().as_u16();
        let served_by = response
            .headers()
            .get("x-mesh-served-by")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let body = response.json().await.map_err(internal)?;
        let result = HostDecisionResponse {
            status_code,
            body,
            served_by,
        };
        Ok(RpcResult {
            result_json: serde_json::to_string(&result).map_err(internal)?,
        })
    }
}

impl PluginRpcBridge for InferenceRpcBridge {
    fn handle_request(
        &self,
        plugin_name: String,
        method: String,
        params_json: String,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        self.handle_invocation_request(
            plugin_name,
            proto::RpcRequest {
                method,
                params_json,
                invocation_id: None,
            },
        )
    }

    fn handle_invocation_request(
        &self,
        plugin_name: String,
        request: proto::RpcRequest,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        let this = self.clone();
        Box::pin(async move {
            let proto::RpcRequest {
                method,
                params_json,
                invocation_id,
            } = request;
            match method.as_str() {
                "inference/chat_completions" => {
                    let parent = this
                        .plugins
                        .nested_exchanges()
                        .parent_of(&plugin_name, invocation_id);
                    this.infer_under(&plugin_name, &params_json, parent).await
                }
                "inference/decisions" => {
                    let parent = this
                        .plugins
                        .nested_exchanges()
                        .parent_of(&plugin_name, invocation_id);
                    this.decide_under(&plugin_name, &params_json, parent).await
                }
                _ => Err(proto::ErrorResponse {
                    code: -32601,
                    message: format!("Unsupported host RPC method '{method}'"),
                    data_json: String::new(),
                }),
            }
        })
    }

    fn handle_notification(
        &self,
        _plugin_name: String,
        _method: String,
        _params_json: String,
    ) -> BridgeFuture<()> {
        Box::pin(async {})
    }
}

fn invalid_params(message: impl Into<String>) -> proto::ErrorResponse {
    proto::ErrorResponse {
        code: -32602,
        message: message.into(),
        data_json: String::new(),
    }
}

fn internal(error: impl std::fmt::Display) -> proto::ErrorResponse {
    proto::ErrorResponse {
        code: -32603,
        message: error.to_string(),
        data_json: String::new(),
    }
}

pub(crate) async fn install_inference_bridge(plugins: &PluginManager, api_port: u16) {
    plugins
        .set_rpc_bridge(Some(Arc::new(InferenceRpcBridge::new(
            api_port,
            plugins.clone(),
        ))))
        .await;
}

// `RouteDispatchOutcome` is deliberately `Copy`; its usage-plus-output-digests variant
// (three optional 32-byte digests inline) exceeds clippy's 128-byte `Err` threshold.
#[allow(clippy::result_large_err)]
pub(crate) async fn route_virtual_model_or_passthrough(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    request: &mut proxy::BufferedHttpRequest,
    route_observer: OpenAiRouteObserver<'_>,
) -> Result<ClientStream, proxy::RouteDispatchOutcome> {
    if request.is_tokenize_request() {
        return Ok(tcp_stream);
    }
    let Some(mut model_id) = request.model_name.clone() else {
        return Ok(tcp_stream);
    };
    if super::automatic::is_directive(&model_id) {
        super::automatic::warn_if_deprecated_alias(Some(&model_id));
        request.ensure_body_json();
        let Some(body) = request.body_json.as_ref() else {
            return Ok(tcp_stream);
        };
        if matches!(
            super::automatic::serving_mode(super::automatic::AutomaticRequest {
                model: Some(&model_id),
                path: &request.path,
                body,
            }),
            super::automatic::ServingMode::SingleModel(_)
        ) {
            return Ok(tcp_stream);
        }
        model_id = super::automatic::DIRECTIVE.to_string();
    }
    let Some(plugin_manager) = node.plugin_manager().await else {
        return Ok(tcp_stream);
    };
    let Some(route) = plugin_manager
        .virtual_model_for_model(&model_id)
        .await
        .ok()
        .flatten()
    else {
        return Ok(tcp_stream);
    };
    if let Some(rejection) = super::trust_policy::unprovable(request, "a virtual model") {
        return Err(super::trust_policy::answer(tcp_stream, rejection, route_observer).await);
    }
    if super::ingress::mesh_routing_headers_requested(request) {
        let write = proxy::send_error_observed(
            tcp_stream,
            409,
            "x-mesh-target/x-mesh-exclude are not supported for virtual models",
            route_observer,
        )
        .await;
        return Err(if write.is_ok() {
            proxy::RouteDispatchOutcome::Responded(409)
        } else {
            proxy::RouteDispatchOutcome::Dropped("virtual_model_response_write_failed")
        });
    }
    request.ensure_body_json();
    let Some(body) = request.body_json.clone() else {
        let write = proxy::send_400_observed(
            tcp_stream,
            "virtual models require a JSON body",
            route_observer,
        )
        .await;
        return Err(if write.is_ok() {
            proxy::RouteDispatchOutcome::Responded(400)
        } else {
            proxy::RouteDispatchOutcome::Dropped("virtual_model_response_write_failed")
        });
    };
    // Only local concrete models can collide with a local plugin's virtual
    // model; peer-advertised names must not let a remote peer 409 a local
    // virtual model (including a plugin overriding `mesh`).
    let mut candidates = node.serving_models().await;
    if let Ok(inference_models) = plugin_manager.inference_models().await {
        candidates.extend(inference_models);
    }
    candidates.extend(
        node.served_model_descriptors()
            .await
            .into_iter()
            .map(|descriptor| descriptor.identity.model_name),
    );
    // Peer models remain selectable, but a peer cannot manufacture a
    // collision with the local virtual route being dispatched.
    let mut remote = node.models_being_served().await;
    remote.extend(
        node.all_served_model_descriptors()
            .await
            .into_iter()
            .map(|d| d.identity.model_name),
    );
    candidates.extend(remote.into_iter().filter(|name| name != &model_id));
    let required_tokens = proxy::request_context_budget(request);
    Err(try_handle_virtual_model(
        &plugin_manager,
        node,
        tcp_stream,
        &request.path,
        &request.client_path,
        &route,
        &model_id,
        body,
        candidates,
        required_tokens,
        request.response_adapter,
        request.responses_turn.clone(),
        route_observer,
        request.exchange_observation_id.as_deref(),
        request.exchange_id(),
        request.request_id.as_uuid().to_string(),
        request.client_nonce.clone(),
        crate::network::openai::routing_scope::is_peer_caller(&request.raw),
        // This proxy publishes no exchange events for any route.
        None,
    )
    .await)
}

fn validate_virtual_request(
    forwarded_path: &str,
    model_id: &str,
    route: &crate::plugin::VirtualModelRoute,
    request_body: &serde_json::Value,
    candidate_models: &[String],
) -> Option<(u16, String)> {
    if !super::automatic::is_chat_shaped_path(forwarded_path) {
        return Some((
            422,
            format!("virtual model '{model_id}' supports chat-shaped requests only"),
        ));
    }
    if candidate_models
        .iter()
        .any(|candidate| candidate == model_id)
    {
        return Some((
            409,
            format!("virtual model '{model_id}' collides with a concrete model"),
        ));
    }
    let requests_tools = request_body.get("tools").is_some_and(|tools| {
        !tools.is_null() && tools.as_array().is_none_or(|items| !items.is_empty())
    });
    if requests_tools && !route.supports_tools {
        return Some((
            422,
            format!("virtual model '{model_id}' does not support tools"),
        ));
    }
    let requests_stream = request_body
        .get("stream")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if requests_stream && !route.supports_streaming {
        return Some((
            422,
            format!("virtual model '{model_id}' does not support streaming"),
        ));
    }
    None
}

fn virtual_progress_plan(
    route: &crate::plugin::VirtualModelRoute,
    response_adapter: proxy::ResponseAdapter,
    requests_stream: bool,
    has_responses_turn: bool,
) -> Option<progress::ProgressPlan> {
    // The shared Responses state machine owns the response identity and
    // terminal commit. The legacy progress adapter creates its own identity,
    // so do not mix it into an ingress-owned turn.
    if has_responses_turn && response_adapter == proxy::ResponseAdapter::OpenAiResponsesStream {
        return None;
    }
    progress::ProgressPlan::for_route(route, response_adapter, requests_stream)
}

/// Invoke the plugin's turn. A private turn keeps the plugin's own inference
/// calls private for as long as the turn runs, including after progress has
/// been committed. The scope is read here, on the request's task, not when
/// the returned future is first polled.
fn invoke_in_scope<'a>(
    plugins: &'a PluginManager,
    route: &'a crate::plugin::VirtualModelRoute,
    input_json: &'a str,
    parent: ParentTurn,
) -> impl std::future::Future<Output = anyhow::Result<mesh_llm_plugin::VirtualModelResponse>> + 'a {
    let private_turn = mesh::current_private_scope()
        .map(|scope| plugins.begin_private_invocation(&route.plugin_name, Some(scope)));
    // Its nested calls run no higher than the request's tier.
    let tiered_turn = plugins.begin_tiered_invocation(
        &route.plugin_name,
        mesh::request_tier::current_request_tier(),
    );
    // Its nested calls name the exchange it answers and carry its nonce.
    let linked_turn = plugins.nested_exchanges().begin(&route.plugin_name, parent);
    let (manager, owned_route, input_json) =
        (plugins.clone(), route.clone(), input_json.to_string());
    // A private or lowered turn runs to the plugin's reply even if the
    // client leaves, and lingers unless the plugin replied: a timed-out turn
    // may still run. Any reply ends it, an error or invalid output included.
    // Boxed: the turn's future is copied through several progress layers,
    // and the call would otherwise be held twice inside each copy.
    let call = Box::pin(crate::plugin::private_invocations::run_to_reply(
        private_turn,
        async move {
            let call = manager.invoke_virtual_model_service(
                &owned_route,
                &input_json,
                Some(std::time::Duration::from_secs(300)),
            );
            linked_turn.scope(call).await
        },
    ));
    async move {
        let response = crate::plugin::tiered_invocations::run_to_reply(tiered_turn, call).await?;
        PluginManager::virtual_model_response(route, response)
    }
}

#[allow(clippy::cognitive_complexity, clippy::too_many_arguments)]
pub(crate) async fn try_handle_virtual_model(
    plugins: &PluginManager,
    node: &mesh::Node,
    tcp_stream: ClientStream,
    forwarded_path: &str,
    client_path: &str,
    route: &crate::plugin::VirtualModelRoute,
    model_id: &str,
    request_body: serde_json::Value,
    candidate_models: Vec<String>,
    required_tokens: Option<u32>,
    response_adapter: proxy::ResponseAdapter,
    responses_turn: Option<std::sync::Arc<skippy_inference_api::responses::ResponsesTurn>>,
    route_observer: OpenAiRouteObserver<'_>,
    observation_id: Option<&str>,
    exchange_id: String,
    request_id: String,
    client_nonce: ClientNonce,
    caller_is_peer: bool,
    announced: Option<&ReplyDigestSink>,
) -> proxy::RouteDispatchOutcome {
    if let Some((status, message)) = validate_virtual_request(
        forwarded_path,
        model_id,
        route,
        &request_body,
        &candidate_models,
    ) {
        let result = proxy::send_error_observed(tcp_stream, status, &message, route_observer).await;
        return response_outcome(status, result);
    }
    let virtual_ids = plugins
        .virtual_models()
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|route| route.model_id)
        .collect::<std::collections::BTreeSet<_>>();
    let mut candidates =
        virtual_model_candidates(node, candidate_models, &virtual_ids, required_tokens).await;
    drop_instances_too_small_for_media(
        &mut candidates,
        preferred_context_budget(Some(&request_body), required_tokens),
    );
    let (input_json, requests_stream) =
        match exchange_admission::prepare_invocation(request_body, candidates, response_adapter) {
            Ok(value) => value,
            Err(error) => {
                let result =
                    proxy::send_error_observed(tcp_stream, 500, &error, route_observer).await;
                return response_outcome(500, result);
            }
        };
    let parent = ParentTurn {
        exchange_id: announced.map(|_| exchange_id.clone()),
        client_nonce,
    };
    let tcp_stream = match exchange_admission::admit_invocation(
        node,
        tcp_stream,
        super::response::prepared_dispatch::PreparedSubdispatch {
            observation_id,
            exchange_id,
            request_id,
            bytes: input_json.as_bytes(),
            client_path,
            encoding: "plugin_invocation_json",
            model: model_id,
            provider: "virtual_model",
            target: &route.plugin_name,
            attempt: 1,
        },
        route_observer,
        caller_is_peer,
    )
    .await
    {
        Ok(stream) => stream,
        Err(outcome) => return *outcome,
    };
    let invocation = invoke_in_scope(plugins, route, &input_json, parent);
    let invocation = async move {
        let response = invocation.await;
        if let (Some(sink), Ok(response)) = (announced, &response) {
            sink.record_usage(&response.body);
        }
        response
    };
    // A virtual model answers once, so a streaming caller would otherwise wait
    // out the whole turn with nothing on the wire. When the route declares
    // progress lines the host commits the head and drips them while the turn
    // runs; see `progress` for what that commit costs.
    let plan = virtual_progress_plan(
        route,
        response_adapter,
        requests_stream,
        responses_turn.is_some(),
    );
    let (tcp_stream, response, continuation, progress_text) =
        match progress::drive(plan, tcp_stream, invocation, announced.is_some()).await {
            progress::Driven::Buffered { stream, response } => {
                if !(200..=599).contains(&response.status_code) {
                    let result = proxy::send_error_observed(
                        stream,
                        502,
                        &format!(
                            "virtual model '{}' returned invalid HTTP status {}",
                            route.model_id, response.status_code
                        ),
                        route_observer,
                    )
                    .await;
                    return response_outcome(502, result);
                }
                (stream, response, None, String::new())
            }
            progress::Driven::Committed {
                stream,
                response,
                continuation,
                chat_progress,
            } => (stream, response, Some(continuation), chat_progress),
            progress::Driven::WorkFailed { stream, error } => {
                let result = proxy::send_error_observed(
                    stream,
                    502,
                    &format!("virtual model '{}' failed: {error}", route.model_id),
                    route_observer,
                )
                .await;
                return response_outcome(502, result);
            }
            progress::Driven::FailedAfterCommit { reason } => {
                // The head is committed, so the turn's failure was already
                // delivered in-band and only the outcome is left to record.
                return proxy::RouteDispatchOutcome::FailedWithStatus {
                    status_code: 200,
                    reason,
                };
            }
            progress::Driven::ClientGone { reason } => {
                return proxy::RouteDispatchOutcome::Dropped(reason);
            }
        };
    let status = response.status_code;
    let headers = virtual_response_headers(&response, continuation.is_some());
    let streamed = requests_stream && (200..300).contains(&status);
    let sent = if streamed {
        let header_already_sent = continuation.is_some();
        let chat_reply = reply_digests::SentReply::Stream {
            adapter: response_adapter,
            progress: progress_text,
        };
        match response_adapter {
            proxy::ResponseAdapter::OpenAiResponsesStream => stream_adapters::send_responses_sse(
                tcp_stream,
                &response.body,
                &headers,
                continuation,
                responses_turn.as_deref(),
            )
            .await
            .map(|events| reply_digests::SentReply::ResponsesStream { events }),
            proxy::ResponseAdapter::AnthropicMessagesStream => {
                stream_adapters::send_anthropic_messages_sse(
                    tcp_stream,
                    &response.body,
                    &headers,
                    header_already_sent,
                )
                .await
                .map(|()| chat_reply)
            }
            _ => stream_adapters::send_chat_sse(
                tcp_stream,
                &response.body,
                &headers,
                header_already_sent,
            )
            .await
            .map(|()| chat_reply),
        }
    } else {
        let body = match translated_json_body(
            &response.body,
            response_adapter,
            status,
            responses_turn.as_deref(),
        ) {
            Ok(body) => body,
            Err(error) => {
                return send_terminal_transform_error(
                    tcp_stream,
                    error,
                    &headers,
                    route_observer,
                    continuation.is_some(),
                )
                .await;
            }
        };
        proxy::send_json_with_status_and_headers_observed(
            tcp_stream,
            status,
            &body,
            &headers,
            route_observer,
        )
        .await
        .map(|()| reply_digests::SentReply::Json { body })
    };
    let Ok(reply) = sent else {
        return proxy::RouteDispatchOutcome::Dropped("virtual_model_response_write_failed");
    };
    if let Some(sink) = announced {
        sink.record(&response.body, &reply);
    }
    // A stream's head always says 200, whichever 2xx the plugin answered with.
    let client_status = if streamed { 200 } else { status };
    virtual_response_outcome(client_status, &response.body)
}

fn virtual_response_outcome(status: u16, body: &serde_json::Value) -> proxy::RouteDispatchOutcome {
    if !(200..300).contains(&status) {
        proxy::RouteDispatchOutcome::FailedWithStatus {
            status_code: status,
            reason: "virtual_model_failed",
        }
    } else if let Some(usage) = parse_usage(body) {
        proxy::RouteDispatchOutcome::RespondedWithUsage {
            status_code: status,
            usage,
            output_digests: Default::default(),
        }
    } else {
        proxy::RouteDispatchOutcome::Responded(status)
    }
}

fn virtual_response_headers(
    response: &mesh_llm_plugin::VirtualModelResponse,
    committed: bool,
) -> Vec<(&str, String)> {
    // A committed progress stream already sent its response head.
    if committed {
        return Vec::new();
    }
    response
        .headers
        .iter()
        .take(32)
        .filter(|(name, value)| virtual_response_header_allowed(name, value))
        .map(|(name, value)| (name.as_str(), value.clone()))
        .collect()
}

async fn send_terminal_transform_error(
    tcp_stream: ClientStream,
    error: skippy_inference_api::InferenceError,
    headers: &[(&str, String)],
    route_observer: OpenAiRouteObserver<'_>,
    committed: bool,
) -> proxy::RouteDispatchOutcome {
    if committed {
        return proxy::RouteDispatchOutcome::FailedWithStatus {
            status_code: 200,
            reason: "responses_terminal_transform_failed_after_commit",
        };
    }
    let status = error.status().as_u16();
    let body = serde_json::to_value(error.body()).expect("InferenceError body should serialize");
    let written = proxy::send_json_with_status_and_headers_observed(
        tcp_stream,
        status,
        &body,
        headers,
        route_observer,
    )
    .await;
    if written.is_ok() {
        proxy::RouteDispatchOutcome::FailedWithStatus {
            status_code: status,
            reason: "responses_terminal_transform_failed",
        }
    } else {
        proxy::RouteDispatchOutcome::Dropped("virtual_model_response_write_failed")
    }
}

/// The concrete models a virtual model may route to, with the capability and
/// sizing facts a plugin needs to choose between them.
pub(super) async fn virtual_model_candidates(
    node: &mesh::Node,
    candidate_models: Vec<String>,
    virtual_ids: &std::collections::BTreeSet<String>,
    required_tokens: Option<u32>,
) -> Vec<VirtualModelCandidate> {
    // Virtual inference sends chat completions, so its committee must obey the
    // same workload admission policy as concrete chat routes.
    const CHAT_PATH: &str = "/v1/chat/completions";
    let descriptors = node.all_served_model_descriptors().await;
    let local_descriptors = node.served_model_descriptors().await;
    let local_models = node.hosted_models().await;
    // Serving assignments are set when a local load starts; a model only joins
    // `hosted_models` once it can answer.
    let local_assignments = node.serving_models().await;
    let peers = node.peers().await;
    let deprioritized_peers = peers
        .iter()
        .filter(|peer| {
            peer.inference_admission_state
                == Some(crate::proto::node::InferenceAdmissionState::AcceptingDeprioritized)
        })
        .map(|peer| hex::encode(peer.id.as_bytes()))
        .collect::<std::collections::BTreeSet<_>>();
    let peer_descriptors = peers
        .into_iter()
        .map(|peer| (peer.id, peer.served_model_descriptors))
        .collect::<std::collections::HashMap<_, _>>();
    let mut model_ids = candidate_models
        .into_iter()
        .filter(|candidate| !virtual_ids.contains(candidate))
        .collect::<Vec<_>>();
    model_ids.sort();
    model_ids.dedup();

    // Plugin-served models are advertised by name and dispatched by endpoint
    // protocol, so they are the only local evidence for an id `hosted_models`
    // does not list.
    let plugin_descriptors = node.plugin_inference_descriptors().await;
    let mut candidates = Vec::new();
    for model_id in model_ids {
        if node.model_unavailable_due_to_channels(&model_id).await {
            continue;
        }
        if !super::workload_routing::model_satisfies_request(&model_id, CHAT_PATH, &descriptors) {
            continue;
        }
        let fallback_descriptor =
            super::workload_routing::descriptor_for_request(&model_id, CHAT_PATH, &descriptors);
        let candidate_from =
            |target_node_id: Option<String>,
             context_length: Option<u32>,
             placement_descriptor: Option<&crate::mesh::ServedModelDescriptor>| {
                let descriptor = placement_descriptor.or(fallback_descriptor);
                let deprioritized = target_node_id
                    .as_ref()
                    .is_some_and(|target| deprioritized_peers.contains(target));
                let specialties = placement_descriptor
                    .and_then(|descriptor| descriptor.metadata.as_ref())
                    .map(|metadata| {
                        metadata
                            .specialties
                            .iter()
                            .map(|spec| VirtualModelSpecialty {
                                domain: spec.domain.clone(),
                                scope: spec.scope.clone(),
                                description: spec.description.clone(),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                VirtualModelCandidate {
                    model_id: model_id.clone(),
                    target_node_id,
                    parameter_count_b: descriptor
                        .and_then(|descriptor| descriptor.metadata.as_ref())
                        .and_then(|metadata| metadata.parameter_count_b),
                    context_length,
                    deprioritized,
                    supports_tools: descriptor.is_some_and(|descriptor| {
                        descriptor.capabilities.tool_use != crate::models::CapabilityLevel::None
                    }),
                    supports_vision: descriptor.is_some_and(|descriptor| {
                        descriptor.capabilities.supports_vision_runtime()
                    }),
                    supports_audio: descriptor
                        .is_some_and(|descriptor| descriptor.capabilities.supports_audio_runtime()),
                    supports_system_one: placement_descriptor
                        .is_some_and(super::workload_routing::descriptor_supports_system_one),
                    specialties,
                }
            };
        let has_local_instance = local_models.iter().any(|local| local == &model_id);
        if has_local_instance
            && super::workload_routing::model_satisfies_request(
                &model_id,
                CHAT_PATH,
                &local_descriptors,
            )
        {
            let context_length = node.local_model_context_length(&model_id).await;
            if context_can_satisfy(required_tokens, context_length) {
                let local_desc = super::workload_routing::unambiguous_descriptor_for_request(
                    &model_id,
                    CHAT_PATH,
                    &local_descriptors,
                );
                candidates.push(candidate_from(
                    Some(hex::encode(node.id().as_bytes())),
                    context_length,
                    local_desc,
                ));
            }
        }

        let discovered_hosts = node.hosts_for_model(&model_id).await;
        let has_discovered_remote_host = !discovered_hosts.is_empty();
        let mut remote_hosts = discovered_hosts;
        // Explicitly pinned nested calls fail closed on a blocked peer. Do not
        // offer it as a virtual-model candidate in the first place, or it can
        // become the direct route's non-retryable first choice.
        node.peer_blocks
            .retain_unblocked(&mut remote_hosts, crate::network::peer_blocks::now_ms());
        let remote_hosts = super::workload_routing::eligible_remote_hosts(
            node,
            &model_id,
            CHAT_PATH,
            &remote_hosts,
        )
        .await;
        for host in remote_hosts {
            let context_length = node.peer_model_context_length(host, &model_id).await;
            if context_can_satisfy(required_tokens, context_length) {
                let peer_desc = peer_descriptors.get(&host).and_then(|descs| {
                    super::workload_routing::unambiguous_descriptor_for_request(
                        &model_id, CHAT_PATH, descs,
                    )
                });
                candidates.push(candidate_from(
                    Some(hex::encode(host.as_bytes())),
                    context_length,
                    peer_desc,
                ));
            }
        }

        // Plugin-backed inference models have no mesh endpoint, and
        // `hosted_models` lists native instances only, so a plugin-served id
        // never has a local instance to match. Keep one untargeted candidate
        // when discovery found no host at all -- never when instances exist but
        // every one was filtered out, or the plugin's nested call would
        // re-enter the ingress filter that just excluded them.
        //
        // The exception is a host filtered out on *workload class*: it cannot
        // serve this request at all, so it must not hide the local plugin that
        // serves the requested class. Requiring a
        // matching plugin descriptor -- rather than model-level admission,
        // which treats an absent descriptor as a legacy name-only chat
        // advertisement -- keeps a name no plugin serves, such as a paid-only
        // replica, out of the committee entirely.
        //
        // A model still loading locally is not plugin-backed either: its
        // nested call would get 404 until the load finishes (#2674).
        let plugin_desc = super::workload_routing::unambiguous_descriptor_for_request(
            &model_id,
            CHAT_PATH,
            &plugin_descriptors,
        );
        let plugin_serves_model = plugin_desc.is_some();
        let loading_locally = local_assignments.iter().any(|local| local == &model_id);
        if !has_local_instance
            && !loading_locally
            && (!has_discovered_remote_host || plugin_serves_model)
        {
            candidates.push(candidate_from(None, None, plugin_desc));
        }
    }
    candidates.sort_by(|left, right| {
        left.model_id
            .cmp(&right.model_id)
            .then_with(|| left.target_node_id.cmp(&right.target_node_id))
    });
    candidates
}

/// A nested call is pinned to its candidate and has no fallback host. Drops an
/// instance that might not hold the inline media when another instance of the
/// same model can.
fn drop_instances_too_small_for_media(
    candidates: &mut Vec<VirtualModelCandidate>,
    preferred_tokens: Option<u32>,
) {
    let has_room = |candidate: &VirtualModelCandidate| {
        context_can_satisfy(preferred_tokens, candidate.context_length)
    };
    let roomy_models = candidates
        .iter()
        .filter(|candidate| has_room(candidate))
        .map(|candidate| candidate.model_id.clone())
        .collect::<std::collections::BTreeSet<_>>();
    candidates
        .retain(|candidate| has_room(candidate) || !roomy_models.contains(&candidate.model_id));
}

fn context_can_satisfy(required_tokens: Option<u32>, context_length: Option<u32>) -> bool {
    !matches!(
        (required_tokens, context_length),
        (Some(required), Some(context)) if context < required
    )
}

fn virtual_response_header_allowed(name: &str, value: &str) -> bool {
    if value.len() > 8 * 1024 || !proxy::is_valid_header_name(name) {
        return false;
    }
    !matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "content-length"
            | "content-type"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            // The host sets these on every response from the request.
            | "x-capsule-client-nonce"
            | "x-capsule-nonce-origin"
            | "x-request-id"
    )
}

fn response_outcome(status: u16, result: std::io::Result<()>) -> proxy::RouteDispatchOutcome {
    if result.is_ok() {
        proxy::RouteDispatchOutcome::Responded(status)
    } else {
        proxy::RouteDispatchOutcome::Dropped("virtual_model_response_write_failed")
    }
}

fn parse_usage(body: &serde_json::Value) -> Option<TokenUsage> {
    super::response::parse_token_usage_from_json_body(body.to_string().as_bytes())
}

/// Adapt a buffered body to the caller's non-streaming protocol.
///
/// A failed turn that carries no top-level `error` object is still translated
/// for the Anthropic adapter: the Messages envelope has no way to express a
/// chat completion whose `finish_reason` is `error`.
pub(super) fn translated_json_body(
    body: &serde_json::Value,
    response_adapter: proxy::ResponseAdapter,
    status: u16,
    responses_turn: Option<&skippy_inference_api::responses::ResponsesTurn>,
) -> Result<serde_json::Value, skippy_inference_api::InferenceError> {
    match response_adapter {
        proxy::ResponseAdapter::OpenAiResponsesJson if (200..300).contains(&status) => {
            match responses_turn {
                Some(turn) => turn.try_finish_chat_completion(body),
                None => Ok(stream_adapters::chat_completion_to_responses_json(body)),
            }
        }
        proxy::ResponseAdapter::AnthropicMessagesJson => Ok(
            stream_adapters::chat_completion_to_messages_json(body, !(200..300).contains(&status)),
        ),
        _ => Ok(body.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_response_headers_cannot_override_http_framing() {
        assert!(virtual_response_header_allowed(
            "x-plugin-route",
            "worker-a"
        ));
        assert!(!virtual_response_header_allowed("content-length", "0"));
        for name in [
            "X-Capsule-Client-Nonce",
            "X-Capsule-Nonce-Origin",
            "X-Request-Id",
        ] {
            assert!(!virtual_response_header_allowed(name, "forged"), "{name}");
        }
        assert!(!virtual_response_header_allowed(
            "Transfer-Encoding",
            "chunked"
        ));
        assert!(!virtual_response_header_allowed("bad\r\nname", "value"));
        assert!(!virtual_response_header_allowed(
            "x-too-large",
            &"x".repeat(8 * 1024 + 1)
        ));
    }

    #[test]
    fn context_filter_rejects_known_short_windows_but_keeps_unknowns() {
        assert!(!context_can_satisfy(Some(16_384), Some(4_096)));
        assert!(context_can_satisfy(Some(16_384), Some(32_768)));
        assert!(context_can_satisfy(Some(16_384), None));
        assert!(context_can_satisfy(None, Some(4_096)));
    }

    #[test]
    fn a_small_instance_gives_way_only_to_a_larger_one_of_the_same_model() {
        let candidate = |model: &str, context_length| VirtualModelCandidate {
            model_id: model.into(),
            target_node_id: None,
            parameter_count_b: None,
            context_length,
            deprioritized: false,
            supports_tools: false,
            supports_vision: false,
            supports_audio: false,
            supports_system_one: false,
            specialties: Vec::new(),
        };
        let all = [
            candidate("replicated", Some(8_192)),
            candidate("replicated", Some(131_072)),
            candidate("small-only", Some(8_192)),
            candidate("unknown", None),
        ];
        let kept = |preferred_tokens| {
            let mut candidates = all.to_vec();
            drop_instances_too_small_for_media(&mut candidates, preferred_tokens);
            candidates
                .into_iter()
                .map(|candidate| (candidate.model_id, candidate.context_length))
                .collect::<Vec<_>>()
        };
        assert_eq!(kept(None).len(), all.len(), "no inline media");
        assert_eq!(
            kept(Some(9_000)),
            [
                ("replicated".to_string(), Some(131_072)),
                ("small-only".to_string(), Some(8_192)),
                ("unknown".to_string(), None),
            ]
        );
    }

    /// A local model is assigned when its load starts and hosted once it can
    /// answer. In between it must not fall back to an untargeted candidate:
    /// the committee's nested call would get 404 for the whole load.
    #[tokio::test]
    async fn a_local_model_still_loading_is_not_a_candidate() {
        let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .expect("test node must start");
        node.set_serving_models(vec!["local-model".into()]).await;

        let loading =
            virtual_model_candidates(&node, vec!["local-model".into()], &Default::default(), None)
                .await;
        assert!(
            loading.is_empty(),
            "a loading model must yield no candidate: {loading:?}"
        );

        node.set_hosted_models(vec!["local-model".into()]).await;
        let hosted =
            virtual_model_candidates(&node, vec!["local-model".into()], &Default::default(), None)
                .await;
        let targets = hosted
            .iter()
            .map(|candidate| candidate.target_node_id.clone())
            .collect::<Vec<_>>();
        assert_eq!(targets, vec![Some(hex::encode(node.id().as_bytes()))]);
        node.endpoint.close().await;
    }

    /// Plugin-backed inference models have no mesh endpoint and are never a
    /// local serving assignment, so they keep their untargeted candidate.
    #[tokio::test]
    async fn a_plugin_backed_model_keeps_its_untargeted_candidate() {
        let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .expect("test node must start");
        node.set_serving_models(vec!["local-model".into()]).await;

        let candidates = virtual_model_candidates(
            &node,
            vec!["plugin-model".into()],
            &Default::default(),
            None,
        )
        .await;
        let found = candidates
            .iter()
            .map(|candidate| {
                (
                    candidate.model_id.as_str(),
                    candidate.target_node_id.clone(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(found, vec![("plugin-model", None)]);
        node.endpoint.close().await;
    }

    #[tokio::test]
    async fn virtual_model_candidates_expose_placement_specialties_and_decide_bridge_works() {
        let node = crate::mesh::Node::new_for_tests(crate::mesh::NodeRole::Worker)
            .await
            .expect("test node must start");
        let med = "google/medgemma-2-26b-a4b-it:UD-Q4_K_XL";
        let dec = "ggml-org/Clef-Flash-GGUF";
        node.set_hosted_models(vec![med.into(), dec.into()]).await;
        node.set_served_model_descriptors(vec![
            crate::mesh::ServedModelDescriptor {
                identity: crate::mesh::ServedModelIdentity {
                    model_name: med.into(),
                    ..Default::default()
                },
                capabilities_known: true,
                capabilities: crate::models::ModelCapabilities::default(),
                metadata: Some(crate::mesh::ServedModelMetadata {
                    workload_class: Some(crate::mesh::ModelWorkloadClass::CausalGeneration),
                    specialties: vec![crate::mesh::ModelSpecialty {
                        domain: "medical".into(),
                        scope: Some("clinical".into()),
                        description: Some("Medical reasoning".into()),
                    }],
                    ..Default::default()
                }),
                ..Default::default()
            },
            crate::mesh::ServedModelDescriptor {
                identity: crate::mesh::ServedModelIdentity {
                    model_name: dec.into(),
                    ..Default::default()
                },
                capabilities_known: true,
                capabilities: crate::models::ModelCapabilities {
                    system_one: crate::models::CapabilityLevel::Supported,
                    ..Default::default()
                },
                metadata: Some(crate::mesh::ServedModelMetadata {
                    workload_class: Some(crate::mesh::ModelWorkloadClass::CausalGeneration),
                    ..Default::default()
                }),
                ..Default::default()
            },
        ])
        .await;

        let candidates = virtual_model_candidates(
            &node,
            vec![med.into(), dec.into()],
            &Default::default(),
            None,
        )
        .await;
        let med_cand = candidates
            .iter()
            .find(|cand| cand.model_id == med)
            .expect("medgemma candidate");
        assert!(!med_cand.supports_system_one);
        assert_eq!(
            med_cand.specialties,
            vec![VirtualModelSpecialty {
                domain: "medical".into(),
                scope: Some("clinical".into()),
                description: Some("Medical reasoning".into()),
            }]
        );
        let dec_cand = candidates
            .iter()
            .find(|cand| cand.model_id == dec)
            .expect("decision candidate");
        assert!(dec_cand.supports_system_one);
        assert!(dec_cand.specialties.is_empty());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).await.expect("read");
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.starts_with("POST /v1/decisions HTTP/1.1"));
            let body = r#"{"object":"decisions","model":"ggml-org/Clef-Flash-GGUF","decisions":[{"name":"pick","type":"choice","choice":"specialist"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nx-mesh-served-by: node-1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).await.expect("write");
        });

        let plugins = PluginManager::for_test_summaries(Vec::new());
        let bridge = InferenceRpcBridge::new(port, plugins);
        let params = serde_json::to_string(&HostDecisionRequest {
            model_id: Some(dec.into()),
            request: serde_json::json!({
                "input": "A vs B",
                "questions": [{"type": "choice", "name": "pick", "choices": [{"value": "specialist"}, {"value": "general"}]}]
            }),
            timeout_ms: Some(3_000),
            target_node_id: None,
        })
        .expect("serialize");
        let rpc = bridge
            .handle_request("moa-plugin".into(), "inference/decisions".into(), params)
            .await
            .expect("rpc ok");
        let decoded: HostDecisionResponse =
            serde_json::from_str(&rpc.result_json).expect("decode response");
        assert_eq!(decoded.status_code, 200);
        assert_eq!(decoded.served_by.as_deref(), Some("node-1"));
        assert_eq!(decoded.body["decisions"][0]["choice"], "specialist");
        let _ = server.await;
        node.endpoint.close().await;
    }
}
