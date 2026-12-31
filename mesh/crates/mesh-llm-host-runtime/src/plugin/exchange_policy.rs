//! Compose core hooks and plugin observation on the real typed serving backend.
use super::ExchangeSession;
use async_trait::async_trait;
use serde_json::json;
use skippy_inference_api::http_exchange::{HttpExchangeAdmission, HttpExchangePolicy};
use skippy_inference_api::wire_bytes::{WireBytesCommitment, WireBytesObserver};
use skippy_inference_api::{
    CapsuleMarker, ChatCompletionOutcome, ChatExchangeRoute, InferenceHookPolicy, InferenceResult,
    generation::GenerationRequest, generation::GenerationResponse,
};
use std::sync::{Arc, Mutex};

#[derive(Clone)]
pub(crate) struct NodeExchangePolicy {
    node: crate::mesh::Node,
}
impl NodeExchangePolicy {
    pub(crate) fn new(node: crate::mesh::Node) -> Arc<Self> {
        Arc::new(Self { node })
    }
    async fn legacy_bridge(&self) -> Option<super::openai_exchange::OpenAiExchangeHookBridge> {
        self.node
            .plugin_manager()
            .await
            .map(|manager| super::openai_exchange::OpenAiExchangeHookBridge::new(Arc::new(manager)))
    }
    async fn admit_typed_request(
        &self,
        encode_request: impl FnOnce() -> Result<Vec<u8>, serde_json::Error> + Send,
        model: &str,
        endpoint: &str,
        path: &str,
        exchange_id: &str,
    ) -> InferenceResult<()> {
        let Some(manager) = self.node.plugin_manager().await else {
            return Ok(());
        };
        if !manager.has_exchange_hooks().await {
            return Ok(());
        }
        if skippy_inference_api::http_exchange::current_http_exchange_observation_id().is_none()
            && crate::network::openai::response::is_in_local_direct_stream()
        {
            return Err(crate::network::openai::response::local_direct_stream_fallback_error());
        }
        let bytes = encode_request().map_err(|_| {
            skippy_inference_api::InferenceError::backend("cannot encode effective request")
        })?;
        let mut event = super::request_event(
            exchange_id.to_owned(),
            endpoint,
            "POST",
            path,
            &bytes,
            Default::default(),
            false,
        );
        event["phase"] = json!("backend_selected");
        event["observation_point"] = json!("backend_dispatch");
        event["dispatch_path"] = json!("typed_frontend");
        event["backend_exchange_id"] = json!(exchange_id);
        event["model"] = json!(model);
        event["provider"] = json!("native_runtime");
        event["target"] = json!("local");
        event["attempt"] = json!(0);
        event["effective_request_wire_digest"] = event["request_wire_digest"].take();
        event["effective_request_encoding"] = json!("typed_json_serialization");
        event.as_object_mut().unwrap().remove("request_wire_digest");
        let result =
            match skippy_inference_api::http_exchange::current_http_exchange_observation_id() {
                // The typed backend's id is `backend_exchange_id`; inside a
                // session the event's `exchange_id` is the session's, which
                // the session fills in once the typed one is dropped.
                Some(id) => {
                    event.as_object_mut().unwrap().remove("exchange_id");
                    manager.selected_exchange_phase(&id, event).await
                }
                // No HTTP exchange says who is calling (a mesh peer's native
                // chat comes this way), so the plugin's reason is not given.
                None => {
                    let mut result = manager.exchange_phase(event).await;
                    result.peer_caller = true;
                    result
                }
            };
        check_admission(result)
    }
}

/// The plugin receives exactly the bytes admitted here. Bind the selected
/// provider and the authenticated peer, never a caller-supplied identity.
pub(crate) async fn admit_plugin_chat(
    manager: &super::PluginManager,
    provider: &str,
    url: &url::Url,
    body: &[u8],
    peer: Option<iroh::EndpointId>,
) -> InferenceResult<()> {
    if !manager.has_exchange_hooks().await {
        return Ok(());
    }
    let mut event = super::request_event(
        uuid::Uuid::new_v4().to_string(),
        "chat_completions",
        "POST",
        "/v1/chat/completions",
        body,
        Default::default(),
        peer.is_some(),
    );
    event["phase"] = json!("backend_selected");
    event["observation_point"] = json!("backend_dispatch");
    event["provider"] = json!(provider);
    event["target"] = json!(url.origin().ascii_serialization());
    event["attempt"] = json!(1);
    if let Some(peer) = peer {
        event["requested_by_node_id"] = json!(hex::encode(peer.as_bytes()));
    }
    event["effective_request_wire_digest"] = event["request_wire_digest"].take();
    event.as_object_mut().unwrap().remove("request_wire_digest");
    let mut result = manager.exchange_phase(event).await;
    // Keep operator reasons private on native calls, as on typed dispatch.
    result.peer_caller = true;
    check_admission(result)
}

fn check_admission(result: super::exchange_lifecycle::PhaseResult) -> InferenceResult<()> {
    match result.error_status() {
        Some(status @ (402 | 403)) => Err(policy_denial(
            status,
            result.deny_message(
                result.peer_caller,
                "OpenAI plugin policy denied the selected backend",
            ),
        )),
        Some(_) => Err(hook_unavailable(
            "required OpenAI plugin admission unavailable",
        )),
        None => Ok(()),
    }
}
#[async_trait]
impl InferenceHookPolicy for NodeExchangePolicy {
    fn requires_exchange_lifecycle(&self) -> bool {
        true
    }
    fn http_exchange_policy(&self) -> Option<Arc<dyn HttpExchangePolicy>> {
        Some(Arc::new(self.clone()))
    }
    async fn admit_effective_chat_completion(
        &self,
        request: &GenerationRequest,
        route: &ChatExchangeRoute,
    ) -> InferenceResult<()> {
        // Skippy does not carry the request's class, so on a task that
        // carries no tier the admission runs at the lowest one.
        let tier = crate::mesh::request_tier::classified_request_tier()
            .unwrap_or(crate::mesh::request_tier::InferenceRequestTier::Mesh);
        let admission = self.admit_typed_request(
            || {
                serde_json::to_vec(
                    &skippy_inference_api::chat::request_view::ChatCompletionRequestRef(request),
                )
            },
            &request.model,
            "chat_completions",
            "/v1/chat/completions",
            &route.exchange_id,
        );
        crate::mesh::request_tier::with_request_tier(tier, admission).await
    }
    async fn admit_effective_completion(
        &self,
        request: &skippy_inference_api::CompletionRequest,
        exchange_id: &str,
    ) -> InferenceResult<()> {
        self.admit_typed_request(
            || serde_json::to_vec(request),
            &request.model,
            "completions",
            "/v1/completions",
            exchange_id,
        )
        .await
    }
    async fn on_effective_chat_completion(
        &self,
        request: &GenerationRequest,
        route: &ChatExchangeRoute,
    ) {
        if let Some(bridge) = self.legacy_bridge().await {
            bridge.on_effective_chat_completion(request, route).await;
        }
    }
    async fn on_chat_completion_terminal(
        &self,
        request: &GenerationRequest,
        id: &str,
        outcome: &ChatCompletionOutcome<'_>,
    ) {
        if crate::network::openai::response::is_in_local_direct_stream()
            && matches!(
                outcome,
                ChatCompletionOutcome::Denied { status: 503, reason }
                    if *reason
                        == crate::network::openai::response::LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE
            )
        {
            return;
        }
        if let Some(manager) = self.node.plugin_manager().await {
            if let ChatCompletionOutcome::Success { response } = outcome {
                manager.record_typed_usage(id, json!(response.usage));
            }
            let execution_outcome = match outcome {
                ChatCompletionOutcome::Success { .. } | ChatCompletionOutcome::StreamCompleted => {
                    "completed"
                }
                ChatCompletionOutcome::Error { status: 504, .. } => "timed_out",
                ChatCompletionOutcome::Error { .. } => "backend_error",
                ChatCompletionOutcome::Denied { status: 403, .. } => "policy_denied",
                ChatCompletionOutcome::Denied { .. } => "internal_hook_failure",
                ChatCompletionOutcome::Cancelled => "client_cancelled",
                _ => "evidence_unavailable",
            };
            manager.record_typed_execution_outcome(id, execution_outcome);
        }
        if let Some(bridge) = self.legacy_bridge().await {
            bridge
                .on_chat_completion_terminal(request, id, outcome)
                .await;
        }
    }
    async fn on_completion_terminal(&self, exchange_id: &str, outcome: &str) {
        if let Some(manager) = self.node.plugin_manager().await {
            manager.record_typed_execution_outcome(exchange_id, outcome);
        }
    }
    async fn capsule_marker_for_response(
        &self,
        request: &GenerationRequest,
        response: &GenerationResponse,
    ) -> Option<CapsuleMarker> {
        match self.legacy_bridge().await {
            Some(bridge) => bridge.capsule_marker_for_response(request, response).await,
            None => None,
        }
    }
}

#[async_trait]
impl HttpExchangePolicy for NodeExchangePolicy {
    async fn is_enabled(&self) -> bool {
        match self.node.plugin_manager().await {
            Some(manager) => manager.has_exchange_hooks().await,
            None => false,
        }
    }
    async fn received(
        &self,
        method: &str,
        path: &str,
        headers: &axum::http::HeaderMap,
        body: &[u8],
        request_id: skippy_inference_api::RequestId,
    ) -> HttpExchangeAdmission {
        let Some(manager) = self.node.plugin_manager().await else {
            return HttpExchangeAdmission::default();
        };
        if !manager.has_exchange_hooks().await {
            return HttpExchangeAdmission::default();
        }
        let endpoint = match path.split('?').next() {
            Some("/v1/chat/completions") => "chat_completions",
            Some("/v1/completions") => "completions",
            Some("/v1/responses") => "responses",
            _ => return HttpExchangeAdmission::default(),
        };
        let sanitized = headers
            .iter()
            .filter_map(|(name, value)| {
                (mesh_llm_config::safe_exchange_header(name.as_str()))
                    .then(|| {
                        value
                            .to_str()
                            .ok()
                            .map(|v| (name.to_string(), v.to_string()))
                    })
                    .flatten()
            })
            .collect();
        // The exchange id is node-made, like the other paths'; the client's
        // request id stays its own field. The typed dispatch inside this
        // exchange takes the same id (`HttpExchangeAdmission::exchange_id`), so
        // its `X-Exchange-Id` header, the request log and the channel events
        // all name it alike.
        let exchange_id = crate::network::openai::request_parse::new_node_exchange_id();
        let mut event = super::request_event(
            exchange_id.clone(),
            endpoint,
            method,
            path,
            body,
            sanitized,
            false,
        );
        event["request_id"] = json!(request_id.as_uuid().to_string());
        event["node_endpoint_id"] = json!(self.node.id().to_string());
        event["emission_boundary"] = json!("http_body_poll");
        event["dispatch_path"] = json!("typed_frontend");
        // A private request's hooks run in its scope here too.
        let scope = crate::network::openai::routing_scope::local_server_scope(headers);
        // And at its tier, which this node named on the loopback hop.
        let tier = crate::mesh::request_tier::InferenceRequestTier::from_headers(
            headers,
            crate::mesh::request_tier::SKIPPY_REQUEST_TIER_HEADER,
        );
        let (session, result) = crate::mesh::with_private_scope(
            scope,
            crate::mesh::request_tier::with_request_tier(
                tier,
                ExchangeSession::begin(&manager, event),
            ),
        )
        .await;
        let caller_is_peer =
            crate::network::openai::routing_scope::is_peer_caller_in_headers(headers);
        if caller_is_peer {
            session.mark_peer_caller();
        }
        let denial = result.error_status().map(|status| match status {
            402 | 403 => policy_denial(
                status,
                result.deny_message(caller_is_peer, "OpenAI plugin policy denied the exchange"),
            ),
            _ => hook_unavailable("required OpenAI plugin admission unavailable"),
        });
        HttpExchangeAdmission {
            observation_id: Some(session.observation_id().to_owned()),
            exchange_id: Some(exchange_id),
            observer: Some(TypedEmission::new(session)),
            denial,
            response_headers: result.headers,
        }
    }
}
pub(super) struct TypedEmission {
    inner: Arc<dyn WireBytesObserver>,
    session: Mutex<Option<ExchangeSession>>,
}
impl TypedEmission {
    pub(super) fn new(session: ExchangeSession) -> Arc<Self> {
        Arc::new(Self {
            inner: session.observer(),
            session: Mutex::new(Some(session)),
        })
    }
}
impl WireBytesObserver for TypedEmission {
    fn execution_outcome(&self, outcome: &str) {
        self.inner.execution_outcome(outcome);
    }

    fn response_headers(&self) -> Vec<(String, String)> {
        self.inner.response_headers()
    }
    fn response_status(&self, status: u16) {
        self.inner.response_status(status);
    }
    fn try_chunk(&self, offset: u64, bytes: &[u8]) -> bool {
        self.inner.try_chunk(offset, bytes)
    }
    fn finish(&self, commitment: WireBytesCommitment) {
        self.inner.finish(commitment);
        if let Some(mut session) = self.session.lock().unwrap().take() {
            let outcome = session.outcome_from_status();
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                runtime.spawn(async move {
                    session.finish(outcome).await;
                });
            }
        }
    }
}

pub(crate) fn compose_node_hooks(node: crate::mesh::Node) -> Arc<dyn InferenceHookPolicy> {
    skippy_inference_api::composite_hooks::CompositeOpenAiHookPolicy::new(vec![
        crate::inference::skippy::MeshAutoHookPolicy::new(node.clone()),
        NodeExchangePolicy::new(node),
    ])
}

/// A plugin deny as the typed frontend's error: 403 when the caller can never
/// pass, 402 when the denying plugin says the caller can satisfy its gate and
/// retry (its `response_headers` carry the terms; the host never reads them).
fn policy_denial(status: u16, message: &str) -> skippy_inference_api::InferenceError {
    let status =
        axum::http::StatusCode::from_u16(status).unwrap_or(axum::http::StatusCode::FORBIDDEN);
    skippy_inference_api::InferenceError::from_kind(
        status,
        skippy_inference_api::InferenceErrorKind::Permission,
        message,
    )
    .with_code("plugin_policy_denied")
}

fn hook_unavailable(message: &str) -> skippy_inference_api::InferenceError {
    skippy_inference_api::InferenceError::from_kind(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        skippy_inference_api::InferenceErrorKind::ServiceUnavailable,
        message,
    )
    .with_code("plugin_hook_unavailable")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::openai::response::{
        LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE, is_local_direct_stream_fallback_error,
        scope_local_direct_stream,
    };
    use crate::plugin::selected_attempt_test_support::attempt_policy_probe;
    use skippy_inference_api::generation::GenerationEventStream;
    use skippy_inference_api::{
        ChatCompletionRequest, HookedInferenceBackend, InferenceBackend, InferenceRequestContext,
        Usage,
    };
    use std::time::{Duration, Instant};

    struct UnreachableBackend;

    #[async_trait]
    impl InferenceBackend for UnreachableBackend {
        async fn models(&self) -> InferenceResult<Vec<skippy_inference_api::ModelObject>> {
            Ok(Vec::new())
        }

        async fn chat_completion(
            &self,
            request: GenerationRequest,
        ) -> InferenceResult<GenerationResponse> {
            Ok(GenerationResponse::new(
                request.model,
                "ok",
                Usage::new(1, 1),
            ))
        }

        async fn chat_completion_stream(
            &self,
            _request: GenerationRequest,
            _context: InferenceRequestContext,
        ) -> InferenceResult<GenerationEventStream> {
            Ok(Box::pin(futures_util::stream::empty()))
        }
    }

    fn sample_request() -> GenerationRequest {
        serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
        .into()
    }

    async fn begin_selected_session(
        manager: &crate::plugin::PluginManager,
        backend_exchange_id: &str,
    ) -> ExchangeSession {
        let (session, _) = ExchangeSession::begin(
            manager,
            crate::plugin::request_event(
                backend_exchange_id.into(),
                "chat_completions",
                "POST",
                "/v1/chat/completions",
                b"{}",
                Default::default(),
                false,
            ),
        )
        .await;
        let mut selected = crate::plugin::request_event(
            backend_exchange_id.into(),
            "chat_completions",
            "POST",
            "/v1/chat/completions",
            b"{}",
            Default::default(),
            false,
        );
        selected["phase"] = json!("backend_selected");
        selected["backend_exchange_id"] = json!(backend_exchange_id);
        selected["attempt"] = json!(0);
        selected["target"] = json!("local");
        manager
            .selected_exchange_phase(session.observation_id(), selected)
            .await;
        session
    }

    #[tokio::test]
    async fn local_direct_stream_fallback_suppresses_spurious_terminal_events() {
        let (probe, _seen) = attempt_policy_probe(None, false).await;
        let node = Box::pin(crate::mesh::Node::new_for_tests(
            crate::mesh::NodeRole::Worker,
        ))
        .await
        .expect("test node");
        node.set_plugin_manager(probe.manager.clone()).await;

        let policy = NodeExchangePolicy::new(node.clone());
        let hooked = HookedInferenceBackend::new(Arc::new(UnreachableBackend), policy.clone());
        let request = sample_request();

        let stream_err = match scope_local_direct_stream(
            hooked.chat_completion_stream(request.clone(), InferenceRequestContext::default()),
        )
        .await
        {
            Ok(_) => panic!("hot-attached exchange hook must trigger fallback sentinel"),
            Err(err) => err,
        };
        assert!(is_local_direct_stream_fallback_error(&stream_err));

        let unary_err = scope_local_direct_stream(hooked.chat_completion(request.clone()))
            .await
            .expect_err("unary hot-attached exchange hook must trigger fallback sentinel");
        assert!(is_local_direct_stream_fallback_error(&unary_err));
        assert!(
            probe.lifecycle.lock().unwrap().is_empty(),
            "pre-commit fallback must not dispatch backend_selected lifecycle callbacks"
        );

        let mut fallback_session = begin_selected_session(&probe.manager, "exch-fallback").await;
        scope_local_direct_stream(policy.on_chat_completion_terminal(
            &request,
            "exch-fallback",
            &ChatCompletionOutcome::Denied {
                status: 503,
                reason: LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE,
            },
        ))
        .await;
        fallback_session.finish("completed").await;

        // Negative control 1: non-sentinel 503 inside local direct stream still records & emits.
        let mut real_503_session = begin_selected_session(&probe.manager, "exch-real-503").await;
        scope_local_direct_stream(policy.on_chat_completion_terminal(
            &request,
            "exch-real-503",
            &ChatCompletionOutcome::Denied {
                status: 503,
                reason: "required OpenAI plugin admission unavailable",
            },
        ))
        .await;
        real_503_session.finish("completed").await;

        // Negative control 2: same sentinel text outside local direct stream is not suppressed.
        let mut outside_session = begin_selected_session(&probe.manager, "exch-outside-503").await;
        policy
            .on_chat_completion_terminal(
                &request,
                "exch-outside-503",
                &ChatCompletionOutcome::Denied {
                    status: 503,
                    reason: LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE,
                },
            )
            .await;
        outside_session.finish("completed").await;

        // Wait deterministically for the three lifecycle terminals and the two
        // negative-control channel broadcasts; FIFO delivery proves neither
        // earlier fallback emitted a spurious Terminal event on openai.exchange.v1.
        let deadline = Instant::now() + Duration::from_secs(2);
        while (probe.terminals.lock().unwrap().len() < 3 || probe.channel.lock().unwrap().len() < 2)
            && Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let terminals = probe.terminals.lock().unwrap().clone();
        assert_eq!(
            terminals.len(),
            3,
            "expected 3 finished sessions: {terminals:?}"
        );
        assert_eq!(
            terminals[0]["execution_outcome"], "completed",
            "fallback sentinel must not record internal_hook_failure: {:?}",
            terminals[0]
        );
        assert_eq!(terminals[1]["execution_outcome"], "internal_hook_failure");
        assert_eq!(terminals[2]["execution_outcome"], "internal_hook_failure");

        let events = probe.channel.lock().unwrap().clone();
        assert_eq!(
            events.len(),
            2,
            "expected only the two non-suppressed terminal events: {events:?}"
        );
        assert_eq!(events[0]["exchange_id"], "exch-real-503");
        assert_eq!(events[0]["phase"], "terminal");
        assert_eq!(events[0]["status"], 503);
        assert_eq!(events[1]["exchange_id"], "exch-outside-503");
        assert_eq!(events[1]["phase"], "terminal");
        assert_eq!(events[1]["status"], 503);

        node.take_plugin_manager().await;
        probe.manager.shutdown().await;
        node.endpoint.close().await;
    }
}
