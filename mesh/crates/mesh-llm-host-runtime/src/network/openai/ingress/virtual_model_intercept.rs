//! Requests for a plugin's virtual model: handing them to the owning plugin,
//! and the `openai.exchange.v1` events of the exchange the client asked for.
//! The model calls the plugin makes to answer it are exchanges of their own.
use super::exchange_events::{
    exchange_failure_class, exchange_usage_from_outcome, plugin_route_status,
};
use super::*;
use crate::network::openai::virtual_model::{self, ReplyDigestSink};
use crate::plugin::openai_exchange::{ExchangeFailureClass, OpenAiExchangeChannel};
use crate::plugin::{PluginManager, VirtualModelRoute};

pub(super) enum VirtualModelInterceptResult {
    Handled(proxy::RouteDispatchOutcome),
    NotVirtual(ClientStream),
}

/// The events of one virtual-model exchange. Exists only while some plugin
/// subscribes to the channel, so no other request pays for a digest. Dropping
/// it before [`finish`](Self::finish) publishes a `dropped` terminal: the
/// ingress aborts a turn whose client has gone, and the exchange still ends.
struct AnnouncedExchange {
    plugins: PluginManager,
    exchange_id: String,
    model_id: String,
    request_digest: Option<String>,
    reply: ReplyDigestSink,
    ended: bool,
}

impl AnnouncedExchange {
    async fn begin(
        plugins: &PluginManager,
        request: &mut proxy::BufferedHttpRequest,
        model_id: &str,
    ) -> Option<Self> {
        if !plugins.has_subscriber().await {
            return None;
        }
        request.ensure_body_json();
        let request_digest = request
            .body_json
            .as_ref()
            .and_then(|body| request_body_digest(body, request.body_bytes.as_deref()));
        let exchange = Self {
            plugins: plugins.clone(),
            exchange_id: request.exchange_id(),
            model_id: model_id.to_string(),
            request_digest,
            reply: ReplyDigestSink::default(),
            ended: false,
        };
        plugins
            .publish(&OpenAiExchangeEnvelope::effective(
                exchange.exchange_id.clone(),
                OpenAiExchangeDispatchPath::VirtualModel,
                model_id,
            ))
            .await;
        Some(exchange)
    }

    async fn finish(mut self, outcome: &proxy::RouteDispatchOutcome) {
        // Its own task, so an abort while it publishes cannot lose it.
        if let Some(published) = self.end(outcome) {
            let _ = published.await;
        }
    }

    /// Publish the terminal, once. It carries no serving provenance: this
    /// exchange ran no model itself, its nested exchanges name who served them.
    fn end(
        &mut self,
        outcome: &proxy::RouteDispatchOutcome,
    ) -> Option<tokio::task::JoinHandle<()>> {
        if std::mem::replace(&mut self.ended, true) {
            return None;
        }
        // Absent only while the host itself shuts down.
        let runtime = tokio::runtime::Handle::try_current().ok()?;
        let digests = self.reply.digests();
        // A plugin can answer 200 with an error envelope; the outcome alone
        // calls that a success.
        let failure_class = exchange_failure_class(outcome).or(digests
            .error_body
            .then_some(ExchangeFailureClass::UpstreamError));
        let mut terminal = OpenAiExchangeEnvelope::terminal(
            self.exchange_id.clone(),
            OpenAiExchangeDispatchPath::VirtualModel,
            self.model_id.clone(),
            plugin_route_status(outcome),
        )
        .with_failure_class(failure_class)
        .with_output_digests(digests);
        if let Some(usage) = exchange_usage_from_outcome(outcome) {
            terminal = terminal.with_usage(usage);
        }
        if let Some(digest) = self.request_digest.take() {
            terminal = terminal.with_request_digest(digest);
        }
        let plugins = self.plugins.clone();
        Some(runtime.spawn(async move { plugins.publish(&terminal).await }))
    }
}

impl Drop for AnnouncedExchange {
    fn drop(&mut self) {
        self.end(&proxy::RouteDispatchOutcome::Dropped(
            "virtual_model_turn_abandoned",
        ));
    }
}

/// Dispatch any manifest-declared virtual model through its owning plugin.
pub(super) async fn try_handle_virtual_model_intercept(
    tcp_stream: ClientStream,
    request: &mut proxy::BufferedHttpRequest,
    ctx: &ProxyConnectionContext<'_>,
    decision: &AutoRouteDecision,
    route_observer: OpenAiRouteObserver<'_>,
) -> VirtualModelInterceptResult {
    let Some(model_id) = decision.effective_model.as_deref() else {
        return VirtualModelInterceptResult::NotVirtual(tcp_stream);
    };
    let Some(plugin_manager) = ctx.route.plugin_manager else {
        return VirtualModelInterceptResult::NotVirtual(tcp_stream);
    };
    let Some(route) = plugin_manager
        .virtual_model_for_model(model_id)
        .await
        .ok()
        .flatten()
    else {
        return VirtualModelInterceptResult::NotVirtual(tcp_stream);
    };
    let announced = AnnouncedExchange::begin(plugin_manager, request, model_id).await;
    let outcome = answer_virtual_model(
        tcp_stream,
        request,
        &ctx.route,
        plugin_manager,
        &route,
        model_id,
        decision.required_tokens,
        route_observer,
        announced.as_ref().map(|exchange| &exchange.reply),
    )
    .await;
    if let Some(exchange) = announced {
        exchange.finish(&outcome).await;
    }
    VirtualModelInterceptResult::Handled(outcome)
}

#[allow(clippy::too_many_arguments)]
async fn answer_virtual_model(
    tcp_stream: ClientStream,
    request: &mut proxy::BufferedHttpRequest,
    ctx: &IngressRouteContext<'_>,
    plugin_manager: &PluginManager,
    route: &VirtualModelRoute,
    model_id: &str,
    required_tokens: Option<u32>,
    route_observer: OpenAiRouteObserver<'_>,
    announced: Option<&ReplyDigestSink>,
) -> proxy::RouteDispatchOutcome {
    if let Some(rejection) = trust_policy::unprovable(request, "a virtual model") {
        return trust_policy::answer(tcp_stream, rejection, route_observer).await;
    }
    if mesh_routing_headers_requested(request) {
        return response_outcome(
            409,
            proxy::send_error_observed(
                tcp_stream,
                409,
                "x-mesh-target/x-mesh-exclude are not supported for virtual models",
                route_observer,
            )
            .await,
        );
    }
    request.ensure_body_json();
    let Some(body) = request.body_json.clone() else {
        return response_outcome(
            400,
            proxy::send_400_observed(
                tcp_stream,
                "virtual models require a JSON body",
                route_observer,
            )
            .await,
        );
    };
    let mut candidate_models = callable_models(ctx.targets);
    candidate_models.extend(ctx.node.models_being_served().await);
    candidate_models.extend(ctx.node.serving_models().await);
    if let Ok(inference_models) = plugin_manager.inference_models().await {
        candidate_models.extend(inference_models);
    }
    let outcome = virtual_model::try_handle_virtual_model(
        plugin_manager,
        ctx.node,
        tcp_stream,
        &request.path,
        &request.client_path,
        route,
        model_id,
        body,
        candidate_models,
        required_tokens,
        request.response_adapter,
        request.responses_turn.clone(),
        route_observer,
        request.exchange_observation_id.as_deref(),
        request.exchange_id(),
        request.request_id.as_uuid().to_string(),
        crate::network::openai::routing_scope::is_peer_caller(&request.raw),
        announced,
    )
    .await;
    proxy::release_request_objects(ctx.node, &request.request_object_request_ids).await;
    outcome
}
