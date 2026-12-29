//! Exclusive GPU handoff acquisition before forwarding to an `exclusive_gpu` plugin.
use super::*;
use crate::runtime::native_model_lifecycle::ExclusiveGpuHandoffLease;

/// Stable OpenAI error code returned with HTTP 503 when exclusive GPU handoff fails.
pub(in crate::network::openai) const HANDOFF_FAILED_CODE: &str = "plugin_gpu_handoff_failed";

pub(in crate::network::openai) enum PluginGpuHandoffError {
    ClientDisconnected,
    Failed(&'static str),
}

pub(crate) struct PluginGpuHandoffLease {
    _handoff: ExclusiveGpuHandoffLease,
    _active_plugin: Option<crate::plugin::ExclusiveGpuHandoffPluginGuard>,
}

/// Acquire an exclusive GPU handoff lease when `plugin_name` opts into `exclusive_gpu`.
/// Races acquisition against downstream client disconnect so disconnected callers do
/// not evict native models or dial the plugin; any unload already accepted by the
/// control loop remains owned by its detached task until completion.
pub(in crate::network::openai) async fn acquire_for_plugin(
    node: &mesh::Node,
    tcp_stream: &ClientStream,
    plugin_name: &str,
    model_name: Option<&str>,
) -> Result<Option<PluginGpuHandoffLease>, PluginGpuHandoffError> {
    tokio::select! {
        biased;
        disconnected = tcp_stream.wait_for_response_disconnect() => {
            debug_assert!(disconnected);
            tracing::info!(
                plugin = %plugin_name,
                model = model_name.unwrap_or(""),
                "downstream client disconnected while waiting for exclusive_gpu handoff"
            );
            Err(PluginGpuHandoffError::ClientDisconnected)
        }
        result = acquire_lease(node, plugin_name, model_name) => result.map_err(PluginGpuHandoffError::Failed),
    }
}

/// Both transports hold the same lease until the response ends. Each
/// caller races this wait against its own disconnect signal.
pub(crate) async fn acquire_lease(
    node: &mesh::Node,
    plugin_name: &str,
    model_name: Option<&str>,
) -> Result<Option<PluginGpuHandoffLease>, &'static str> {
    if !node.plugin_exclusive_gpu_enabled(plugin_name).await {
        return Ok(None);
    }
    let Some(lifecycle) = node.native_model_lifecycle.get() else {
        return Ok(None);
    };
    let handoff = lifecycle
        .acquire_exclusive_gpu_handoff()
        .await
        .map_err(|error| {
            tracing::warn!(
                plugin = %plugin_name,
                model = model_name.unwrap_or(""),
                %error,
                "exclusive_gpu handoff failed before forwarding to plugin endpoint"
            );
            HANDOFF_FAILED_CODE
        })?;
    let active_plugin = node
        .plugin_manager()
        .await
        .map(|manager| manager.begin_exclusive_gpu_handoff(plugin_name));
    Ok(Some(PluginGpuHandoffLease {
        _handoff: handoff,
        _active_plugin: active_plugin,
    }))
}

/// The handoff for a selected route; a route without a plugin provider takes none.
pub(in crate::network::openai) async fn acquire_for_route(
    node: &mesh::Node,
    tcp_stream: &ClientStream,
    provider: Option<&str>,
    model_name: Option<&str>,
) -> Result<Option<PluginGpuHandoffLease>, PluginGpuHandoffError> {
    match provider {
        Some(plugin_name) => acquire_for_plugin(node, tcp_stream, plugin_name, model_name).await,
        None => Ok(None),
    }
}

impl PluginGpuHandoffError {
    /// Record route selection and an unavailable routed-request outcome when
    /// handoff acquisition fails. Client disconnects stay out of unavailable
    /// request accounting, matching the relay disconnect path.
    pub(in crate::network::openai) fn record_route_accounting(
        &self,
        node: &mesh::Node,
        model: Option<&str>,
        route_metadata: proxy::RouteSelectionMetadata<'_>,
        route_observer: OpenAiRouteObserver<'_>,
    ) {
        if matches!(self, Self::Failed(_)) {
            route_observer.route_selected_with_metadata(
                model,
                route_metadata.provider,
                route_metadata.engine,
            );
            node.record_routed_request(
                model,
                0,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
        }
    }

    /// The outcome a route returns instead of dialing the plugin.
    pub(in crate::network::openai) fn into_outcome(self) -> proxy::RouteDispatchOutcome {
        match self {
            Self::ClientDisconnected => proxy::RouteDispatchOutcome::Dropped("client_disconnected"),
            Self::Failed(reason) => proxy::RouteDispatchOutcome::Failed(reason),
        }
    }
}

pub(in crate::network::openai) fn is_handoff_failure(
    outcome: &proxy::RouteDispatchOutcome,
) -> bool {
    matches!(
        outcome,
        proxy::RouteDispatchOutcome::Failed(HANDOFF_FAILED_CODE)
    )
}

/// HTTP 503 carrying the stable `plugin_gpu_handoff_failed` code.
pub(in crate::network::openai) async fn send_handoff_failed(
    stream: ClientStream,
    model_name: &str,
    observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    Box::pin(proxy::send_503_with_code_observed(
        stream,
        &format!("exclusive GPU handoff failed ({HANDOFF_FAILED_CODE}) for model '{model_name}'"),
        HANDOFF_FAILED_CODE,
        observer,
    ))
    .await
}

/// HTTP 503 when a nested `PluginContext::infer` call from an `exclusive_gpu` plugin
/// would wait on its own GPU handoff to load a local-only on-demand native model.
pub(in crate::network::openai) async fn send_nested_handoff_rejected(
    stream: ClientStream,
    model_name: &str,
    observer: OpenAiRouteObserver<'_>,
) -> std::io::Result<()> {
    Box::pin(proxy::send_503_with_code_observed(
        stream,
        &format!(
            "cannot load local on-demand model '{model_name}' while caller holds an exclusive_gpu handoff"
        ),
        HANDOFF_FAILED_CODE,
        observer,
    ))
    .await
}
