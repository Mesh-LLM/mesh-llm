mod core;
mod http1_sink;
#[cfg(test)]
mod ingress_tests;
mod lifecycle;
mod request_parse;
#[cfg(test)]
mod stress_tests;
#[cfg(test)]
mod tests;

use super::common::{RouteAttemptLoggingContext, RouteAttemptResult};
use super::routing::served_model_headers_for_mesh_peer;
use crate::mesh;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use skippy_inference_api::{ChatCompletionRequest, InferenceError, InferenceErrorKind};

tokio::task_local! {
    static IN_LOCAL_DIRECT_STREAM: ();
}

const LOCAL_DIRECT_STREAM_FALLBACK_CODE: &str = "local_direct_stream_fallback";
pub(crate) const LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE: &str =
    "local direct stream requires HTTP exchange fallback";

pub(crate) struct LocalChatInput {
    pub(crate) chat: ChatCompletionRequest,
    pub(crate) obfuscate: bool,
    pub(crate) client_nonce: String,
    pub(crate) nonce_origin: Option<String>,
}

pub(crate) async fn scope_local_direct_stream<F: std::future::Future>(future: F) -> F::Output {
    IN_LOCAL_DIRECT_STREAM.scope((), future).await
}

pub(crate) fn is_in_local_direct_stream() -> bool {
    IN_LOCAL_DIRECT_STREAM.try_with(|()| ()).is_ok()
}

pub(crate) fn local_direct_stream_fallback_error() -> InferenceError {
    InferenceError::from_kind(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        InferenceErrorKind::ServiceUnavailable,
        LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE,
    )
    .with_code(LOCAL_DIRECT_STREAM_FALLBACK_CODE)
}

pub(crate) fn is_local_direct_stream_fallback_error(err: &InferenceError) -> bool {
    err.body().error.code.as_deref() == Some(LOCAL_DIRECT_STREAM_FALLBACK_CODE)
}

pub(super) fn is_eligible_surface(
    tcp_stream: &ClientStream,
    logging: &RouteAttemptLoggingContext<'_>,
) -> bool {
    matches!(
        logging.response_adapter,
        ResponseAdapter::None
            | ResponseAdapter::OpenAiChatCompletionsJson
            | ResponseAdapter::OpenAiChatCompletionsStream
    ) && logging.responses_turn.is_none()
        && logging.receipt_audit.is_none()
        && super::stream_resume::continuation().is_none()
        // Peer requests rely on the HTTP prefill progress headers.
        && !tcp_stream.is_mesh_peer()
        && !tcp_stream.is_anthropic()
        && !tcp_stream.has_exchange_wrappers()
}

struct LocalDirectAdmission {
    port: u16,
    _residency: Option<crate::runtime::native_model_lifecycle::RequestLease>,
    _instance: crate::runtime::InstanceRequestGuard,
}

async fn admit_local_direct_instance(
    node: &mesh::Node,
    port: u16,
    model: Option<&str>,
) -> Option<LocalDirectAdmission> {
    let managed_model = node
        .native_model_lifecycle
        .get()
        .and_then(|service| service.managed_model_for(port, model));
    match node.begin_runtime_instance_request(port).await {
        Ok(Some(instance)) => {
            return Some(LocalDirectAdmission {
                port,
                _residency: None,
                _instance: instance,
            });
        }
        Ok(None) => return None,
        Err(_) => {}
    }

    let (Some(service), Some(managed_model)) = (node.native_model_lifecycle.get(), managed_model)
    else {
        return None;
    };
    let reacquired = Box::pin(
        crate::network::openai::managed_reacquire::reacquire_managed_instance(
            node,
            service,
            &managed_model,
        ),
    )
    .await
    .ok()?;
    let instance = reacquired.instance?;
    Some(LocalDirectAdmission {
        port: reacquired.port,
        _residency: Some(reacquired.lease),
        _instance: instance,
    })
}

/// Route an eligible local `POST /v1/chat/completions` request directly to the
/// in-process [`skippy_inference_api::InferenceBackend`], bypassing the
/// loopback TCP/Axum hop. Returns `None` when the request must fall back to
/// the legacy loopback path.
pub(super) async fn try_route_local_streaming(
    node: &mesh::Node,
    tcp_stream: &mut ClientStream,
    port: u16,
    model: Option<&str>,
    prefetched: &[u8],
    logging: RouteAttemptLoggingContext<'_>,
) -> Option<RouteAttemptResult> {
    if !is_eligible_surface(tcp_stream, &logging) {
        return None;
    }
    let input = request_parse::parse_http1_chat_request(prefetched, model)?;

    let private_scope = mesh::current_private_scope();
    let private = private_scope.is_some();
    if let Some(scope) = &private_scope
        && !node.local_in_private_scope(scope)
    {
        return Some(RouteAttemptResult::RetryableUnavailable);
    }

    let admission = admit_local_direct_instance(node, port, model).await?;
    let active_port = admission.port;
    let target_model = model.unwrap_or(input.chat.model.as_str());
    let backend = node
        .native_backend_for_port(target_model, active_port)
        .await?;
    if let Some(policy) = backend.http_exchange_policy()
        && policy.is_enabled().await
    {
        return None;
    }
    let _admission = admission;
    let _inflight = node.begin_inflight_request();

    let served_model =
        served_model_headers_for_mesh_peer(node, tcp_stream, model, active_port).await;
    let sink = http1_sink::Http1SseSink::new(tcp_stream);
    core::execute_local_chat_turn(
        backend,
        sink,
        input,
        core::LocalTurnMeta {
            model,
            private,
            request_id: logging.request_id,
            response_adapter: logging.response_adapter,
            served_by: logging.served_by,
            served_model: served_model.as_ref(),
            retry_policy: logging.retry_policy,
            route_observer: logging.route_observer,
        },
    )
    .await
}
