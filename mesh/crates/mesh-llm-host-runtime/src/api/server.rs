use super::{
    MeshApi,
    access::{RouteAccess, is_trusted_local_request, request_host, request_origin, route_access},
    assets::{respond_console_asset, respond_console_index},
    http::{http_body_text, respond_error},
    routes::dispatch_request,
};
use crate::{
    inference::election,
    network::{local_listener::bind_ipv6_loopback, proxy},
};
use std::{task::Poll, time::Duration};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::watch,
    task::JoinSet,
};

/// Time between two release checks of a node that stays up.
const RELEASE_CHECK_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
/// Time before the first retry of a check that got no answer, as when the node
/// starts before the network is up. It doubles up to the interval.
const RELEASE_CHECK_FIRST_RETRY: Duration = Duration::from_secs(5 * 60);

// ── Server ──

pub(crate) async fn start_with_listener(
    port: u16,
    state: MeshApi,
    target_rx: watch::Receiver<election::InferenceTarget>,
    listen_all: bool,
    headless: bool,
    existing_listeners: Vec<TcpListener>,
) {
    state.set_headless(headless).await;
    spawn_target_watcher(state.clone(), target_rx);
    spawn_peer_watcher(state.clone()).await;
    spawn_inflight_watcher(state.clone()).await;
    let _release_checks = spawn_latest_version_checks(state.clone());

    let Some(listeners) = bind_management_listeners(port, listen_all, existing_listeners).await
    else {
        return;
    };
    {
        let mut inner = state.inner.lock().await;
        inner.listeners_ready = true;
    }
    let management_url = management_url(&listeners[0], port);
    tracing::info!("Management API on {management_url}");

    let mut turn = 0;
    loop {
        let Ok((stream, _)) = accept_any(&listeners, &mut turn).await else {
            continue;
        };
        let state = state.clone();
        tokio::spawn(async move {
            if let Err(e) = Box::pin(handle_request(stream, &state)).await {
                tracing::debug!("API connection error: {e}");
            }
        });
    }
}

fn spawn_target_watcher(state: MeshApi, mut target_rx: watch::Receiver<election::InferenceTarget>) {
    tokio::spawn(async move {
        loop {
            if target_rx.changed().await.is_err() {
                break;
            }
            let target = { target_rx.borrow().clone() };
            apply_inference_target(&state, target).await;
        }
    });
}

async fn apply_inference_target(state: &MeshApi, target: election::InferenceTarget) {
    match target {
        election::InferenceTarget::Local(port) => state.set_llama_port(Some(port)).await,
        election::InferenceTarget::Remote(_) => mark_remote_llama_ready(state).await,
        election::InferenceTarget::None => state.set_llama_port(None).await,
    }
}

async fn mark_remote_llama_ready(state: &MeshApi) {
    let mut inner = state.inner.lock().await;
    inner.llama_ready = true;
    inner.llama_port = None;
    inner
        .runtime_data_producer
        .publish_runtime_status(|runtime_status| {
            let mut changed = false;
            if !runtime_status.llama_ready {
                runtime_status.llama_ready = true;
                changed = true;
            }
            if runtime_status.llama_port.is_some() {
                runtime_status.llama_port = None;
                changed = true;
            }
            changed
        });
}

async fn spawn_peer_watcher(state: MeshApi) {
    let mut peer_rx = {
        let inner = state.inner.lock().await;
        inner.node.peer_change_rx.clone()
    };
    tokio::spawn(async move {
        loop {
            if peer_rx.changed().await.is_err() {
                break;
            }
            state.push_status().await;
        }
    });
}

async fn spawn_inflight_watcher(state: MeshApi) {
    let mut inflight_rx = {
        let inner = state.inner.lock().await;
        inner.node.inflight_change_rx()
    };
    tokio::spawn(async move {
        loop {
            if inflight_rx.changed().await.is_err() {
                break;
            }
            state.push_status().await;
        }
    });
}

/// The checks stop when the returned set is dropped, so they end with the
/// console server that holds it.
fn spawn_latest_version_checks(state: MeshApi) -> JoinSet<()> {
    let mut checks = JoinSet::new();
    checks.spawn(watch_latest_version(
        state,
        crate::system::autoupdate::latest_release_version,
    ));
    checks
}

/// Runs `fetch` at once, then every [`RELEASE_CHECK_INTERVAL`], and sooner
/// after a check that got no answer. Shows a newer release in the console.
/// Does nothing when `updates.check` turns the checks off.
pub(super) async fn watch_latest_version<F, Fut>(state: MeshApi, fetch: F)
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Option<String>>,
{
    if !state.inner.lock().await.update_check {
        return;
    }
    let mut retry = RELEASE_CHECK_FIRST_RETRY;
    loop {
        let wait = match fetch().await {
            Some(latest) => {
                record_latest_version(&state, latest).await;
                retry = RELEASE_CHECK_FIRST_RETRY;
                RELEASE_CHECK_INTERVAL
            }
            None => {
                let wait = retry;
                retry = (retry * 2).min(RELEASE_CHECK_INTERVAL);
                wait
            }
        };
        tokio::time::sleep(wait).await;
    }
}

async fn record_latest_version(state: &MeshApi, latest: String) {
    if !crate::system::autoupdate::version_newer(&latest, crate::VERSION) {
        return;
    }
    {
        let mut inner = state.inner.lock().await;
        if inner.latest_version.as_ref() == Some(&latest) {
            return;
        }
        inner.latest_version = Some(latest);
    }
    state.push_status().await;
}

async fn bind_management_listeners(
    port: u16,
    listen_all: bool,
    existing_listeners: Vec<TcpListener>,
) -> Option<Vec<TcpListener>> {
    if !existing_listeners.is_empty() {
        return Some(existing_listeners);
    }
    let addr = if listen_all { "0.0.0.0" } else { "127.0.0.1" };
    match crate::network::exclusive_listener::bind_exclusive_tcp_listener(&format!("{addr}:{port}"))
        .await
    {
        Ok(listener) => Some(with_ipv6_loopback(listener).await),
        Err(e) => {
            tracing::error!("Management API: failed to bind :{port}: {e}");
            None
        }
    }
}

/// `listener`, then the `[::1]` one beside it where `localhost` needs it.
pub(crate) async fn with_ipv6_loopback(listener: TcpListener) -> Vec<TcpListener> {
    let ipv6_loopback = match listener.local_addr() {
        Ok(addr) => bind_ipv6_loopback(addr.port()).await,
        Err(_) => None,
    };
    std::iter::once(listener).chain(ipv6_loopback).collect()
}

/// The next connection on any of `listeners`. `turn` names the listener asked
/// first and moves past the one that answered, so a busy listener cannot keep
/// the others waiting.
pub(crate) async fn accept_any(
    listeners: &[TcpListener],
    turn: &mut usize,
) -> std::io::Result<(TcpStream, std::net::SocketAddr)> {
    std::future::poll_fn(|cx| {
        poll_in_turn(listeners.len(), turn, |index| {
            listeners[index].poll_accept(cx)
        })
    })
    .await
}

/// Polls `count` sources once each, starting at `turn`, and moves `turn` past
/// the first that is ready.
fn poll_in_turn<T>(
    count: usize,
    turn: &mut usize,
    mut poll: impl FnMut(usize) -> Poll<T>,
) -> Poll<T> {
    for offset in 0..count {
        let index = (*turn + offset) % count;
        if let Poll::Ready(ready) = poll(index) {
            *turn = index + 1;
            return Poll::Ready(ready);
        }
    }
    Poll::Pending
}

fn management_url(listener: &TcpListener, port: u16) -> String {
    listener
        .local_addr()
        .map(|addr| format!("http://{addr}"))
        .unwrap_or_else(|err| {
            tracing::warn!("Management API: failed to read listener address: {err}");
            format!("http://localhost:{port}")
        })
}

// ── Request dispatch ──

pub(crate) fn is_console_index_route(path: &str) -> bool {
    matches!(
        path,
        "/" | "/dashboard"
            | "/dashboard/"
            | "/logs"
            | "/logs/"
            | "/chat"
            | "/chat/"
            | "/configuration"
            | "/configuration/"
            | "/plugins"
            | "/__playground"
            | "/__meshviz-perf"
    ) || path.starts_with("/chat/")
        || path.starts_with("/configuration/")
        || path.starts_with("/logs/")
        || path.starts_with("/plugins/")
}

pub(crate) fn is_console_asset_route(path: &str) -> bool {
    // A plugin's document, whatever its extension.
    if path.starts_with("/.well-known/") {
        return false;
    }
    path.starts_with("/assets/")
        || matches!(path.rsplit('.').next(), Some("png" | "ico" | "webmanifest"))
        || (path.ends_with(".json") && !path.starts_with("/api/"))
}

pub(crate) fn is_ui_only_route(path: &str) -> bool {
    is_console_index_route(path) || is_console_asset_route(path)
}

pub(crate) async fn handle_request(mut stream: TcpStream, state: &MeshApi) -> anyhow::Result<()> {
    let source_addr = stream.peer_addr().ok();
    let Some(request) = read_management_request(&mut stream).await? else {
        return Ok(());
    };
    let req = String::from_utf8_lossy(&request.raw);
    let method = request.method.as_str();
    let path = request.path.as_str();
    let path_only = path.split('?').next().unwrap_or(path);
    let body = http_body_text(&request.raw);
    if state.capture_node.swarm_capture_enabled() {
        state
            .capture_node
            .capture_http_request(crate::mesh::HttpCaptureEvent {
                event: "management_http_request",
                source_addr,
                method,
                path,
                body_len_bytes: request.body_len_bytes,
                model_name: request.model_name.as_deref(),
                completion_tokens: request.completion_tokens,
                stream: request.stream,
            });
    }

    let dispatch = dispatch_management_request(
        &mut stream,
        state,
        source_addr,
        method,
        path,
        path_only,
        body,
        req.as_ref(),
        &request.raw,
    );
    if super::management_lifecycle::eligible_management_route(method, path_only) {
        let request_id = super::management_lifecycle::request_id_from_raw(&request.raw);
        if let Some(lifecycle) = crate::logging_runtime_state().and_then(|state| {
            state.register_management_request(
                request_id,
                super::management_lifecycle::method_route_label(method, path_only),
                source_addr,
            )
        }) {
            return super::management_lifecycle::scope(lifecycle, dispatch).await;
        }
    }
    dispatch.await
}

/// Applies the caller-trust, media-type and owner-credential gates that every
/// management request must clear before it reaches routing.
///
/// `Ok(Some(trusted_local))` admits the request. `Ok(None)` means a response was
/// already written and the caller must stop.
async fn admit_management_request(
    stream: &mut TcpStream,
    state: &MeshApi,
    source_addr: Option<std::net::SocketAddr>,
    method: &str,
    path_only: &str,
    raw_request: &[u8],
) -> anyhow::Result<Option<bool>> {
    let trusted_local_request = match (request_origin(raw_request), request_host(raw_request)) {
        (Ok(origin), Ok(host)) => is_trusted_local_request(source_addr, origin, host),
        _ => false,
    };
    let access = route_access(method, path_only);
    if matches!(access, RouteAccess::Local | RouteAccess::LocalOwner) && !trusted_local_request {
        if path_only == "/api/logs/events" {
            super::routes::logs::LogsError::Forbidden
                .write(stream)
                .await?;
        } else {
            respond_error(
                stream,
                403,
                "This management route requires a trusted local caller",
            )
            .await?;
        }
        return Ok(None);
    }

    // A destructive cache mutation must arrive as JSON. That media type is the
    // one a cross-origin page cannot send without a CORS preflight, which the
    // management listener never answers.
    if super::access::requires_json_content_type(method, path_only)
        && !super::access::request_content_type_is_json(raw_request).unwrap_or(false)
    {
        respond_error(stream, 415, "Content-Type must be application/json").await?;
        return Ok(None);
    }

    if access == RouteAccess::LocalOwner
        && !super::owner_control_token::owner_control_request_is_authorized(
            stream,
            state,
            raw_request,
        )
        .await
    {
        respond_error(stream, 401, "owner control credential required").await?;
        return Ok(None);
    }

    Ok(Some(trusted_local_request))
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_management_request(
    stream: &mut TcpStream,
    state: &MeshApi,
    source_addr: Option<std::net::SocketAddr>,
    method: &str,
    path: &str,
    path_only: &str,
    body: &str,
    req: &str,
    raw_request: &[u8],
) -> anyhow::Result<()> {
    if method == "GET" && state.is_headless().await && is_ui_only_route(path_only) {
        respond_error(stream, 404, "Not found").await?;
        return Ok(());
    }

    let Some(trusted_local_request) =
        admit_management_request(stream, state, source_addr, method, path_only, raw_request)
            .await?
    else {
        return Ok(());
    };

    match (method, path_only) {
        ("GET", p) if is_console_index_route(p) => {
            if !respond_console_index(stream).await? {
                respond_error(stream, 500, "Dashboard bundle missing").await?;
            }
        }

        // ── Frontend static assets (bundled UI dist) ──
        ("GET", p) if is_console_asset_route(p) => {
            if !respond_console_asset(stream, p).await? {
                respond_error(stream, 404, "Not found").await?;
            }
        }

        _ => {
            if !dispatch_request(
                stream,
                state,
                method,
                path,
                path_only,
                body,
                req,
                raw_request,
                super::routes::chat::CallerTrust::from_trusted_local(trusted_local_request),
            )
            .await?
            {
                respond_error(stream, 404, "Not found").await?;
            }
        }
    }
    Ok(())
}

async fn read_management_request(
    stream: &mut TcpStream,
) -> anyhow::Result<Option<proxy::BufferedHttpRequest>> {
    match tokio::time::timeout(
        std::time::Duration::from_secs(5),
        proxy::read_http_request(stream),
    )
    .await
    {
        Ok(Ok(request)) => Ok(Some(request)),
        Ok(Err(e)) => Err(e),
        Err(_) => Ok(None), // read timeout — health check probe, just close
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_source_does_not_keep_the_others_waiting() {
        let mut turn = 0;
        let served: Vec<_> = (0..4)
            .map(|_| poll_in_turn(2, &mut turn, Poll::Ready))
            .collect();
        assert_eq!(served, [0, 1, 0, 1].map(Poll::Ready));
    }

    #[test]
    fn a_source_that_is_not_ready_is_passed_over() {
        let mut turn = 0;
        let only_second = |index| match index {
            1 => Poll::Ready(index),
            _ => Poll::Pending,
        };
        assert_eq!(poll_in_turn(2, &mut turn, only_second), Poll::Ready(1));
        assert_eq!(poll_in_turn(2, &mut turn, only_second), Poll::Ready(1));
    }
}
