//! HTTP proxy plumbing — request parsing, model routing, response helpers.
//!
//! Used by the API proxy (port 9337), bootstrap proxy, and passive mode.
//! All inference traffic flows through these functions.

use crate::inference::election;
use crate::logging::{
    CallerPathType, OpenAiLifecycleAttachment, OpenAiRouteAttempt, OpenAiRouteObserver,
    ProxyAttemptFinish,
};
use crate::mesh;
use crate::network::affinity::{
    AffinityRouter, PreparedTargets, TargetSelection, prepare_remote_targets_for_request,
};
use crate::network::openai::auto_route;
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::response_quality::ResponseQualityFailure;
use crate::network::openai::workload_routing;
use crate::network::router;
use std::time::{Duration, Instant};

pub(crate) use super::context_budget::request_context_budget;
pub use super::request_normalize::{ResponseAdapter, release_request_objects};
pub(crate) use super::request_parse::read_http_request_with_plugin_manager_with_context;
pub use super::request_parse::{
    BufferedHttpRequest, inject_skippy_hooks_flag, is_legacy_lifecycle_path, read_http_request,
    rewrite_model_field, rewrite_public_model_alias,
};
pub(crate) use super::response::{
    PeerServedModelSink, ServedByNodeIdSink, append_safe_header, is_valid_header_name,
    send_400_observed, send_409_observed, send_503_observed, send_503_with_code_observed,
    send_error_observed, send_json_with_status_and_headers_observed, send_model_not_ready_observed,
    send_plugin_denial_observed, send_route_not_found_observed,
};

use super::response::{
    CacheCostObservation, ResponseRetryPolicy, RouteAttemptLoggingContext, RouteAttemptResult,
    attempt_outcome_for_result, attempt_report_for_result, completion_tokens_for_result,
    request_outcome_for_status, request_service_for_target, route_attempt_result_label,
    route_http_endpoint_attempt, route_local_attempt, route_remote_attempt,
    target_health_outcome_for_attempt,
};
#[cfg(test)]
use super::routing_rank::order_remote_hosts_by_context;
use super::routing_rank::{
    cached_auto_model_satisfies_media_requirements, move_target_first, rank_remote_hosts_by_context,
};
use crate::network::router::PlacementWeight;
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_events::logging::identifiers::RequestId;

const REMOTE_UNCOMMITTED_RETRIES: usize = 1;

#[path = "transport_mesh_route_trust.rs"]
mod mesh_route_trust;
#[path = "transport_route_model.rs"]
mod route_model;
pub(crate) use route_model::RouteModelRequestContext;
#[cfg(test)]
pub(crate) use route_model::finalize_route_model_result;
pub use route_model::route_model_request;

/// Response result returned to the ingress boundary. Unlike the historical
/// boolean, this preserves the downstream HTTP status and distinguishes a
/// transport failure from a client disconnect.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RouteDispatchOutcome {
    /// A plugin denied the exchange and the client was told so. The status
    /// is the one the denying plugin chose: 403 (never) or 402 (its gate can
    /// be satisfied and the request retried).
    PolicyDenied {
        status_code: u16,
    },
    RequiredHookFailed,
    Responded(u16),
    RespondedWithUsage {
        status_code: u16,
        usage: TokenUsage,
        /// Digests over the REAL served response body (response / tool_calls
        /// / reasoning), lifted from [`RouteAttemptResult::Delivered`]'s own
        /// field of the same name. `Copy` (raw sha-256 bytes) so this outcome
        /// stays `Copy`. Default (all-`None`) wherever no such body was
        /// captured or assembled, so the terminal event simply omits those
        /// digests rather than fabricating any.
        output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests,
    },
    /// A response body was written whose digests the host captured, but the
    /// backend reported no `usage` for it. Digests do not depend on `usage`:
    /// a JSON error body, or a served body from any backend that omits the
    /// OpenAI `usage` object, still digests — and would otherwise be silently
    /// dropped at the `usage.map_or` boundary that builds these outcomes.
    RespondedWithDigests {
        status_code: u16,
        output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests,
    },
    Failed(&'static str),
    FailedWithStatus {
        status_code: u16,
        reason: &'static str,
    },
    Dropped(&'static str),
}

/// The dispatch outcome for a [`RouteAttemptResult::Delivered`] attempt: the
/// backend's `usage` when it reported any, and the captured response digests
/// whenever the body was digestsable — the two are independent, so a delivered
/// body that carried no `usage` still reports its digests.
pub(super) fn delivered_outcome(
    status_code: u16,
    usage: Option<TokenUsage>,
    output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests,
) -> RouteDispatchOutcome {
    match usage {
        Some(usage) => RouteDispatchOutcome::RespondedWithUsage {
            status_code,
            usage,
            output_digests,
        },
        None if output_digests.has_any() => RouteDispatchOutcome::RespondedWithDigests {
            status_code,
            output_digests,
        },
        None => RouteDispatchOutcome::Responded(status_code),
    }
}

pub(super) fn record_virtual_model_stream_lifecycle(
    observer: OpenAiRouteObserver<'_>,
    model_id: &str,
    adapter: ResponseAdapter,
    outcome: RouteDispatchOutcome,
) {
    if !matches!(
        adapter,
        ResponseAdapter::OpenAiChatCompletionsStream
            | ResponseAdapter::OpenAiResponsesStream
            | ResponseAdapter::AnthropicMessagesStream
    ) {
        return;
    }
    observer.stream_started(Some(model_id));
    match outcome {
        RouteDispatchOutcome::RespondedWithUsage {
            status_code: 200..=299,
            usage,
            ..
        } => observer.stream_completed(Some(usage)),
        RouteDispatchOutcome::Responded(200..=299)
        | RouteDispatchOutcome::RespondedWithDigests {
            status_code: 200..=299,
            ..
        } => observer.stream_completed(None),
        RouteDispatchOutcome::PolicyDenied { .. }
        | RouteDispatchOutcome::RequiredHookFailed
        | RouteDispatchOutcome::Failed(_)
        | RouteDispatchOutcome::FailedWithStatus { .. }
        | RouteDispatchOutcome::Responded(_)
        | RouteDispatchOutcome::RespondedWithDigests { .. }
        | RouteDispatchOutcome::RespondedWithUsage { .. }
        | RouteDispatchOutcome::Dropped(_) => observer.stream_error("virtual_model_stream_failed"),
    }
}

impl RouteDispatchOutcome {
    /// The outcome of an admission rejection the client has already been sent:
    /// a plugin deny (402 or 403) is `PolicyDenied`; anything else the host
    /// synthesised because a required hook was unavailable.
    pub(crate) const fn admission_rejected(status_code: u16) -> Self {
        match status_code {
            402 | 403 => Self::PolicyDenied { status_code },
            _ => Self::RequiredHookFailed,
        }
    }

    pub(crate) const fn response_written(self) -> bool {
        matches!(
            self,
            Self::Responded(_)
                | Self::PolicyDenied { .. }
                | Self::RequiredHookFailed
                | Self::RespondedWithUsage { .. }
                | Self::RespondedWithDigests { .. }
        )
    }

    pub(crate) fn terminal_outcome(self) -> crate::logging::TerminalOutcome {
        match self {
            Self::PolicyDenied { status_code } => {
                crate::logging::TerminalOutcome::RejectedWithStatus {
                    reason: Some("plugin_policy_denied".into()),
                    status_code,
                }
            }
            Self::RequiredHookFailed => crate::logging::TerminalOutcome::FailedWithStatus {
                error: "plugin_hook_unavailable".into(),
                status_code: 503,
            },
            Self::Responded(status @ 200..=299) => {
                crate::logging::TerminalOutcome::CompletedWithStatus(status)
            }
            Self::RespondedWithUsage {
                status_code, usage, ..
            } => match status_code {
                200..=299 => {
                    crate::logging::TerminalOutcome::CompletedWithUsage { status_code, usage }
                }
                400..=499 => crate::logging::TerminalOutcome::RejectedWithStatus {
                    reason: Some(format!("http_status_{status_code}")),
                    status_code,
                },
                _ => crate::logging::TerminalOutcome::FailedWithStatus {
                    error: format!("http_status_{status_code}"),
                    status_code,
                },
            },
            Self::Responded(status @ 400..=499) => {
                crate::logging::TerminalOutcome::RejectedWithStatus {
                    reason: Some(format!("http_status_{status}")),
                    status_code: status,
                }
            }
            Self::Responded(status) => crate::logging::TerminalOutcome::FailedWithStatus {
                error: format!("http_status_{status}"),
                status_code: status,
            },
            // Same classification as `Responded`: this variant exists only to
            // carry digests, which the terminal outcome does not report.
            Self::RespondedWithDigests { status_code, .. } => {
                Self::Responded(status_code).terminal_outcome()
            }
            Self::Failed(reason) => crate::logging::TerminalOutcome::Failed(reason.into()),
            Self::FailedWithStatus {
                status_code,
                reason,
            } => crate::logging::TerminalOutcome::FailedWithStatus {
                error: reason.into(),
                status_code,
            },
            Self::Dropped(reason) => crate::logging::TerminalOutcome::Dropped(Some(reason.into())),
        }
    }
}

fn response_outcome(status_code: u16, result: std::io::Result<()>) -> RouteDispatchOutcome {
    match result {
        Ok(()) => RouteDispatchOutcome::Responded(status_code),
        Err(_) => RouteDispatchOutcome::Dropped("response_write_failed"),
    }
}

const LEGACY_LIFECYCLE_ROUTE_MESSAGE: &str =
    "model lifecycle routes moved to the trusted local management API at :3131/api/runtime/models";

pub(crate) async fn reject_legacy_lifecycle_request(
    tcp_stream: ClientStream,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteDispatchOutcome {
    response_outcome(
        410,
        send_error_observed(
            tcp_stream,
            410,
            LEGACY_LIFECYCLE_ROUTE_MESSAGE,
            route_observer,
        )
        .await,
    )
}

enum AutoModelResolution {
    Model(Option<String>),
    UnsupportedMedia,
    UnsupportedWorkload,
}

enum MeshTargetResolution {
    Hosts(Vec<iroh::EndpointId>),
    ModelUnavailable(String),
    NoHostsAvailable,
}

struct MeshRequestPlan {
    effective_model: Option<String>,
    auto_session_key: Option<u64>,
    target_hosts: Vec<iroh::EndpointId>,
    /// Hosts that might be too small for the inline media, tried last.
    media_fallback: Vec<iroh::EndpointId>,
    /// Leading run of `target_hosts` whose throughput rank ties with the best
    /// one; reservation spreading is confined to this run.
    equivalent_hosts: usize,
    /// Capacity and RTT per host for the two-choice pick of new sessions.
    placements: std::collections::HashMap<iroh::EndpointId, PlacementWeight>,
    /// Hosts that accept work only as spillover capacity.
    deprioritized: std::collections::HashSet<iroh::EndpointId>,
    affinity_applied: bool,
}

enum MeshRequestFailure {
    UnsupportedMedia,
    UnsupportedWorkload,
    ModelUnavailable(String),
    NoHostsAvailable,
    /// No host may serve the request under its trust policy.
    TrustPolicy(crate::network::request_trust::Unsatisfied),
}

struct MeshAttemptState {
    route_started: Instant,
    attempts: usize,
    last_retryable: bool,
    refreshed: bool,
    /// Prompt bytes of the request body, to learn the model's bytes per token
    /// from the reply's `usage.prompt_tokens`.
    prompt_bytes: Option<usize>,
    /// The request's trust policy refused a host when its turn came.
    refused_by_trust_policy: bool,
}

enum MeshAttemptDisposition {
    Continue,
    Return(RouteAttemptResult),
}

enum MeshRouteResult {
    Exhausted(ClientStream),
    /// No host was contacted: none still qualified under the request's
    /// trust policy when its turn came.
    RefusedByTrustPolicy(ClientStream),
    Finished(RouteAttemptResult),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RouteSelectionMetadata<'a> {
    pub(crate) provider: Option<&'a str>,
    pub(crate) engine: Option<&'a str>,
    pub(crate) observe_local_inference: bool,
}

fn capture_path_for_request(request: &BufferedHttpRequest) -> &str {
    &request.client_path
}

fn attach_request_logging(
    request: &mut BufferedHttpRequest,
    source_addr: Option<std::net::SocketAddr>,
) -> OpenAiLifecycleAttachment {
    let caller_addr = source_addr.map(|addr| addr.to_string());
    let metadata =
        crate::logging::RequestSummaryMetadata::from_openai_ingress_path(&request.client_path)
            .with_source(Some("mesh_forwarded"))
            .with_method(Some(&request.method))
            .with_caller_identity(
                None,
                caller_addr.as_deref(),
                caller_addr.as_ref().map(|_| CallerPathType::LocalHttp),
            );
    let lifecycle = crate::logging_runtime_state()
        .map(|state| state.openai_ingress_attachment(request.request_id, metadata))
        .unwrap_or_else(OpenAiLifecycleAttachment::unowned);
    if lifecycle.owns_parent() {
        request.mark_raw_lifecycle_owned();
        if let Some(body) = request.body_bytes.as_deref() {
            lifecycle.capture_request_body(body, request.artifact_request_media_kind());
        }
    }
    lifecycle
}

/// Records the request read at this ingress when swarm capture is on.
fn capture_ingress_request(
    node: &mesh::Node,
    request: &BufferedHttpRequest,
    source_addr: Option<std::net::SocketAddr>,
) {
    if node.swarm_capture_enabled() {
        node.capture_http_request(crate::mesh::HttpCaptureEvent {
            event: "openai_ingress_http_request",
            source_addr,
            method: &request.method,
            path: capture_path_for_request(request),
            body_len_bytes: request.body_len_bytes,
            model_name: request.model_name.as_deref(),
            completion_tokens: request.completion_tokens,
            stream: request.stream,
        });
    }
}

async fn handle_mesh_control_request(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    request: &BufferedHttpRequest,
    lifecycle: &mut OpenAiLifecycleAttachment,
) -> Option<ClientStream> {
    if is_legacy_lifecycle_path(&request.path) {
        let outcome = reject_legacy_lifecycle_request(tcp_stream, lifecycle.route_observer()).await;
        lifecycle.terminal(outcome.terminal_outcome());
        release_request_objects(node, &request.request_object_request_ids).await;
        return None;
    }

    if super::model_discovery::is_request(&request.method, &request.path) {
        let outcome =
            super::model_discovery::respond(tcp_stream, node, request, lifecycle.route_observer())
                .await;
        lifecycle.terminal(outcome.terminal_outcome());
        return None;
    }

    if !super::workload_routing::is_openai_ingress_backend_path(
        &request.method,
        &request.client_path,
    ) {
        let outcome = response_outcome(
            404,
            send_route_not_found_observed(
                tcp_stream,
                "route not found on OpenAI ingress",
                lifecycle.route_observer(),
            )
            .await,
        );
        lifecycle.terminal(outcome.terminal_outcome());
        release_request_objects(node, &request.request_object_request_ids).await;
        return None;
    }

    Some(tcp_stream)
}

// ── Model-aware tunnel routing ──

/// Private routing is decided by the full ingress; the bootstrap path never
/// scopes, so it refuses a private request instead of routing it to whichever
/// host it finds. Returns the stream back when the request is not private.
async fn refuse_private_at_bootstrap(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    request: &mut BufferedHttpRequest,
) -> Option<ClientStream> {
    let (status, message) = match super::routing_scope::resolve(node, request).await {
        Ok(None) => return Some(tcp_stream),
        Ok(Some(_)) => (
            503,
            "private routing is not available until this node finishes starting".to_string(),
        ),
        Err(rejection) => (rejection.status, rejection.message),
    };
    release_request_objects(node, &request.request_object_request_ids).await;
    let _ = super::response::send_error(tcp_stream, status, &message).await;
    None
}

/// The common request-handling path used by idle proxy, passive proxy, and bootstrap proxy.
///
/// Peeks at the HTTP request, handles `/v1/models`, resolves the target host
/// by model name (or falls back to any host), and tunnels the request via QUIC.
///
/// Set `track_demand` to record requests for demand-based rebalancing.
pub async fn handle_mesh_request(
    node: mesh::Node,
    tcp_stream: ClientStream,
    track_demand: bool,
    affinity: AffinityRouter,
) {
    let mut tcp_stream = tcp_stream;
    let source_addr = tcp_stream.peer_addr().ok();
    let plugin_manager = node.plugin_manager().await;
    let request = match read_http_request_with_plugin_manager_with_context(
        &mut tcp_stream,
        plugin_manager.as_ref(),
        super::request_parse::RequestTransforms::Apply,
        affinity.response_store(),
    )
    .await
    {
        Ok(v) => v,
        Err(err) => {
            let _ = super::parse_failure::send_read_failure(tcp_stream, &err).await;
            return;
        }
    };
    // Every client of this port is local; one may lower its own request.
    let tier = crate::mesh::request_tier::claimed_request_tier(&request.raw);
    crate::mesh::request_tier::with_request_tier(
        tier,
        Box::pin(serve_mesh_request(
            node,
            tcp_stream,
            request,
            source_addr,
            track_demand,
            affinity,
        )),
    )
    .await;
}

/// Serve a request read by [`handle_mesh_request`], at the tier in scope.
async fn serve_mesh_request(
    node: mesh::Node,
    tcp_stream: ClientStream,
    mut request: BufferedHttpRequest,
    source_addr: Option<std::net::SocketAddr>,
    track_demand: bool,
    affinity: AffinityRouter,
) {
    let Some(tcp_stream) = refuse_private_at_bootstrap(&node, tcp_stream, &mut request).await
    else {
        return;
    };
    if super::ingress::responses_websocket::is_upgrade(&request) {
        let _ = super::response::send_503(
            tcp_stream,
            "Responses WebSocket ingress is unavailable while the Mesh proxy is starting",
        )
        .await;
        return;
    }
    // The one trust policy decision of the request. This proxy serves every
    // request through a peer, so the decision comes before anything else.
    let trust_decided = super::trust_policy::decide(&node, &mut request, false).await;
    // The parsed host ingress owns the parent. Downstream route code receives
    // only the attachment's metadata observer and cannot terminalize it.
    let mut lifecycle = attach_request_logging(&mut request, source_addr);
    if let Err(rejection) = trust_decided {
        super::trust_policy::reject_and_finish(&node, tcp_stream, &request, rejection, lifecycle)
            .await;
        return;
    }
    capture_ingress_request(&node, &request, source_addr);

    let Some(tcp_stream) =
        handle_mesh_control_request(&node, tcp_stream, &request, &mut lifecycle).await
    else {
        return;
    };
    if let Some(rejection) = super::trust_policy::uncovered(&request) {
        super::trust_policy::reject_and_finish(&node, tcp_stream, &request, rejection, lifecycle)
            .await;
        return;
    }

    // Manifest-declared virtual models run through their owning plugin.
    // Tokenization remains a direct capability RPC. A plugin's own nested
    // single-model call (one-use capability) must not re-enter the plugin;
    // the bootstrap proxy serves the same port before the full API proxy.
    let nested_single_model = super::nested_inference::consume(request.request_id);
    let tcp_stream = if nested_single_model {
        Ok(tcp_stream)
    } else {
        super::virtual_model::route_virtual_model_or_passthrough(
            &node,
            tcp_stream,
            &mut request,
            lifecycle.route_observer(),
        )
        .await
    };
    let tcp_stream = match tcp_stream {
        Ok(stream) => stream,
        Err(outcome) => {
            // A virtual-model plugin handled the request and consumed the
            // stream. A streamed virtual model owes the same stream lifecycle
            // the active ingress records, so its events are not invisible to a
            // passive (mesh transport) caller.
            record_virtual_model_stream_lifecycle(
                lifecycle.route_observer(),
                request.model_name.as_deref().unwrap_or("virtual-model"),
                request.response_adapter,
                outcome,
            );
            lifecycle.terminal(outcome.terminal_outcome());
            release_request_objects(&node, &request.request_object_request_ids).await;
            return;
        }
    };

    let _selected_specialty_guard =
        super::specialist_routing::selected_specialty_guard(request.exchange_seq);
    let plan = match build_mesh_request_plan(&node, &mut request, track_demand, &affinity).await {
        Ok(plan) => plan,
        Err(failure) => {
            let outcome = terminal_outcome_for_mesh_request_failure(&failure);
            handle_mesh_request_failure(
                &node,
                tcp_stream,
                &request,
                failure,
                lifecycle.route_observer(),
            )
            .await;
            lifecycle.terminal(outcome);
            return;
        }
    };

    let outcome = execute_mesh_request_plan(
        &node,
        tcp_stream,
        &request,
        &plan,
        &affinity,
        lifecycle.route_observer(),
    )
    .await;
    lifecycle.terminal(outcome);
    release_request_objects(&node, &request.request_object_request_ids).await;
}

async fn execute_mesh_request_plan(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    request: &BufferedHttpRequest,
    plan: &MeshRequestPlan,
    affinity: &AffinityRouter,
    route_observer: OpenAiRouteObserver<'_>,
) -> crate::logging::TerminalOutcome {
    route_observer.route_selected(plan.effective_model.as_deref());
    match route_mesh_request_attempts(node, tcp_stream, request, plan, affinity, route_observer)
        .await
    {
        MeshRouteResult::Exhausted(tcp_stream) => {
            finish_exhausted_mesh_request(
                node,
                tcp_stream,
                plan.effective_model.as_deref(),
                plan.target_hosts.len() + plan.media_fallback.len(),
                affinity,
                route_observer,
            )
            .await;
            crate::logging::TerminalOutcome::Failed("mesh_route_exhausted".into())
        }
        MeshRouteResult::RefusedByTrustPolicy(tcp_stream) => {
            mesh_route_trust::answer_refused(tcp_stream, request, plan, route_observer).await
        }
        MeshRouteResult::Finished(result) => terminal_outcome_for_mesh_route_result(result),
    }
}

async fn build_mesh_request_plan(
    node: &mesh::Node,
    request: &mut BufferedHttpRequest,
    track_demand: bool,
    affinity: &AffinityRouter,
) -> std::result::Result<MeshRequestPlan, MeshRequestFailure> {
    let served = node.models_being_served().await;
    let descriptors = node.all_served_model_descriptors().await;
    rewrite_public_model_alias(request, &served, &descriptors);

    let tokenize_request = request.is_tokenize_request();
    // The automatic directive (either spelling) and a model-less request both
    // resolve through the auto selector, so they get the media-capability
    // filter, readiness, affinity and context-budget fit. A directive reaches
    // here only in single-model mode; committee-eligible requests have already
    // been dispatched through the manifest-declared virtual model.
    let is_auto_request = !tokenize_request
        && request
            .model_name
            .as_deref()
            .is_none_or(crate::network::openai::automatic::is_directive);
    let auto_session_key = auto_session_key_for_request(request, is_auto_request);
    let required_tokens = request_context_budget(request);
    let effective_model = match resolve_auto_model_request(AutoModelRequestArgs {
        node,
        request,
        served: &served,
        descriptors: &descriptors,
        is_auto_request,
        auto_session_key,
        required_tokens,
        affinity,
    })
    .await
    {
        AutoModelResolution::Model(effective_model) => {
            effective_model.or(request.model_name.clone())
        }
        AutoModelResolution::UnsupportedMedia => {
            return Err(MeshRequestFailure::UnsupportedMedia);
        }
        AutoModelResolution::UnsupportedWorkload => {
            return Err(MeshRequestFailure::UnsupportedWorkload);
        }
    };
    if let Some(model) = effective_model.as_deref()
        && !workload_routing::model_satisfies_request(model, &request.client_path, &descriptors)
    {
        return Err(MeshRequestFailure::UnsupportedWorkload);
    }
    rewrite_effective_model(request, effective_model.as_deref());
    if is_auto_request {
        request.automatic_route = true;
        inject_skippy_hooks_flag(&mut request.raw, true);
    }
    if track_demand && let Some(name) = effective_model.as_deref() {
        node.record_request(name);
    }

    let resolved_hosts = match resolve_mesh_target_hosts(node, effective_model.as_deref()).await {
        MeshTargetResolution::Hosts(hosts) => hosts,
        MeshTargetResolution::ModelUnavailable(model) => {
            return Err(MeshRequestFailure::ModelUnavailable(model));
        }
        MeshTargetResolution::NoHostsAvailable => return Err(MeshRequestFailure::NoHostsAvailable),
    };

    let resolved_hosts = if let Some(model) = effective_model.as_deref() {
        let hosts = workload_routing::eligible_remote_hosts(
            node,
            model,
            &request.client_path,
            &resolved_hosts,
        )
        .await;
        let required_spec =
            super::specialist_routing::selected_specialty_for_request(request.exchange_seq, model);
        if let Some(specialty) = required_spec {
            let capable = workload_routing::specialty_capable_targets(
                node,
                model,
                &request.client_path,
                Some(&specialty),
                hosts
                    .iter()
                    .copied()
                    .map(election::InferenceTarget::Remote)
                    .collect(),
            )
            .await;
            hosts
                .into_iter()
                .filter(|id| capable.contains(&election::InferenceTarget::Remote(*id)))
                .collect()
        } else {
            hosts
        }
    } else {
        resolved_hosts
    };
    if resolved_hosts.is_empty() {
        // Fleet-wide admission already rejected a workload no descriptor
        // advertises, so an empty set here means the resolved hosts dropped out
        // of the eligible set — a peer that vanished between discovery and this
        // filter, most often. That is transient routing state, not a client
        // request error, so answer with the no-hosts path the resolver uses.
        return Err(MeshRequestFailure::NoHostsAvailable);
    }
    // Only the hosts the request's trust policy permits enter the plan.
    let model = effective_model.as_deref();
    let resolved_hosts = super::trust_policy::permitted_hosts(node, request, model, resolved_hosts)
        .await
        .map_err(MeshRequestFailure::TrustPolicy)?;
    let resolved_hosts = filter_mesh_hosts_for_routing_headers(request, resolved_hosts);
    if resolved_hosts.is_empty() {
        return Err(MeshRequestFailure::NoHostsAvailable);
    }

    let mut prepared = prepare_mesh_targets(
        request,
        effective_model.as_deref(),
        &resolved_hosts,
        affinity,
    );
    let media_fallback = auto_route::split_off_media_fallback(
        node,
        effective_model.as_deref().unwrap_or_default(),
        request.body_json.as_ref(),
        required_tokens,
        &mut prepared.ordered,
    )
    .await;
    let request_cost = crate::network::affinity::request_cost_input(
        super::workload_routing::affinity_body(request),
        affinity,
        effective_model.as_deref().unwrap_or_default(),
    );
    let (target_hosts, equivalent_hosts, placements) = order_mesh_target_hosts(
        node,
        effective_model.as_deref(),
        required_tokens,
        &mut prepared,
        affinity,
        request_cost,
    )
    .await;
    Ok(MeshRequestPlan {
        effective_model,
        auto_session_key,
        target_hosts,
        media_fallback: remote_hosts(&media_fallback),
        equivalent_hosts,
        placements,
        deprioritized: node.deprioritized_peer_ids().await,
        affinity_applied: prepared.affinity_applied,
    })
}

fn filter_mesh_hosts_for_routing_headers(
    request: &BufferedHttpRequest,
    hosts: Vec<iroh::EndpointId>,
) -> Vec<iroh::EndpointId> {
    let Ok((forced_target, excluded)) = super::ingress::parse_mesh_routing_headers(request) else {
        return hosts;
    };
    hosts
        .into_iter()
        .filter(|host| {
            forced_target.is_none_or(|target| target == *host) && !excluded.contains(host)
        })
        .collect()
}

fn rewrite_effective_model(request: &mut BufferedHttpRequest, effective_model: Option<&str>) {
    if request.is_tokenize_request() {
        // The tokenizer's expected identity is authoritative. Never let a
        // later routing decision diverge the routing key from the unchanged
        // wire identity.
        return;
    }
    if let Some(name) = effective_model
        && request.model_name.as_deref() != Some(name)
    {
        rewrite_model_field(request, name);
    }
}

fn prepare_mesh_targets(
    request: &mut BufferedHttpRequest,
    effective_model: Option<&str>,
    target_hosts: &[iroh::EndpointId],
    affinity: &AffinityRouter,
) -> PreparedTargets {
    if !request.is_tokenize_request() && effective_model.is_some() && !target_hosts.is_empty() {
        request.ensure_body_json();
    }
    let body_json = workload_routing::affinity_body(request);
    effective_model
        .map(|name| prepare_remote_targets_for_request(name, target_hosts, body_json, affinity))
        .unwrap_or(PreparedTargets {
            ordered: target_hosts
                .iter()
                .copied()
                .map(election::InferenceTarget::Remote)
                .collect(),
            prefix_hash: None,
            cache_target: None,
            affinity_applied: false,
        })
}

fn remote_hosts(targets: &[election::InferenceTarget]) -> Vec<iroh::EndpointId> {
    targets
        .iter()
        .filter_map(|target| match target {
            election::InferenceTarget::Remote(host_id) => Some(*host_id),
            _ => None,
        })
        .collect()
}

async fn order_mesh_target_hosts(
    node: &mesh::Node,
    effective_model: Option<&str>,
    required_tokens: Option<u32>,
    prepared: &mut PreparedTargets,
    affinity: &AffinityRouter,
    request_cost: mesh_llm_routing::request_cost::RequestCostInput,
) -> (
    Vec<iroh::EndpointId>,
    usize,
    std::collections::HashMap<iroh::EndpointId, PlacementWeight>,
) {
    let target_hosts = remote_hosts(&prepared.ordered);
    let Some(name) = effective_model else {
        let hosts_len = target_hosts.len();
        return (target_hosts, hosts_len, Default::default());
    };
    let ranked = rank_remote_hosts_by_context(node, name, required_tokens, &target_hosts).await;
    let equivalent_hosts = ranked.equivalent_prefix;
    let placements = ranked.placements;
    let mut ordered = ranked.ordered;
    if affinity.prefix_enabled()
        && let Some(prefix_hash) = prepared.prefix_hash
    {
        let candidates: Vec<_> = ordered
            .iter()
            .copied()
            .map(election::InferenceTarget::Remote)
            .collect();
        prepared.cache_target = node
            .cache_target_with_lease(affinity, name, prefix_hash, &candidates, request_cost)
            .await;
        prepared.affinity_applied |= prepared.cache_target.is_some();
        affinity.record_cache_probe(prepared.cache_target.is_some());
        if let Some(election::InferenceTarget::Remote(cache_host)) = prepared.cache_target.as_ref()
        {
            // Cache affinity sets `affinity_applied`, which disables
            // reservation spreading, so this rotation cannot leak a
            // lower-ranked host into the equivalent run.
            move_target_first(&mut ordered, cache_host);
        }
    }
    (ordered, equivalent_hosts, placements)
}

async fn handle_mesh_request_failure(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    request: &BufferedHttpRequest,
    failure: MeshRequestFailure,
    route_observer: OpenAiRouteObserver<'_>,
) {
    let mut tcp_stream = Some(tcp_stream);
    match failure {
        MeshRequestFailure::UnsupportedWorkload => {
            let _ = send_error_observed(
                tcp_stream.take().unwrap(),
                422,
                "no serving target advertises support for the requested workload endpoint",
                route_observer,
            )
            .await;
        }
        MeshRequestFailure::UnsupportedMedia => {
            let _ = send_error_observed(
                tcp_stream.take().unwrap(),
                422,
                "no served model can satisfy the requested media inputs",
                route_observer,
            )
            .await;
        }
        MeshRequestFailure::ModelUnavailable(model) => {
            node.record_routed_request(
                Some(&model),
                0,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            tracing::warn!(
                "API proxy: model {:?} not available, no hosts serving it",
                model
            );
            let _ = send_error_observed(
                tcp_stream.take().unwrap(),
                429,
                &format!("model {:?} not currently available — retry later", model),
                route_observer,
            )
            .await;
        }
        MeshRequestFailure::NoHostsAvailable => {
            node.record_routed_request(
                None,
                0,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            let _ = send_503_observed(
                tcp_stream.take().unwrap(),
                "no peers serving any model (mesh empty or gossip stale)",
                route_observer,
            )
            .await;
        }
        MeshRequestFailure::TrustPolicy(rejection) => {
            node.record_routed_request(
                request.model_name.as_deref(),
                0,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            let stream = tcp_stream.take().unwrap();
            super::trust_policy::answer(stream, rejection, route_observer).await;
        }
    }
    release_request_objects(node, &request.request_object_request_ids).await;
}

async fn route_mesh_request_attempts(
    node: &mesh::Node,
    mut tcp_stream: ClientStream,
    request: &BufferedHttpRequest,
    plan: &MeshRequestPlan,
    affinity: &AffinityRouter,
    route_observer: OpenAiRouteObserver<'_>,
) -> MeshRouteResult {
    let effective_model = plan.effective_model.as_deref();
    let auto_session_key = plan.auto_session_key;
    let (target_hosts, mut reservation) = reserve_mesh_request_target(plan, affinity);
    let total_targets = target_hosts.len();
    let mut state = MeshAttemptState {
        route_started: Instant::now(),
        attempts: 0,
        last_retryable: false,
        refreshed: false,
        prompt_bytes: crate::network::affinity::prompt_bytes(
            super::workload_routing::affinity_body(request),
        ),
        refused_by_trust_policy: false,
    };
    for (idx, target_host) in target_hosts.iter().enumerate() {
        let host = *target_host;
        if mesh_route_trust::host_refused(node, request, effective_model, host, &mut state).await {
            continue;
        }
        transfer_mesh_reservation(reservation.as_mut(), *target_host);
        state.attempts += 1;
        let attempt_started = Instant::now();
        let retry_policy = ResponseRetryPolicy::next_target_available(idx + 1 < total_targets)
            .with_caller_completion_cap(request.completion_tokens);
        let attempt_result = route_remote_attempt_with_retry(
            node,
            &mut tcp_stream,
            *target_host,
            effective_model,
            &request.raw,
            retry_policy,
            RouteAttemptLoggingContext {
                request_id: request.request_id,
                retry_policy,
                response_adapter: request.response_adapter,
                responses_turn: request.responses_turn.as_ref(),
                route_observer,
                // This is the separate "mesh" auto-plan fan-out across many
                // candidate hosts, not the `x-mesh-target` forced single-peer
                // path -- there is no one chosen target to echo here.
                served_by: None,
                // Not the `RemoteMesh` dispatch path (see
                // `network::openai::ingress::route_missing_local_model`) —
                // this fan-out has no plugin-channel pair to attach a peer's
                // served model to.
                peer_served_model_sink: None,
                trust: request.trust,
                receipt_audit: None,
            },
        )
        .await;
        let attempt_target = election::InferenceTarget::Remote(*target_host);
        record_mesh_request_attempt(
            node,
            effective_model,
            &attempt_target,
            attempt_started.duration_since(state.route_started),
            attempt_started.elapsed(),
            &attempt_result,
        );
        affinity.record_target_outcome(
            effective_model,
            &attempt_target,
            target_health_outcome_for_attempt(&attempt_result),
        );
        let mut context = MeshAttemptResultContext {
            node,
            effective_model,
            auto_session_key,
            target_host: *target_host,
            state: &mut state,
            affinity,
        };
        match handle_mesh_attempt_result(&mut context, attempt_result) {
            MeshAttemptDisposition::Continue => continue,
            MeshAttemptDisposition::Return(result) => return MeshRouteResult::Finished(result),
        }
    }
    mesh_route_trust::unserved(node, tcp_stream, plan, &state, affinity)
}

fn reserve_mesh_request_target(
    plan: &MeshRequestPlan,
    affinity: &AffinityRouter,
) -> (
    Vec<iroh::EndpointId>,
    Option<crate::network::reservations::RoutingReservation>,
) {
    let mut target_hosts = plan.target_hosts.clone();
    let reservation = plan.effective_model.as_deref().and_then(|model| {
        let candidates = target_hosts
            .iter()
            .copied()
            .map(election::InferenceTarget::Remote)
            .collect::<Vec<_>>();
        // Affinity pins its host; so does the two-choice draw, which already
        // weighed load per unit of capacity and reserves its own pick. Neither
        // is re-spread by the reservation's raw in-flight scan.
        let (selected, reservation) = if plan.affinity_applied {
            let preferred = candidates.first()?.clone();
            affinity.reserve_route(model, &candidates, plan.equivalent_hosts, &preferred, true)?
        } else {
            // New session: two-choice draw weighted by capacity × locality,
            // fewer local in-flight wins; see
            // `RoutingReservations::reserve_two_choice`.
            affinity.reserve_two_choice_target(
                model,
                &candidates,
                |target| {
                    matches!(target, election::InferenceTarget::Remote(host) if plan.deprioritized.contains(host))
                },
                |target| match target {
                    election::InferenceTarget::Remote(host) => plan
                        .placements
                        .get(host)
                        .copied()
                        .unwrap_or_else(PlacementWeight::unmeasured),
                    _ => PlacementWeight::unmeasured(),
                },
            )?
        };
        if let election::InferenceTarget::Remote(selected_host) = selected {
            move_target_first(&mut target_hosts, &selected_host);
        }
        Some(reservation)
    });
    target_hosts.extend(&plan.media_fallback);
    (target_hosts, reservation)
}

fn transfer_mesh_reservation(
    reservation: Option<&mut crate::network::reservations::RoutingReservation>,
    target_host: iroh::EndpointId,
) {
    if let Some(reservation) = reservation {
        reservation.transfer_to(&election::InferenceTarget::Remote(target_host));
    }
}

fn finish_route_attempt(
    route_observer: OpenAiRouteObserver<'_>,
    attempt: Option<OpenAiRouteAttempt>,
    target: &'static str,
    response_adapter: ResponseAdapter,
    result: &RouteAttemptResult,
) {
    let (status_code, error) = proxy_result_metadata(result);
    route_observer.finish_proxy_attempt(
        attempt,
        ProxyAttemptFinish {
            target,
            provider: proxy_provider_for_target(target),
            engine: proxy_engine_for_response_adapter(response_adapter),
            status_code,
            lifecycle_error: status_code
                .is_none()
                .then(|| route_attempt_result_label(result)),
            error,
        },
    );
}

fn proxy_provider_for_target(target: &'static str) -> Option<&'static str> {
    match target {
        "local" | "remote" | "external" => Some(target),
        "none" => None,
        _ => None,
    }
}

fn proxy_engine_for_response_adapter(adapter: ResponseAdapter) -> Option<&'static str> {
    match adapter {
        ResponseAdapter::AnthropicMessagesJson => Some("messages"),
        ResponseAdapter::AnthropicMessagesStream => Some("messages_stream"),
        ResponseAdapter::None => None,
        ResponseAdapter::OpenAiChatCompletionsJson => Some("chat_completion"),
        ResponseAdapter::OpenAiChatCompletionsStream => Some("chat_completion_stream"),
        ResponseAdapter::OpenAiResponsesJson => Some("responses"),
        ResponseAdapter::OpenAiResponsesStream => Some("responses_stream"),
    }
}

fn proxy_result_metadata(result: &RouteAttemptResult) -> (Option<u16>, Option<&'static str>) {
    match result {
        RouteAttemptResult::Delivered { status_code, .. } => (
            Some(*status_code),
            (!(200..400).contains(status_code)).then_some("upstream_status"),
        ),
        RouteAttemptResult::RetryableTimeout => (None, Some("timeout")),
        RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => (None, Some("unavailable")),
        RouteAttemptResult::RetryableContextOverflow
        | RouteAttemptResult::RetryableShedding { .. }
        | RouteAttemptResult::RetryableGateUnsatisfied
        | RouteAttemptResult::RetryableResponseQuality(_) => (None, Some("rejected")),
        RouteAttemptResult::CommittedStreamFailure { status_code, cause } => {
            (Some(*status_code), Some(cause.reason()))
        }
        RouteAttemptResult::ClientDisconnected => (None, Some("client_disconnected")),
    }
}

fn record_mesh_request_attempt(
    node: &mesh::Node,
    effective_model: Option<&str>,
    attempt_target: &election::InferenceTarget,
    queue_wait: Duration,
    attempt_time: Duration,
    attempt_result: &RouteAttemptResult,
) {
    node.record_inference_attempt_report(
        effective_model,
        attempt_target,
        attempt_report_for_result(attempt_result, queue_wait, attempt_time, false),
    );
}

struct MeshAttemptResultContext<'a> {
    node: &'a mesh::Node,
    effective_model: Option<&'a str>,
    auto_session_key: Option<u64>,
    target_host: iroh::EndpointId,
    state: &'a mut MeshAttemptState,
    affinity: &'a AffinityRouter,
}

fn handle_mesh_attempt_result(
    context: &mut MeshAttemptResultContext<'_>,
    attempt_result: RouteAttemptResult,
) -> MeshAttemptDisposition {
    match attempt_result {
        RouteAttemptResult::Delivered {
            status_code,
            usage,
            cache_cost,
            output_digests,
        } => {
            let outcome = request_outcome_for_status(
                status_code,
                crate::network::metrics::RequestService::Remote,
            );
            if let Some(usage) = usage.as_ref() {
                context.node.record_prompt_shape(
                    context.effective_model,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    outcome,
                );
                if (200..300).contains(&status_code)
                    && let Some(((model, bytes), tokens)) = context
                        .effective_model
                        .zip(context.state.prompt_bytes)
                        .zip(usage.prompt_tokens)
                {
                    context.affinity.observe_prompt_size(model, bytes, tokens);
                }
            }
            handle_delivered_mesh_attempt(context, status_code);
            MeshAttemptDisposition::Return(RouteAttemptResult::Delivered {
                status_code,
                usage,
                cache_cost,
                output_digests,
            })
        }
        RouteAttemptResult::RetryableContextOverflow => handle_retryable_context_overflow(context),
        RouteAttemptResult::RetryableShedding { .. } => MeshAttemptDisposition::Continue,
        RouteAttemptResult::RetryableGateUnsatisfied => handle_retryable_gate_unsatisfied(context),
        RouteAttemptResult::RetryableResponseQuality(failure) => {
            handle_retryable_mesh_response_quality(context, failure)
        }
        RouteAttemptResult::RetryableTimeout => handle_retryable_mesh_timeout(context),
        RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => {
            handle_retryable_mesh_unavailable(context)
        }
        RouteAttemptResult::CommittedStreamFailure { .. } => {
            // Terminal once committed, and a failed request, not a success.
            context.node.record_routed_request(
                context.effective_model,
                context.state.attempts,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            MeshAttemptDisposition::Return(attempt_result)
        }
        RouteAttemptResult::ClientDisconnected => {
            tracing::info!(
                "Downstream client disconnected while routing to host {}",
                context.target_host.fmt_short()
            );
            MeshAttemptDisposition::Return(RouteAttemptResult::ClientDisconnected)
        }
    }
}

fn handle_delivered_mesh_attempt(context: &MeshAttemptResultContext<'_>, status_code: u16) {
    if let Some(key) = context
        .auto_session_key
        .filter(|_| (500..600).contains(&status_code))
    {
        let pinned_matches = context
            .affinity
            .lookup_auto_model(key)
            .is_some_and(|pinned| Some(pinned.as_str()) == context.effective_model);
        if pinned_matches {
            tracing::debug!(
                "auto: upstream returned {status_code}, forgetting cached model for session {key:016x}"
            );
            context.affinity.forget_auto_model(key);
        }
    }
    context.node.record_routed_request(
        context.effective_model,
        context.state.attempts,
        request_outcome_for_status(status_code, crate::network::metrics::RequestService::Remote),
    );
}

fn terminal_outcome_for_mesh_route_result(
    result: RouteAttemptResult,
) -> crate::logging::TerminalOutcome {
    match result {
        RouteAttemptResult::Delivered {
            status_code,
            usage: Some(usage),
            ..
        } if (200..400).contains(&status_code) => {
            crate::logging::TerminalOutcome::CompletedWithUsage { status_code, usage }
        }
        RouteAttemptResult::Delivered { status_code, .. } if (200..400).contains(&status_code) => {
            crate::logging::TerminalOutcome::CompletedWithStatus(status_code)
        }
        RouteAttemptResult::Delivered { status_code, .. } if (400..500).contains(&status_code) => {
            crate::logging::TerminalOutcome::RejectedWithStatus {
                reason: Some(format!("upstream_status_{status_code}")),
                status_code,
            }
        }
        RouteAttemptResult::Delivered { status_code, .. } => {
            crate::logging::TerminalOutcome::FailedWithStatus {
                error: format!("upstream_status_{status_code}"),
                status_code,
            }
        }
        RouteAttemptResult::CommittedStreamFailure { status_code, cause } => {
            crate::logging::TerminalOutcome::FailedWithStatus {
                error: cause.reason().into(),
                status_code,
            }
        }
        RouteAttemptResult::ClientDisconnected => {
            crate::logging::TerminalOutcome::Cancelled(Some("client_disconnected".into()))
        }
        RouteAttemptResult::RetryableContextOverflow
        | RouteAttemptResult::RetryableShedding { .. }
        | RouteAttemptResult::RetryableGateUnsatisfied
        | RouteAttemptResult::RetryableResponseQuality(_)
        | RouteAttemptResult::RetryableTimeout
        | RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => {
            crate::logging::TerminalOutcome::Failed("mesh_route_unavailable".into())
        }
    }
}

/// Distinguish rejected workload/media admission from unavailable-model routing failures.
fn terminal_outcome_for_mesh_request_failure(
    failure: &MeshRequestFailure,
) -> crate::logging::TerminalOutcome {
    match failure {
        MeshRequestFailure::UnsupportedWorkload => {
            crate::logging::TerminalOutcome::Rejected(Some("unsupported_workload".into()))
        }
        MeshRequestFailure::UnsupportedMedia => {
            crate::logging::TerminalOutcome::Rejected(Some("unsupported_media".into()))
        }
        MeshRequestFailure::ModelUnavailable(_) => {
            crate::logging::TerminalOutcome::Failed("model_unavailable".into())
        }
        MeshRequestFailure::NoHostsAvailable => {
            crate::logging::TerminalOutcome::Failed("no_hosts_available".into())
        }
        MeshRequestFailure::TrustPolicy(_) => mesh_route_trust::unplanned_terminal_outcome(),
    }
}

fn handle_retryable_context_overflow(
    context: &mut MeshAttemptResultContext<'_>,
) -> MeshAttemptDisposition {
    tracing::warn!(
        "Host {} rejected request with context overflow-style 400, trying next",
        context.target_host.fmt_short()
    );
    forget_failed_target_cache_leases(context);
    context.state.last_retryable = true;
    MeshAttemptDisposition::Continue
}

fn handle_retryable_gate_unsatisfied(
    context: &mut MeshAttemptResultContext<'_>,
) -> MeshAttemptDisposition {
    // The 402 was never relayed; `record_target_outcome` has already cached
    // the (model, host) verdict, so the next request skips this host while an
    // alternative exists. Routing diagnostics are the only place a plugin-less
    // operator ever sees a gate: "peer answered 402, trying next".
    tracing::info!(
        "Host {} answered 402 for {:?} (gate unsatisfied), trying next",
        context.target_host.fmt_short(),
        context.effective_model
    );
    forget_failed_target_cache_leases(context);
    context.state.last_retryable = true;
    MeshAttemptDisposition::Continue
}

fn handle_retryable_mesh_response_quality(
    context: &mut MeshAttemptResultContext<'_>,
    failure: ResponseQualityFailure,
) -> MeshAttemptDisposition {
    tracing::warn!(
        reason = failure.label(),
        "Host {} returned low-quality success response, trying next",
        context.target_host.fmt_short()
    );
    forget_failed_target_cache_leases(context);
    context.state.last_retryable = true;
    MeshAttemptDisposition::Continue
}

fn handle_retryable_mesh_timeout(
    context: &mut MeshAttemptResultContext<'_>,
) -> MeshAttemptDisposition {
    tracing::warn!(
        "Host {} timed out, trying next",
        context.target_host.fmt_short()
    );
    forget_failed_target_cache_leases(context);
    context.state.last_retryable = true;
    spawn_mesh_refresh_once(context.node, &mut context.state.refreshed);
    MeshAttemptDisposition::Continue
}

fn handle_retryable_mesh_unavailable(
    context: &mut MeshAttemptResultContext<'_>,
) -> MeshAttemptDisposition {
    tracing::warn!(
        "Failed to tunnel to host {}, trying next",
        context.target_host.fmt_short()
    );
    forget_failed_target_cache_leases(context);
    context.state.last_retryable = true;
    spawn_mesh_refresh_once(context.node, &mut context.state.refreshed);
    MeshAttemptDisposition::Continue
}

fn forget_failed_target_cache_leases(context: &MeshAttemptResultContext<'_>) {
    let target = election::InferenceTarget::Remote(context.target_host);
    let invalidated = context.affinity.forget_cache_leases_for_target(&target);
    if invalidated > 0 {
        tracing::debug!(
            target = %context.target_host.fmt_short(),
            invalidated,
            "invalidated cache leases after retryable target failure"
        );
    }
}

fn spawn_mesh_refresh_once(node: &mesh::Node, refreshed: &mut bool) {
    if *refreshed {
        return;
    }
    let refresh_node = node.clone();
    tokio::spawn(async move {
        refresh_node.gossip_one_peer().await;
    });
    *refreshed = true;
}

async fn finish_exhausted_mesh_request(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    effective_model: Option<&str>,
    total_targets: usize,
    affinity: &AffinityRouter,
    route_observer: OpenAiRouteObserver<'_>,
) {
    let reason = format!(
        "all {} tunnel(s) to hosts for {:?} failed (mesh request)",
        total_targets, effective_model,
    );
    let _ = affinity;
    let _ = node;
    let _ = send_503_observed(tcp_stream, &reason, route_observer).await;
}

/// Derive generation affinity only for automatic chat routes, never stateless workloads.
fn auto_session_key_for_request(
    request: &mut BufferedHttpRequest,
    is_auto_request: bool,
) -> Option<u64> {
    if !is_auto_request || !workload_routing::supports_generation_affinity(&request.client_path) {
        return None;
    }
    request.ensure_body_json();
    request
        .body_json
        .as_ref()
        .and_then(|body| crate::network::affinity::auto_model_session_key(Some(body)))
}

struct AutoModelRequestArgs<'a> {
    node: &'a mesh::Node,
    request: &'a mut BufferedHttpRequest,
    served: &'a [String],
    descriptors: &'a [mesh::ServedModelDescriptor],
    is_auto_request: bool,
    auto_session_key: Option<u64>,
    required_tokens: Option<u32>,
    affinity: &'a AffinityRouter,
}

async fn resolve_auto_model_request(args: AutoModelRequestArgs<'_>) -> AutoModelResolution {
    let AutoModelRequestArgs {
        node,
        request,
        served,
        descriptors,
        is_auto_request,
        auto_session_key,
        required_tokens,
        affinity,
    } = args;
    if !is_auto_request {
        return AutoModelResolution::Model(None);
    }
    request.ensure_body_json();
    if request.body_json.is_none()
        && !workload_routing::is_audio_upload_path(&request.client_path)
        && !workload_routing::is_binary_task_path(&request.client_path)
    {
        return AutoModelResolution::Model(None);
    }
    let empty_body = serde_json::Value::Null;
    let body_json = request.body_json.as_ref().unwrap_or(&empty_body);
    let media = workload_routing::request_media(&request.client_path, request.body_json.as_ref());
    let with_caps =
        workload_routing::routing_candidates(node, served, &request.client_path, descriptors).await;
    if with_caps.is_empty()
        && (workload_routing::request_workload_class(&request.client_path).is_some()
            || workload_routing::is_system_one_path(&request.client_path))
    {
        return AutoModelResolution::UnsupportedWorkload;
    }
    let Some(available) = router::filter_media_compatible_candidates(&with_caps, &media) else {
        return AutoModelResolution::UnsupportedMedia;
    };
    let (available, ready_models) = auto_route::readiness::ready_models(
        node,
        None,
        request,
        &available,
        required_tokens,
        affinity,
    )
    .await;
    let pool = auto_route::pool_for_ready_models(&available, &ready_models);
    let pool = super::specialist_routing::filter_candidates_for_routing_headers(
        node, None, request, &pool,
    )
    .await;
    let has_specialists = pool.iter().any(router::RoutingCandidate::is_specialist);
    let cl = router::classify(body_json);
    let cached_generalist = lookup_cached_generalist_auto_model(
        node,
        descriptors,
        affinity,
        auto_session_key,
        &media,
        &ready_models,
        &pool,
    )
    .await
    .filter(|model| {
        pool.iter()
            .any(|candidate| candidate.name == model.as_str())
            && router::pinned_model_fits(&cl, &pool, model)
    });
    if !has_specialists && let Some(model) = cached_generalist {
        return AutoModelResolution::Model(Some(model));
    }

    let baseline =
        cached_generalist.or_else(|| router::pick_model_classified(&cl, &pool).map(str::to_string));
    let Some(general_model) = baseline else {
        return AutoModelResolution::Model(None);
    };
    let pre_route = Box::pin(super::specialist_routing::select_specialist_or_general(
        node,
        None,
        request,
        descriptors,
        &pool,
        &general_model,
        cl.needs_tools,
        media.has_media,
    ))
    .await;
    super::specialist_routing::record_selected_specialty(
        request.exchange_seq,
        &pre_route.selected_model,
        pre_route.selected_specialty,
    );
    tracing::info!(
        "router: tools={} media={} → {}",
        cl.needs_tools,
        cl.has_media_inputs,
        pre_route.selected_model
    );
    // Pin the generalist baseline in session affinity so a single specialist
    // turn does not force off-domain turns onto that specialist, while keeping
    // generalist turns on one host/model for prompt-cache locality.
    if let Some(key) = auto_session_key
        && available
            .iter()
            .any(|cand| cand.name == pre_route.general_model && !cand.is_specialist())
    {
        affinity.remember_auto_model(key, &pre_route.general_model);
    }
    AutoModelResolution::Model(Some(pre_route.selected_model))
}

async fn lookup_cached_generalist_auto_model(
    node: &mesh::Node,
    descriptors: &[mesh::ServedModelDescriptor],
    affinity: &AffinityRouter,
    auto_session_key: Option<u64>,
    media: &router::MediaRequirements,
    ready_models: &[&str],
    available: &[router::RoutingCandidate<'_>],
) -> Option<String> {
    let model = lookup_cached_auto_model(
        node,
        descriptors,
        affinity,
        auto_session_key,
        media,
        ready_models,
    )
    .await?;
    if available
        .iter()
        .any(|cand| cand.name == model && !cand.is_specialist())
    {
        return Some(model);
    }
    if let Some(key) = auto_session_key {
        affinity.forget_auto_model(key);
    }
    None
}

async fn lookup_cached_auto_model(
    node: &mesh::Node,
    descriptors: &[mesh::ServedModelDescriptor],
    affinity: &AffinityRouter,
    auto_session_key: Option<u64>,
    media: &router::MediaRequirements,
    ready_models: &[&str],
) -> Option<String> {
    let key = auto_session_key?;
    let model = affinity.lookup_auto_model(key)?;
    if let Some(reason) =
        cached_auto_model_reclassify_reason(node, &model, media, descriptors, ready_models).await
    {
        tracing::debug!("auto: cached model {model} {reason}, reclassifying");
        affinity.forget_auto_model(key);
        return None;
    }
    tracing::debug!("auto: reusing cached model {model} for session {key:016x}");
    Some(model)
}

async fn cached_auto_model_reclassify_reason(
    node: &mesh::Node,
    model: &str,
    media: &router::MediaRequirements,
    descriptors: &[mesh::ServedModelDescriptor],
    ready_models: &[&str],
) -> Option<&'static str> {
    if cached_auto_model_missing(node, model).await {
        return Some("no longer served");
    }
    if cached_auto_model_needs_reclassify(model, media, descriptors) {
        return Some("cannot satisfy media requirements");
    }
    if !ready_models.is_empty() && !ready_models.contains(&model) {
        return Some("has no eligible target for this request");
    }
    None
}

async fn cached_auto_model_missing(node: &mesh::Node, model: &str) -> bool {
    node.hosts_for_model(model).await.is_empty()
}

fn cached_auto_model_needs_reclassify(
    model: &str,
    media: &router::MediaRequirements,
    descriptors: &[mesh::ServedModelDescriptor],
) -> bool {
    !cached_auto_model_satisfies_media_requirements(model, media, descriptors)
}

async fn resolve_mesh_target_hosts(
    node: &mesh::Node,
    effective_model: Option<&str>,
) -> MeshTargetResolution {
    let target_hosts = if let Some(name) = effective_model {
        node.hosts_for_model(name).await
    } else {
        Vec::new()
    };
    if !target_hosts.is_empty() {
        return MeshTargetResolution::Hosts(target_hosts);
    }
    if let Some(model) = effective_model {
        return MeshTargetResolution::ModelUnavailable(model.to_string());
    }
    match node.any_host().await {
        Some(peer) => MeshTargetResolution::Hosts(vec![peer.id]),
        None => MeshTargetResolution::NoHostsAvailable,
    }
}

async fn route_attempt_for_target(
    node: &mesh::Node,
    tcp_stream: &mut ClientStream,
    target: &election::InferenceTarget,
    model: Option<&str>,
    prefetched: &[u8],
    retry_policy: ResponseRetryPolicy,
    logging: RouteAttemptLoggingContext<'_>,
) -> RouteAttemptResult {
    let logging = RouteAttemptLoggingContext {
        retry_policy,
        ..logging
    };
    let route_observer = logging.route_observer;
    match target {
        election::InferenceTarget::Local(port) => {
            route_local_transport_attempt(
                node,
                tcp_stream,
                *port,
                model,
                prefetched,
                retry_policy,
                logging,
            )
            .await
        }
        election::InferenceTarget::Remote(host_id) => {
            route_remote_attempt_with_retry(
                node,
                tcp_stream,
                *host_id,
                model,
                prefetched,
                retry_policy,
                logging,
            )
            .await
        }
        election::InferenceTarget::None => {
            let lifecycle_attempt = route_observer.start_proxy_attempt();
            let result = RouteAttemptResult::RetryableUnavailable;
            finish_route_attempt(
                route_observer,
                lifecycle_attempt,
                "none",
                logging.response_adapter,
                &result,
            );
            result
        }
    }
}

async fn route_local_transport_attempt(
    node: &mesh::Node,
    tcp_stream: &mut ClientStream,
    port: u16,
    model: Option<&str>,
    prefetched: &[u8],
    retry_policy: ResponseRetryPolicy,
    logging: RouteAttemptLoggingContext<'_>,
) -> RouteAttemptResult {
    let logging = RouteAttemptLoggingContext {
        retry_policy,
        ..logging
    };
    let route_observer = logging.route_observer;
    let lifecycle_attempt = route_observer.start_proxy_attempt();
    let result = route_local_attempt(node, tcp_stream, port, model, prefetched, logging).await;
    finish_route_attempt(
        route_observer,
        lifecycle_attempt,
        "local",
        logging.response_adapter,
        &result,
    );
    result
}

async fn route_remote_attempt_with_retry(
    node: &mesh::Node,
    tcp_stream: &mut ClientStream,
    host_id: iroh::EndpointId,
    model: Option<&str>,
    prefetched: &[u8],
    retry_policy: ResponseRetryPolicy,
    logging: RouteAttemptLoggingContext<'_>,
) -> RouteAttemptResult {
    let rewritten = match model {
        Some(model) => {
            super::request_parse::request_for_peer(node, host_id, model, prefetched).await
        }
        None => None,
    };
    let prefetched = rewritten.as_deref().unwrap_or(prefetched);
    let mut result = route_remote_transport_attempt(
        node,
        tcp_stream,
        host_id,
        prefetched,
        retry_policy,
        logging,
    )
    .await;
    // Another tunnel can be another billable turn, even when the first
    // response did not arrive. It must not share a single audit attempt id.
    if logging.receipt_audit.is_some() {
        return result;
    }
    for retry in 1..=REMOTE_UNCOMMITTED_RETRIES {
        if !should_retry_uncommitted_remote_attempt(result) {
            return result;
        }
        tracing::warn!(
            host = %host_id.fmt_short(),
            retry,
            outcome = route_attempt_result_label(&result),
            "API proxy: retrying remote target on fresh tunnel before committing response"
        );
        result = route_remote_transport_attempt(
            node,
            tcp_stream,
            host_id,
            prefetched,
            retry_policy,
            logging,
        )
        .await;
    }
    result
}

async fn route_remote_transport_attempt(
    node: &mesh::Node,
    tcp_stream: &mut ClientStream,
    host_id: iroh::EndpointId,
    prefetched: &[u8],
    retry_policy: ResponseRetryPolicy,
    logging: RouteAttemptLoggingContext<'_>,
) -> RouteAttemptResult {
    let logging = RouteAttemptLoggingContext {
        retry_policy,
        ..logging
    };
    let route_observer = logging.route_observer;
    let lifecycle_attempt = route_observer.start_proxy_attempt();
    // Boxed: inlined into every routing future above it, this one overflowed the
    // 2 MiB test threads on Windows.
    let result = Box::pin(route_remote_attempt(
        node, tcp_stream, host_id, prefetched, logging,
    ))
    .await;
    finish_route_attempt(
        route_observer,
        lifecycle_attempt,
        "remote",
        logging.response_adapter,
        &result,
    );
    result
}

#[cfg(test)]
fn record_local_inference_attempt(
    route_observer: OpenAiRouteObserver<'_>,
    result: RouteAttemptResult,
) -> RouteAttemptResult {
    let lifecycle_attempt = route_observer.start_proxy_attempt();
    finish_route_attempt(
        route_observer,
        lifecycle_attempt,
        "local",
        ResponseAdapter::None,
        &result,
    );
    result
}

#[cfg(test)]
fn record_remote_transport_attempt(
    route_observer: OpenAiRouteObserver<'_>,
    result: RouteAttemptResult,
) -> RouteAttemptResult {
    let lifecycle_attempt = route_observer.start_proxy_attempt();
    finish_route_attempt(
        route_observer,
        lifecycle_attempt,
        "remote",
        ResponseAdapter::None,
        &result,
    );
    result
}

fn should_retry_uncommitted_remote_attempt(result: RouteAttemptResult) -> bool {
    matches!(
        result,
        RouteAttemptResult::RetryableTimeout | RouteAttemptResult::RetryableUnavailable
    )
}

/// Context passed when routing a request to one elected inference target.
pub(crate) struct RouteTargetContext<'a> {
    pub(crate) request_id: RequestId,
    pub(crate) response_adapter: ResponseAdapter,
    pub(crate) responses_turn:
        Option<&'a std::sync::Arc<skippy_inference_api::responses::ResponsesTurn>>,
    pub(crate) route_observer: OpenAiRouteObserver<'a>,
    /// The trust policy of the request. This route takes whatever target it
    /// is given, so it serves no request whose policy requires receipts.
    pub(crate) trust: crate::network::request_trust::RequestTrust,
}

/// Routes a request to its elected local or remote inference target.
///
/// A target timeout is reported as HTTP 504 so OpenAI clients can distinguish
/// it from context overflow and other unavailable-target responses (HTTP 503).
pub async fn route_to_target(
    node: mesh::Node,
    tcp_stream: ClientStream,
    model: Option<&str>,
    target: election::InferenceTarget,
    prefetched: &[u8],
    context: RouteTargetContext<'_>,
) -> RouteDispatchOutcome {
    let what = "a route to one elected target";
    if let Some(rejection) = super::trust_policy::unprovable_under(context.trust, what) {
        return super::trust_policy::answer(tcp_stream, rejection, context.route_observer).await;
    }
    route_to_elected_target(node, tcp_stream, model, target, prefetched, context).await
}

async fn route_to_elected_target(
    node: mesh::Node,
    tcp_stream: ClientStream,
    model: Option<&str>,
    target: election::InferenceTarget,
    prefetched: &[u8],
    context: RouteTargetContext<'_>,
) -> RouteDispatchOutcome {
    let RouteTargetContext {
        request_id,
        response_adapter,
        responses_turn,
        route_observer,
        trust,
    } = context;
    let route_started = Instant::now();
    let mut tcp_stream = tcp_stream;
    route_observer.route_selected(model);
    tracing::info!("API proxy: routing to target {target:?}");
    let retry_policy = ResponseRetryPolicy::next_target_available(false);
    let result = route_attempt_for_target(
        &node,
        &mut tcp_stream,
        &target,
        model,
        prefetched,
        retry_policy,
        RouteAttemptLoggingContext {
            request_id,
            retry_policy,
            response_adapter,
            responses_turn,
            route_observer,
            served_by: None,
            peer_served_model_sink: None,
            trust,
            receipt_audit: None,
        },
    )
    .await;
    node.record_inference_attempt_report(
        model,
        &target,
        attempt_report_for_result(&result, Duration::ZERO, route_started.elapsed(), true),
    );
    tracing::info!(
        target = ?target,
        outcome = route_attempt_result_label(&result),
        route_ms = route_started.elapsed().as_millis(),
        "openai route_to_target result"
    );
    match result {
        RouteAttemptResult::Delivered {
            status_code,
            usage,
            output_digests,
            ..
        } => {
            let service = request_service_for_target(&target);
            let outcome = request_outcome_for_status(status_code, service);
            if let Some(usage) = usage.as_ref() {
                node.record_prompt_shape(
                    model,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    outcome,
                );
            }
            node.record_routed_request(model, 1, outcome);
            delivered_outcome(status_code, usage, output_digests)
        }
        // A single target that ran out its deadline is a gateway timeout, not
        // generic unavailability: 504 is the status the OpenAI error contract
        // labels `timeout`, and it is the one an operator can act on by
        // raising the budget (#2195).
        RouteAttemptResult::RetryableTimeout => {
            node.record_routed_request(
                model,
                1,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            let result = send_error_observed(
                tcp_stream,
                504,
                &format!("single target {target:?} timed out (route_to_target)"),
                route_observer,
            )
            .await;
            response_outcome(504, result)
        }
        RouteAttemptResult::RetryableContextOverflow
        | RouteAttemptResult::RetryableShedding { .. }
        | RouteAttemptResult::RetryableGateUnsatisfied
        | RouteAttemptResult::RetryableResponseQuality(_)
        | RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => {
            node.record_routed_request(
                model,
                1,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            let result = send_503_observed(
                tcp_stream,
                &format!("single target {target:?} unavailable (route_to_target)"),
                route_observer,
            )
            .await;
            response_outcome(503, result)
        }
        RouteAttemptResult::CommittedStreamFailure { status_code, cause } => {
            node.record_routed_request(
                model,
                1,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            RouteDispatchOutcome::FailedWithStatus {
                status_code,
                reason: cause.reason(),
            }
        }
        RouteAttemptResult::ClientDisconnected => {
            RouteDispatchOutcome::Dropped("client_disconnected")
        }
    }
}

pub async fn route_http_endpoint_request(
    node: &mesh::Node,
    model: Option<&str>,
    route_metadata: RouteSelectionMetadata<'_>,
    tcp_stream: &mut ClientStream,
    base_url: &str,
    request: &BufferedHttpRequest,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteDispatchOutcome {
    if let Some(outcome) = super::exchange_admission::admit_selected_route(
        node,
        tcp_stream,
        request,
        model,
        route_metadata.provider.unwrap_or("external"),
        super::exchange_admission::SelectedRouteTarget::Url(base_url),
        1,
    )
    .await
    {
        return outcome;
    }
    // Boxed so the handoff's `select!` future stays off this frame on Windows debug builds.
    let _gpu_handoff = match Box::pin(super::ingress::plugin_gpu_handoff::acquire_for_route(
        node,
        tcp_stream,
        route_metadata.provider,
        model,
    ))
    .await
    {
        Ok(lease) => lease,
        Err(error) => {
            error.record_route_accounting(node, model, route_metadata, route_observer);
            return error.into_outcome();
        }
    };
    let started = Instant::now();
    route_observer.route_selected_with_metadata(
        model,
        route_metadata.provider,
        route_metadata.engine,
    );
    let pending_observation =
        crate::plugin::inference_observation::plugin_endpoint::PendingPluginExecutionObservation::prepare_for_request(
            model,
            request,
            route_metadata.observe_local_inference,
        );
    #[cfg(test)]
    if route_metadata.provider.is_some()
        && let Some(lifecycle) = node.native_model_lifecycle.get()
    {
        lifecycle.record_test_checkpoint("plugin_endpoint_dial");
    }
    let lifecycle_attempt = route_observer.start_proxy_attempt();
    let result = route_http_endpoint_attempt(
        tcp_stream,
        base_url,
        &request.raw,
        &request.path,
        RouteAttemptLoggingContext {
            request_id: request.request_id,
            retry_policy: ResponseRetryPolicy::next_target_available(false),
            response_adapter: request.response_adapter,
            responses_turn: request.responses_turn.as_ref(),
            route_observer,
            served_by: None,
            peer_served_model_sink: None,
            trust: request.trust,
            receipt_audit: None,
        },
        pending_observation,
    )
    .await;
    finish_route_attempt(
        route_observer,
        lifecycle_attempt,
        "external",
        request.response_adapter,
        &result,
    );
    node.record_endpoint_attempt(
        model,
        base_url,
        Duration::ZERO,
        started.elapsed(),
        attempt_outcome_for_result(&result),
        completion_tokens_for_result(&result),
    );
    tracing::info!(
        endpoint = base_url,
        path = request.path,
        outcome = route_attempt_result_label(&result),
        route_ms = started.elapsed().as_millis(),
        "openai route_http_endpoint_request result"
    );
    match result {
        RouteAttemptResult::Delivered {
            status_code,
            usage,
            output_digests,
            ..
        } => {
            let outcome = request_outcome_for_status(
                status_code,
                crate::network::metrics::RequestService::Endpoint,
            );
            if let Some(usage) = usage.as_ref() {
                node.record_prompt_shape(
                    model,
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    outcome,
                );
            }
            node.record_routed_request(model, 1, outcome);
            delivered_outcome(status_code, usage, output_digests)
        }
        RouteAttemptResult::RetryableTimeout
        | RouteAttemptResult::RetryableContextOverflow
        | RouteAttemptResult::RetryableShedding { .. }
        | RouteAttemptResult::RetryableGateUnsatisfied
        | RouteAttemptResult::RetryableResponseQuality(_)
        | RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => {
            node.record_routed_request(
                model,
                1,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            RouteDispatchOutcome::Failed("endpoint_transport_failed")
        }
        RouteAttemptResult::CommittedStreamFailure { status_code, cause } => {
            node.record_routed_request(
                model,
                1,
                crate::network::metrics::RequestOutcome::Unavailable,
            );
            RouteDispatchOutcome::FailedWithStatus {
                status_code,
                reason: cause.reason(),
            }
        }
        RouteAttemptResult::ClientDisconnected => {
            RouteDispatchOutcome::Dropped("client_disconnected")
        }
    }
}
#[cfg(test)]
#[path = "transport_tests.rs"]
mod tests;
