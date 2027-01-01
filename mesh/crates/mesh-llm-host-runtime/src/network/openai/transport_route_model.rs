#[path = "transport_route_exhaustion.rs"]
mod exhaustion;
#[path = "transport_route_trust.rs"]
mod trust;
use trust::{finish_unserved_route_model_request, trust_policy_refuses};

use super::super::exchange_admission::SelectedRouteAdmission;
use super::*;
use crate::network::openai::auto_route::split_off_media_fallback;
use crate::network::openai::response::stream_resume;
use crate::network::openai::routing_rank::{RankedCandidates, rank_targets_by_context};
use crate::network::reservations::RoutingReservation;
use crate::network::router::PlacementWeight;
use mesh_llm_routing::context::no_context_eligible_target_reason;

pub(crate) struct RouteModelRequestContext<'a> {
    /// Peer ingress may execute local targets only, never discover a fallback peer.
    pub(crate) local_execution_only: bool,
    pub(crate) automatic_retry: Option<&'a super::super::automatic_retry::AutomaticRetryHandoff>,
    pub(crate) required_tokens: Option<u32>,
    pub(crate) affinity: &'a AffinityRouter,
    pub(crate) route_observer: OpenAiRouteObserver<'a>,
    /// Hex-encoded `EndpointId` to echo back as `x-mesh-served-by` once the
    /// response is delivered. Set only when the caller (an `x-mesh-target`
    /// forced single-candidate dispatch) already knows the exact peer that
    /// will serve the request; `None` everywhere else, including ordinary
    /// multi-candidate remote-mesh routing.
    pub(crate) served_by_header: Option<&'a str>,
    /// Where to record a peer's served-model response headers. Set only by
    /// the `RemoteMesh` dispatch path (`ingress::route_missing_local_model`),
    /// which reads it back out after this call to attach it to its own
    /// terminal plugin event; `None` for every other caller.
    pub(crate) peer_served_model_sink: Option<&'a PeerServedModelSink>,
    /// Where to record which peer delivered a served attempt. Set by the
    /// ingress paths that publish a terminal exchange event, which read it
    /// back after this call to name the serving node even when the client
    /// sent no `x-mesh-target`; `None` for every other caller.
    pub(crate) served_by_node_id: Option<&'a ServedByNodeIdSink>,
}

/// A delivered 2xx outcome: the routing-side test for "this attempt was
/// served", which gates the `ServedByNodeIdSink` write. Mirrors
/// `ingress::exchange_events::outcome_was_served`, kept here where the
/// per-attempt target is in scope.
fn route_outcome_was_served(outcome: &RouteDispatchOutcome) -> bool {
    matches!(
        outcome,
        RouteDispatchOutcome::Responded(200..=299)
            | RouteDispatchOutcome::RespondedWithDigests {
                status_code: 200..=299,
                ..
            }
            | RouteDispatchOutcome::RespondedWithUsage {
                status_code: 200..=299,
                ..
            }
    )
}

/// Name the peer that delivered this attempt, so the terminal event can carry
/// `served_by_node_id` even when the client sent no `x-mesh-target`. Only for
/// a served outcome from a `Remote` target: never a value for a local serve or
/// a failure.
fn record_served_by_node_id(
    sink: Option<&ServedByNodeIdSink>,
    outcome: &RouteDispatchOutcome,
    target: &election::InferenceTarget,
) {
    if let (Some(sink), true) = (sink, route_outcome_was_served(outcome))
        && let election::InferenceTarget::Remote(endpoint_id) = target
    {
        sink.set(hex::encode(endpoint_id.as_bytes()));
    }
}

pub async fn route_model_request(
    node: mesh::Node,
    tcp_stream: ClientStream,
    targets: &election::ModelTargets,
    model: &str,
    request: &BufferedHttpRequest,
    context: RouteModelRequestContext<'_>,
) -> RouteDispatchOutcome {
    let model_resumable = model_resumable(&node, model).await;
    let args = RouteModelRequestArgs {
        node,
        tcp_stream,
        targets,
        model,
        request,
        local_execution_only: context.local_execution_only,
        automatic_retry: context.automatic_retry,
        required_tokens: context.required_tokens,
        affinity: context.affinity,
        route_observer: context.route_observer,
        served_by_header: context.served_by_header,
        peer_served_model_sink: context.peer_served_model_sink,
        served_by_node_id: context.served_by_node_id,
    };
    // Boxed: the resume scope wraps the whole route loop, and that future on
    // the caller's stack overflows a 1 MiB Windows test thread.
    stream_resume::with_stream_resume(Box::pin(async move {
        stream_resume::set_model_resumable(model_resumable);
        route_model_request_inner(args).await
    }))
    .await
}

/// End a caller's stream that was held open for a resume that did not happen.
/// The stream never reached `[DONE]`, so the wire transcript is marked
/// incomplete before the terminating chunk, as a truncated relay does.
async fn close_held_stream(tcp_stream: &mut ClientStream) {
    crate::network::openai::response::close_incomplete_chat(tcp_stream, &mut None).await;
}

struct RouteModelRequestArgs<'a> {
    automatic_retry: Option<&'a super::super::automatic_retry::AutomaticRetryHandoff>,
    local_execution_only: bool,
    node: mesh::Node,
    tcp_stream: ClientStream,
    targets: &'a election::ModelTargets,
    model: &'a str,
    request: &'a BufferedHttpRequest,
    required_tokens: Option<u32>,
    affinity: &'a AffinityRouter,
    route_observer: OpenAiRouteObserver<'a>,
    served_by_header: Option<&'a str>,
    peer_served_model_sink: Option<&'a PeerServedModelSink>,
    served_by_node_id: Option<&'a ServedByNodeIdSink>,
}

struct RouteModelState {
    route_started: Instant,
    attempts: usize,
    timeout_attempts: usize,
    refreshed: bool,
    /// Prompt bytes of the request body, to learn the model's bytes per token
    /// from the reply's `usage.prompt_tokens`.
    prompt_bytes: Option<usize>,
    /// The request's trust policy refused a candidate when its turn came.
    refused_by_trust_policy: bool,
}

enum RouteModelDisposition {
    Continue,
    /// Continue the caller's committed stream with this request on the next target.
    Resume(Vec<u8>),
    Return(RouteDispatchOutcome),
}

async fn cache_target_for_request(
    node: &mesh::Node,
    affinity: &AffinityRouter,
    model: &str,
    affinity_body: Option<&serde_json::Value>,
    candidates: &[election::InferenceTarget],
) -> Option<election::InferenceTarget> {
    let prefix_hash = crate::network::affinity::cache_prefix_hash(affinity_body)?;
    let request = crate::network::affinity::request_cost_input(affinity_body, affinity, model);
    node.cache_target_with_lease(affinity, model, prefix_hash, candidates, request)
        .await
}

pub(super) async fn execution_candidates(
    node: &mesh::Node,
    model: &str,
    request: &BufferedHttpRequest,
    targets: &election::ModelTargets,
    local_execution_only: bool,
) -> Vec<election::InferenceTarget> {
    let path = &request.client_path;
    if local_execution_only {
        let local = targets
            .candidates(model)
            .into_iter()
            .filter(|target| matches!(target, election::InferenceTarget::Local(_)))
            .collect::<Vec<_>>();
        let eligible =
            super::super::workload_routing::eligible_targets(node, model, path, &local).await;
        crate::network::request_trust::permitted(node, request.trust, model, path, eligible).await
    } else if request.automatic_route
        || request
            .model_name
            .as_deref()
            .is_none_or(super::super::automatic::is_directive)
    {
        // Automatic routing chose the model; the host is drawn over every
        // placement, this node's and its peers', so capacity decides the
        // split instead of whichever node the request happened to reach.
        // The flag, not the name: ingress already rewrote the directive into
        // the resolved model's name before this point.
        // The draw bypasses `ingress_candidates`, so it applies the request's
        // trust policy itself.
        let candidates = automatic_execution_candidates(node, model, request, targets).await;
        crate::network::request_trust::permitted(node, request.trust, model, path, candidates).await
    } else {
        super::super::workload_routing::ingress_candidates(
            node,
            model,
            path,
            targets,
            request.trust,
        )
        .await
    }
}

/// The automatic host draw, bounded by the client's routing headers. Ingress
/// already applied `x-mesh-target` / `x-mesh-exclude` to `targets`; widening
/// to every peer must not undo that. A target fixes the host, so nothing is
/// added; an excluded peer is never re-added. A malformed header was rejected
/// at ingress, so it cannot reach here, and widens nothing if it does. The
/// widened draw keeps only placements that can see the request's image or
/// audio input.
async fn automatic_execution_candidates(
    node: &mesh::Node,
    model: &str,
    request: &BufferedHttpRequest,
    targets: &election::ModelTargets,
) -> Vec<election::InferenceTarget> {
    let path = &request.client_path;
    let Ok((None, excluded)) = super::super::ingress::parse_mesh_routing_headers(request) else {
        let eligible = super::super::workload_routing::eligible_targets(
            node,
            model,
            path,
            &targets.candidates(model),
        )
        .await;
        let required_spec = super::super::specialist_routing::selected_specialty_for_request(
            request.exchange_seq,
            model,
        );
        return super::super::workload_routing::specialty_capable_targets(
            node,
            model,
            path,
            required_spec.as_ref(),
            eligible,
        )
        .await;
    };
    let mut candidates =
        super::super::workload_routing::mesh_candidates(node, model, path, targets).await;
    candidates.retain(|target| {
        !matches!(target, election::InferenceTarget::Remote(peer) if excluded.contains(peer))
    });
    let candidates = super::super::workload_routing::media_capable_targets(
        node,
        model,
        path,
        request.body_json.as_ref(),
        candidates,
    )
    .await;
    let required_spec = super::super::specialist_routing::selected_specialty_for_request(
        request.exchange_seq,
        model,
    );
    super::super::workload_routing::specialty_capable_targets(
        node,
        model,
        path,
        required_spec.as_ref(),
        candidates,
    )
    .await
}

fn clear_peer_served_model(sink: Option<&PeerServedModelSink>) {
    if let Some(sink) = sink {
        sink.clear();
    }
}

struct PreparedModelCandidates {
    ranked: RankedCandidates<election::InferenceTarget>,
    ordered_candidates: Vec<election::InferenceTarget>,
    /// Hosts that might be too small for the inline media, tried last.
    media_fallback: Vec<election::InferenceTarget>,
}

enum ModelRouteRejection {
    Status {
        status: u16,
        reason: String,
    },
    /// No candidate may serve the request under its trust policy.
    TrustPolicy(crate::network::request_trust::Unsatisfied),
    /// The reservation found no target for the model.
    NoTarget,
}

impl ModelRouteRejection {
    async fn respond(
        self,
        node: &mesh::Node,
        model: &str,
        stream: ClientStream,
        observer: OpenAiRouteObserver<'_>,
    ) -> RouteDispatchOutcome {
        let (status, reason) = match self {
            Self::Status { status, reason } => (status, reason),
            Self::TrustPolicy(rejection) => {
                return super::super::trust_policy::answer(stream, rejection, observer).await;
            }
            Self::NoTarget => {
                return send_route_model_none_target(node, stream, model, observer).await;
            }
        };
        let result = match status {
            503 => send_503_observed(stream, &reason, observer).await,
            status => send_error_observed(stream, status, &reason, observer).await,
        };
        response_outcome(status, result)
    }
}

/// Prepare the context/health eligible candidates before affinity and
/// reservation selection. A rejection carries the existing HTTP error boundary.
#[derive(Clone, Copy)]
struct ModelCandidatePolicy {
    local_execution_only: bool,
    strict_health: bool,
    required_tokens: Option<u32>,
}

async fn prepare_model_candidates(
    node: &mesh::Node,
    targets: &election::ModelTargets,
    model: &str,
    request: &BufferedHttpRequest,
    affinity: &AffinityRouter,
    policy: ModelCandidatePolicy,
) -> Result<PreparedModelCandidates, ModelRouteRejection> {
    let required_tokens = policy.required_tokens;
    let candidates =
        execution_candidates(node, model, request, targets, policy.local_execution_only).await;
    // The pool holds only candidates the request's trust policy permits. If
    // that leaves none, the policy is why, not context or health.
    if candidates.is_empty()
        && let Some(rejection) = super::super::trust_policy::no_candidate(request, model)
    {
        record_route_model_unavailable(node, model, 0);
        return Err(ModelRouteRejection::TrustPolicy(rejection));
    }
    let mut ranked = rank_targets_by_context(node, model, required_tokens, &candidates).await;
    let mut ordered_candidates =
        route_health_candidates(affinity, model, &ranked.ordered, policy.strict_health);
    if ordered_candidates.is_empty() {
        record_route_model_unavailable(node, model, 0);
        return Err(ModelRouteRejection::Status {
            status: 503,
            reason: no_context_eligible_target_reason(model, required_tokens),
        });
    }
    let media_fallback = split_off_media_fallback(
        node,
        model,
        request.body_json.as_ref(),
        required_tokens,
        &mut ordered_candidates,
    )
    .await;
    if !media_fallback.is_empty() {
        // The selection draws from `ranked`, in any order.
        ranked = rank_targets_by_context(node, model, required_tokens, &ordered_candidates).await;
    }
    Ok(PreparedModelCandidates {
        ranked,
        ordered_candidates,
        media_fallback,
    })
}

/// Answers a model route with no usable candidate, or hands an automatic
/// route back to its directive so another model can be chosen.
async fn reject_model_route(
    node: &mesh::Node,
    model: &str,
    rejection: ModelRouteRejection,
    tcp_stream: ClientStream,
    automatic_retry: Option<&super::super::automatic_retry::AutomaticRetryHandoff>,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteDispatchOutcome {
    if let Some(handoff) = automatic_retry {
        handoff.retain(tcp_stream);
        return RouteDispatchOutcome::Failed("automatic_model_exhausted");
    }
    rejection
        .respond(node, model, tcp_stream, route_observer)
        .await
}

/// Chooses the candidates of a model route and reserves the first of them,
/// or says why no candidate can serve the request.
async fn plan_model_route(
    node: &mesh::Node,
    targets: &election::ModelTargets,
    model: &str,
    request: &BufferedHttpRequest,
    affinity: &AffinityRouter,
    policy: ModelCandidatePolicy,
    route_observer: OpenAiRouteObserver<'_>,
) -> Result<ReservedModelRoute, ModelRouteRejection> {
    let prepared =
        prepare_model_candidates(node, targets, model, request, affinity, policy).await?;
    route_observer.route_selected(Some(model));

    let affinity_body = super::super::workload_routing::affinity_body(request);
    let ordered_candidates = &prepared.ordered_candidates;
    let cache_target =
        cache_target_for_request(node, affinity, model, affinity_body, ordered_candidates).await;
    reserve_prepared_route(
        node,
        targets,
        model,
        prepared,
        affinity_body,
        affinity,
        cache_target,
        policy,
    )
    .await
    .ok_or(ModelRouteRejection::NoTarget)
}

/// Reserves a prepared candidate. When every one of them went unhealthy during
/// the cache lookup, the media fallback hosts that can still answer go first.
#[allow(clippy::too_many_arguments)]
async fn reserve_prepared_route(
    node: &mesh::Node,
    targets: &election::ModelTargets,
    model: &str,
    prepared: PreparedModelCandidates,
    affinity_body: Option<&serde_json::Value>,
    affinity: &AffinityRouter,
    cache_target: Option<election::InferenceTarget>,
    policy: ModelCandidatePolicy,
) -> Option<ReservedModelRoute> {
    let deprioritized = node.deprioritized_peer_ids().await;
    let (mut ranked, mut last) = (prepared.ranked, prepared.media_fallback);
    // Chosen before the selection, which counts a request each time it runs.
    if !affinity.any_route_available(model, &ranked.ordered)
        && affinity.any_route_available(model, &last)
    {
        let fallback = rank_targets_by_context(node, model, policy.required_tokens, &last).await;
        let cooling = std::mem::replace(&mut ranked, fallback).ordered;
        last = if policy.strict_health {
            Vec::new()
        } else {
            cooling
        };
    }
    let cache_target = cache_target.filter(|target| ranked.ordered.contains(target));
    let mut route = select_and_reserve_model_route_with_health(
        targets,
        &ranked,
        model,
        affinity_body,
        affinity,
        cache_target,
        policy.strict_health,
        &deprioritized,
    )?;
    route.ordered.extend(last);
    Some(route)
}

async fn route_model_request_inner(args: RouteModelRequestArgs<'_>) -> RouteDispatchOutcome {
    let RouteModelRequestArgs {
        node,
        tcp_stream,
        targets,
        model,
        request,
        local_execution_only,
        automatic_retry,
        required_tokens,
        affinity,
        route_observer,
        served_by_header,
        peer_served_model_sink,
        served_by_node_id,
    } = args;
    let route_started = Instant::now();
    let mut tcp_stream = tcp_stream;
    let strict_health = automatic_retry.is_some_and(|handoff| handoff.requires_ready_host());
    let policy = ModelCandidatePolicy {
        local_execution_only,
        strict_health,
        required_tokens,
    };
    let planned = plan_model_route(
        &node,
        targets,
        model,
        request,
        affinity,
        policy,
        route_observer,
    );
    let ReservedModelRoute {
        selection,
        ordered,
        mut reservation,
    } = match planned.await {
        Ok(planned) => planned,
        Err(rejection) => {
            let retry = automatic_retry;
            return reject_model_route(&node, model, rejection, tcp_stream, retry, route_observer)
                .await;
        }
    };
    let affinity_body = super::super::workload_routing::affinity_body(request);
    let total_targets = ordered.len();
    let mut state = RouteModelState {
        route_started,
        attempts: 0,
        timeout_attempts: 0,
        refreshed: false,
        prompt_bytes: crate::network::affinity::prompt_bytes(affinity_body),
        refused_by_trust_policy: false,
    };
    // The request's nonce was settled when it was read, so every attempt here,
    // a retry on another target included, sends the same one.
    // After a committed stream broke, the request rewritten to continue it.
    let mut resumed_request: Option<BufferedHttpRequest> = None;
    for (idx, target) in ordered.into_iter().enumerate() {
        if trust_policy_refuses(&node, request, model, &target, &mut state).await {
            continue;
        }
        // Admission and dispatch read the same request: the continuation's
        // rewritten body once a committed stream broke, the original before.
        let forwarding_request = resumed_request.as_ref().unwrap_or(request);
        let forwarding_raw = attempt_raw(request, forwarding_request, idx + 1 < total_targets);
        // A prior attempt in this same loop may have probed a response,
        // recorded ITS peer's served-model headers into the sink, and then still
        // been classified retryable (e.g. context overflow) -- drain that
        // stale value before moving on, or a retry that never sees (or
        // never sets) the header would silently inherit the PREVIOUS
        // peer's served model and misattribute it to this attempt.
        clear_peer_served_model(peer_served_model_sink);
        reservation.transfer_to(&target);
        let attempt_started = Instant::now();
        let mut retry_policy = ResponseRetryPolicy::next_target_available(
            idx + 1 < total_targets || automatic_retry.is_some(),
        )
        .with_caller_completion_cap(forwarding_request.completion_tokens);
        // An answer the last host produced is terminal even for an automatic
        // directive: the model spill covers uncommitted exhaustion (busy,
        // unavailable, 402, context overflow), not a delivered response the
        // quality probe dislikes. A `finish_reason: length` reply is the
        // client's own `max_tokens` at work and recurs on every model, so
        // rejecting it here turned a served answer into "all eligible
        // automatic models exhausted" (CI smoke, max_tokens 4, 2026-11-08).
        retry_policy.response_quality = idx + 1 < total_targets;
        let receipt_audit_attempt_id =
            match super::super::exchange_admission::admit_selected_candidate(
                &node,
                &mut tcp_stream,
                forwarding_request,
                Some(model),
                "mesh",
                super::super::exchange_admission::SelectedRouteTarget::Mesh(&target),
                idx + 1,
                idx + 1 < total_targets,
            )
            .await
            {
                SelectedRouteAdmission::Proceed {
                    receipt_audit_attempt_id,
                } => receipt_audit_attempt_id,
                // A plugin said no to this peer, not to the request: try the next.
                SelectedRouteAdmission::NextCandidate => continue,
                SelectedRouteAdmission::Rejected(outcome) => {
                    return end_rejected_route(
                        &node,
                        model,
                        &mut tcp_stream,
                        &state,
                        route_observer,
                        outcome,
                    )
                    .await;
                }
            };
        // Only a contacted candidate is an attempt: a skipped one must not
        // turn an all-timeouts route into a 503 or inflate attempt metrics.
        state.attempts += 1;
        // Read before the attempt: a continuation that commits clears it.
        let continuing = stream_resume::continuation().is_some();
        let attempt_result = route_attempt_for_target(
            &node,
            &mut tcp_stream,
            &target,
            Some(model),
            &forwarding_raw,
            retry_policy,
            RouteAttemptLoggingContext {
                request_id: request.request_id,
                retry_policy,
                response_adapter: request.response_adapter,
                responses_turn: request.responses_turn.as_ref(),
                route_observer,
                served_by: served_by_header,
                peer_served_model_sink,
                trust: request.trust,
                receipt_audit: receipt_audit_attempt(receipt_audit_attempt_id, request),
            },
        )
        .await;
        let queue_wait = attempt_started.duration_since(route_started);
        let attempt_time = attempt_started.elapsed();
        record_route_model_attempt(
            &node,
            model,
            &target,
            queue_wait,
            attempt_time,
            &attempt_result,
        );
        affinity.record_target_outcome(
            Some(model),
            &target,
            target_health_outcome_for_attempt(&attempt_result),
        );
        tracing::info!(
            model = model,
            target = ?target,
            attempt = state.attempts,
            total_targets = total_targets,
            outcome = stream_resume::attempt_label(
                continuing,
                &attempt_result
            ),
            attempt_ms = attempt_started.elapsed().as_millis(),
            total_route_ms = route_started.elapsed().as_millis(),
            "openai route_model_request attempt"
        );
        match route_model_attempt_disposition(
            AttemptDispositionContext {
                node: &node,
                model,
                target: &target,
                selection: &selection,
                affinity,
                state: &mut state,
                raw: request.raw.as_slice(),
            },
            attempt_result,
        ) {
            RouteModelDisposition::Continue => continue,
            RouteModelDisposition::Resume(raw) => {
                resumed_request = Some(request.forwarded_as(raw));
                continue;
            }
            RouteModelDisposition::Return(result) => {
                // A held stream that no continuation committed to (the
                // target would not confirm it continued) ends incomplete,
                // as when no target is left.
                close_uncontinued_stream(&mut tcp_stream, route_observer).await;
                record_served_by_node_id(served_by_node_id, &result, &target);
                return finalize_route_model_result(
                    &node,
                    model,
                    request,
                    route_started,
                    state.attempts,
                    result,
                    &target,
                );
            }
        }
    }

    if state.timeout_attempts == 0
        && stream_resume::continuation().is_none()
        && let Some(handoff) = automatic_retry
    {
        handoff.retain(tcp_stream);
        return RouteDispatchOutcome::Failed("automatic_model_exhausted");
    }
    finish_unserved_route_model_request(
        &node,
        tcp_stream,
        request,
        model,
        total_targets,
        &state,
        route_observer,
    )
    .await
}

/// Whether a broken stream of `model` may be continued on another target,
/// judged from every served descriptor the node knows for it (its own and
/// its peers'): one that reports reasoning wins, so a mesh serving the model
/// with mixed templates is not armed. Read only when resume is on.
async fn model_resumable(node: &mesh::Node, model: &str) -> bool {
    if !stream_resume::enabled() {
        return false;
    }
    #[cfg(test)]
    if let Ok(resumable) = stream_resume::MODEL_RESUMABLE_FOR_TEST.try_with(|value| *value) {
        return resumable;
    }
    let reasoning = node
        .all_served_model_descriptors()
        .await
        .into_iter()
        .filter(|descriptor| descriptor.identity.model_name == model)
        .map(|descriptor| descriptor.capabilities.reasoning)
        .reduce(|seen, level| {
            if seen == crate::models::CapabilityLevel::None {
                level
            } else {
                seen
            }
        });
    stream_resume::model_supports_resume(model, reasoning)
}

/// The bytes one attempt sends for `forwarding`, `request` or its
/// continuation, once it is settled whether this attempt's stream may be
/// resumed: a capped one that may asks its target for token counts.
fn attempt_raw<'r>(
    request: &BufferedHttpRequest,
    forwarding: &'r BufferedHttpRequest,
    another_target: bool,
) -> std::borrow::Cow<'r, [u8]> {
    stream_resume::set_allowed(another_target, &request.raw);
    stream_resume::with_counts_requested(&forwarding.raw, request.response_adapter)
}

/// After a committed stream broke with another target left, the request that
/// continues it there; `None` to handle the attempt as before.
fn resume_after_attempt(attempt_result: &RouteAttemptResult, raw: &[u8]) -> Option<Vec<u8>> {
    if !matches!(
        attempt_result,
        RouteAttemptResult::CommittedStreamFailure {
            cause: crate::network::openai::response::CommittedStreamFailureCause::Truncated,
            ..
        }
    ) {
        return None;
    }
    let delivered = stream_resume::take_delivered()?;
    let resumed = stream_resume::resumed_request(raw, &delivered)?;
    stream_resume::begin_continuation(stream_resume::StreamContinuation {
        id: delivered.id,
        created: delivered.created,
        model: delivered.model,
        prior_completion_tokens: delivered.completion_tokens,
        delivered_content: delivered.content,
    });
    Some(resumed)
}

/// Pair the admission's receipt-audit attempt id with the request's exchange
/// observation id, when both are present.
fn receipt_audit_attempt(
    attempt_id: Option<uuid::Uuid>,
    request: &BufferedHttpRequest,
) -> Option<super::super::response::ReceiptAuditAttempt<'_>> {
    attempt_id
        .zip(request.exchange_observation_id.as_deref())
        .map(
            |(attempt_id, observation_id)| super::super::response::ReceiptAuditAttempt {
                observation_id,
                attempt_id,
            },
        )
}

/// An admission refusal ends the route with `outcome`. During a continuation
/// the caller already has its 200 head and the refusal wrote nothing into
/// the stream, so end that stream here, as an exhausted resume does.
async fn end_rejected_route(
    node: &mesh::Node,
    model: &str,
    tcp_stream: &mut ClientStream,
    state: &RouteModelState,
    route_observer: OpenAiRouteObserver<'_>,
    outcome: RouteDispatchOutcome,
) -> RouteDispatchOutcome {
    if close_uncontinued_stream(tcp_stream, route_observer).await {
        record_route_model_unavailable(node, model, state.attempts);
    }
    outcome
}

/// End the caller's stream if it is still held for a continuation that no
/// target committed to; `true` when there was one.
async fn close_uncontinued_stream(
    tcp_stream: &mut ClientStream,
    route_observer: OpenAiRouteObserver<'_>,
) -> bool {
    if stream_resume::continuation().is_none() {
        return false;
    }
    // The held stream ends without completing: record that on the parent
    // lifecycle, whose stream_error the hand-off deliberately skipped.
    route_observer.stream_error("upstream_stream_incomplete");
    close_held_stream(tcp_stream).await;
    true
}

struct ReservedModelRoute {
    selection: TargetSelection,
    ordered: Vec<election::InferenceTarget>,
    reservation: RoutingReservation,
}

fn route_health_candidates(
    affinity: &AffinityRouter,
    model: &str,
    candidates: &[election::InferenceTarget],
    strict: bool,
) -> Vec<election::InferenceTarget> {
    if strict {
        affinity.route_strict_eligible_candidates(model, candidates)
    } else {
        affinity.route_eligible_candidates(model, candidates)
    }
}

#[cfg(test)]
fn select_and_reserve_model_route(
    targets: &election::ModelTargets,
    ranked: &RankedCandidates<election::InferenceTarget>,
    model: &str,
    parsed_body: Option<&serde_json::Value>,
    affinity: &AffinityRouter,
    cache_target: Option<election::InferenceTarget>,
) -> Option<ReservedModelRoute> {
    select_and_reserve_model_route_with_health(
        targets,
        ranked,
        model,
        parsed_body,
        affinity,
        cache_target,
        false,
        &Default::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn select_and_reserve_model_route_with_health(
    targets: &election::ModelTargets,
    ranked: &RankedCandidates<election::InferenceTarget>,
    model: &str,
    parsed_body: Option<&serde_json::Value>,
    affinity: &AffinityRouter,
    cache_target: Option<election::InferenceTarget>,
    strict_health: bool,
    deprioritized: &std::collections::HashSet<iroh::EndpointId>,
) -> Option<ReservedModelRoute> {
    // Cache lookup can await while another request cools a target. Refresh
    // health once here, then use exactly this snapshot for selection,
    // reservation spreading, and retries. A second filter inside selection
    // would let the reservation undo a health decision it never saw.
    let mut ordered = route_health_candidates(affinity, model, &ranked.ordered, strict_health);
    let mut selection = crate::network::affinity::select_model_target_from_eligible_candidates(
        targets,
        &ordered,
        parsed_body,
        affinity,
        cache_target,
    );
    if matches!(selection.target, election::InferenceTarget::None) {
        return None;
    }
    // No affinity: replace the round-robin default with the two-choice draw
    // (capacity × locality weighted, fewer local in-flight wins) so a faster
    // or nearer replica carries proportionally more of the new sessions. The
    // draw reserves its pick itself; the reservation must not re-spread it by
    // raw in-flight count.
    let drawn = if selection.affinity_applied {
        None
    } else {
        affinity.reserve_two_choice_target(
            model,
            &ordered,
            |target| {
                matches!(target, election::InferenceTarget::Remote(peer) if deprioritized.contains(peer))
            },
            |target| {
                ranked
                    .placements
                    .get(target)
                    .copied()
                    .unwrap_or_else(PlacementWeight::unmeasured)
            },
        )
    };
    let (target, reservation) = match drawn {
        Some(drawn) => drawn,
        None => {
            // Health policy can remove or reorder candidates, so the original
            // equivalent run can shrink or disappear. Never let its old length
            // admit a lower-ranked fallback.
            let spread_limit = ordered
                .iter()
                .take_while(|candidate| {
                    ranked.ordered[..ranked.equivalent_prefix].contains(candidate)
                })
                .count();
            affinity.reserve_route(
                model,
                &ordered,
                spread_limit,
                &selection.target,
                selection.affinity_applied,
            )?
        }
    };
    selection.target = target;
    move_target_first(&mut ordered, &selection.target);
    Some(ReservedModelRoute {
        selection,
        ordered,
        reservation,
    })
}

fn record_route_model_unavailable(node: &mesh::Node, model: &str, attempts: usize) {
    node.record_routed_request(
        Some(model),
        attempts,
        crate::network::metrics::RequestOutcome::Unavailable,
    );
}

async fn send_route_model_none_target(
    node: &mesh::Node,
    tcp_stream: ClientStream,
    model: &str,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteDispatchOutcome {
    record_route_model_unavailable(node, model, 0);
    let result = send_503_observed(
        tcp_stream,
        &format!("target for model '{model}' resolved to None (election in progress or host down)"),
        route_observer,
    )
    .await;
    response_outcome(503, result)
}

/// What the route loop knows about the attempt that just ended.
struct AttemptDispositionContext<'a> {
    node: &'a mesh::Node,
    model: &'a str,
    target: &'a election::InferenceTarget,
    selection: &'a TargetSelection,
    affinity: &'a AffinityRouter,
    state: &'a mut RouteModelState,
    /// The original request, which a resume rewrites.
    raw: &'a [u8],
}

/// How the route loop goes on after an attempt: resume a broken committed
/// stream on the next target when it can, else handle the result as before.
fn route_model_attempt_disposition(
    context: AttemptDispositionContext<'_>,
    attempt_result: RouteAttemptResult,
) -> RouteModelDisposition {
    if let Some(resumed) = resume_after_attempt(&attempt_result, context.raw) {
        tracing::info!(
            model = context.model,
            target = ?context.target,
            attempt = context.state.attempts,
            "openai route_model_request resuming a committed stream on the next target"
        );
        return RouteModelDisposition::Resume(resumed);
    }
    handle_route_model_attempt_result(
        context.node,
        context.model,
        context.target,
        context.selection,
        context.affinity,
        attempt_result,
        context.state,
    )
}

fn handle_route_model_attempt_result(
    node: &mesh::Node,
    model: &str,
    target: &election::InferenceTarget,
    selection: &TargetSelection,
    affinity: &AffinityRouter,
    attempt_result: RouteAttemptResult,
    state: &mut RouteModelState,
) -> RouteModelDisposition {
    match attempt_result {
        RouteAttemptResult::Delivered {
            status_code,
            usage,
            cache_cost,
            output_digests,
        } => handle_delivered_route_model_attempt(
            DeliveredRouteModelContext {
                node,
                model,
                target,
                selection,
                affinity,
                state,
            },
            status_code,
            usage,
            cache_cost,
            output_digests,
        ),
        RouteAttemptResult::RetryableContextOverflow => {
            handle_retryable_route_model_context(target)
        }
        RouteAttemptResult::RetryableShedding { .. } => RouteModelDisposition::Continue,
        RouteAttemptResult::RetryableGateUnsatisfied => {
            tracing::info!("Target {target:?} answered 402 (gate unsatisfied), trying next");
            RouteModelDisposition::Continue
        }
        RouteAttemptResult::RetryableResponseQuality(failure) => {
            handle_retryable_route_model_response_quality(target, failure)
        }
        RouteAttemptResult::RetryableTimeout => {
            handle_retryable_route_model_timeout(node, target, state)
        }
        RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => {
            handle_retryable_route_model_unavailable(node, target, state)
        }
        RouteAttemptResult::CommittedStreamFailure { status_code, cause } => {
            // Committed, so terminal here; but the inference failed, so the
            // request counts as failed, not as the success its 200 head says.
            record_route_model_unavailable(node, model, state.attempts);
            RouteModelDisposition::Return(RouteDispatchOutcome::FailedWithStatus {
                status_code,
                reason: cause.reason(),
            })
        }
        RouteAttemptResult::ClientDisconnected => {
            tracing::info!(
                model = model,
                attempts = state.attempts,
                route_ms = state.route_started.elapsed().as_millis(),
                "openai route_model_request downstream disconnected"
            );
            RouteModelDisposition::Return(RouteDispatchOutcome::Dropped("client_disconnected"))
        }
    }
}

struct DeliveredRouteModelContext<'a> {
    node: &'a mesh::Node,
    model: &'a str,
    target: &'a election::InferenceTarget,
    selection: &'a TargetSelection,
    affinity: &'a AffinityRouter,
    state: &'a RouteModelState,
}

fn handle_delivered_route_model_attempt(
    context: DeliveredRouteModelContext<'_>,
    status_code: u16,
    usage: Option<TokenUsage>,
    cache_cost: Option<CacheCostObservation>,
    output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests,
) -> RouteModelDisposition {
    update_local_cache_evidence(&context, status_code, usage.as_ref(), cache_cost);
    // A continuation's prompt is the original one plus the delivered text as
    // prefill, so its prompt tokens do not match the original body's bytes.
    if (200..300).contains(&status_code)
        && !stream_resume::resumed()
        && let Some((bytes, tokens)) = context
            .state
            .prompt_bytes
            .zip(usage.as_ref().and_then(|usage| usage.prompt_tokens))
    {
        context
            .affinity
            .observe_prompt_size(context.model, bytes, tokens);
    }
    context.node.record_routed_request(
        Some(context.model),
        context.state.attempts,
        stream_resume::request_outcome(
            stream_resume::resumed(),
            status_code,
            request_service_for_target(context.target),
        ),
    );
    tracing::info!(
        model = context.model,
        attempts = context.state.attempts,
        status_code = status_code,
        route_ms = context.state.route_started.elapsed().as_millis(),
        "openai route_model_request delivered"
    );
    // The cache evidence and prompt size above are this attempt's own; the
    // exchange's terminal outcome reports what the caller received in all,
    // the tokens delivered before a resume included.
    let exchange_usage = usage.map(stream_resume::stitched_usage);
    RouteModelDisposition::Return(delivered_outcome(
        status_code,
        exchange_usage,
        output_digests,
    ))
}

fn update_local_cache_evidence(
    context: &DeliveredRouteModelContext<'_>,
    status_code: u16,
    usage: Option<&TokenUsage>,
    cache_cost: Option<CacheCostObservation>,
) {
    if !(200..400).contains(&status_code) {
        return;
    }
    let is_local = matches!(context.target, election::InferenceTarget::Local(_));
    if is_local {
        context.node.observe_local_prefill_cost(
            context.model,
            cache_cost.and_then(|cost| cost.prefill_micros_per_token),
        );
    }

    let Some(prefix_hash) = context.selection.prefix_hash else {
        return;
    };
    let Some(cached_tokens) = usage.and_then(|usage| usage.cached_prompt_tokens) else {
        return;
    };
    if cached_tokens > 0 {
        if is_local {
            let suffix = usage
                .and_then(|usage| usage.prompt_tokens)
                .unwrap_or(cached_tokens)
                .saturating_sub(cached_tokens);
            context.node.record_local_cache_hit_with_cost(
                context.model,
                prefix_hash,
                u32::try_from(cached_tokens).unwrap_or(u32::MAX),
                u32::try_from(suffix).unwrap_or(u32::MAX),
                crate::network::affinity::LocalCacheCost {
                    queue_delay_micros: cache_cost.map_or(0, |cost| cost.queue_delay_micros),
                    restore_micros: cache_cost.map_or(0, |cost| cost.restore_micros),
                    // The model-level observation was recorded above so each
                    // response contributes exactly once to its EWMA.
                    prefill_micros_per_token: None,
                },
            );
        }
        return;
    }

    let inventory_invalidated = is_local
        && context
            .node
            .invalidate_local_cache_evidence(context.model, prefix_hash);
    let lease_invalidated = context
        .affinity
        .forget_cache_lease(context.model, prefix_hash);
    if inventory_invalidated || lease_invalidated {
        tracing::debug!(
            model = context.model,
            prefix_hash,
            inventory_invalidated,
            lease_invalidated,
            "invalidated cache affinity after authoritative miss"
        );
    }
}

fn handle_retryable_route_model_context(
    target: &election::InferenceTarget,
) -> RouteModelDisposition {
    tracing::warn!(
        "Target {target:?} rejected request with context overflow-style 400, trying next"
    );
    RouteModelDisposition::Continue
}

fn handle_retryable_route_model_response_quality(
    target: &election::InferenceTarget,
    failure: ResponseQualityFailure,
) -> RouteModelDisposition {
    tracing::warn!(
        reason = failure.label(),
        "Target {target:?} returned low-quality success response, trying next"
    );
    RouteModelDisposition::Continue
}

fn handle_retryable_route_model_timeout(
    node: &mesh::Node,
    target: &election::InferenceTarget,
    state: &mut RouteModelState,
) -> RouteModelDisposition {
    state.timeout_attempts += 1;
    spawn_mesh_refresh_once(node, &mut state.refreshed);
    tracing::warn!("Target {target:?} timed out, trying next");
    RouteModelDisposition::Continue
}

fn handle_retryable_route_model_unavailable(
    node: &mesh::Node,
    target: &election::InferenceTarget,
    state: &mut RouteModelState,
) -> RouteModelDisposition {
    spawn_mesh_refresh_once(node, &mut state.refreshed);
    tracing::warn!("Target {target:?} unavailable, trying next");
    RouteModelDisposition::Continue
}

pub(crate) fn finalize_route_model_result(
    node: &mesh::Node,
    model: &str,
    _request: &BufferedHttpRequest,
    _route_started: Instant,
    _attempts: usize,
    result: RouteDispatchOutcome,
    target: &election::InferenceTarget,
) -> RouteDispatchOutcome {
    if let RouteDispatchOutcome::RespondedWithUsage {
        status_code, usage, ..
    } = result
    {
        node.record_prompt_shape(
            Some(model),
            usage.prompt_tokens,
            usage.completion_tokens,
            request_outcome_for_status(status_code, request_service_for_target(target)),
        );
    }
    result
}

fn record_route_model_attempt(
    node: &mesh::Node,
    model: &str,
    target: &election::InferenceTarget,
    queue_wait: Duration,
    attempt_time: Duration,
    attempt_result: &RouteAttemptResult,
) {
    node.record_inference_attempt_report(
        Some(model),
        target,
        attempt_report_for_result(attempt_result, queue_wait, attempt_time, false),
    );
}

#[cfg(test)]
#[path = "transport_route_model_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "transport_route_admission_tests.rs"]
mod admission_tests;
