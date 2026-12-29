use super::cache_cost::CacheCostObservation;
use crate::inference::election;
use crate::logging::OpenAiRouteObserver;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::openai::response_quality::{self, ResponseQualityFailure};
use crate::network::target_health::TargetHealthOutcome;
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_events::logging::identifiers::RequestId;

/// Detect an OpenAI-shaped error body carried as an SSE `data:` frame.
///
/// Embedded backends report mid-stream failures this way: HTTP stays 200 and
/// the terminal failure is a `{"error": {...}}` JSON frame. Recognizing it
/// lets stream relays distinguish a failed stream from a completed one in the
/// operations log instead of silently counting a contentless stream as
/// delivered.
pub(in crate::network::openai::response) fn sse_data_frame_is_openai_error(data: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
        return false;
    };
    sse_data_json_is_openai_error(&value)
}

pub(super) fn sse_data_json_is_openai_error(value: &serde_json::Value) -> bool {
    value
        .get("error")
        .is_some_and(|error| error.is_object() || error.is_string())
}

#[derive(Clone, Copy)]
pub(crate) struct RouteAttemptLoggingContext<'a> {
    pub(in crate::network::openai) request_id: RequestId,
    pub(in crate::network::openai) retry_policy: ResponseRetryPolicy,
    pub(in crate::network::openai) response_adapter: ResponseAdapter,
    pub(in crate::network::openai) responses_turn:
        Option<&'a std::sync::Arc<skippy_inference_api::responses::ResponsesTurn>>,
    pub(in crate::network::openai) route_observer: OpenAiRouteObserver<'a>,
    /// Hex-encoded `EndpointId` to echo back as `x-mesh-served-by` on
    /// delivery. See `RouteModelRequestContext::served_by_header`.
    pub(in crate::network::openai) served_by: Option<&'a str>,
    /// Where to record a peer's served-model response headers, when this
    /// attempt targets a remote peer this node is routing to (not serving).
    /// `None` on every attempt that isn't the `RemoteMesh` dispatch path.
    pub(in crate::network::openai) peer_served_model_sink: Option<&'a PeerServedModelSink>,
    /// The trust policy of the request this attempt serves, decided once at
    /// ingress: whether a turn a peer serves for it is audited.
    pub(in crate::network::openai) trust: crate::network::request_trust::RequestTrust,
    /// Local lifecycle observation and selected attempt requiring an audit.
    pub(in crate::network::openai) receipt_audit: Option<ReceiptAuditAttempt<'a>>,
}

#[derive(Clone, Copy)]
pub(in crate::network::openai) struct ReceiptAuditAttempt<'a> {
    pub(in crate::network::openai) observation_id: &'a str,
    pub(in crate::network::openai) attempt_id: uuid::Uuid,
}

/// A single-slot, write-once-per-attempt side channel for the peer's
/// served-model response headers, threaded through
/// [`RouteAttemptLoggingContext`] rather than added to [`RouteAttemptResult`]
/// — the latter is constructed at call sites across local, remote, and
/// adapted-response paths that have nothing to do with the `RemoteMesh`
/// dispatch path this exists for.
///
/// A plain `std::sync::Mutex` (not `RefCell`): route attempts run inside a
/// per-connection tokio task, and a type reachable from an `.await` point
/// must stay `Send`, which `RefCell` is not. The lock is never held across
/// an `.await`.
///
/// It is cleared before each attempt, so a retry never inherits the previous
/// peer's model. The headers are the peer's own unverified statement.
#[derive(Default)]
pub(crate) struct PeerServedModelSink(std::sync::Mutex<super::ServedModelHeaders>);

impl PeerServedModelSink {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(in crate::network::openai) fn set_served_model(&self, value: super::ServedModelHeaders) {
        *self.0.lock().unwrap() = value;
    }

    pub(crate) fn take_served_model(&self) -> super::ServedModelHeaders {
        std::mem::take(&mut *self.0.lock().unwrap())
    }

    /// Drop the recorded headers, before a new attempt records its own.
    pub(in crate::network::openai) fn clear(&self) {
        *self.0.lock().unwrap() = super::ServedModelHeaders::default();
    }
}

/// A single-slot side channel for the hex-encoded `EndpointId` of the peer that
/// actually delivered a routed attempt. Same threading rationale as
/// [`PeerServedModelSink`]: `RouteDispatchOutcome` is `Copy` and built on paths
/// that have nothing to do with which peer served, so the served peer id rides
/// this sink rather than being folded into the outcome.
///
/// Set where the delivered attempt returns and its chosen target is in scope,
/// so a request that never named an `x-mesh-target` still learns which peer
/// served it. Never invents a value: stays `None` when nothing was served or
/// the delivering target was this node's own local backend.
#[derive(Default)]
pub(crate) struct ServedByNodeIdSink(std::sync::Mutex<Option<String>>);

impl ServedByNodeIdSink {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(in crate::network::openai) fn set(&self, value: String) {
        *self.0.lock().unwrap() = Some(value);
    }

    pub(crate) fn take(&self) -> Option<String> {
        self.0.lock().unwrap().take()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::network::openai) enum RouteAttemptResult {
    Delivered {
        status_code: u16,
        usage: Option<TokenUsage>,
        cache_cost: Option<CacheCostObservation>,
        /// Digests over the REAL served response body (response body /
        /// tool_calls / reasoning), captured at the JSON-relay delivery point
        /// where the whole body — or, on a streamed delivery, the assembled
        /// result of the chunks actually sent to the client — is in hand.
        /// `Copy` (raw sha-256 bytes) so this variant stays `Copy`. Default
        /// (all-`None`) wherever no such body was assembled, so the terminal
        /// event simply omits those digests rather than fabricating any.
        output_digests: crate::plugin::openai_exchange::ExchangeOutputDigests,
    },
    RetryableTimeout,
    RetryableUnavailable,
    /// The peer answered 502–504 itself, or with a whole 200 that can't become
    /// the client's protocol. Treated like `RetryableUnavailable`, except that
    /// the same host is not retried on a fresh tunnel: the host is up and its
    /// backend is no use, so the request moves on. So it does from a peer that
    /// went silent when another host has the model: redialing it takes 10 s.
    RetryableUpstreamUnavailable,
    RetryableShedding {
        retry_after: std::time::Duration,
    },
    RetryableContextOverflow,
    /// The peer answered 402 before any body was relayed: a gate plugin on
    /// that host says this caller cannot pass right now (pay, present
    /// credit, ...). Generic to the host — the terms travel in the peer's
    /// response headers, which the host never reads. Another host may let
    /// the same request through, so the fan-out tries the next one.
    RetryableGateUnsatisfied,
    RetryableResponseQuality(ResponseQualityFailure),
    /// The response head (and possibly output) already reached the client, so
    /// the attempt is terminal: nothing is replayed on another target. It is
    /// still a failed inference, never a success.
    CommittedStreamFailure {
        status_code: u16,
        cause: CommittedStreamFailureCause,
    },
    ClientDisconnected,
}

/// Why a committed stream failed. Bounded on purpose: it labels routing
/// feedback and terminal events, never the backend's own message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::network::openai) enum CommittedStreamFailureCause {
    /// The upstream stream ended or broke before its terminal frame.
    Truncated,
    /// The upstream sent an explicit error frame inside a 200 stream.
    BackendError,
    /// The target asked to continue a held stream answered without
    /// confirming it continued the delivered text, so its answer could not
    /// be relayed into the caller's stream. It produced a well-formed
    /// response, so this is no mark against its health, but the resume ends
    /// here: the next target would be asked for the same thing.
    ContinuationNotConfirmed,
}

impl CommittedStreamFailureCause {
    pub(in crate::network::openai) fn reason(self) -> &'static str {
        match self {
            Self::Truncated => "upstream_stream_incomplete",
            Self::BackendError => "upstream_stream_error",
            Self::ContinuationNotConfirmed => "continuation_not_confirmed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::network::openai) struct ResponseRetryPolicy {
    pub(in crate::network::openai) context_overflow: bool,
    pub(in crate::network::openai) response_quality: bool,
    /// Retry an uncommitted busy or unavailable response while a fallback exists.
    pub(in crate::network::openai) availability: bool,
    /// Another host serving this model is left: a silent peer isn't waited for.
    pub(in crate::network::openai) next_host: bool,
    /// Try the next host on a 402 instead of relaying it.
    pub(in crate::network::openai) gate_unsatisfied: bool,
    /// The output cap the request set itself. A `length` stop that reached it
    /// is the reply the caller asked for, not a reason to try the next host.
    pub(in crate::network::openai) caller_completion_cap: Option<u32>,
}

impl ResponseRetryPolicy {
    pub(in crate::network::openai) fn next_target_available(available: bool) -> Self {
        Self {
            context_overflow: available,
            response_quality: available,
            availability: available,
            next_host: available,
            gate_unsatisfied: available,
            caller_completion_cap: None,
        }
    }

    /// The policy for the attempt on host `idx` of `hosts`. `automatic` means
    /// another model can take over once every host of this one is exhausted.
    pub(in crate::network::openai) fn for_host(idx: usize, hosts: usize, automatic: bool) -> Self {
        let next_host = idx + 1 < hosts;
        Self {
            // An answer the last host produced is terminal even for an automatic
            // directive: the model spill covers uncommitted exhaustion (busy,
            // unavailable, 402, context overflow), not a delivered response the
            // quality probe dislikes. A `finish_reason: length` reply is the
            // client's own `max_tokens` at work and recurs on every model, so
            // rejecting it here turned a served answer into "all eligible
            // automatic models exhausted" (CI smoke, max_tokens 4, 2026-11-08).
            response_quality: next_host,
            // Nor is a last host that goes quiet given up for another model,
            // which may not exist: it can still answer.
            next_host,
            ..Self::next_target_available(next_host || automatic)
        }
    }

    pub(in crate::network::openai) fn with_caller_completion_cap(self, cap: Option<u32>) -> Self {
        Self {
            caller_completion_cap: cap,
            ..self
        }
    }
}

/// Decides, from the probed headers alone and before a byte reaches the
/// client, whether this attempt should move on to the next target. Every
/// relay path calls it first so an uncommitted 402 or context overflow never
/// leaks to the client while another host could still serve the request.
pub(in crate::network::openai::response) fn retry_before_relay(
    probe: &super::probe::ResponseProbe,
    retry_policy: ResponseRetryPolicy,
) -> Option<RouteAttemptResult> {
    if retry_policy.availability {
        if probe.status_code == 429 {
            let retry_after = super::probe::peer_response_header_value(
                &probe.buffered,
                probe.header_end,
                "retry-after",
            )
            .and_then(|value| retry_after_seconds(&value, chrono::Utc::now()))
            .unwrap_or(2)
            .min(30);
            return Some(RouteAttemptResult::RetryableShedding {
                retry_after: std::time::Duration::from_secs(retry_after),
            });
        }
        if matches!(probe.status_code, 502..=504) {
            return Some(RouteAttemptResult::RetryableUpstreamUnavailable);
        }
    }
    if retry_policy.context_overflow && probe.retryable_context_overflow {
        return Some(RouteAttemptResult::RetryableContextOverflow);
    }
    if retry_policy.gate_unsatisfied && probe.status_code == 402 {
        return Some(RouteAttemptResult::RetryableGateUnsatisfied);
    }
    None
}

/// `Retry-After` is either delay-seconds or an HTTP-date (RFC 9110 §10.2.3).
/// A date already past means retry now.
fn retry_after_seconds(value: &str, now: chrono::DateTime<chrono::Utc>) -> Option<u64> {
    let value = value.trim();
    if let Ok(seconds) = value.parse::<u64>() {
        return Some(seconds);
    }
    let at = chrono::DateTime::parse_from_rfc2822(value).ok()?;
    Some((at.timestamp() - now.timestamp()).max(0) as u64)
}

pub(in crate::network::openai) fn route_attempt_result_label(
    result: &RouteAttemptResult,
) -> &'static str {
    match result {
        RouteAttemptResult::Delivered { .. } => "delivered",
        RouteAttemptResult::RetryableTimeout => "retryable_timeout",
        RouteAttemptResult::RetryableUnavailable => "retryable_unavailable",
        RouteAttemptResult::RetryableUpstreamUnavailable => "retryable_upstream_unavailable",
        RouteAttemptResult::RetryableShedding { .. } => "retryable_shedding",
        RouteAttemptResult::RetryableContextOverflow => "retryable_context_overflow",
        RouteAttemptResult::RetryableGateUnsatisfied => "retryable_gate_unsatisfied",
        RouteAttemptResult::RetryableResponseQuality(_) => "retryable_response_quality",
        RouteAttemptResult::CommittedStreamFailure {
            cause: CommittedStreamFailureCause::Truncated,
            ..
        } => "committed_stream_failure",
        RouteAttemptResult::CommittedStreamFailure {
            cause: CommittedStreamFailureCause::BackendError,
            ..
        } => "committed_stream_backend_error",
        RouteAttemptResult::CommittedStreamFailure {
            cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
            ..
        } => "continuation_not_confirmed",
        RouteAttemptResult::ClientDisconnected => "client_disconnected",
    }
}

pub(in crate::network::openai) fn target_health_outcome_for_attempt(
    result: &RouteAttemptResult,
) -> TargetHealthOutcome {
    match result {
        RouteAttemptResult::Delivered { status_code, .. } if (200..300).contains(status_code) => {
            TargetHealthOutcome::Success
        }
        RouteAttemptResult::Delivered { status_code, .. } if (500..600).contains(status_code) => {
            TargetHealthOutcome::Unavailable
        }
        RouteAttemptResult::Delivered { status_code, .. } if *status_code == 402 => {
            TargetHealthOutcome::GateUnsatisfied
        }
        RouteAttemptResult::Delivered { .. } => TargetHealthOutcome::Rejected,
        RouteAttemptResult::RetryableGateUnsatisfied => TargetHealthOutcome::GateUnsatisfied,
        RouteAttemptResult::RetryableShedding { retry_after } => TargetHealthOutcome::Shedding {
            retry_after: *retry_after,
        },
        RouteAttemptResult::RetryableTimeout => TargetHealthOutcome::Timeout,
        RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => TargetHealthOutcome::Unavailable,
        RouteAttemptResult::RetryableContextOverflow => TargetHealthOutcome::ContextOverflow,
        RouteAttemptResult::RetryableResponseQuality(_) => TargetHealthOutcome::Rejected,
        // A healthy host that would not continue someone else's answer.
        RouteAttemptResult::CommittedStreamFailure {
            cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
            ..
        } => TargetHealthOutcome::Rejected,
        RouteAttemptResult::CommittedStreamFailure { .. } => TargetHealthOutcome::Unavailable,
        RouteAttemptResult::ClientDisconnected => TargetHealthOutcome::ClientDisconnected,
    }
}

pub(in crate::network::openai) fn is_disconnect_kind(kind: std::io::ErrorKind) -> bool {
    matches!(
        kind,
        std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::NotConnected
            | std::io::ErrorKind::UnexpectedEof
    )
}

/// Tags I/O errors during response relay with their socket direction so an
/// upstream backend reset (`ConnectionReset`, `BrokenPipe`, `UnexpectedEof`)
/// is never misclassified as a downstream client disconnect.
#[derive(Debug)]
pub(in crate::network::openai::response) enum RelayIoError {
    UpstreamRead(std::io::Error),
    DownstreamWrite(std::io::Error),
}

impl std::fmt::Display for RelayIoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UpstreamRead(err) => write!(f, "upstream read error: {err}"),
            Self::DownstreamWrite(err) => write!(f, "downstream write error: {err}"),
        }
    }
}

impl std::error::Error for RelayIoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UpstreamRead(err) | Self::DownstreamWrite(err) => Some(err),
        }
    }
}

/// Whether `err` failed writing to the client: some of the response may
/// already be on the wire.
pub(in crate::network::openai::response) fn is_downstream_write_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<RelayIoError>(),
            Some(RelayIoError::DownstreamWrite(_))
        )
    })
}

pub(in crate::network::openai::response) fn is_disconnect_io_error(err: &std::io::Error) -> bool {
    is_disconnect_kind(err.kind())
}

pub(in crate::network::openai::response) fn is_client_disconnect_error(
    err: &anyhow::Error,
) -> bool {
    for cause in err.chain() {
        if let Some(relay_err) = cause.downcast_ref::<RelayIoError>() {
            return match relay_err {
                RelayIoError::UpstreamRead(_) => false,
                RelayIoError::DownstreamWrite(io_err) => is_disconnect_kind(io_err.kind()),
            };
        }
    }
    err.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .map(|io_err| is_disconnect_kind(io_err.kind()))
            .unwrap_or(false)
    })
}

pub(in crate::network::openai) fn is_timeout_error(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .map(|io_err| io_err.kind() == std::io::ErrorKind::TimedOut)
            .unwrap_or(false)
            || cause.is::<tokio::time::error::Elapsed>()
    })
}

fn response_message_text(json: &serde_json::Value) -> Option<String> {
    fn value_to_text(value: &serde_json::Value) -> Option<String> {
        match value {
            serde_json::Value::String(text) => Some(text.clone()),
            serde_json::Value::Object(map) => map
                .get("message")
                .and_then(value_to_text)
                .or_else(|| map.get("error").and_then(value_to_text)),
            _ => None,
        }
    }

    value_to_text(json)
}

pub(in crate::network::openai::response) fn is_retryable_context_overflow_response(
    body: &[u8],
) -> bool {
    let text = serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|json| response_message_text(&json))
        .unwrap_or_else(|| String::from_utf8_lossy(body).to_string())
        .to_ascii_lowercase();

    let mentions_context = [
        "context", "n_ctx", "ctx", "prompt", "token", "slot", "window",
    ]
    .into_iter()
    .any(|needle| text.contains(needle));
    let mentions_limit = [
        "exceed",
        "overflow",
        "too long",
        "too many",
        "greater than",
        "longer than",
        "limit",
        "maximum",
    ]
    .into_iter()
    .any(|needle| text.contains(needle));

    mentions_context && mentions_limit
}

/// Parse only upstream-reported token usage. Chat Completions and Responses
/// use different names for prompt and completion counts; both map into the
/// shared contract without deriving or estimating missing values.
pub(in crate::network::openai) fn parse_token_usage_from_json_body(
    body: &[u8],
) -> Option<TokenUsage> {
    let json = serde_json::from_slice::<serde_json::Value>(body).ok()?;
    parse_token_usage_from_json(&json)
}

pub(super) fn parse_token_usage_from_json(json: &serde_json::Value) -> Option<TokenUsage> {
    let usage = json.get("usage")?;
    let cached_prompt_tokens = usage
        .get("prompt_tokens_details")
        .or_else(|| usage.get("input_tokens_details"))
        .and_then(|details| details.get("cached_tokens"))
        .and_then(serde_json::Value::as_u64);
    TokenUsage::from_counts(
        usage
            .get("prompt_tokens")
            .or_else(|| usage.get("input_tokens"))
            .and_then(serde_json::Value::as_u64),
        usage
            .get("completion_tokens")
            .or_else(|| usage.get("output_tokens"))
            .and_then(serde_json::Value::as_u64),
        usage
            .get("total_tokens")
            .and_then(serde_json::Value::as_u64),
    )
    .map(|usage| usage.with_cached_prompt_tokens(cached_prompt_tokens))
}

pub(in crate::network::openai::response) fn retryable_quality_result(
    body: &[u8],
    policy: ResponseRetryPolicy,
) -> Option<RouteAttemptResult> {
    if !policy.response_quality {
        return None;
    }
    let failure = response_quality::failure_from_json_body(body, policy.caller_completion_cap)?;
    tracing::warn!(
        reason = failure.label(),
        "API proxy: upstream returned retryable low-quality success response before commit"
    );
    Some(RouteAttemptResult::RetryableResponseQuality(failure))
}

fn delivered_attempt_outcome(status_code: u16) -> crate::network::metrics::AttemptOutcome {
    match status_code {
        200..=299 => crate::network::metrics::AttemptOutcome::Success,
        400..=499 => crate::network::metrics::AttemptOutcome::Rejected,
        500..=599 => crate::network::metrics::AttemptOutcome::Unavailable,
        _ => crate::network::metrics::AttemptOutcome::Rejected,
    }
}

pub(in crate::network::openai) fn request_outcome_for_status(
    status_code: u16,
    service: crate::network::metrics::RequestService,
) -> crate::network::metrics::RequestOutcome {
    match status_code {
        200..=299 => crate::network::metrics::RequestOutcome::Success(service),
        _ => crate::network::metrics::RequestOutcome::Rejected(service),
    }
}

pub(in crate::network::openai::response) fn retryable_route_result_from_error(
    err: &anyhow::Error,
) -> RouteAttemptResult {
    if is_timeout_error(err) {
        RouteAttemptResult::RetryableTimeout
    } else {
        RouteAttemptResult::RetryableUnavailable
    }
}

pub(in crate::network::openai) fn attempt_outcome_for_result(
    result: &RouteAttemptResult,
) -> crate::network::metrics::AttemptOutcome {
    match result {
        RouteAttemptResult::Delivered { status_code, .. } => {
            delivered_attempt_outcome(*status_code)
        }
        RouteAttemptResult::RetryableTimeout => crate::network::metrics::AttemptOutcome::Timeout,
        RouteAttemptResult::RetryableUnavailable
        | RouteAttemptResult::RetryableUpstreamUnavailable => {
            crate::network::metrics::AttemptOutcome::Unavailable
        }
        RouteAttemptResult::RetryableShedding { .. } => {
            crate::network::metrics::AttemptOutcome::Rejected
        }
        RouteAttemptResult::RetryableContextOverflow => {
            crate::network::metrics::AttemptOutcome::ContextOverflow
        }
        RouteAttemptResult::RetryableGateUnsatisfied => {
            crate::network::metrics::AttemptOutcome::Rejected
        }
        RouteAttemptResult::RetryableResponseQuality(_) => {
            crate::network::metrics::AttemptOutcome::Rejected
        }
        RouteAttemptResult::CommittedStreamFailure {
            cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
            ..
        } => crate::network::metrics::AttemptOutcome::Rejected,
        RouteAttemptResult::CommittedStreamFailure { .. } => {
            crate::network::metrics::AttemptOutcome::Unavailable
        }
        RouteAttemptResult::ClientDisconnected => {
            crate::network::metrics::AttemptOutcome::Unavailable
        }
    }
}

/// An attempt's report for routing metrics and analytics.
///
/// Analytics separates a stream that failed after it started, and a client
/// that disconnected, from a target that was unavailable. Routing metrics keep
/// scoring them as before; `score_client_disconnect` says whether this call
/// site counts a client disconnect against the target at all.
pub(in crate::network::openai) fn attempt_report_for_result(
    result: &RouteAttemptResult,
    queue_wait: std::time::Duration,
    attempt_time: std::time::Duration,
    score_client_disconnect: bool,
) -> crate::mesh::InferenceAttemptReport {
    use crate::inference_analytics::RouteOutcome;

    let metrics_outcome = attempt_outcome_for_result(result);
    let (route_outcome, metrics_outcome) = match result {
        RouteAttemptResult::ClientDisconnected => (
            RouteOutcome::ClientDisconnected,
            score_client_disconnect.then_some(metrics_outcome),
        ),
        // Not scored against the target: it answered, only not as a
        // continuation (see `target_health_outcome_for_attempt`).
        RouteAttemptResult::CommittedStreamFailure {
            cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
            ..
        } => (metrics_outcome.into(), None),
        RouteAttemptResult::CommittedStreamFailure { .. } => {
            (RouteOutcome::StreamFailed, Some(metrics_outcome))
        }
        _ => (metrics_outcome.into(), Some(metrics_outcome)),
    };
    crate::mesh::InferenceAttemptReport {
        queue_wait,
        attempt_time,
        metrics_outcome,
        route_outcome,
        completion_tokens: completion_tokens_for_result(result),
    }
}

pub(in crate::network::openai) fn completion_tokens_for_result(
    result: &RouteAttemptResult,
) -> Option<u64> {
    match result {
        RouteAttemptResult::Delivered { usage, .. } => {
            usage.and_then(|usage| usage.completion_tokens)
        }
        _ => None,
    }
}

pub(in crate::network::openai) fn request_service_for_target(
    target: &election::InferenceTarget,
) -> crate::network::metrics::RequestService {
    match target {
        election::InferenceTarget::Local(_) => crate::network::metrics::RequestService::Local,
        election::InferenceTarget::Remote(_) | election::InferenceTarget::None => {
            crate::network::metrics::RequestService::Remote
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_automatic_request_still_waits_for_its_last_host() {
        let last = ResponseRetryPolicy::for_host(1, 2, true);
        assert!(last.availability, "another model can still take over");
        assert!(!last.next_host && !last.response_quality);
        assert_eq!(
            ResponseRetryPolicy::for_host(0, 2, false),
            ResponseRetryPolicy::next_target_available(true)
        );
        assert_eq!(
            ResponseRetryPolicy::for_host(1, 2, false),
            ResponseRetryPolicy::next_target_available(false)
        );
    }

    fn probe(status_code: u16) -> super::super::probe::ResponseProbe {
        super::super::probe::ResponseProbe {
            buffered: Vec::new(),
            header_end: 0,
            status_code,
            retryable_context_overflow: false,
        }
    }

    #[test]
    fn busy_headers_retry_before_commit_and_honor_retry_after() {
        let policy = ResponseRetryPolicy::next_target_available(true);
        for (value, seconds) in [("7", 7), ("999", 30), ("invalid", 2)] {
            let mut busy = probe(429);
            busy.buffered =
                format!("HTTP/1.1 429 Too Many Requests\r\nRetry-After: {value}\r\n\r\n")
                    .into_bytes();
            busy.header_end = busy.buffered.len();
            assert_eq!(
                retry_before_relay(&busy, policy),
                Some(RouteAttemptResult::RetryableShedding {
                    retry_after: std::time::Duration::from_secs(seconds),
                })
            );
        }
        for status in [502, 503, 504] {
            assert_eq!(
                retry_before_relay(&probe(status), policy),
                Some(RouteAttemptResult::RetryableUpstreamUnavailable)
            );
        }
        assert_eq!(retry_before_relay(&probe(500), policy), None);
        assert_eq!(
            retry_before_relay(
                &probe(429),
                ResponseRetryPolicy::next_target_available(false)
            ),
            None
        );
    }

    #[test]
    fn retry_after_accepts_an_http_date() {
        let now = chrono::DateTime::parse_from_rfc2822("Wed, 21 Oct 2015 07:28:00 GMT")
            .unwrap()
            .with_timezone(&chrono::Utc);
        assert_eq!(
            retry_after_seconds("Wed, 21 Oct 2015 07:28:12 GMT", now),
            Some(12)
        );
        assert_eq!(
            retry_after_seconds("Wed, 21 Oct 2015 07:27:00 GMT", now),
            Some(0)
        );
        assert_eq!(retry_after_seconds(" 5 ", now), Some(5));
        assert_eq!(retry_after_seconds("soon", now), None);
    }

    #[test]
    fn a_402_moves_to_the_next_host_before_relay_only_while_one_exists() {
        let more_hosts = ResponseRetryPolicy::next_target_available(true);
        let last_host = ResponseRetryPolicy::next_target_available(false);
        assert_eq!(
            retry_before_relay(&probe(402), more_hosts),
            Some(RouteAttemptResult::RetryableGateUnsatisfied)
        );
        // The last host's 402 is relayed: the client sees the gate's own
        // verdict and headers, never a synthesized error.
        assert_eq!(retry_before_relay(&probe(402), last_host), None);
        for status in [200, 400, 401, 403, 500] {
            assert_eq!(
                retry_before_relay(&probe(status), more_hosts),
                None,
                "{status}"
            );
        }
        // Either shape of the verdict caches the (model, host) pair.
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::RetryableGateUnsatisfied),
            TargetHealthOutcome::GateUnsatisfied
        );
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::Delivered {
                status_code: 402,
                usage: None,
                cache_cost: None,
                output_digests: Default::default(),
            }),
            TargetHealthOutcome::GateUnsatisfied
        );
    }
    use crate::network::openai::response_quality::ResponseQualityFailure;
    use std::time::Duration;

    #[test]
    fn caller_capped_empty_reply_does_not_select_another_target() {
        let body = br#"{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"length"}],"usage":{"completion_tokens":16}}"#;
        let policy = ResponseRetryPolicy::next_target_available(true);
        assert!(
            retryable_quality_result(body, policy.with_caller_completion_cap(Some(16))).is_none()
        );
        assert!(matches!(
            retryable_quality_result(body, policy),
            Some(RouteAttemptResult::RetryableResponseQuality(
                ResponseQualityFailure::LengthFinishReason
            ))
        ));
        let empty = br#"{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"stop"}]}"#;
        assert!(matches!(
            retryable_quality_result(empty, policy),
            Some(RouteAttemptResult::RetryableResponseQuality(
                ResponseQualityFailure::EmptyAssistantOutput
            ))
        ));
    }

    #[test]
    fn test_route_attempt_result_label_values() {
        assert_eq!(
            route_attempt_result_label(&RouteAttemptResult::Delivered {
                status_code: 200,
                usage: None,
                cache_cost: None,
                output_digests: Default::default(),
            }),
            "delivered"
        );
        assert_eq!(
            route_attempt_result_label(&RouteAttemptResult::RetryableTimeout),
            "retryable_timeout"
        );
        assert_eq!(
            route_attempt_result_label(&RouteAttemptResult::RetryableUnavailable),
            "retryable_unavailable"
        );
        assert_eq!(
            route_attempt_result_label(&RouteAttemptResult::RetryableContextOverflow),
            "retryable_context_overflow"
        );
        assert_eq!(
            route_attempt_result_label(&RouteAttemptResult::RetryableResponseQuality(
                ResponseQualityFailure::EmptyAssistantOutput
            )),
            "retryable_response_quality"
        );
        assert_eq!(
            route_attempt_result_label(&RouteAttemptResult::ClientDisconnected),
            "client_disconnected"
        );
    }

    #[test]
    fn test_target_health_outcome_for_attempt_values() {
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::Delivered {
                status_code: 200,
                usage: None,
                cache_cost: None,
                output_digests: Default::default(),
            }),
            TargetHealthOutcome::Success
        );
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::Delivered {
                status_code: 503,
                usage: None,
                cache_cost: None,
                output_digests: Default::default(),
            }),
            TargetHealthOutcome::Unavailable
        );
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::Delivered {
                status_code: 400,
                usage: None,
                cache_cost: None,
                output_digests: Default::default(),
            }),
            TargetHealthOutcome::Rejected
        );
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::RetryableContextOverflow),
            TargetHealthOutcome::ContextOverflow
        );
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::RetryableResponseQuality(
                ResponseQualityFailure::LengthFinishReason
            )),
            TargetHealthOutcome::Rejected
        );
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::RetryableTimeout),
            TargetHealthOutcome::Timeout
        );
        assert_eq!(
            target_health_outcome_for_attempt(&RouteAttemptResult::CommittedStreamFailure {
                status_code: 200,
                cause: CommittedStreamFailureCause::ContinuationNotConfirmed,
            }),
            TargetHealthOutcome::Rejected
        );
    }
    #[test]
    fn token_usage_parser_supports_chat_responses_and_absence() {
        let chat = serde_json::json!({
            "usage": {
                "prompt_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens": 3,
                "total_tokens": 8
            }
        });
        let responses = serde_json::json!({
            "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9}
        });

        assert_eq!(
            parse_token_usage_from_json_body(chat.to_string().as_bytes()),
            Some(TokenUsage {
                prompt_tokens: Some(5),
                cached_prompt_tokens: Some(4),
                completion_tokens: Some(3),
                total_tokens: Some(8),
            })
        );
        assert_eq!(
            parse_token_usage_from_json_body(responses.to_string().as_bytes()),
            Some(TokenUsage {
                prompt_tokens: Some(5),
                cached_prompt_tokens: None,
                completion_tokens: Some(4),
                total_tokens: Some(9),
            })
        );
        assert_eq!(
            parse_token_usage_from_json_body(br#"{"usage":{"prompt_tokens":"five"}}"#),
            None
        );
        assert_eq!(
            parse_token_usage_from_json_body(
                br#"{"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":7}}"#
            ),
            None
        );
        assert_eq!(parse_token_usage_from_json_body(br#"{"usage":{"prompt_tokens":18446744073709551615,"completion_tokens":1,"total_tokens":0}}"#), None);
    }

    #[tokio::test]
    async fn test_is_timeout_error_accepts_concrete_timeout_types_only() {
        let io_timeout = anyhow::Error::from(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "socket timed out",
        ));
        let elapsed_timeout = anyhow::Error::from(
            tokio::time::timeout(Duration::from_millis(1), std::future::pending::<()>())
                .await
                .unwrap_err(),
        );
        let generic_timeout_text = anyhow::anyhow!("context timeout budget exceeded");

        assert!(is_timeout_error(&io_timeout));
        assert!(is_timeout_error(&elapsed_timeout));
        assert!(!is_timeout_error(&generic_timeout_text));
    }
    #[test]
    fn test_is_retryable_context_overflow_response_detects_llama_style_message() {
        let body = br#"{"error":{"message":"prompt tokens exceed context window (n_ctx=4096)"}}"#;
        assert!(is_retryable_context_overflow_response(body));
        assert!(!is_retryable_context_overflow_response(
            br#"{"error":{"message":"missing required field: messages"}}"#
        ));
    }
    #[test]
    fn a_request_refused_by_the_local_kv_reserve_is_retried_elsewhere() {
        let body = br#"{"error":{"message":"request requires 6 KV tokens, which exceeds the 5 of the 10-token runtime pool that mesh requests may use; the rest is reserved for local requests"}}"#;
        assert!(is_retryable_context_overflow_response(body));
    }
}
