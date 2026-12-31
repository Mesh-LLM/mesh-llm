mod body_reader;
mod cache_cost;
mod cancellation;
mod captured_responses;
mod chat_stream;
mod common;
mod completions_stream_digest;
mod delivered_count;
mod dispatch;
mod external_endpoint;
pub(crate) use external_endpoint::endpoint_url;
mod json_adaptation;
mod local_stream;
#[cfg(feature = "bench-support")]
pub(crate) mod local_stream_bench;
mod local_upstream;
mod models;
pub(crate) mod prepared_dispatch;
mod probe;
mod raw_stream_inspector;
mod receipt_watch;
mod relay;
mod routing;
mod send;
mod served_model_headers;
mod shared_responses_stream;
mod sse_frames;
pub(super) mod stream_resume;
mod stream_translation;

pub(in crate::network::openai) use body_reader::BodyReader;
pub(super) use cache_cost::CacheCostObservation;
pub(crate) use captured_responses::{CapturedResponsesOutcome, capture_responses_events};
pub(super) use common::{
    CommittedStreamFailureCause, ReceiptAuditAttempt, ResponseRetryPolicy,
    RouteAttemptLoggingContext, RouteAttemptResult, attempt_outcome_for_result,
    attempt_report_for_result, completion_tokens_for_result, is_disconnect_kind,
    parse_token_usage_from_json_body, request_outcome_for_status, request_service_for_target,
    route_attempt_result_label, target_health_outcome_for_attempt,
};
pub(crate) use common::{PeerServedModelSink, ServedByNodeIdSink};
pub(super) use external_endpoint::route_http_endpoint_attempt;
pub(crate) use local_stream::{
    LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE, is_in_local_direct_stream,
    local_direct_stream_fallback_error,
};
#[cfg(test)]
pub(crate) use local_stream::{is_local_direct_stream_fallback_error, scope_local_direct_stream};
pub(in crate::network::openai) use local_upstream::acquire_local_attempt_upstream;
pub(crate) use models::{
    error_response as model_error_response, models_response, skippy_models_response,
};
pub(in crate::network::openai) use probe::{
    ResponseBodyReadLimits, ResponseProbe, probe_http_response, probe_http_response_local,
    try_parse_response_headers,
};
pub(super) use routing::{route_local_attempt, route_remote_attempt};
pub(crate) use send::{
    append_safe_header, is_valid_header_name, send_400, send_400_observed, send_409_observed,
    send_503, send_503_observed, send_503_with_code_observed, send_error, send_error_observed,
    send_json_with_status_and_headers_observed, send_model_not_ready_observed,
    send_plugin_denial_observed, send_route_not_found_observed,
};
pub(crate) use served_model_headers::ServedModelHeaders;
pub(super) use stream_translation::StreamedChatAssembly;
pub(super) use stream_translation::close_incomplete_chat;

#[cfg(test)]
pub(crate) use probe::TEST_RESPONSE_FIRST_BYTE_TIMEOUT;
