//! Terminal emission and outcome recording for normalized chat SSE.
use super::{
    CacheCostObservation, CommittedStreamFailureCause, RouteAttemptResult, StreamedChatAssembly,
    normalized_stream_is_truncated,
};
use crate::logging::{OpenAiRouteObserver, OpenAiStreamArtifactCapture};
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::response::stream_resume;
use anyhow::{Result, anyhow};
use mesh_llm_events::logging::events::TokenUsage;
use tokio::io::AsyncWriteExt;

pub(super) async fn finish_normalized_chat_stream(
    tcp_stream: &mut ClientStream,
    route_observer: OpenAiRouteObserver<'_>,
    progress: (bool, bool, bool),
    mut response_capture: Option<OpenAiStreamArtifactCapture>,
    assembly: &StreamedChatAssembly,
    observed_usage: Option<TokenUsage>,
    observed_cache_cost: Option<CacheCostObservation>,
) -> Result<RouteAttemptResult> {
    let (done_seen, upstream_error_seen, body_cut) = progress;
    if upstream_error_seen {
        tcp_stream.record_exchange_outcome("backend_error");
    }
    let body_cut = body_cut && !done_seen;
    if !done_seen && !upstream_error_seen && (!assembly.finished || assembly.multi_choice) {
        // A clean EOF without [DONE] may still be valid on the receiving peer.
        let _ = super::write_incomplete_chat_error(tcp_stream, &mut response_capture).await;
    }
    if body_cut || normalized_stream_is_truncated(done_seen, upstream_error_seen) {
        tcp_stream.finish_wire_bytes(
            skippy_inference_api::wire_bytes::WireBytesIncomplete::TransportError,
        );
    }
    // The missing closing chunk tells a mesh peer about the cut. A stream that ended
    // properly without `[DONE]` goes on as it came: the peer's endpoint may allow it.
    if !(body_cut && tcp_stream.is_mesh_peer()) {
        let _ = tcp_stream.write_all(b"0\r\n\r\n").await;
    }
    let _ = tcp_stream.shutdown().await;
    if upstream_error_seen {
        route_observer.stream_error("upstream_stream_error");
        return Ok(RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::BackendError,
        });
    }
    if !done_seen {
        route_observer.stream_error("upstream_stream_incomplete");
        return Err(anyhow!("upstream chat stream ended before [DONE]"));
    }
    route_observer.complete_stream_response_capture(response_capture);
    // The caller's terminal usage frame already stitches the continuation's raw
    // count with the tokens delivered before the resume (continue_chunk), so the
    // parent completion event must report the same stitched numbers. Per-attempt
    // accounting in the Delivered result keeps the continuation's raw count.
    let parent_usage = observed_usage.map(stream_resume::stitched_usage);
    route_observer.stream_completed(parent_usage);
    Ok(RouteAttemptResult::Delivered {
        status_code: 200,
        usage: observed_usage,
        cache_cost: observed_cache_cost,
        output_digests: assembly.output_digests(),
    })
}
