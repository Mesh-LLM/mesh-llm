use super::http1_sink::{
    ChatResponseHead, ChatStreamTrailers, CommittedChatStreamSink, ResponseExchangeSink,
    TransportWriteError, is_header_value_safe,
};
use super::{LocalChatInput, is_local_direct_stream_fallback_error, scope_local_direct_stream};
use crate::logging::{OpenAiRouteObserver, OpenAiStreamArtifactCapture};
use crate::mesh;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::openai::response::cache_cost::{
    CacheCostObservation, parse_cache_cost_from_timings,
};
use crate::network::openai::response::common::{
    CommittedStreamFailureCause, ResponseRetryPolicy, RouteAttemptResult, retryable_quality_result,
};
use crate::network::openai::response::probe::local_direct_backend_timeout;
use crate::network::openai::response::served_model_headers::ServedModelHeaders;
use crate::network::openai::response::stream_translation::StreamedChatAssembly;
use bytes::Bytes;
use futures_util::{FutureExt, StreamExt};
use mesh_llm_events::logging::events::TokenUsage;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::chat::identifiers::{
    ChatStreamNormalizationState, normalize_chat_completion_json_body,
};
use skippy_inference_api::generation::{GenerationEvent, GenerationEventStream, GenerationRequest};
use skippy_inference_api::{
    CancellationToken, ChatCompletionChunk, ChatCompletionResponse, InferenceBackend,
    InferenceError, InferenceErrorKind, InferenceRequestClass, InferenceRequestContext,
    InferenceRequestTier, InferenceSessionStream, StreamCancelReason, Usage, capsule_id_is_valid,
    completion_id, now_unix_secs, set_chat_skippy_hooks_enabled,
};
use std::sync::Arc;
use std::time::Duration;

const MAX_BURST_CHUNKS: usize = 8;
const MAX_BURST_BYTES: usize = 8 * 1024;

pub(super) struct LocalTurnMeta<'a> {
    pub(super) model: Option<&'a str>,
    pub(super) private: bool,
    pub(super) request_id: RequestId,
    pub(super) response_adapter: ResponseAdapter,
    pub(super) served_by: Option<&'a str>,
    pub(super) served_model: Option<&'a ServedModelHeaders>,
    pub(super) retry_policy: ResponseRetryPolicy,
    pub(super) route_observer: OpenAiRouteObserver<'a>,
}

struct CancelOnDrop {
    token: CancellationToken,
    armed: bool,
    reason: StreamCancelReason,
}

impl CancelOnDrop {
    fn new(token: CancellationToken) -> Self {
        Self {
            token,
            armed: true,
            reason: StreamCancelReason::ClientDisconnected,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }

    fn cancel_now(&mut self, reason: StreamCancelReason) {
        self.armed = false;
        self.token.cancel_with_reason(reason);
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.cancel_with_reason(self.reason);
        }
    }
}

fn build_request_context(
    request_id: RequestId,
    private: bool,
    is_streaming: bool,
) -> InferenceRequestContext {
    let tier = match mesh::request_tier::current_request_tier() {
        mesh::request_tier::InferenceRequestTier::Mesh => InferenceRequestTier::Mesh,
        mesh::request_tier::InferenceRequestTier::Trusted => InferenceRequestTier::Trusted,
        mesh::request_tier::InferenceRequestTier::Local => InferenceRequestTier::Local,
    };
    let ctx = InferenceRequestContext::with_request_id(skippy_inference_api::RequestId::from(
        request_id.as_uuid(),
    ))
    .with_request_class(InferenceRequestClass::new(tier, private));
    if is_streaming {
        ctx.with_stream_usage_observation()
    } else {
        ctx
    }
}

fn token_usage_from_skippy(usage: &Usage) -> TokenUsage {
    TokenUsage {
        prompt_tokens: Some(u64::from(usage.prompt_tokens)),
        cached_prompt_tokens: usage
            .prompt_tokens_details
            .as_ref()
            .map(|details| u64::from(details.cached_tokens)),
        completion_tokens: Some(u64::from(usage.completion_tokens)),
        total_tokens: Some(u64::from(usage.total_tokens)),
    }
}

fn is_usage_only_chunk(chunk: &ChatCompletionChunk) -> bool {
    chunk.choices.is_empty() && chunk.usage.is_some()
}

fn is_finish_chunk(chunk: &ChatCompletionChunk) -> bool {
    !chunk.choices.is_empty()
        && chunk
            .choices
            .iter()
            .all(|choice| choice.finish_reason.is_some())
}

fn estimated_chunk_bytes(chunk: &ChatCompletionChunk) -> usize {
    let mut size = 128;
    for choice in &chunk.choices {
        if let Some(content) = choice.delta.content.as_deref() {
            size += content.len();
        }
        if let Some(reasoning) = choice.delta.reasoning_content.as_deref() {
            size += reasoning.len();
        }
        if choice.delta.tool_calls.is_some() {
            size += 256;
        }
    }
    size
}

async fn sleep_until_optional(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(instant) => tokio::time::sleep_until(instant).await,
        None => std::future::pending().await,
    }
}

fn local_direct_first_byte_deadline() -> Option<tokio::time::Instant> {
    local_direct_backend_timeout()
        .and_then(|timeout| tokio::time::Instant::now().checked_add(timeout))
}

pub(super) async fn execute_local_chat_turn<S: ResponseExchangeSink>(
    backend: Arc<dyn InferenceBackend>,
    sink: S,
    input: LocalChatInput,
    meta: LocalTurnMeta<'_>,
) -> Option<RouteAttemptResult> {
    let is_streaming = input.chat.stream;
    let include_usage = input.chat.include_usage();
    let request_model = input.chat.model.clone();
    let context = build_request_context(meta.request_id, meta.private, is_streaming);
    let cancel = CancelOnDrop::new(context.cancellation_token());

    let mut generation_request = GenerationRequest::from(input.chat);
    if meta.private {
        set_chat_skippy_hooks_enabled(&mut generation_request, false);
    }

    let observer =
        super::lifecycle::LocalExecution::start(meta.request_id, &request_model, is_streaming);
    let observed_context = context.clone();
    let result = if is_streaming {
        execute_streaming(
            backend,
            sink,
            generation_request,
            context,
            cancel,
            StreamingTurnContext {
                request_model,
                include_usage,
                obfuscate: input.obfuscate,
                client_nonce: &input.client_nonce,
                nonce_origin: input.nonce_origin.as_deref(),
                meta,
            },
        )
        .await
    } else {
        execute_non_streaming(
            backend,
            sink,
            generation_request,
            context,
            cancel,
            NonStreamingTurnContext {
                client_nonce: &input.client_nonce,
                nonce_origin: input.nonce_origin.as_deref(),
                meta,
            },
        )
        .await
    };
    observer.finish(result.as_ref(), observed_context.exchange_id());
    result
}

struct StreamingTurnContext<'a> {
    request_model: String,
    include_usage: bool,
    obfuscate: bool,
    client_nonce: &'a str,
    nonce_origin: Option<&'a str>,
    meta: LocalTurnMeta<'a>,
}

struct NonStreamingTurnContext<'a> {
    client_nonce: &'a str,
    nonce_origin: Option<&'a str>,
    meta: LocalTurnMeta<'a>,
}

enum OpenOutcome<S, T> {
    Ready(S, T),
    Done(Option<RouteAttemptResult>),
}

#[allow(clippy::too_many_arguments)]
async fn run_backend_open<S, T, F>(
    sink: S,
    context: &InferenceRequestContext,
    cancel: &mut CancelOnDrop,
    deadline: Option<tokio::time::Instant>,
    client_nonce: &str,
    nonce_origin: Option<&str>,
    meta: &LocalTurnMeta<'_>,
    open_fut: F,
) -> OpenOutcome<S, T>
where
    S: ResponseExchangeSink,
    F: std::future::Future<Output = Result<T, InferenceError>>,
{
    enum Race<T> {
        Disconnected(Option<StreamCancelReason>),
        TimedOut,
        Finished(Result<T, InferenceError>),
    }

    let outcome = {
        let scoped = scope_local_direct_stream(open_fut);
        tokio::pin!(scoped);
        let sleep = sleep_until_optional(deadline);
        tokio::pin!(sleep);

        tokio::select! {
            biased;
            reason = sink.wait_disconnect() => {
                cancel.cancel_now(reason.unwrap_or(StreamCancelReason::ClientDisconnected));
                Race::Disconnected(reason)
            }
            () = &mut sleep => {
                cancel.cancel_now(StreamCancelReason::DeadlineExceeded);
                Race::TimedOut
            }
            result = &mut scoped => Race::Finished(result),
        }
    };

    match outcome {
        Race::Disconnected(reason) => {
            cancel.cancel_now(reason.unwrap_or(StreamCancelReason::ClientDisconnected));
            OpenOutcome::Done(Some(RouteAttemptResult::ClientDisconnected))
        }
        Race::TimedOut => {
            if meta.retry_policy.availability {
                return OpenOutcome::Done(Some(RouteAttemptResult::RetryableTimeout));
            }
            let exchange_id = context.exchange_id().filter(|id| is_header_value_safe(id));
            let err = InferenceError::timeout("backend request timed out");
            let head = error_head(
                &err,
                meta.request_id,
                meta.served_by,
                client_nonce,
                nonce_origin,
                exchange_id.as_deref(),
                None,
            );
            OpenOutcome::Done(Some(
                write_json_error_response(sink, &err, head, meta.route_observer).await,
            ))
        }
        Race::Finished(Ok(value)) => OpenOutcome::Ready(sink, value),
        Race::Finished(Err(err)) => {
            if is_local_direct_stream_fallback_error(&err) {
                cancel.disarm();
                return OpenOutcome::Done(None);
            }
            let exchange_id = context.exchange_id().filter(|id| is_header_value_safe(id));
            cancel.disarm();
            let head = error_head(
                &err,
                meta.request_id,
                meta.served_by,
                client_nonce,
                nonce_origin,
                exchange_id.as_deref(),
                err.retry_after_secs(),
            );
            OpenOutcome::Done(Some(
                handle_pre_commit_error(sink, &err, head, meta.retry_policy, meta.route_observer)
                    .await,
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn await_first_stream_event<S: ResponseExchangeSink>(
    sink: S,
    chunks: &mut GenerationEventStream,
    context: &InferenceRequestContext,
    cancel: &mut CancelOnDrop,
    deadline: Option<tokio::time::Instant>,
    client_nonce: &str,
    nonce_origin: Option<&str>,
    meta: &LocalTurnMeta<'_>,
) -> OpenOutcome<S, Option<Result<GenerationEvent, InferenceError>>> {
    enum FirstEventRace {
        Disconnected(Option<StreamCancelReason>),
        TimedOut,
        Item(Option<Result<GenerationEvent, InferenceError>>),
    }

    let race = {
        let sleep = sleep_until_optional(deadline);
        tokio::pin!(sleep);
        tokio::select! {
            biased;
            reason = sink.wait_disconnect() => {
                cancel.cancel_now(reason.unwrap_or(StreamCancelReason::ClientDisconnected));
                FirstEventRace::Disconnected(reason)
            }
            () = &mut sleep => {
                cancel.cancel_now(StreamCancelReason::DeadlineExceeded);
                FirstEventRace::TimedOut
            }
            item = chunks.next() => FirstEventRace::Item(item),
        }
    };

    match race {
        FirstEventRace::Disconnected(reason) => {
            cancel.cancel_now(reason.unwrap_or(StreamCancelReason::ClientDisconnected));
            OpenOutcome::Done(Some(RouteAttemptResult::ClientDisconnected))
        }
        FirstEventRace::TimedOut => {
            if meta.retry_policy.availability {
                return OpenOutcome::Done(Some(RouteAttemptResult::RetryableTimeout));
            }
            let exchange_id = context.exchange_id().filter(|id| is_header_value_safe(id));
            let err = InferenceError::timeout("backend request timed out");
            let head = error_head(
                &err,
                meta.request_id,
                meta.served_by,
                client_nonce,
                nonce_origin,
                exchange_id.as_deref(),
                None,
            );
            OpenOutcome::Done(Some(
                write_json_error_response(sink, &err, head, meta.route_observer).await,
            ))
        }
        FirstEventRace::Item(item) => OpenOutcome::Ready(sink, item),
    }
}

async fn execute_streaming<S: ResponseExchangeSink>(
    backend: Arc<dyn InferenceBackend>,
    sink: S,
    generation_request: GenerationRequest,
    context: InferenceRequestContext,
    mut cancel: CancelOnDrop,
    turn: StreamingTurnContext<'_>,
) -> Option<RouteAttemptResult> {
    let first_byte_deadline = local_direct_first_byte_deadline();
    let (sink, mut chunks) = match run_backend_open(
        sink,
        &context,
        &mut cancel,
        first_byte_deadline,
        turn.client_nonce,
        turn.nonce_origin,
        &turn.meta,
        InferenceSessionStream::open_chat_stream(
            backend.as_ref(),
            generation_request,
            context.clone(),
        ),
    )
    .await
    {
        OpenOutcome::Ready(sink, stream) => (sink, stream),
        OpenOutcome::Done(result) => return result,
    };

    let (sink, initial_item) = match await_first_stream_event(
        sink,
        &mut chunks,
        &context,
        &mut cancel,
        first_byte_deadline,
        turn.client_nonce,
        turn.nonce_origin,
        &turn.meta,
    )
    .await
    {
        OpenOutcome::Ready(sink, item) => (sink, item),
        OpenOutcome::Done(result) => return result,
    };

    let exchange_id = context.exchange_id().filter(|id| is_header_value_safe(id));
    let initial_item = match initial_item {
        Some(Ok(item)) => Some(Ok(item)),
        failed => {
            let err = failed
                .and_then(Result::err)
                .unwrap_or_else(|| InferenceError::internal("backend returned an empty stream"));
            let head = error_head(
                &err,
                turn.meta.request_id,
                turn.meta.served_by,
                turn.client_nonce,
                turn.nonce_origin,
                exchange_id.as_deref(),
                err.retry_after_secs(),
            );
            return Some(
                handle_pre_commit_error(
                    sink,
                    &err,
                    head,
                    turn.meta.retry_policy,
                    turn.meta.route_observer,
                )
                .await,
            );
        }
    };
    let stream_id = completion_id("chatcmpl");
    let created = now_unix_secs();

    let mut role_chunk = ChatCompletionChunk::role(turn.request_model);
    role_chunk.created = created;
    role_chunk.id.clone_from(&stream_id);
    role_chunk.emit_usage = turn.include_usage;

    let mut response_capture = turn.meta.route_observer.begin_stream_response_capture();
    let head = ChatResponseHead {
        status_code: 200,
        reason: "OK",
        request_id: turn.meta.request_id,
        served_by: turn.meta.served_by,
        served_model: turn.meta.served_model,
        client_nonce: turn.client_nonce,
        nonce_origin: turn.nonce_origin,
        capsule_id: None,
        exchange_id: exchange_id.as_deref(),
        retry_after_secs: None,
    };

    let stream_sink = match sink
        .begin_stream(
            head,
            &stream_id,
            std::slice::from_ref(&role_chunk),
            turn.obfuscate,
            &mut response_capture,
        )
        .await
    {
        Ok(stream_sink) => stream_sink,
        Err(err) => {
            cancel.cancel_now(err.cancel_reason());
            turn.meta
                .route_observer
                .abandon_stream_response_capture(response_capture);
            return Some(committed_write_error_result(&err, 200));
        }
    };
    turn.meta.route_observer.stream_started(turn.meta.model);

    Some(
        pump_stream_chunks(
            stream_sink,
            &mut chunks,
            initial_item,
            cancel,
            PumpState::new(&stream_id, created, turn.include_usage, turn.obfuscate),
            response_capture,
            turn.meta.route_observer,
        )
        .await,
    )
}

struct PumpState<'a> {
    stream_id: &'a str,
    created: u64,
    include_usage: bool,
    obfuscate: bool,
    sent_first_token: bool,
    normalizer: ChatStreamNormalizationState,
    assembly: StreamedChatAssembly,
    pending_usage: Option<ChatCompletionChunk>,
    observed_usage: Option<TokenUsage>,
    observed_cache_cost: Option<CacheCostObservation>,
    batch: Vec<ChatCompletionChunk>,
}

impl<'a> PumpState<'a> {
    fn new(stream_id: &'a str, created: u64, include_usage: bool, obfuscate: bool) -> Self {
        Self {
            stream_id,
            created,
            include_usage,
            obfuscate,
            sent_first_token: false,
            normalizer: ChatStreamNormalizationState::default(),
            assembly: StreamedChatAssembly::default(),
            pending_usage: None,
            observed_usage: None,
            observed_cache_cost: None,
            batch: Vec::with_capacity(MAX_BURST_CHUNKS),
        }
    }

    fn ingest_event(&mut self, event: GenerationEvent) -> usize {
        let mut chunk = ChatCompletionChunk::from(event);
        chunk.created = self.created;
        if let Some(chunk_usage) = chunk.usage.as_mut() {
            self.observed_usage = Some(token_usage_from_skippy(chunk_usage));
            *chunk_usage = std::mem::take(chunk_usage).with_chat_details();
        }
        if let Some(timings) = chunk.timings.as_ref() {
            self.observed_cache_cost = self
                .observed_cache_cost
                .or_else(|| Some(parse_cache_cost_from_timings(timings)));
        }
        self.stream_id.clone_into(&mut chunk.id);
        if chunk
            .choices
            .iter()
            .any(|choice| choice.delta.tool_calls.is_some())
        {
            let mut value = serde_json::json!(&chunk);
            self.normalizer.normalize_chunk(&mut value);
            for (index, choice) in chunk.choices.iter_mut().enumerate() {
                if choice.delta.tool_calls.is_some() {
                    choice.delta.tool_calls =
                        Some(value["choices"][index]["delta"]["tool_calls"].take());
                }
            }
        }
        self.assembly.ingest_typed_chunk(&chunk);

        if is_usage_only_chunk(&chunk) {
            if self.include_usage {
                chunk.emit_usage = true;
                self.pending_usage = Some(chunk);
            }
            return 0;
        }
        if !chunk.choices.is_empty() && !is_finish_chunk(&chunk) {
            self.pending_usage = None;
        }
        if !self.include_usage && chunk.usage.is_some() {
            return 0;
        }
        chunk.emit_usage = self.include_usage;
        let bytes = estimated_chunk_bytes(&chunk);
        self.batch.push(chunk);
        bytes
    }

    fn record_progress(&mut self, count: usize, observer: OpenAiRouteObserver<'_>) {
        for _ in 0..count {
            if !self.sent_first_token {
                self.sent_first_token = true;
                observer.stream_first_token();
            } else {
                observer.stream_chunk();
            }
        }
    }
}

enum DrainStop {
    Continue,
    Eof,
    Error(InferenceError),
}

fn drain_ready_burst(
    chunks: &mut GenerationEventStream,
    state: &mut PumpState<'_>,
    mut estimated_bytes: usize,
) -> DrainStop {
    while state.batch.len() < MAX_BURST_CHUNKS && estimated_bytes < MAX_BURST_BYTES {
        match chunks.next().now_or_never() {
            None => return DrainStop::Continue,
            Some(None) => return DrainStop::Eof,
            Some(Some(Err(err))) => return DrainStop::Error(err),
            Some(Some(Ok(event))) => {
                estimated_bytes += state.ingest_event(event);
            }
        }
    }
    DrainStop::Continue
}

async fn flush_pending_usage<S: CommittedChatStreamSink>(
    stream_sink: &mut S,
    state: &mut PumpState<'_>,
    response_capture: &mut Option<OpenAiStreamArtifactCapture>,
) -> Result<(), TransportWriteError> {
    let Some(usage_chunk) = state.pending_usage.take() else {
        return Ok(());
    };
    stream_sink
        .send_chunks(
            state.stream_id,
            std::slice::from_ref(&usage_chunk),
            state.obfuscate,
            response_capture,
        )
        .await
}

async fn pump_stream_chunks<S: CommittedChatStreamSink>(
    mut stream_sink: S,
    chunks: &mut GenerationEventStream,
    mut initial_item: Option<Result<GenerationEvent, InferenceError>>,
    mut cancel: CancelOnDrop,
    mut state: PumpState<'_>,
    mut response_capture: Option<OpenAiStreamArtifactCapture>,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteAttemptResult {
    let mut initial_consumed = false;
    loop {
        let next = if !initial_consumed {
            initial_consumed = true;
            initial_item.take()
        } else {
            tokio::select! {
                biased;
                reason = stream_sink.wait_disconnect() => {
                    cancel.cancel_now(reason.unwrap_or(StreamCancelReason::ClientDisconnected));
                    route_observer.abandon_stream_response_capture(response_capture);
                    route_observer.stream_cancelled();
                    return RouteAttemptResult::ClientDisconnected;
                }
                next = chunks.next() => next,
            }
        };
        let Some(first_item) = next else {
            break;
        };
        let stop = match first_item {
            Ok(event) => {
                let bytes = state.ingest_event(event);
                drain_ready_burst(chunks, &mut state, bytes)
            }
            Err(err) => DrainStop::Error(err),
        };
        if !state.batch.is_empty() {
            let count = state.batch.len();
            if let Err(err) = stream_sink
                .send_chunks(
                    state.stream_id,
                    &state.batch,
                    state.obfuscate,
                    &mut response_capture,
                )
                .await
            {
                cancel.cancel_now(err.cancel_reason());
                route_observer.abandon_stream_response_capture(response_capture);
                return committed_write_error_result(&err, 200);
            }
            state.batch.clear();
            state.record_progress(count, route_observer);
        }
        match stop {
            DrainStop::Continue => {}
            DrainStop::Eof => break,
            DrainStop::Error(err) => {
                if let Err(write_err) =
                    flush_pending_usage(&mut stream_sink, &mut state, &mut response_capture).await
                {
                    cancel.cancel_now(write_err.cancel_reason());
                    route_observer.abandon_stream_response_capture(response_capture);
                    route_observer.stream_error("upstream_stream_error");
                    return committed_write_error_result(&write_err, 200);
                }
                route_observer.abandon_stream_response_capture(response_capture);
                cancel.disarm();
                route_observer.stream_error("upstream_stream_error");
                if let Err(write_err) = stream_sink.finish_mid_stream_error(&err).await {
                    return committed_write_error_result(&write_err, 200);
                }
                return RouteAttemptResult::CommittedStreamFailure {
                    status_code: 200,
                    cause: CommittedStreamFailureCause::BackendError,
                };
            }
        }
    }

    if let Err(err) = flush_pending_usage(&mut stream_sink, &mut state, &mut response_capture).await
    {
        cancel.cancel_now(err.cancel_reason());
        route_observer.abandon_stream_response_capture(response_capture);
        return committed_write_error_result(&err, 200);
    }
    if let Err(err) = stream_sink
        .finish_ok(&ChatStreamTrailers, &mut response_capture)
        .await
    {
        cancel.cancel_now(err.cancel_reason());
        route_observer.abandon_stream_response_capture(response_capture);
        return committed_write_error_result(&err, 200);
    }

    cancel.disarm();
    route_observer.complete_stream_response_capture(response_capture);
    route_observer.stream_completed(state.observed_usage);
    RouteAttemptResult::Delivered {
        status_code: 200,
        usage: state.observed_usage,
        cache_cost: state.observed_cache_cost,
        output_digests: state.assembly.output_digests(),
    }
}

async fn execute_non_streaming<S: ResponseExchangeSink>(
    backend: Arc<dyn InferenceBackend>,
    sink: S,
    generation_request: GenerationRequest,
    context: InferenceRequestContext,
    mut cancel: CancelOnDrop,
    turn: NonStreamingTurnContext<'_>,
) -> Option<RouteAttemptResult> {
    let (sink, response) = match run_backend_open(
        sink,
        &context,
        &mut cancel,
        local_direct_first_byte_deadline(),
        turn.client_nonce,
        turn.nonce_origin,
        &turn.meta,
        InferenceSessionStream::complete_chat(
            backend.as_ref(),
            generation_request,
            context.clone(),
        ),
    )
    .await
    {
        OpenOutcome::Ready(sink, response) => (sink, response),
        OpenOutcome::Done(result) => return result,
    };

    let chat_response = ChatCompletionResponse::from(response);
    let usage = Some(token_usage_from_skippy(&chat_response.usage));
    let cache_cost = chat_response
        .timings
        .as_ref()
        .map(parse_cache_cost_from_timings);
    let capsule_id = chat_response
        .capsule_marker
        .as_ref()
        .map(|marker| marker.capsule_id.as_str())
        .filter(|id| capsule_id_is_valid(id));
    let exchange_id = context
        .exchange_id()
        .filter(|id| is_header_value_safe(id))
        .or_else(|| {
            chat_response
                .exchange_id
                .clone()
                .filter(|id| is_header_value_safe(id))
        });

    let body_vec = match serde_json::to_vec(&chat_response) {
        Ok(body) => body,
        Err(_) => {
            cancel.disarm();
            let err = InferenceError::internal("failed to serialize chat completion response");
            return Some(
                write_json_error_response(
                    sink,
                    &err,
                    error_head(
                        &err,
                        turn.meta.request_id,
                        turn.meta.served_by,
                        turn.client_nonce,
                        turn.nonce_origin,
                        exchange_id.as_deref(),
                        None,
                    ),
                    turn.meta.route_observer,
                )
                .await,
            );
        }
    };
    let body = if turn.meta.response_adapter == ResponseAdapter::OpenAiChatCompletionsJson
        && chat_response
            .choices
            .iter()
            .any(|choice| choice.message.tool_calls.is_some())
    {
        Bytes::from(normalize_chat_completion_json_body(&body_vec).unwrap_or(body_vec))
    } else {
        Bytes::from(body_vec)
    };

    if let Some(retry_result) = retryable_quality_result(&body, turn.meta.retry_policy) {
        cancel.disarm();
        return Some(retry_result);
    }

    let output_digests =
        crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_body(&body);
    let head = ChatResponseHead {
        status_code: 200,
        reason: "OK",
        request_id: turn.meta.request_id,
        served_by: turn.meta.served_by,
        served_model: turn.meta.served_model,
        client_nonce: turn.client_nonce,
        nonce_origin: turn.nonce_origin,
        capsule_id,
        exchange_id: exchange_id.as_deref(),
        retry_after_secs: None,
    };

    if let Err(err) = sink.send_unary_json(head, body.clone()).await {
        cancel.cancel_now(err.cancel_reason());
        return Some(committed_write_error_result(&err, 200));
    }

    cancel.disarm();
    turn.meta
        .route_observer
        .capture_response_body(&body, Some("application/json"));
    turn.meta
        .route_observer
        .inference_observation_first_output();
    Some(RouteAttemptResult::Delivered {
        status_code: 200,
        usage,
        cache_cost,
        output_digests,
    })
}

fn error_head<'a>(
    err: &InferenceError,
    request_id: RequestId,
    served_by: Option<&'a str>,
    client_nonce: &'a str,
    nonce_origin: Option<&'a str>,
    exchange_id: Option<&'a str>,
    retry_after_secs: Option<u64>,
) -> ChatResponseHead<'a> {
    ChatResponseHead {
        status_code: err.status().as_u16(),
        reason: err.status().canonical_reason().unwrap_or("Error"),
        request_id,
        served_by,
        served_model: None,
        client_nonce,
        nonce_origin,
        capsule_id: None,
        exchange_id,
        retry_after_secs,
    }
}

const MAX_RETRY_AFTER_SECS: u64 = 30;

async fn handle_pre_commit_error<S: ResponseExchangeSink>(
    sink: S,
    err: &InferenceError,
    head: ChatResponseHead<'_>,
    retry_policy: ResponseRetryPolicy,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteAttemptResult {
    let status = err.status().as_u16();
    if status == 402 && retry_policy.gate_unsatisfied {
        return RouteAttemptResult::RetryableGateUnsatisfied;
    }
    match err.kind() {
        InferenceErrorKind::Cancelled => return RouteAttemptResult::ClientDisconnected,
        InferenceErrorKind::RateLimit if retry_policy.availability => {
            return RouteAttemptResult::RetryableShedding {
                retry_after: Duration::from_secs(
                    err.retry_after_secs()
                        .unwrap_or(2)
                        .min(MAX_RETRY_AFTER_SECS),
                ),
            };
        }
        InferenceErrorKind::ServiceUnavailable | InferenceErrorKind::Timeout
            if retry_policy.availability =>
        {
            return RouteAttemptResult::RetryableUpstreamUnavailable;
        }
        InferenceErrorKind::ContextLengthExceeded if retry_policy.context_overflow => {
            return RouteAttemptResult::RetryableContextOverflow;
        }
        _ => {}
    }
    if retry_policy.availability && matches!(status, 502..=504) {
        return RouteAttemptResult::RetryableUpstreamUnavailable;
    }
    write_json_error_response(sink, err, head, route_observer).await
}

async fn write_json_error_response<S: ResponseExchangeSink>(
    sink: S,
    err: &InferenceError,
    head: ChatResponseHead<'_>,
    route_observer: OpenAiRouteObserver<'_>,
) -> RouteAttemptResult {
    let status_code = head.status_code;
    let body = Bytes::from(serde_json::to_vec(&err.body()).unwrap_or_else(|_| b"{}".to_vec()));
    if let Err(write_err) = sink.send_unary_json(head, body.clone()).await {
        return committed_write_error_result(&write_err, status_code);
    }
    route_observer.capture_response_body(&body, Some("application/json"));
    let output_digests =
        crate::plugin::openai_exchange::ExchangeOutputDigests::from_response_body(&body);
    RouteAttemptResult::Delivered {
        status_code,
        usage: None,
        cache_cost: None,
        output_digests,
    }
}

fn committed_write_error_result(err: &TransportWriteError, status_code: u16) -> RouteAttemptResult {
    if err.is_client_disconnect() {
        return RouteAttemptResult::ClientDisconnected;
    }
    RouteAttemptResult::CommittedStreamFailure {
        status_code,
        cause: CommittedStreamFailureCause::Truncated,
    }
}
