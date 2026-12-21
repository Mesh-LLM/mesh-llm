//! Deterministic, fault-injectable `InferenceBackend` for the synthetic runtime.

use async_trait::async_trait;
use serde_json::{Map, Value, json};
use skippy_inference_api::{
    CompletionChunk, CompletionChunkChoice, CompletionPrompt, CompletionRequest,
    CompletionResponse, CompletionStream, Embedding, EmbeddingInput, EmbeddingResponse,
    EmbeddingsRequest, FinishReason, InferenceBackend, InferenceError, InferenceRequestContext,
    InferenceResult, ModelMetadata, ModelObject, Usage, completion_id,
    generation::{
        GeneratedMessage, GenerationChoice, GenerationDelta, GenerationEvent,
        GenerationEventChoice, GenerationEventStream, GenerationMessage, GenerationRequest,
        GenerationResponse, message_content_to_text,
    },
    now_unix_secs, resolve_embedding_dimensions,
};
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use super::faults::{RequestPlan, begin_request, record_cancellation, record_mid_stream_fault};
use super::spec::{SyntheticModelSpec, SyntheticWorkload};

pub(crate) struct SyntheticInferenceBackend {
    model_id: String,
    spec: SyntheticModelSpec,
    persona_label: Option<String>,
}

impl SyntheticInferenceBackend {
    pub(crate) fn new(model_id: String, spec: SyntheticModelSpec) -> Self {
        let persona_label = crate::system::hardware::simulated::active_profile_label();
        Self {
            model_id,
            spec,
            persona_label,
        }
    }

    fn model_object(&self) -> ModelObject {
        let mut object = ModelObject::new(self.model_id.clone());
        object.owned_by = "mesh-synthetic-runtime".to_string();
        object.context_window_tokens = NonZeroUsize::new(self.spec.context_length as usize);
        object.metadata = Some(self.model_metadata());
        object
    }

    fn model_metadata(&self) -> ModelMetadata {
        match self.spec.workload {
            SyntheticWorkload::Causal => {
                let mut input_modalities = vec!["text".to_string()];
                if self.spec.vision {
                    input_modalities.push("image".to_string());
                }
                if self.spec.audio {
                    input_modalities.push("audio".to_string());
                }
                ModelMetadata {
                    workload_class: Some("causal_generation".to_string()),
                    artifact_format: Some("synthetic".to_string()),
                    operations: vec![
                        "chat.completions".to_string(),
                        "completions".to_string(),
                        "responses".to_string(),
                    ],
                    input_modalities,
                    output_modalities: vec!["text".to_string()],
                    embedding_dimensions: None,
                    supports_embedding_dimensions: false,
                }
            }
            SyntheticWorkload::Embedding => ModelMetadata {
                workload_class: Some("embedding".to_string()),
                artifact_format: Some("synthetic".to_string()),
                operations: vec!["embeddings".to_string()],
                input_modalities: vec!["text".to_string()],
                output_modalities: vec!["embedding".to_string()],
                embedding_dimensions: Some(self.spec.effective_embedding_dimensions()),
                supports_embedding_dimensions: true,
            },
        }
    }

    fn resolve_reply_text(&self, plan: &RequestPlan, fallback: impl FnOnce() -> String) -> String {
        plan.override_reply
            .clone()
            .or_else(|| self.spec.reply_template.clone())
            .or_else(|| plan.default_reply.clone())
            .unwrap_or_else(fallback)
    }

    fn render_reply(&self, request: &GenerationRequest, plan: &RequestPlan) -> PlannedReply {
        if self.spec.tool_use
            && let Some(tool_calls) = maybe_build_tool_calls(request, plan.force_tool_call)
        {
            return PlannedReply {
                reasoning: None,
                content: None,
                tool_calls: Some(tool_calls),
                finish_reason: FinishReason::ToolCalls,
            };
        }

        let raw_text = self.resolve_reply_text(plan, || self.default_reply_text(request));

        let (text, hit_limit) = apply_max_tokens(&raw_text, request.effective_max_tokens());
        let reasoning = self.spec.reasoning.then(|| {
            format!(
                "Synthetic reasoning for {} on {}.",
                self.model_id,
                self.persona_tag()
            )
        });

        PlannedReply {
            reasoning,
            content: Some(text),
            tool_calls: None,
            finish_reason: if hit_limit {
                FinishReason::Length
            } else {
                FinishReason::Stop
            },
        }
    }

    fn default_reply_text(&self, request: &GenerationRequest) -> String {
        if let Some(tool_output) = last_message_text_by_role(&request.messages, "tool") {
            return format!(
                "[synthetic:{} persona={}] Tool result observed: {}",
                self.model_id,
                self.persona_tag(),
                truncate_preview(&tool_output, 120)
            );
        }
        let prompt = last_message_text_by_role(&request.messages, "user").unwrap_or_default();
        format!(
            "[synthetic:{} persona={}] Echo: {}",
            self.model_id,
            self.persona_tag(),
            truncate_preview(&prompt, 120)
        )
    }

    fn persona_tag(&self) -> &str {
        self.persona_label.as_deref().unwrap_or("host")
    }
}

struct PlannedReply {
    reasoning: Option<String>,
    content: Option<String>,
    tool_calls: Option<Value>,
    finish_reason: FinishReason,
}

#[async_trait]
impl InferenceBackend for SyntheticInferenceBackend {
    fn served_model_id(&self) -> Option<&str> {
        Some(&self.model_id)
    }

    fn context_window_tokens(&self) -> Option<NonZeroUsize> {
        NonZeroUsize::new(self.spec.context_length as usize)
    }

    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![self.model_object()])
    }

    async fn count_chat_tokens(&self, request: GenerationRequest) -> InferenceResult<u32> {
        Ok(estimate_prompt_tokens(&request.messages))
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        self.chat_completion_with_context(request, InferenceRequestContext::default())
            .await
    }

    async fn chat_completion_with_context(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        request.validate()?;
        ensure_causal(&self.spec)?;
        ensure_single_choice(request.n)?;
        ensure_named_tool_choice_declared(&request)?;
        let plan = begin_request(&self.model_id, false, request.tools.is_some(), false);
        if let Some(error) = plan.immediate_error {
            return Err(error);
        }
        sleep_cancellable(plan.ttft_ms, plan.counter_generation, &context).await?;

        let planned = self.render_reply(&request, &plan);
        let prompt_tokens = estimate_prompt_tokens(&request.messages);
        let completion_tokens = estimate_reply_tokens(&planned);
        let usage = Usage::new(prompt_tokens, completion_tokens);
        let choice = GenerationChoice {
            index: 0,
            message: GeneratedMessage {
                role: "assistant",
                content: planned.content,
                reasoning_content: planned.reasoning,
                tool_calls: planned.tool_calls,
            },
            logprobs: None,
            finish_reason: Some(planned.finish_reason),
            stop_sequence: None,
        };
        Ok(GenerationResponse::from_parts(
            completion_id("chatcmpl"),
            now_unix_secs(),
            self.model_id.clone(),
            vec![choice],
            usage,
            None,
        ))
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        request.validate()?;
        ensure_causal(&self.spec)?;
        ensure_single_choice(request.n)?;
        ensure_named_tool_choice_declared(&request)?;
        let plan = begin_request(&self.model_id, true, request.tools.is_some(), false);
        if let Some(error) = plan.immediate_error {
            return Err(error);
        }
        let planned = self.render_reply(&request, &plan);
        let prompt_tokens = estimate_prompt_tokens(&request.messages);
        let completion_tokens = estimate_reply_tokens(&planned);
        let emit_usage = request.include_usage() || context.observes_stream_usage();
        let model_id = self.model_id.clone();

        let (tx, stream) = synthetic_event_channel(32);
        tokio::spawn(drive_chat_stream(
            tx,
            model_id,
            planned,
            plan,
            Usage::new(prompt_tokens, completion_tokens),
            emit_usage,
            context,
        ));

        Ok(Box::pin(stream))
    }

    async fn completion(&self, request: CompletionRequest) -> InferenceResult<CompletionResponse> {
        self.completion_with_context(request, InferenceRequestContext::default())
            .await
    }

    async fn completion_with_context(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionResponse> {
        request.validate()?;
        ensure_causal(&self.spec)?;
        ensure_single_choice(request.n)?;
        let prompt_text = completion_prompt_text(&request.prompt);
        let plan = begin_request(&self.model_id, false, false, false);
        if let Some(error) = plan.immediate_error {
            return Err(error);
        }
        sleep_cancellable(plan.ttft_ms, plan.counter_generation, &context).await?;
        let raw_text = self.resolve_reply_text(&plan, || {
            format!(
                "[synthetic:{} persona={}] Completion: {}",
                self.model_id,
                self.persona_tag(),
                truncate_preview(&prompt_text, 120)
            )
        });
        let (text, hit_limit) = apply_max_tokens(&raw_text, request.max_tokens);
        let prompt_tokens = estimate_text_tokens(&prompt_text);
        let completion_tokens = estimate_text_tokens(&text);
        let reason = if hit_limit {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        Ok(CompletionResponse::new_with_reason(
            self.model_id.clone(),
            text,
            Usage::new(prompt_tokens, completion_tokens),
            reason,
        ))
    }

    async fn completion_stream(
        &self,
        request: CompletionRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<CompletionStream> {
        request.validate()?;
        ensure_causal(&self.spec)?;
        ensure_single_choice(request.n)?;
        let prompt_text = completion_prompt_text(&request.prompt);
        let plan = begin_request(&self.model_id, true, false, false);
        if let Some(error) = plan.immediate_error {
            return Err(error);
        }
        let raw_text = self.resolve_reply_text(&plan, || {
            format!(
                "[synthetic:{} persona={}] Completion: {}",
                self.model_id,
                self.persona_tag(),
                truncate_preview(&prompt_text, 120)
            )
        });
        let (text, hit_limit) = apply_max_tokens(&raw_text, request.max_tokens);
        let model_id = self.model_id.clone();
        let prompt_tokens = estimate_text_tokens(&prompt_text);
        let completion_tokens = estimate_text_tokens(&text);
        let emit_usage = request.include_usage() || context.observes_stream_usage();
        let reason = if hit_limit {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };

        let (tx, stream) = synthetic_event_channel(32);
        tokio::spawn(drive_completion_stream(
            tx,
            model_id,
            text,
            plan,
            Usage::new(prompt_tokens, completion_tokens),
            emit_usage,
            reason,
            context,
        ));

        Ok(Box::pin(stream))
    }

    async fn embeddings(
        &self,
        request: EmbeddingsRequest,
        context: InferenceRequestContext,
    ) -> InferenceResult<EmbeddingResponse> {
        ensure_embedding(&self.spec)?;
        request.validate()?;
        let native_dims = self.spec.effective_embedding_dimensions() as usize;
        let target_dims = resolve_embedding_dimensions(request.dimensions, native_dims, true)?;
        let plan = begin_request(&self.model_id, false, false, true);
        if let Some(error) = plan.immediate_error {
            return Err(error);
        }
        sleep_cancellable(plan.ttft_ms, plan.counter_generation, &context).await?;

        let inputs = flatten_embedding_inputs(&request.input);
        let mut prompt_tokens = 0_u32;
        let embeddings = inputs
            .into_iter()
            .enumerate()
            .map(|(index, text)| {
                prompt_tokens = prompt_tokens.saturating_add(estimate_text_tokens(&text));
                Embedding {
                    values: deterministic_embedding_vector(&text, target_dims),
                    index,
                }
            })
            .collect();
        Ok(EmbeddingResponse::from_embeddings(
            self.model_id.clone(),
            embeddings,
            prompt_tokens,
            &request.encoding_format,
        ))
    }
}

fn build_stream_delta_events(
    id: &str,
    created: u64,
    model_id: &str,
    planned: &PlannedReply,
) -> Vec<GenerationEvent> {
    let mut events = Vec::new();
    if let Some(reasoning) = &planned.reasoning {
        events.push(GenerationEvent {
            id: id.to_string(),
            created,
            model: model_id.to_string(),
            choices: vec![GenerationEventChoice {
                index: 0,
                delta: GenerationDelta {
                    role: None,
                    content: None,
                    reasoning_content: Some(reasoning.clone()),
                    tool_calls: None,
                },
                logprobs: None,
                finish_reason: None,
                stop_sequence: None,
            }],
            usage: None,
            timings: None,
            receipt: None,
        });
    }
    if let Some(tool_calls) = &planned.tool_calls {
        events.push(GenerationEvent {
            id: id.to_string(),
            created,
            model: model_id.to_string(),
            choices: vec![GenerationEventChoice {
                index: 0,
                delta: GenerationDelta {
                    role: None,
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(stream_tool_calls_delta(tool_calls)),
                },
                logprobs: None,
                finish_reason: None,
                stop_sequence: None,
            }],
            usage: None,
            timings: None,
            receipt: None,
        });
    } else if let Some(content) = &planned.content {
        for piece in split_stream_pieces(content) {
            let mut event = GenerationEvent::delta(model_id.to_string(), piece);
            event.id = id.to_string();
            event.created = created;
            events.push(event);
        }
    }
    events
}

struct SyntheticEventSender<T> {
    tx: tokio::sync::mpsc::Sender<T>,
    terminal_error: Arc<Mutex<Option<InferenceError>>>,
}

enum StreamWaitOutcome {
    Continue,
    Closed,
    Error(InferenceError),
}

impl<T> SyntheticEventSender<T> {
    fn set_terminal_error(&self, error: InferenceError) {
        let mut slot = self
            .terminal_error
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(error);
        }
    }

    async fn wait_cancellable(
        &self,
        ms: u64,
        counter_generation: u64,
        context: &InferenceRequestContext,
    ) -> StreamWaitOutcome {
        if context.is_cancelled() {
            record_cancellation(counter_generation);
            return StreamWaitOutcome::Error(InferenceError::cancelled("request cancelled"));
        }
        if self.tx.is_closed() {
            return StreamWaitOutcome::Closed;
        }
        if ms == 0 {
            return StreamWaitOutcome::Continue;
        }
        let cancel = context.cancellation_token();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                record_cancellation(counter_generation);
                StreamWaitOutcome::Error(InferenceError::cancelled("request cancelled"))
            }
            _ = self.tx.closed() => StreamWaitOutcome::Closed,
            _ = tokio::time::sleep(Duration::from_millis(ms)) => StreamWaitOutcome::Continue,
        }
    }

    async fn send_cancellable(
        &self,
        item: T,
        counter_generation: u64,
        context: &InferenceRequestContext,
    ) -> bool {
        if context.is_cancelled() {
            record_cancellation(counter_generation);
            self.set_terminal_error(InferenceError::cancelled("request cancelled"));
            return false;
        }
        let cancel = context.cancellation_token();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                record_cancellation(counter_generation);
                self.set_terminal_error(InferenceError::cancelled("request cancelled"));
                false
            }
            res = self.tx.send(item) => res.is_ok(),
        }
    }

    fn send_error(&self, error: InferenceError) {
        self.set_terminal_error(error);
    }
}

struct SyntheticEventStream<T> {
    rx: tokio::sync::mpsc::Receiver<T>,
    terminal_error: Arc<Mutex<Option<InferenceError>>>,
}

impl<T> tokio_stream::Stream for SyntheticEventStream<T> {
    type Item = InferenceResult<T>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(item)) => Poll::Ready(Some(Ok(item))),
            Poll::Ready(None) => {
                let error = self
                    .terminal_error
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                Poll::Ready(error.map(Err))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

fn synthetic_event_channel<T>(
    capacity: usize,
) -> (SyntheticEventSender<T>, SyntheticEventStream<T>) {
    let (tx, rx) = tokio::sync::mpsc::channel(capacity);
    let terminal_error = Arc::new(Mutex::new(None));
    (
        SyntheticEventSender {
            tx,
            terminal_error: Arc::clone(&terminal_error),
        },
        SyntheticEventStream { rx, terminal_error },
    )
}

fn finish_stream_wait<T>(tx: &SyntheticEventSender<T>, outcome: StreamWaitOutcome) -> bool {
    match outcome {
        StreamWaitOutcome::Continue => true,
        StreamWaitOutcome::Closed => false,
        StreamWaitOutcome::Error(err) => {
            tx.send_error(err);
            false
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "stream driver forwards validated completion metadata and cancellation context"
)]
async fn drive_completion_stream(
    tx: SyntheticEventSender<CompletionChunk>,
    model_id: String,
    text: String,
    plan: RequestPlan,
    usage: Usage,
    emit_usage: bool,
    reason: FinishReason,
    context: InferenceRequestContext,
) {
    let wait = tx
        .wait_cancellable(plan.ttft_ms, plan.counter_generation, &context)
        .await;
    if !finish_stream_wait(&tx, wait) {
        return;
    }
    let id = completion_id("cmpl");
    let created = now_unix_secs();
    let pieces = split_stream_pieces(&text);
    let total_pieces = pieces.len();
    for (index, piece) in pieces.into_iter().enumerate() {
        let wait = maybe_inject_stream_fault(&tx, index, &plan, &context).await;
        if !finish_stream_wait(&tx, wait) {
            return;
        }
        let chunk = CompletionChunk {
            id: id.clone(),
            object: "text_completion",
            created,
            model: model_id.clone(),
            choices: vec![CompletionChunkChoice {
                text: piece,
                index: 0,
                logprobs: None,
                finish_reason: None,
            }],
            usage: None,
            timings: None,
            receipt: None,
        };
        if !tx
            .send_cancellable(chunk, plan.counter_generation, &context)
            .await
        {
            return;
        }
    }
    let wait = check_terminal_stream_fault(&tx, total_pieces, &plan, &context).await;
    if !finish_stream_wait(&tx, wait) {
        return;
    }
    let final_chunk = CompletionChunk {
        id,
        object: "text_completion",
        created,
        model: model_id,
        choices: vec![CompletionChunkChoice {
            text: String::new(),
            index: 0,
            logprobs: None,
            finish_reason: Some(reason),
        }],
        usage: emit_usage.then_some(usage),
        timings: None,
        receipt: None,
    };
    let _ = tx
        .send_cancellable(final_chunk, plan.counter_generation, &context)
        .await;
}

async fn drive_chat_stream(
    tx: SyntheticEventSender<GenerationEvent>,
    model_id: String,
    planned: PlannedReply,
    plan: RequestPlan,
    usage: Usage,
    emit_usage: bool,
    context: InferenceRequestContext,
) {
    let wait = tx
        .wait_cancellable(plan.ttft_ms, plan.counter_generation, &context)
        .await;
    if !finish_stream_wait(&tx, wait) {
        return;
    }

    let id = completion_id("chatcmpl");
    let created = now_unix_secs();

    let mut role_event = GenerationEvent::role(model_id.clone());
    role_event.id = id.clone();
    role_event.created = created;
    if !tx
        .send_cancellable(role_event, plan.counter_generation, &context)
        .await
    {
        return;
    }

    let delta_events = build_stream_delta_events(&id, created, &model_id, &planned);
    let total_deltas = delta_events.len();
    for (emitted_deltas, event) in delta_events.into_iter().enumerate() {
        let wait = maybe_inject_stream_fault(&tx, emitted_deltas, &plan, &context).await;
        if !finish_stream_wait(&tx, wait) {
            return;
        }
        if !tx
            .send_cancellable(event, plan.counter_generation, &context)
            .await
        {
            return;
        }
    }

    let wait = check_terminal_stream_fault(&tx, total_deltas, &plan, &context).await;
    if !finish_stream_wait(&tx, wait) {
        return;
    }

    let mut done_event = GenerationEvent::done_with_reason(model_id.clone(), planned.finish_reason);
    done_event.id = id.clone();
    done_event.created = created;
    if !tx
        .send_cancellable(done_event, plan.counter_generation, &context)
        .await
    {
        return;
    }

    if emit_usage {
        let mut usage_event = GenerationEvent::usage(model_id, usage);
        usage_event.id = id;
        usage_event.created = created;
        let _ = tx
            .send_cancellable(usage_event, plan.counter_generation, &context)
            .await;
    }
}

async fn check_terminal_stream_fault<T>(
    tx: &SyntheticEventSender<T>,
    emitted_so_far: usize,
    plan: &RequestPlan,
    context: &InferenceRequestContext,
) -> StreamWaitOutcome {
    if plan.fail_mid_stream_after_tokens == Some(emitted_so_far) {
        record_mid_stream_fault(plan.counter_generation);
        return StreamWaitOutcome::Error(InferenceError::backend(
            plan.mid_stream_error_message.clone(),
        ));
    }
    if plan.stall_after_tokens == Some(emitted_so_far) && plan.stall_ms > 0 {
        return tx
            .wait_cancellable(plan.stall_ms, plan.counter_generation, context)
            .await;
    }
    StreamWaitOutcome::Continue
}

async fn maybe_inject_stream_fault<T>(
    tx: &SyntheticEventSender<T>,
    emitted_so_far: usize,
    plan: &RequestPlan,
    context: &InferenceRequestContext,
) -> StreamWaitOutcome {
    match check_terminal_stream_fault(tx, emitted_so_far, plan, context).await {
        StreamWaitOutcome::Continue => {
            tx.wait_cancellable(plan.token_delay_ms, plan.counter_generation, context)
                .await
        }
        other => other,
    }
}

async fn sleep_cancellable(
    ms: u64,
    counter_generation: u64,
    context: &InferenceRequestContext,
) -> InferenceResult<()> {
    if context.is_cancelled() {
        record_cancellation(counter_generation);
        return Err(InferenceError::cancelled("request cancelled"));
    }
    if ms == 0 {
        return Ok(());
    }
    let cancel = context.cancellation_token();
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_millis(ms)) => Ok(()),
        _ = cancel.cancelled() => {
            record_cancellation(counter_generation);
            Err(InferenceError::cancelled("request cancelled"))
        }
    }
}

fn ensure_causal(spec: &SyntheticModelSpec) -> InferenceResult<()> {
    if spec.workload != SyntheticWorkload::Causal {
        return Err(InferenceError::unsupported(
            "this synthetic model serves embeddings only",
        ));
    }
    Ok(())
}

fn ensure_embedding(spec: &SyntheticModelSpec) -> InferenceResult<()> {
    if spec.workload != SyntheticWorkload::Embedding {
        return Err(InferenceError::unsupported(
            "this synthetic model serves causal generation only",
        ));
    }
    Ok(())
}

fn ensure_single_choice(n: Option<u32>) -> InferenceResult<()> {
    if n.is_some_and(|count| count > 1) {
        return Err(InferenceError::unsupported(
            "synthetic runtime currently supports n=1",
        ));
    }
    Ok(())
}

fn ensure_named_tool_choice_declared(request: &GenerationRequest) -> InferenceResult<()> {
    let Some(name) = request
        .tool_choice
        .as_ref()
        .and_then(|choice| choice.get("function"))
        .and_then(|func| func.get("name"))
        .and_then(Value::as_str)
    else {
        return Ok(());
    };
    let declared = request
        .tools
        .as_ref()
        .and_then(Value::as_array)
        .is_some_and(|tools| {
            tools.iter().any(|tool| {
                tool.get("function")
                    .and_then(|func| func.get("name"))
                    .and_then(Value::as_str)
                    == Some(name)
            })
        });
    if declared {
        return Ok(());
    }
    Err(
        InferenceError::invalid_request(format!("tool_choice names undeclared function '{name}'"))
            .with_param("tool_choice"),
    )
}

fn maybe_build_tool_calls(request: &GenerationRequest, force_tool_call: bool) -> Option<Value> {
    if request
        .tool_choice
        .as_ref()
        .and_then(Value::as_str)
        .is_some_and(|choice| choice == "none")
    {
        return None;
    }
    if !force_tool_call
        && request
            .messages
            .last()
            .is_some_and(|msg| msg.role == "tool")
    {
        return None;
    }
    let tools = request.tools.as_ref()?.as_array()?;
    let selected = select_tool_definition(tools, request.tool_choice.as_ref())?;
    let function = selected.get("function")?;
    let name = function.get("name")?.as_str()?;
    let args = synthesize_tool_arguments(function.get("parameters"));
    let args_json = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
    Some(json!([{
        "id": format!("call_sim_{}", name),
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_json
        }
    }]))
}

fn select_tool_definition<'a>(
    tools: &'a [Value],
    tool_choice: Option<&Value>,
) -> Option<&'a Value> {
    if let Some(requested_name) = tool_choice
        .and_then(|choice| choice.get("function"))
        .and_then(|func| func.get("name"))
        .and_then(Value::as_str)
        && let Some(found) = tools.iter().find(|tool| {
            tool.get("function")
                .and_then(|func| func.get("name"))
                .and_then(Value::as_str)
                == Some(requested_name)
        })
    {
        return Some(found);
    }
    tools.first()
}

fn synthesize_tool_arguments(parameters: Option<&Value>) -> Value {
    let mut result = Map::new();
    let Some(properties) = parameters
        .and_then(|schema| schema.get("properties"))
        .and_then(Value::as_object)
    else {
        return Value::Object(result);
    };
    for (key, prop) in properties {
        let value = if let Some(first_enum) = prop
            .get("enum")
            .and_then(Value::as_array)
            .and_then(|values| values.first())
        {
            first_enum.clone()
        } else {
            match prop.get("type").and_then(Value::as_str) {
                Some("integer") => json!(1),
                Some("number") => json!(1.0),
                Some("boolean") => json!(true),
                Some("array") => json!([]),
                Some("object") => json!({}),
                _ => json!("synthetic"),
            }
        };
        result.insert(key.clone(), value);
    }
    Value::Object(result)
}

fn stream_tool_calls_delta(tool_calls: &Value) -> Value {
    let Some(items) = tool_calls.as_array() else {
        return tool_calls.clone();
    };
    let indexed: Vec<Value> = items
        .iter()
        .enumerate()
        .map(|(index, item)| {
            let mut obj = item.as_object().cloned().unwrap_or_default();
            obj.insert("index".to_string(), json!(index));
            Value::Object(obj)
        })
        .collect();
    Value::Array(indexed)
}

fn last_message_text_by_role(messages: &[GenerationMessage], role: &str) -> Option<String> {
    messages
        .iter()
        .rev()
        .find(|message| message.role == role)
        .and_then(|message| message.content.as_ref())
        .and_then(message_content_to_text)
}

fn completion_prompt_text(prompt: &CompletionPrompt) -> String {
    match prompt {
        CompletionPrompt::Text(text) => text.clone(),
        CompletionPrompt::ManyText(values) => values.join("\n"),
        CompletionPrompt::Tokens(tokens) => format!("[{} tokens]", tokens.len()),
        CompletionPrompt::ManyTokens(batches) => format!("[{} token batches]", batches.len()),
        CompletionPrompt::Other(value) => value.to_string(),
    }
}

/// Split `text` into lossless token-like pieces preserving all whitespace.
///
/// Each piece attaches any leading whitespace to the following non-whitespace
/// word (and trailing whitespace to the last piece), so `pieces.concat() == text`
/// holds for every input while word-count fault triggers remain intuitive.
fn split_stream_pieces(text: &str) -> Vec<String> {
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut pieces = Vec::new();
    let mut start = 0usize;
    let mut saw_non_ws = false;
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if saw_non_ws {
                pieces.push(text[start..idx].to_string());
                start = idx;
                saw_non_ws = false;
            }
        } else {
            saw_non_ws = true;
        }
    }
    if start < text.len() {
        if !saw_non_ws && let Some(last) = pieces.last_mut() {
            last.push_str(&text[start..]);
        } else {
            pieces.push(text[start..].to_string());
        }
    }
    pieces
}

fn apply_max_tokens(text: &str, max_tokens: Option<u32>) -> (String, bool) {
    let Some(limit) = max_tokens else {
        return (text.to_string(), false);
    };
    let limit = limit as usize;
    let mut words_seen = 0usize;
    let mut in_word = false;
    let mut cutoff_end = 0usize;

    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            in_word = false;
            continue;
        }
        if !in_word {
            if words_seen == limit {
                return (text[..cutoff_end].to_string(), true);
            }
            words_seen += 1;
            in_word = true;
        }
        cutoff_end = idx + ch.len_utf8();
    }

    (text.to_string(), false)
}

fn estimate_prompt_tokens(messages: &[GenerationMessage]) -> u32 {
    messages
        .iter()
        .filter_map(|msg| msg.content.as_ref())
        .filter_map(message_content_to_text)
        .map(|text| estimate_text_tokens(&text))
        .sum::<u32>()
        .max(1)
}

fn estimate_reply_tokens(reply: &PlannedReply) -> u32 {
    let text_tokens = reply
        .content
        .as_deref()
        .map(estimate_text_tokens)
        .unwrap_or(0);
    let reasoning_tokens = reply
        .reasoning
        .as_deref()
        .map(estimate_text_tokens)
        .unwrap_or(0);
    let tool_tokens = reply
        .tool_calls
        .as_ref()
        .map(|value| estimate_text_tokens(&value.to_string()))
        .unwrap_or(0);
    text_tokens
        .saturating_add(reasoning_tokens)
        .saturating_add(tool_tokens)
        .max(1)
}

fn estimate_text_tokens(text: &str) -> u32 {
    let words = text.split_whitespace().count();
    u32::try_from(words.max(1)).unwrap_or(u32::MAX)
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let truncated: String = trimmed.chars().take(max_chars).collect();
    format!("{truncated}...")
}

fn flatten_embedding_inputs(input: &EmbeddingInput) -> Vec<String> {
    match input {
        EmbeddingInput::Text(text) => vec![text.clone()],
        EmbeddingInput::Texts(values) => values.clone(),
        EmbeddingInput::Tokens(tokens) => vec![format!("{tokens:?}")],
        EmbeddingInput::TokenArrays(batches) => {
            batches.iter().map(|batch| format!("{batch:?}")).collect()
        }
    }
}

fn deterministic_embedding_vector(text: &str, dims: usize) -> Vec<f32> {
    use sha2::{Digest, Sha256};

    let bytes = Sha256::digest(text.as_bytes());
    let raw: Vec<f32> = (0..dims)
        .map(|idx| {
            let byte = bytes[idx % bytes.len()];
            ((f32::from(byte) / 255.0) * 2.0) - 1.0
        })
        .collect();
    let norm = raw
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return raw;
    }
    raw.into_iter()
        .map(|value| (f64::from(value) / norm) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::local_synthetic::faults::{
        SyntheticFaultPatch, apply_patch, reset_for_test,
    };
    use crate::runtime::local_synthetic::spec::{SimRuntimeEnvGuard, parse_synthetic_model_ref};
    use futures_util::StreamExt;
    use serial_test::serial;

    fn chat_message(role: &str, text: &str) -> GenerationMessage {
        serde_json::from_value(json!({
            "role": role,
            "content": text,
        }))
        .expect("construct synthetic test chat message")
    }

    fn user_request(model: &str, prompt: &str) -> GenerationRequest {
        GenerationRequest {
            model: model.to_string(),
            messages: vec![chat_message("user", prompt)],
            ..Default::default()
        }
    }

    #[test]
    fn split_stream_pieces_preserves_whitespace_losslessly() {
        for sample in [
            "",
            "alpha beta gamma",
            "one\n  two\tthree  ",
            "   leading\n\n  indented",
        ] {
            let pieces = split_stream_pieces(sample);
            assert_eq!(pieces.concat(), sample);
        }
        assert_eq!(
            split_stream_pieces("alpha beta gamma"),
            vec!["alpha", " beta", " gamma"]
        );
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn synthetic_chat_and_tool_call_roundtrip() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();
        let spec = parse_synthetic_model_ref("sim://qwen3-8b")
            .unwrap()
            .unwrap();
        let backend = SyntheticInferenceBackend::new(spec.id.clone(), spec);

        let mut req = user_request("sim-qwen3-8b", "Check weather in Austin");
        req.tools = Some(json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "days": { "type": "integer" }
                    }
                }
            }
        }]));
        let first = backend.chat_completion(req.clone()).await.unwrap();
        assert_eq!(
            first.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
        let tool_calls = first.choices[0].message.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls[0]["function"]["name"], "get_weather");

        req.messages.push(chat_message("tool", "72F sunny"));
        let second = backend.chat_completion(req).await.unwrap();
        assert_eq!(second.choices[0].finish_reason, Some(FinishReason::Stop));
        assert!(
            second.choices[0]
                .message
                .content
                .as_deref()
                .unwrap()
                .contains("72F sunny")
        );
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn synthetic_mid_stream_fault_injection_errors_after_k_tokens() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();
        apply_patch(SyntheticFaultPatch {
            override_reply: Some("one two three four five".to_string()),
            fail_mid_stream_after_tokens: Some(2),
            ..Default::default()
        });
        let spec = parse_synthetic_model_ref("sim://small-1b")
            .unwrap()
            .unwrap();
        let backend = SyntheticInferenceBackend::new(spec.id.clone(), spec);
        let mut stream = backend
            .chat_completion_stream(
                user_request("sim-small-1b", "stream"),
                InferenceRequestContext::default(),
            )
            .await
            .unwrap();

        let mut ok_chunks = 0;
        let mut saw_error = false;
        while let Some(item) = stream.next().await {
            match item {
                Ok(_) => ok_chunks += 1,
                Err(_) => {
                    saw_error = true;
                    break;
                }
            }
        }
        assert!(saw_error, "expected injected mid-stream error");
        // role chunk + 2 content token chunks before fault on token index 2
        assert_eq!(ok_chunks, 3);
        reset_for_test();
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn synthetic_tool_call_stream_honors_mid_stream_fault() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();
        apply_patch(SyntheticFaultPatch {
            fail_mid_stream_after_tokens: Some(0),
            ..Default::default()
        });
        let spec = parse_synthetic_model_ref("sim://small-1b")
            .unwrap()
            .unwrap();
        let backend = SyntheticInferenceBackend::new(spec.id.clone(), spec);
        let mut req = user_request("sim-small-1b", "Use a tool");
        req.tools = Some(json!([{
            "type": "function",
            "function": { "name": "ping", "parameters": { "type": "object", "properties": {} } }
        }]));
        let mut stream = backend
            .chat_completion_stream(req, InferenceRequestContext::default())
            .await
            .unwrap();

        let mut ok_events = Vec::new();
        let mut saw_error = false;
        while let Some(item) = stream.next().await {
            match item {
                Ok(event) => ok_events.push(event),
                Err(_) => {
                    saw_error = true;
                    break;
                }
            }
        }
        assert!(
            saw_error,
            "expected injected stream fault on tool-call delta"
        );
        assert_eq!(
            ok_events.len(),
            1,
            "threshold-zero fault must emit only the role event before failing"
        );
        assert!(
            ok_events[0].choices[0].delta.role.is_some()
                && ok_events[0].choices[0].delta.tool_calls.is_none(),
            "tool-call delta must not be emitted before a threshold-zero fault"
        );
        reset_for_test();
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn causal_model_rejects_embeddings_while_embedding_model_succeeds() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();
        let causal_spec = parse_synthetic_model_ref("sim://small-1b")
            .unwrap()
            .unwrap();
        let causal_backend = SyntheticInferenceBackend::new(causal_spec.id.clone(), causal_spec);
        let req: EmbeddingsRequest = serde_json::from_value(json!({
            "model": "sim-small-1b",
            "input": "hello"
        }))
        .unwrap();
        assert!(
            causal_backend
                .embeddings(req.clone(), InferenceRequestContext::default())
                .await
                .is_err(),
            "causal synthetic model must reject embedding requests"
        );

        let embed_spec = parse_synthetic_model_ref("sim://embed-small")
            .unwrap()
            .unwrap();
        let embed_backend = SyntheticInferenceBackend::new(embed_spec.id.clone(), embed_spec);
        let resp = embed_backend
            .embeddings(req, InferenceRequestContext::default())
            .await
            .expect("embedding synthetic model should serve embeddings");
        assert_eq!(resp.data.len(), 1);
        reset_for_test();
    }

    async fn wait_until_channel_full<T>(rx: &tokio::sync::mpsc::Receiver<T>, capacity: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while rx.len() < capacity {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("producer should fill bounded channel");
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn cancellation_while_stream_channel_is_full_remains_observable() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();
        let long_reply = (0..32)
            .map(|idx| format!("tok{idx}"))
            .collect::<Vec<_>>()
            .join(" ");

        // Chat stream: fill the bounded channel, cancel under backpressure, await
        // prompt producer shutdown, then drain buffered items and verify Cancelled.
        let chat_ctx = InferenceRequestContext::default();
        let (chat_tx, mut chat_stream) = synthetic_event_channel(4);
        let chat_plan = begin_request("sim-small-1b", true, false, false);
        let chat_handle = tokio::spawn(drive_chat_stream(
            chat_tx,
            "sim-small-1b".to_string(),
            PlannedReply {
                reasoning: None,
                content: Some(long_reply.clone()),
                tool_calls: None,
                finish_reason: FinishReason::Stop,
            },
            chat_plan,
            Usage::new(1, 32),
            false,
            chat_ctx.clone(),
        ));
        wait_until_channel_full(&chat_stream.rx, 4).await;
        chat_ctx.cancel();
        tokio::time::timeout(Duration::from_secs(2), chat_handle)
            .await
            .expect("chat producer must exit promptly when cancelled under backpressure")
            .unwrap();
        let mut chat_ok = 0usize;
        let mut chat_saw_cancel = false;
        while let Some(item) = chat_stream.next().await {
            match item {
                Ok(_) => chat_ok += 1,
                Err(err) => {
                    assert_eq!(
                        err.kind(),
                        skippy_inference_api::InferenceErrorKind::Cancelled,
                        "expected cancellation error, got {err}"
                    );
                    chat_saw_cancel = true;
                    break;
                }
            }
        }
        assert_eq!(chat_ok, 4, "buffered events must drain before error");
        assert!(
            chat_saw_cancel,
            "chat stream must surface cancellation even when channel is full"
        );

        // Completion stream: same deterministic backpressure cancellation check.
        let cmpl_ctx = InferenceRequestContext::default();
        let (cmpl_tx, mut cmpl_stream) = synthetic_event_channel(4);
        let cmpl_plan = begin_request("sim-small-1b", true, false, false);
        let cmpl_handle = tokio::spawn(drive_completion_stream(
            cmpl_tx,
            "sim-small-1b".to_string(),
            long_reply,
            cmpl_plan,
            Usage::new(1, 32),
            false,
            FinishReason::Stop,
            cmpl_ctx.clone(),
        ));
        wait_until_channel_full(&cmpl_stream.rx, 4).await;
        cmpl_ctx.cancel();
        tokio::time::timeout(Duration::from_secs(2), cmpl_handle)
            .await
            .expect("completion producer must exit promptly when cancelled under backpressure")
            .unwrap();
        let mut cmpl_ok = 0usize;
        let mut cmpl_saw_cancel = false;
        while let Some(item) = cmpl_stream.next().await {
            match item {
                Ok(_) => cmpl_ok += 1,
                Err(err) => {
                    assert_eq!(
                        err.kind(),
                        skippy_inference_api::InferenceErrorKind::Cancelled,
                        "expected cancellation error, got {err}"
                    );
                    cmpl_saw_cancel = true;
                    break;
                }
            }
        }
        assert_eq!(cmpl_ok, 4, "buffered chunks must drain before error");
        assert!(
            cmpl_saw_cancel,
            "completion stream must surface cancellation even when channel is full"
        );
        reset_for_test();
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn reply_template_precedence_and_max_tokens_preserve_formatting() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();

        assert_eq!(
            apply_max_tokens("one\n  two three", Some(2)),
            ("one\n  two".to_string(), true)
        );
        assert_eq!(
            apply_max_tokens("one\n  two", Some(2)),
            ("one\n  two".to_string(), false)
        );

        let mut spec = parse_synthetic_model_ref("sim://small-1b")
            .unwrap()
            .unwrap();
        spec.reply_template = Some("model\n  template reply".to_string());
        let backend = SyntheticInferenceBackend::new(spec.id.clone(), spec);

        // Model reply_template beats generated text in both chat and completions.
        let mut plan = begin_request("sim-small-1b", false, false, false);
        plan.default_reply = Some("scenario default".to_string());
        assert_eq!(
            backend.resolve_reply_text(&plan, || "fallback".to_string()),
            "model\n  template reply"
        );

        // Live override beats model reply_template.
        plan.override_reply = Some("live override".to_string());
        assert_eq!(
            backend.resolve_reply_text(&plan, || "fallback".to_string()),
            "live override"
        );

        let cmpl_req: CompletionRequest = serde_json::from_value(json!({
            "model": "sim-small-1b",
            "prompt": "ignored",
            "max_tokens": 2
        }))
        .unwrap();
        let cmpl = backend
            .completion_with_context(cmpl_req, InferenceRequestContext::default())
            .await
            .unwrap();
        assert_eq!(cmpl.choices[0].text, "model\n  template");
        assert_eq!(cmpl.choices[0].finish_reason, Some(FinishReason::Length));
        reset_for_test();
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn undeclared_named_tool_choice_is_rejected_before_counting() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();
        let spec = parse_synthetic_model_ref("sim://small-1b")
            .unwrap()
            .unwrap();
        let backend = SyntheticInferenceBackend::new(spec.id.clone(), spec);
        let mut req = user_request("sim-small-1b", "Use missing tool");
        req.tools = Some(json!([{
            "type": "function",
            "function": { "name": "ping", "parameters": { "type": "object", "properties": {} } }
        }]));
        req.tool_choice = Some(json!({
            "type": "function",
            "function": { "name": "does_not_exist" }
        }));

        let err = backend
            .chat_completion_with_context(req.clone(), InferenceRequestContext::default())
            .await
            .expect_err("undeclared tool_choice must be rejected");
        assert_eq!(
            err.kind(),
            skippy_inference_api::InferenceErrorKind::InvalidRequest
        );
        assert!(
            backend
                .chat_completion_stream(req, InferenceRequestContext::default())
                .await
                .is_err(),
            "streaming undeclared tool_choice must also be rejected"
        );
        assert_eq!(
            crate::runtime::local_synthetic::faults::snapshot()
                .counters
                .total_requests,
            0,
            "rejected requests must not increment request counters"
        );
        reset_for_test();
    }

    #[tokio::test]
    #[serial(sim_runtime_env)]
    async fn reset_isolates_in_flight_outcomes_and_dropped_receiver_stops_wait() {
        let _env = SimRuntimeEnvGuard::set(None);
        reset_for_test();
        let stale_plan = begin_request("sim-small-1b", true, false, false);
        apply_patch(SyntheticFaultPatch {
            reset: true,
            ..Default::default()
        });
        record_mid_stream_fault(stale_plan.counter_generation);
        record_cancellation(stale_plan.counter_generation);
        let snap = crate::runtime::local_synthetic::faults::snapshot();
        assert_eq!(snap.counters.faulted_requests, 0);
        assert_eq!(snap.counters.cancelled_requests, 0);

        // Dropping the receiver ends a long ttft_ms wait immediately.
        let mut wait_plan = begin_request("sim-small-1b", true, false, false);
        wait_plan.ttft_ms = 30_000;
        let (tx, stream) = synthetic_event_channel(4);
        let handle = tokio::spawn(drive_chat_stream(
            tx,
            "sim-small-1b".to_string(),
            PlannedReply {
                reasoning: None,
                content: Some("hello".to_string()),
                tool_calls: None,
                finish_reason: FinishReason::Stop,
            },
            wait_plan,
            Usage::new(1, 1),
            false,
            InferenceRequestContext::default(),
        ));
        drop(stream);
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("producer must stop promptly when receiver is dropped during ttft wait")
            .unwrap();
        reset_for_test();
    }
}
