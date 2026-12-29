//! Typed task execution: one request frame in, one response frame out.
//!
//! A provider runs the task it was handed. A request that arrives over the mesh
//! is executed here; it is never forwarded to another node.
//!
//! Dropping the caller's future signals cancellation. An admitted decision
//! keeps its slot, in-flight count and model lease until the backend finishes.

use super::*;
use crate::sdk::task::{
    RankedDocument, TaskError, TaskErrorKind, TaskOperation, TaskRequest, TaskResponse,
    TaskRouting, TranscriptSegment, decide::Decision,
};
use mesh_llm_types::models::discovery::catalog::descriptor_operations;
use serde::{Deserialize, Serialize};
use skippy_inference_api::{
    AudioFormat, AudioSpeechRequest, AudioTranscriptionRequest, EmbeddingInput, EmbeddingOutput,
    EmbeddingsRequest, RerankDocument, RerankRequest,
};

#[cfg(test)]
mod tests;

/// One typed task request bound to the provider whose metadata selected it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct NativeTaskCall {
    pub target: ModelTarget,
    pub request: TaskRequest,
}

/// A task outcome as it crosses the mesh.
///
/// The frame's `error` string stays reserved for transport failures, exactly as
/// native chat keeps it, so a typed failure survives the wire intact.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum TaskWireResponse {
    Ok(TaskResponse),
    Err(TaskError),
}

impl TaskWireResponse {
    fn into_result(self) -> Result<TaskResponse, TaskError> {
        match self {
            Self::Ok(response) => Ok(response),
            Self::Err(error) => Err(error),
        }
    }
}

impl From<Result<TaskResponse, TaskError>> for TaskWireResponse {
    fn from(result: Result<TaskResponse, TaskError>) -> Self {
        match result {
            Ok(response) => Self::Ok(response),
            Err(error) => Self::Err(error),
        }
    }
}

/// A task the catalog resolves to one provider.
struct ResolvedTask {
    target: ModelTarget,
}

/// Everything that keeps unload/drain admission and cancellation tied to a call.
struct PreparedNativeTask {
    model: String,
    backend: Arc<dyn InferenceBackend>,
    executor: Option<Arc<dyn task_executor::NativeTaskExecutor>>,
    context: InferenceRequestContext,
    _slot: tokio::sync::OwnedSemaphorePermit,
    _instance: crate::runtime::InstanceRequestGuard,
    _inflight: InflightRequestGuard,
}

impl PreparedNativeTask {
    async fn execute(&self, request: &TaskRequest) -> Result<TaskResponse, TaskError> {
        if self.context.is_cancelled() {
            return Err(TaskError::cancelled().for_model(&self.model));
        }
        execute_task(
            &self.backend,
            self.executor.clone(),
            &self.model,
            request,
            &self.context,
        )
        .await
    }

    /// Join the backend even after cancellation so capacity tracks execution.
    async fn run_decision(
        self,
        request: TaskRequest,
        shutdown: iroh::endpoint::EndpointClosed,
    ) -> Result<TaskResponse, TaskError> {
        let execution = self.execute(&request);
        tokio::pin!(execution);
        tokio::select! {
            biased;
            _ = shutdown => {
                self.context.cancel();
                let _ = execution.await;
                Err(TaskError::cancelled().for_model(&self.model))
            }
            result = &mut execution => result,
        }
    }
}

impl Node {
    /// Run one typed task against a compatible provider allowed by `routing`.
    pub(crate) async fn native_run_task(
        &self,
        model: &str,
        routing: TaskRouting,
        request: TaskRequest,
    ) -> Result<TaskResponse, TaskError> {
        request.validate()?;
        let operation = request.operation();
        let local_execution_supported =
            cfg!(feature = "onnx-task-runtime") || trait_supports(operation);
        if !local_execution_supported && routing == TaskRouting::LocalOnly {
            return Err(unsupported_task(model, operation));
        }
        // Residency is only needed when this node can execute the task. A client
        // without the media runtime can still send a typed task to a peer.
        let lifecycle = self
            .native_model_lifecycle
            .get()
            .filter(|_| local_execution_supported);
        let lease = match lifecycle {
            Some(service) if service.manages(model) => Some(
                service
                    .acquire(model)
                    .await
                    .map_err(|error| task_error_from_failed_load(model, error))?,
            ),
            _ => None,
        };
        let execution_model = lifecycle
            .map(|service| service.execution_model(model))
            .unwrap_or_else(|| model.to_owned());
        let resolved = self
            .resolve_task(
                &execution_model,
                operation,
                routing,
                local_execution_supported,
            )
            .await
            .map_err(|error| {
                if !local_execution_supported && error.kind == TaskErrorKind::ModelUnavailable {
                    unsupported_task(model, operation)
                } else {
                    error
                }
            })?;
        if resolved.target.provider_node_id == self.endpoint.id().to_string() {
            let serving_id = resolved.target.serving_id;
            return crate::runtime::native_model_lifecycle::with_request_lease(
                lease.flatten(),
                self.execute_local_native_task(serving_id, request, IngressType::LocalOpenAi),
            )
            .await;
        }
        // A peer executes this one, so no local residency is held.
        drop(lease);
        self.run_remote_task(resolved.target, request).await
    }

    /// Pick an eligible provider that advertises `operation`.
    async fn resolve_task(
        &self,
        model: &str,
        operation: TaskOperation,
        routing: TaskRouting,
        local_execution_supported: bool,
    ) -> Result<ResolvedTask, TaskError> {
        let local = self.endpoint.id().to_string();
        let mut models = self.native_models().await.map_err(TaskError::from_anyhow)?;
        models.retain(|entry| {
            if entry.target.provider_node_id == local {
                local_execution_supported
            } else {
                routing != TaskRouting::LocalOnly
            }
        });
        let serving = advertised_serving_ids(&models);
        let descriptors = self.served_model_descriptors().await;
        let requested = crate::network::openai::request_parse::internal_model_for_public_id(
            model,
            &serving,
            &descriptors,
        )
        .unwrap_or_else(|| model.to_owned());
        let base = requested.split('#').next().unwrap_or_default().to_string();
        let mut remote: Option<ResolvedTask> = None;
        let mut advertised: Vec<String> = Vec::new();
        for entry in &models {
            if entry.target.serving_id != base {
                continue;
            }
            let operations = descriptor_operations(Some(&entry.descriptor));
            merge_operations(&mut advertised, &operations);
            if !operations
                .iter()
                .any(|name| name == operation.operation_name())
            {
                continue;
            }
            if entry.target.provider_node_id == local {
                return Ok(ResolvedTask {
                    target: entry.target.clone(),
                });
            }
            remote.get_or_insert(ResolvedTask {
                target: entry.target.clone(),
            });
        }
        match remote {
            Some(remote) => Ok(remote),
            None if routing == TaskRouting::LocalOnly => {
                Err(TaskError::model_unavailable(format!(
                    "no local provider for '{model}' can run {}",
                    operation.operation_name()
                ))
                .for_model(model)
                .with_operations(advertised))
            }
            None if advertised.is_empty() => Err(TaskError::model_unavailable(format!(
                "no model named '{model}' is loaded or configured on this mesh"
            ))
            .for_model(model)),
            None => Err(TaskError::unsupported_operation(
                base, operation, advertised,
            )),
        }
    }

    /// Execute on this node. A peer request lands here and stops here.
    pub(crate) async fn execute_local_native_task(
        &self,
        model: String,
        request: TaskRequest,
        ingress: IngressType,
    ) -> Result<TaskResponse, TaskError> {
        let operation = request.operation();
        let prepared = self.prepare_native_task(model, operation, ingress).await?;
        let _cancel = CancelNativeOnDrop(prepared.context.cancellation_token());
        if operation != TaskOperation::Decide {
            return prepared.execute(&request).await;
        }

        // The host runtime drives a decision until the backend exits, even
        // when a cancelled SDK caller stops polling its own runtime. The worker
        // keeps the admission lease and the original request attributes.
        let scope = super::current_private_scope();
        let tier = super::request_tier::current_request_tier();
        let execution = prepared.run_decision(request, self.endpoint.closed());
        self.native_inference
            .runtime
            .spawn(super::with_private_scope(
                scope,
                super::request_tier::with_request_tier(tier, execution),
            ))
            .await
            .map_err(|error| TaskError::backend(format!("decision worker failed: {error}")))?
    }

    /// Admit one local task and hold the instance that will run it.
    async fn prepare_native_task(
        &self,
        model: String,
        operation: TaskOperation,
        ingress: IngressType,
    ) -> Result<PreparedNativeTask, TaskError> {
        if let AdmissionResult::Paused { reason, .. } =
            self.activity_policy_guard.check_admission(ingress)
        {
            return Err(TaskError::capacity(format!("inference paused: {reason}")));
        }
        let slot = self
            .native_inference
            .slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| TaskError::capacity("native task capacity exhausted"))?;
        let candidates = self.task_candidates(&model).await?;
        for (instance_id, port, weak_backend, executor) in candidates {
            if !instance_can_run(executor.as_ref(), operation) {
                continue;
            }
            let Ok(Some(instance)) = self.begin_runtime_instance_request(port).await else {
                continue;
            };
            // Re-read after admission so a waiter parked behind an unload or
            // handoff gate never revives a retired backend on a reused port.
            let Some(active) = self
                .active_task_instance(&model, &instance_id, port, &weak_backend)
                .await
            else {
                continue;
            };
            return Ok(PreparedNativeTask {
                model,
                backend: active.0,
                executor: active.1,
                context: InferenceRequestContext::new(),
                _slot: slot,
                _instance: instance,
                _inflight: self.begin_inflight_request(),
            });
        }
        Err(TaskError::model_unavailable(format!(
            "no active instance of '{model}' can run {}",
            operation.operation_name()
        ))
        .for_model(&model))
    }

    async fn task_candidates(
        &self,
        model: &str,
    ) -> Result<
        Vec<(
            String,
            u16,
            std::sync::Weak<dyn InferenceBackend>,
            Option<Arc<dyn task_executor::NativeTaskExecutor>>,
        )>,
        TaskError,
    > {
        self.native_inference
            .backends
            .read()
            .await
            .get(model)
            .map(|instances| {
                instances
                    .iter()
                    .map(|(id, entry)| {
                        (
                            id.clone(),
                            entry.port,
                            Arc::downgrade(&entry.backend),
                            entry.task_executor.clone(),
                        )
                    })
                    .collect()
            })
            .ok_or_else(|| {
                TaskError::model_unavailable(format!(
                    "native model '{model}' is not loaded on this provider; \
                     the in-process task API reaches native models only"
                ))
                .for_model(model)
            })
    }

    /// The live backend behind a candidate, once admission succeeded.
    async fn active_task_instance(
        &self,
        model: &str,
        instance_id: &str,
        port: u16,
        weak_backend: &std::sync::Weak<dyn InferenceBackend>,
    ) -> Option<(
        Arc<dyn InferenceBackend>,
        Option<Arc<dyn task_executor::NativeTaskExecutor>>,
    )> {
        let backends = self.native_inference.backends.read().await;
        let active = backends.get(model)?.get(instance_id)?;
        (active.port == port && weak_backend.ptr_eq(&Arc::downgrade(&active.backend)))
            .then(|| (active.backend.clone(), active.task_executor.clone()))
    }

    async fn run_remote_task(
        &self,
        target: ModelTarget,
        request: TaskRequest,
    ) -> Result<TaskResponse, TaskError> {
        let provider: EndpointId = target.provider_node_id.parse().map_err(|error| {
            TaskError::model_unavailable(format!("invalid native task provider ID: {error}"))
        })?;
        let frame = checked_task_request_frame(NativeTaskCall { target, request })?;
        tokio::time::timeout(NATIVE_CHAT_TIMEOUT, async {
            let (mut send, mut recv) = self
                .open_native_task(provider, frame)
                .await
                .map_err(TaskError::from_anyhow)?;
            let frame = read_native_task_frame(&mut recv)
                .await
                .map_err(TaskError::from_anyhow)?;
            let _ = send.finish();
            if let Some(error) = frame.error {
                return Err(TaskError::backend(format!("native task provider: {error}")));
            }
            serde_json::from_slice::<TaskWireResponse>(&frame.payload_json)
                .map_err(|error| {
                    TaskError::backend(format!("decode native task response: {error}"))
                })?
                .into_result()
        })
        .await
        .map_err(|_| TaskError::timeout("native task request timed out"))?
    }

    async fn open_native_task(
        &self,
        provider: EndpointId,
        frame: crate::proto::node::NativeTaskFrame,
    ) -> anyhow::Result<(iroh::endpoint::SendStream, iroh::endpoint::RecvStream)> {
        anyhow::ensure!(
            self.routable_peers()
                .await
                .iter()
                .any(|peer| peer.id == provider),
            "native task provider is unavailable or blocked"
        );
        let conn = self.connection_to_peer(provider).await?;
        let (mut send, recv) = conn.open_bi().await?;
        self.ensure_provider_evidence_for_dispatch(provider).await?;
        send.write_all(&[STREAM_NATIVE_TASK]).await?;
        write_native_task_frame(&mut send, frame).await?;
        send.finish()?;
        Ok((send, recv))
    }

    /// Serve one task frame the peer handed this node.
    pub(crate) fn spawn_native_task_stream(
        &self,
        remote: EndpointId,
        mut send: iroh::endpoint::SendStream,
        mut recv: iroh::endpoint::RecvStream,
    ) {
        let Ok(slot) = self
            .native_inference
            .stream_slots
            .clone()
            .try_acquire_owned()
        else {
            let _ = send.reset(0u32.into());
            let _ = recv.stop(0u32.into());
            return;
        };
        let node = self.clone();
        tokio::spawn(async move {
            let _slot = slot;
            let read =
                tokio::time::timeout(NATIVE_READ_TIMEOUT, read_native_task_frame(&mut recv)).await;
            let result = match read {
                Ok(Ok(frame)) => node.serve_native_task(frame, remote, &mut send).await,
                Ok(Err(error)) => Err(error),
                Err(_) => Err(anyhow::anyhow!("native task request read timed out")),
            };
            if let Err(error) = result {
                let frame = crate::proto::node::NativeTaskFrame {
                    generation: 1,
                    payload_json: Vec::new(),
                    error: Some(error.to_string()),
                };
                if let Err(error) = write_native_task_frame(&mut send, frame).await {
                    tracing::debug!(%remote, %error, "native task response stream closed");
                }
            }
            let _ = send.finish();
        });
    }

    /// Run the request this node was handed and answer with exactly one frame.
    async fn serve_native_task(
        &self,
        frame: crate::proto::node::NativeTaskFrame,
        remote: EndpointId,
        send: &mut iroh::endpoint::SendStream,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(frame.error.is_none(), "request contains response error");
        let call: NativeTaskCall =
            serde_json::from_slice(&frame.payload_json).context("decode native task request")?;
        anyhow::ensure!(
            call.target.provider_node_id == self.endpoint.id().to_string(),
            "native task target names a different provider"
        );
        // The requester's tier is task-local, so hooks and plugin calls made
        // while serving read it from here.
        let tier = self.peer_request_tier(remote).await;
        let outcome = super::request_tier::with_request_tier(tier, async {
            tokio::select! {
                // Closing the stream drops the future and signals cancellation.
                // An admitted decision holds its resources until the backend exits.
                _ = send.stopped() => Err(TaskError::cancelled()),
                outcome = self.execute_local_native_task(
                    call.target.serving_id,
                    call.request,
                    IngressType::RemoteQuicHttp,
                ) => outcome,
            }
        })
        .await;
        if matches!(&outcome, Err(error) if error.kind == TaskErrorKind::Cancelled) {
            return Ok(());
        }
        let frame = crate::proto::node::NativeTaskFrame {
            generation: 1,
            payload_json: serde_json::to_vec(&TaskWireResponse::from(outcome))?,
            error: None,
        };
        write_native_task_frame(send, frame).await
    }
}

fn advertised_serving_ids(models: &[Model]) -> Vec<String> {
    let mut names: Vec<String> = models
        .iter()
        .map(|entry| entry.target.serving_id.clone())
        .collect();
    names.sort();
    names.dedup();
    names
}

fn merge_operations(advertised: &mut Vec<String>, operations: &[String]) {
    for name in operations {
        if !advertised.contains(name) {
            advertised.push(name.clone());
        }
    }
}

/// The task families the backend trait itself carries.
fn trait_supports(operation: TaskOperation) -> bool {
    !matches!(
        operation,
        TaskOperation::Ocr
            | TaskOperation::ImageSimilarity
            | TaskOperation::Depth
            | TaskOperation::Classify
    )
}

fn instance_can_run(
    executor: Option<&Arc<dyn task_executor::NativeTaskExecutor>>,
    operation: TaskOperation,
) -> bool {
    executor.is_some_and(|executor| executor.supports(operation)) || trait_supports(operation)
}

/// The single dispatch table. An executor that answers the operation wins;
/// otherwise the shared backend trait does, and anything left over is a
/// provider that cannot run this task in this build.
async fn execute_task(
    backend: &Arc<dyn InferenceBackend>,
    executor: Option<Arc<dyn task_executor::NativeTaskExecutor>>,
    model: &str,
    request: &TaskRequest,
    context: &InferenceRequestContext,
) -> Result<TaskResponse, TaskError> {
    let operation = request.operation();
    if let Some(executor) = executor.filter(|executor| executor.supports(operation)) {
        return executor.execute(model, request, context).await;
    }
    match request {
        TaskRequest::Embed { input } => embed(backend, model, input, context).await,
        TaskRequest::Rerank {
            query,
            documents,
            top_n,
        } => rerank(backend, model, query, documents, *top_n, context).await,
        TaskRequest::Synthesize {
            input,
            voice,
            response_format,
            speed,
        } => {
            synthesize(
                backend,
                model,
                input,
                voice,
                response_format.as_deref(),
                *speed,
                context,
            )
            .await
        }
        TaskRequest::Decide {
            input,
            schema,
            steps,
            samples,
            think,
        } => Decision {
            model,
            input,
            schema,
            steps: *steps,
            samples: *samples,
            think: *think,
        }
        .run(backend.as_ref(), context.clone())
        .await
        .map_err(TaskError::from_anyhow),
        TaskRequest::Transcribe { audio, language } => {
            transcribe(backend, model, audio, language.as_deref(), context).await
        }
        other => Err(unsupported_task(model, other.operation())),
    }
}

/// The provider could not load the model the task needs.
///
/// A load that failed for room is an admission answer: the caller can free
/// memory or ask again later, so it keeps its own kind and stays distinct from
/// a model that is broken. Every other load failure names the model too, so the
/// caller never has to guess which request the message is about.
fn task_error_from_failed_load(model: &str, error: anyhow::Error) -> TaskError {
    match error.downcast::<crate::runtime::model_reconciliation::ModelLoadFailure>() {
        Ok(failure) if failure.out_of_capacity() => {
            TaskError::capacity(failure.message().to_owned()).for_model(model)
        }
        Ok(failure) => TaskError::backend(failure.message().to_owned()).for_model(model),
        Err(error) => TaskError::from_anyhow(error).for_model(model),
    }
}

/// The provider cannot run this task here. Uploaded media needs the ONNX router.
fn unsupported_task(model: &str, operation: TaskOperation) -> TaskError {
    let hint = if trait_supports(operation) {
        String::new()
    } else {
        "; media tasks run through the ONNX task runtime, which this build did not \
         compile — enable the `onnx-task-runtime` feature"
            .to_string()
    };
    TaskError::unsupported(format!(
        "no provider can run {} in this process{hint}",
        operation.operation_name()
    ))
    .for_model(model)
}

async fn embed(
    backend: &Arc<dyn InferenceBackend>,
    model: &str,
    input: &[String],
    context: &InferenceRequestContext,
) -> Result<TaskResponse, TaskError> {
    let request = EmbeddingsRequest {
        model: model.to_owned(),
        input: EmbeddingInput::Texts(input.to_vec()),
        encoding_format: "float".to_string(),
        dimensions: None,
        user: None,
    };
    request.validate().map_err(task_error)?;
    let response = backend
        .embeddings(request, context.clone())
        .await
        .map_err(|error| task_error_for(model, error))?;
    let usage = serde_json::to_value(&response.usage).ok();
    let mut data = response.data;
    data.sort_by_key(|object| object.index);
    let mut embeddings = Vec::with_capacity(data.len());
    for object in data {
        embeddings.push(decode_embedding(object.embedding)?);
    }
    Ok(TaskResponse::Embed { embeddings, usage })
}

fn decode_embedding(output: EmbeddingOutput) -> Result<Vec<f32>, TaskError> {
    match output {
        EmbeddingOutput::Float(values) => Ok(values),
        EmbeddingOutput::Base64(encoded) => {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(encoded.as_bytes())
                .map_err(|error| {
                    TaskError::backend(format!("embedding is not valid base64: {error}"))
                })?;
            let (words, _) = bytes.as_chunks::<4>();
            Ok(words.iter().map(|word| f32::from_le_bytes(*word)).collect())
        }
    }
}

async fn rerank(
    backend: &Arc<dyn InferenceBackend>,
    model: &str,
    query: &str,
    documents: &[String],
    top_n: Option<usize>,
    context: &InferenceRequestContext,
) -> Result<TaskResponse, TaskError> {
    let request = RerankRequest {
        model: model.to_owned(),
        query: query.to_owned(),
        documents: documents
            .iter()
            .cloned()
            .map(RerankDocument::Text)
            .collect(),
        top_n,
        return_documents: true,
    };
    request.validate().map_err(task_error)?;
    let response = backend
        .rerank(request, context.clone())
        .await
        .map_err(|error| task_error_for(model, error))?;
    let results = response
        .results
        .into_iter()
        .map(|result| RankedDocument {
            index: result.index,
            relevance_score: result.relevance_score,
            document: result.document.and_then(|document| match document {
                RerankDocument::Text(text) => Some(text),
                RerankDocument::Object(value) => value
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
            }),
        })
        .collect();
    Ok(TaskResponse::Rerank { results })
}

async fn synthesize(
    backend: &Arc<dyn InferenceBackend>,
    model: &str,
    input: &str,
    voice: &str,
    response_format: Option<&str>,
    speed: Option<f32>,
    context: &InferenceRequestContext,
) -> Result<TaskResponse, TaskError> {
    let request = AudioSpeechRequest {
        model: model.to_owned(),
        input: input.to_owned(),
        voice: voice.to_owned(),
        response_format: response_format.map(audio_format).unwrap_or_default(),
        speed: speed.unwrap_or(1.0),
    };
    request.validate().map_err(task_error)?;
    let response = backend
        .audio_speech(request, context.clone())
        .await
        .map_err(|error| task_error_for(model, error))?;
    Ok(TaskResponse::Synthesize {
        audio: response.bytes,
        content_type: response.content_type,
    })
}

fn audio_format(name: &str) -> AudioFormat {
    match name {
        "opus" => AudioFormat::Opus,
        "aac" => AudioFormat::Aac,
        "flac" => AudioFormat::Flac,
        "wav" => AudioFormat::Wav,
        "pcm" => AudioFormat::Pcm,
        _ => AudioFormat::Mp3,
    }
}

async fn transcribe(
    backend: &Arc<dyn InferenceBackend>,
    model: &str,
    audio: &crate::sdk::task::TaskUpload,
    language: Option<&str>,
    context: &InferenceRequestContext,
) -> Result<TaskResponse, TaskError> {
    let request = AudioTranscriptionRequest {
        model: model.to_owned(),
        file: audio.bytes.clone(),
        filename: (!audio.filename.is_empty()).then(|| audio.filename.clone()),
        language: language.map(str::to_owned),
        prompt: None,
        // JSON is the widest format every backend supports; timing is reported
        // when the backend attaches it anyway.
        response_format: "json".to_string(),
        temperature: Some(0.0),
    };
    request.validate().map_err(task_error)?;
    let response = backend
        .audio_transcription(request, context.clone())
        .await
        .map_err(|error| {
            let failure = task_error_for(model, error);
            if is_wav(&audio.bytes) {
                failure
            } else {
                TaskError {
                    message: format!(
                        "{}; the ONNX Whisper runtime reads 16 kHz mono PCM WAV, \
                         so send a WAV container or transcribe with a ggml Whisper model",
                        failure.message
                    ),
                    ..failure
                }
            }
        })?;
    let timing = response.timing;
    Ok(TaskResponse::Transcribe {
        text: response.text,
        language: timing
            .as_ref()
            .map(|timing| timing.language.clone())
            .filter(|language| !language.is_empty()),
        segments: timing
            .map(|timing| {
                timing
                    .segments
                    .into_iter()
                    .map(|segment| TranscriptSegment {
                        id: segment.id as u32,
                        start: segment.start as f32,
                        end: segment.end as f32,
                        text: segment.text,
                    })
                    .collect()
            })
            .unwrap_or_default(),
    })
}

/// A RIFF/WAVE header, which is the only container the ONNX runtime opens.
fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn task_error(error: skippy_inference_api::InferenceError) -> TaskError {
    use skippy_inference_api::InferenceErrorKind as Kind;
    let kind = match error.kind() {
        Kind::InvalidRequest | Kind::PayloadTooLarge | Kind::Authentication | Kind::Permission => {
            TaskErrorKind::InvalidRequest
        }
        Kind::NotFound => TaskErrorKind::ModelUnavailable,
        Kind::RateLimit | Kind::ServiceUnavailable => TaskErrorKind::Capacity,
        Kind::Timeout => TaskErrorKind::Timeout,
        Kind::Cancelled => TaskErrorKind::Cancelled,
        Kind::UnsupportedFeature => TaskErrorKind::Unsupported,
        _ => TaskErrorKind::Backend,
    };
    TaskError::new(kind, error.message().to_owned())
}

/// A backend failure names the model the caller asked for.
fn task_error_for(model: &str, error: skippy_inference_api::InferenceError) -> TaskError {
    task_error(error).for_model(model)
}

fn checked_task_request_frame(
    call: NativeTaskCall,
) -> Result<crate::proto::node::NativeTaskFrame, TaskError> {
    use mesh_llm_protocol::protocol::MAX_CONTROL_FRAME_BYTES;

    let frame = crate::proto::node::NativeTaskFrame {
        generation: 1,
        payload_json: serde_json::to_vec(&call).map_err(|error| {
            TaskError::invalid_request(format!("encode native task request: {error}"))
        })?,
        error: None,
    };
    let size = frame.encoded_len();
    if size > MAX_CONTROL_FRAME_BYTES {
        return Err(TaskError::invalid_request(format!(
            "remote native task needs {size} encoded bytes, exceeding the {MAX_CONTROL_FRAME_BYTES}-byte mesh limit"
        ))
        .for_model(&call.target.serving_id));
    }
    Ok(frame)
}

fn decode_task_frame(bytes: &[u8]) -> Result<crate::proto::node::NativeTaskFrame> {
    let frame = crate::proto::node::NativeTaskFrame::decode(bytes)?;
    anyhow::ensure!(frame.generation == 1, "unsupported native task generation");
    Ok(frame)
}

async fn read_native_task_frame(
    recv: &mut iroh::endpoint::RecvStream,
) -> Result<crate::proto::node::NativeTaskFrame> {
    let bytes = read_len_prefixed(recv)
        .await
        .context("native task stream closed; provider may not support native tasks")?;
    decode_task_frame(&bytes)
}

async fn write_native_task_frame(
    send: &mut iroh::endpoint::SendStream,
    frame: crate::proto::node::NativeTaskFrame,
) -> Result<()> {
    tokio::time::timeout(
        NATIVE_READ_TIMEOUT,
        write_len_prefixed(send, &frame.encode_to_vec()),
    )
    .await
    .context("native task response write timed out")?
}
