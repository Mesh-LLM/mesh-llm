use super::*;
use crate::runtime::{InstanceLifecycleRecord, InstanceLifecycleState};
use crate::sdk::task::{
    DepthPreview, LabelScore, OcrPage, RankedDocument, TaskUpload, TranscriptSegment,
};
use async_trait::async_trait;
use serde_json::{Value, json};
use skippy_inference_api::generation::{
    GenerationEventStream, GenerationRequest, GenerationResponse,
};
use skippy_inference_api::{
    AudioResponse, AudioTranscriptionResponse, AudioTranscriptionTiming, Embedding,
    EmbeddingResponse, InferenceError, InferenceResult, ModelObject, RerankResponse, RerankResult,
    SystemOneAnswer, SystemOneRequest, SystemOneResponse, SystemOneUsage, Usage,
};
use std::sync::Mutex;

const MODEL: &str = "task-model";
const PORT: u16 = 31337;
const INSTANCE: &str = "instance-1";

/// Every task family one model can advertise.
const ALL_OPERATIONS: &[&str] = &[
    "embedding",
    "rerank",
    "speech",
    "system_one",
    "transcription",
    "document_ocr",
    "image_text_similarity",
    "depth_estimation",
    "image_classification",
];

/// How the fixture's embedding call fails, when it does.
#[derive(Clone, Copy, PartialEq)]
enum EmbeddingFailure {
    None,
    /// The provider itself failed.
    Backend,
    /// The provider is out of room right now.
    Capacity,
}

/// A backend that answers the operations the shared trait carries.
struct TaskBackend {
    calls: Mutex<Vec<&'static str>>,
    /// Report segment timing, as a ggml Whisper model does.
    timing: bool,
    /// Fail every embedding call, to check how a backend failure is reported.
    embedding_failure: EmbeddingFailure,
    /// Answer each decision question with this predicate probability.
    noul: Mutex<f32>,
    /// Answer each decision choice question with this value.
    choice: Mutex<String>,
    /// Signals entry, then parks an embedding call until released.
    park: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
}

impl TaskBackend {
    fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            timing: false,
            embedding_failure: EmbeddingFailure::None,
            noul: Mutex::new(0.9),
            choice: Mutex::new("low".into()),
            park: None,
        }
    }

    fn parked(enter: Arc<tokio::sync::Notify>, release: Arc<tokio::sync::Notify>) -> Self {
        Self {
            park: Some((enter, release)),
            ..Self::new()
        }
    }

    /// Used by the parity test, which only a build with the ONNX runtime has.
    #[cfg(feature = "onnx-task-runtime")]
    fn with_timing(mut self) -> Self {
        self.timing = true;
        self
    }

    fn failing_embeddings(mut self) -> Self {
        self.embedding_failure = EmbeddingFailure::Backend;
        self
    }

    fn embeddings_out_of_capacity(mut self) -> Self {
        self.embedding_failure = EmbeddingFailure::Capacity;
        self
    }

    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().unwrap().clone()
    }
}

#[async_trait]
impl InferenceBackend for TaskBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new(MODEL)])
    }

    async fn chat_completion(&self, _: GenerationRequest) -> InferenceResult<GenerationResponse> {
        Err(InferenceError::unsupported("tasks only"))
    }

    async fn chat_completion_stream(
        &self,
        _: GenerationRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        Err(InferenceError::unsupported("tasks only"))
    }

    async fn embeddings(
        &self,
        request: EmbeddingsRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<EmbeddingResponse> {
        self.calls.lock().unwrap().push("embedding");
        if let Some((enter, release)) = &self.park {
            enter.notify_one();
            release.notified().await;
        }
        match self.embedding_failure {
            EmbeddingFailure::None => {}
            EmbeddingFailure::Backend => {
                return Err(InferenceError::internal("embedding model crashed"));
            }
            EmbeddingFailure::Capacity => {
                return Err(InferenceError::backend("embedding queue is full"));
            }
        }
        Ok(EmbeddingResponse::from_embeddings(
            request.model,
            vec![
                Embedding {
                    values: vec![0.5, 0.25],
                    index: 1,
                },
                Embedding {
                    values: vec![0.75, 1.0],
                    index: 0,
                },
            ],
            4,
            "float",
        ))
    }

    async fn rerank(
        &self,
        _: RerankRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<RerankResponse> {
        self.calls.lock().unwrap().push("rerank");
        Ok(RerankResponse {
            id: "rerank-1".into(),
            results: vec![RerankResult {
                index: 1,
                relevance_score: 0.75,
                document: Some(RerankDocument::Text("beta".into())),
            }],
            usage: Usage::new(5, 0),
        })
    }

    async fn audio_speech(
        &self,
        _: AudioSpeechRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<AudioResponse> {
        self.calls.lock().unwrap().push("speech");
        AudioResponse::new(vec![1, 2, 3], "audio/mpeg")
    }

    async fn audio_transcription(
        &self,
        request: AudioTranscriptionRequest,
        _: InferenceRequestContext,
    ) -> InferenceResult<AudioTranscriptionResponse> {
        self.calls.lock().unwrap().push("transcription");
        let mut response = AudioTranscriptionResponse::text("hello world");
        if self.timing {
            response.timing = Some(AudioTranscriptionTiming {
                language: request.language.clone().unwrap_or_else(|| "en".into()),
                duration: 1.5,
                segments: vec![skippy_inference_api::AudioTranscriptionSegment {
                    id: 0,
                    start: 0.0,
                    end: 1.5,
                    text: "hello world".into(),
                    no_speech_prob: 0.01,
                }],
            });
        }
        Ok(response)
    }

    async fn system_one(&self, request: SystemOneRequest) -> InferenceResult<SystemOneResponse> {
        self.calls.lock().unwrap().push("system_one");
        let noul = *self.noul.lock().unwrap();
        let choice = self.choice.lock().unwrap().clone();
        let answers = request
            .questions
            .iter()
            .enumerate()
            .map(|(index, _)| {
                let key = format!("question_{index}");
                let answer = if index == 0 {
                    SystemOneAnswer::Noul { noul }
                } else {
                    SystemOneAnswer::Choice {
                        choice: choice.clone(),
                        probabilities: Default::default(),
                        confidence: 0.8,
                    }
                };
                (key, answer)
            })
            .collect();
        Ok(SystemOneResponse {
            model: request.model,
            answers,
            usage: SystemOneUsage {
                input_tokens: 1,
                output_tokens: 1,
                cached_tokens: 0,
            },
            readouts: Default::default(),
            readout_usage: None,
        })
    }
}

/// Answers the uploaded-media families the way the ONNX router does.
struct MediaRunner {
    runs: Mutex<Vec<TaskOperation>>,
    /// Also answer transcription, as the ONNX Whisper runtime does.
    transcribes: bool,
    /// Signals entry, then parks until released, so a test can hold the task.
    enter: Option<Arc<tokio::sync::Notify>>,
    release: Option<Arc<tokio::sync::Notify>>,
}

impl MediaRunner {
    fn new() -> Self {
        Self {
            runs: Mutex::new(Vec::new()),
            transcribes: false,
            enter: None,
            release: None,
        }
    }

    /// Used by the parity test, which only a build with the ONNX runtime has.
    #[cfg(feature = "onnx-task-runtime")]
    fn transcribing(mut self) -> Self {
        self.transcribes = true;
        self
    }

    fn runs(&self) -> Vec<TaskOperation> {
        self.runs.lock().unwrap().clone()
    }
}

impl task_executor::NativeTaskExecutor for MediaRunner {
    fn supports(&self, operation: TaskOperation) -> bool {
        matches!(
            operation,
            TaskOperation::Ocr
                | TaskOperation::ImageSimilarity
                | TaskOperation::Depth
                | TaskOperation::Classify
        ) || (self.transcribes && operation == TaskOperation::Transcribe)
    }

    fn execute<'a>(
        &'a self,
        _: &'a str,
        request: &'a TaskRequest,
        _: &'a InferenceRequestContext,
    ) -> task_executor::TaskFuture<'a> {
        Box::pin(async move {
            self.runs.lock().unwrap().push(request.operation());
            if let Some(enter) = &self.enter {
                enter.notify_one();
            }
            if let Some(release) = &self.release {
                release.notified().await;
            }
            Ok(match request {
                TaskRequest::Ocr { .. } => TaskResponse::Ocr {
                    text: "invoice total".into(),
                    markdown: "invoice total".into(),
                    pages: vec![OcrPage {
                        page: 1,
                        text: "invoice total".into(),
                        markdown: "invoice total".into(),
                    }],
                },
                TaskRequest::ImageSimilarity { .. } => TaskResponse::ImageSimilarity {
                    scores: vec![LabelScore {
                        label: "invoice".into(),
                        score: 0.9,
                    }],
                    score_type: "cosine_similarity".into(),
                },
                TaskRequest::Depth { preview, .. } => TaskResponse::Depth {
                    width: 2,
                    height: 1,
                    units: "relative".into(),
                    values: vec![0.0, 1.0],
                    preview: preview.then(|| DepthPreview {
                        width: 2,
                        height: 1,
                        encoding: "grayscale_u8".into(),
                        pixels: vec![0, 255],
                    }),
                },
                TaskRequest::Classify { .. } => TaskResponse::Classify {
                    scores: vec![LabelScore {
                        label: "0".into(),
                        score: 0.5,
                    }],
                    score_type: "model_output".into(),
                },
                TaskRequest::Transcribe { .. } => TaskResponse::Transcribe {
                    text: "hello world".into(),
                    language: Some("en".into()),
                    segments: vec![TranscriptSegment {
                        id: 0,
                        start: 0.0,
                        end: 1.5,
                        text: "hello world".into(),
                    }],
                },
                other => {
                    return Err(TaskError::unsupported(format!(
                        "media runner does not serve {}",
                        other.operation().operation_name()
                    )));
                }
            })
        })
    }
}

/// A host node that advertises `operations` for `MODEL` and holds one backend.
async fn task_node(
    operations: &[&str],
    backend: Arc<dyn InferenceBackend>,
    executor: Option<Arc<dyn task_executor::NativeTaskExecutor>>,
) -> Node {
    let node = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    node.set_serving_models(vec![MODEL.into()]).await;
    node.set_hosted_models(vec![MODEL.into()]).await;
    node.upsert_served_model_descriptor(ServedModelDescriptor {
        identity: super::super::ServedModelIdentity {
            model_name: MODEL.into(),
            is_primary: true,
            ..Default::default()
        },
        capabilities_known: true,
        metadata: Some(super::super::ServedModelMetadata {
            workload_class: Some(super::super::ModelWorkloadClass::CausalGeneration),
            operations: operations.iter().map(|name| (*name).to_string()).collect(),
            ..Default::default()
        }),
        ..Default::default()
    })
    .await;
    node.register_runtime_instance_lifecycle(
        PORT,
        Arc::new(tokio::sync::Mutex::new(InstanceLifecycleRecord::new(
            InstanceLifecycleState::Serving,
            8,
        ))),
    );
    node.register_native_backend(MODEL, INSTANCE, PORT, Some(backend), None, executor)
        .await;
    node
}

async fn full_node(backend: Arc<TaskBackend>) -> (Node, Arc<MediaRunner>) {
    let media = Arc::new(MediaRunner::new());
    let node = task_node(ALL_OPERATIONS, backend, Some(media.clone())).await;
    (node, media)
}

fn upload(bytes: &[u8]) -> TaskUpload {
    TaskUpload::new(bytes.to_vec())
        .filename("input.bin")
        .content_type("application/octet-stream")
}

fn ocr() -> TaskRequest {
    TaskRequest::Ocr {
        document: upload(b"%PDF-1.7"),
        pages: None,
        max_pages: None,
    }
}

fn decision_schema() -> Value {
    json!({
        "type": "object",
        "required": ["allow", "risk"],
        "additionalProperties": false,
        "properties": {
            "allow": {"type": "boolean"},
            "risk": {"type": "string", "enum": ["low", "high"]}
        }
    })
}

fn decide(schema: Value) -> TaskRequest {
    TaskRequest::Decide {
        input: "delete the database".into(),
        schema,
        steps: None,
        samples: None,
        think: None,
    }
}

async fn connect_nodes(client: &Node, provider: &Node) {
    client.start_accepting();
    provider.start_accepting();
    for node in [client.clone(), provider.clone()] {
        tokio::spawn(async move { node.accept_loop().await });
    }
    client
        .connect_to_peer(provider.endpoint_addr_for_advertisement())
        .await
        .unwrap();
}

#[tokio::test]
async fn every_task_family_runs_against_one_local_provider() {
    let backend = Arc::new(TaskBackend::new());
    let (node, media) = full_node(backend.clone()).await;

    let embedded = node
        .native_run_task(
            MODEL,
            TaskRequest::Embed {
                input: vec!["alpha".into(), "beta".into()],
            },
        )
        .await
        .unwrap();
    let TaskResponse::Embed { embeddings, .. } = embedded else {
        panic!("expected embeddings, got {embedded:?}");
    };
    assert_eq!(
        embeddings,
        vec![vec![0.75, 1.0], vec![0.5, 0.25]],
        "embeddings keep the request's index order"
    );

    let reranked = node
        .native_run_task(
            MODEL,
            TaskRequest::Rerank {
                query: "alpha".into(),
                documents: vec!["alpha".into(), "beta".into()],
                top_n: Some(1),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        reranked,
        TaskResponse::Rerank {
            results: vec![RankedDocument {
                index: 1,
                relevance_score: 0.75,
                document: Some("beta".into()),
            }],
        }
    );

    let spoken = node
        .native_run_task(
            MODEL,
            TaskRequest::Synthesize {
                input: "hello".into(),
                voice: "alloy".into(),
                response_format: Some("wav".into()),
                speed: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        spoken,
        TaskResponse::Synthesize {
            audio: vec![1, 2, 3],
            content_type: "audio/mpeg".into(),
        }
    );

    let decided = node
        .native_run_task(MODEL, decide(decision_schema()))
        .await
        .unwrap();
    let TaskResponse::Decide {
        value, confidence, ..
    } = decided
    else {
        panic!("expected a decision, got {decided:?}");
    };
    assert_eq!(value, json!({"allow": true, "risk": "low"}));
    assert_eq!(confidence, Some(0.8));

    let transcribed = node
        .native_run_task(
            MODEL,
            TaskRequest::Transcribe {
                audio: upload(b"RIFF0000WAVE"),
                language: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        transcribed,
        TaskResponse::Transcribe {
            text: "hello world".into(),
            language: None,
            segments: Vec::new(),
        }
    );

    #[cfg(feature = "onnx-task-runtime")]
    {
        assert_eq!(
            node.native_run_task(MODEL, ocr())
                .await
                .unwrap()
                .operation(),
            TaskOperation::Ocr
        );
        assert_eq!(
            node.native_run_task(
                MODEL,
                TaskRequest::ImageSimilarity {
                    image: upload(b"\x89PNG"),
                    labels: vec!["invoice".into()],
                    top_k: Some(1),
                },
            )
            .await
            .unwrap(),
            TaskResponse::ImageSimilarity {
                scores: vec![LabelScore {
                    label: "invoice".into(),
                    score: 0.9,
                }],
                score_type: "cosine_similarity".into(),
            }
        );
        assert_eq!(
            node.native_run_task(
                MODEL,
                TaskRequest::Depth {
                    image: upload(b"\x89PNG"),
                    output_resolution: Some("input".into()),
                    preview: true,
                },
            )
            .await
            .unwrap(),
            TaskResponse::Depth {
                width: 2,
                height: 1,
                units: "relative".into(),
                values: vec![0.0, 1.0],
                preview: Some(DepthPreview {
                    width: 2,
                    height: 1,
                    encoding: "grayscale_u8".into(),
                    pixels: vec![0, 255],
                }),
            }
        );
        assert_eq!(
            node.native_run_task(
                MODEL,
                TaskRequest::Classify {
                    image: upload(b"\x89PNG"),
                    top_k: None,
                },
            )
            .await
            .unwrap(),
            TaskResponse::Classify {
                scores: vec![LabelScore {
                    label: "0".into(),
                    score: 0.5,
                }],
                score_type: "model_output".into(),
            }
        );
    }

    #[cfg(not(feature = "onnx-task-runtime"))]
    assert!(
        media.runs().is_empty(),
        "a build without the ONNX task runtime executes no media task"
    );

    assert_eq!(
        backend.calls(),
        vec![
            "embedding",
            "rerank",
            "speech",
            "system_one",
            "transcription"
        ]
    );
    #[cfg(feature = "onnx-task-runtime")]
    assert_eq!(
        media.runs(),
        vec![
            TaskOperation::Ocr,
            TaskOperation::ImageSimilarity,
            TaskOperation::Depth,
            TaskOperation::Classify,
        ]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_task_reaches_a_peer_and_the_requester_executes_nothing() {
    let provider_backend = Arc::new(TaskBackend::new());
    let provider_media = Arc::new(MediaRunner::new());
    let provider = task_node(
        ALL_OPERATIONS,
        provider_backend.clone(),
        Some(provider_media.clone()),
    )
    .await;
    let requester = Node::new_for_tests(NodeRole::Client).await.unwrap();
    connect_nodes(&requester, &provider).await;

    let embedded = requester
        .native_run_task(
            MODEL,
            TaskRequest::Embed {
                input: vec!["alpha".into()],
            },
        )
        .await
        .unwrap();
    assert!(matches!(embedded, TaskResponse::Embed { .. }));
    #[cfg(feature = "onnx-task-runtime")]
    {
        assert_eq!(
            requester
                .native_run_task(MODEL, ocr())
                .await
                .unwrap()
                .operation(),
            TaskOperation::Ocr
        );
    }

    // The provider executed the task, and the requester holds no backend of its
    // own.
    assert_eq!(provider_backend.calls(), vec!["embedding"]);
    #[cfg(feature = "onnx-task-runtime")]
    assert_eq!(provider_media.runs(), vec![TaskOperation::Ocr]);
    #[cfg(not(feature = "onnx-task-runtime"))]
    assert!(provider_media.runs().is_empty());
    assert!(
        requester.native_inference.backends.read().await.is_empty(),
        "the requester must not register a backend it does not serve"
    );

    requester.endpoint.close().await;
    provider.endpoint.close().await;
}

#[cfg(feature = "onnx-task-runtime")]
#[tokio::test]
async fn ggml_and_onnx_transcripts_share_one_response_shape() {
    // A ggml Whisper model answered through the shared trait.
    let (ggml_node, _) = full_node(Arc::new(TaskBackend::new().with_timing())).await;
    let from_ggml = ggml_node
        .native_run_task(
            MODEL,
            TaskRequest::Transcribe {
                audio: upload(b"RIFF0000WAVE"),
                language: Some("en".into()),
            },
        )
        .await
        .unwrap();

    // The same request answered by the ONNX router's executor.
    let onnx_media = Arc::new(MediaRunner::new().transcribing());
    let onnx_node = task_node(
        &["transcription"],
        Arc::new(TaskBackend::new()),
        Some(onnx_media.clone()),
    )
    .await;
    let from_onnx = onnx_node
        .native_run_task(
            MODEL,
            TaskRequest::Transcribe {
                audio: upload(b"RIFF0000WAVE"),
                language: Some("en".into()),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        onnx_media.runs(),
        vec![TaskOperation::Transcribe],
        "the ONNX executor runs the ONNX half, not the shared trait"
    );

    let TaskResponse::Transcribe {
        text,
        language,
        segments,
    } = &from_ggml
    else {
        panic!("expected a transcript, got {from_ggml:?}");
    };
    assert_eq!(text, "hello world");
    assert_eq!(language.as_deref(), Some("en"));
    assert_eq!(segments.len(), 1);
    // The in-process ONNX path reports the same variant and the same fields, so
    // a caller switches providers without changing its request or its handling.
    assert_eq!(from_onnx.operation(), from_ggml.operation());
    let TaskResponse::Transcribe {
        text,
        language,
        segments,
    } = from_onnx
    else {
        panic!("expected a transcript");
    };
    assert_eq!(text, "hello world");
    assert_eq!(language.as_deref(), Some("en"));
    assert_eq!(segments.len(), 1);
}

#[tokio::test]
async fn a_decision_answer_is_accepted_only_when_it_conforms() {
    let backend = Arc::new(TaskBackend::new());
    let (node, _) = full_node(backend.clone()).await;
    let accepted = node
        .native_run_task(MODEL, decide(decision_schema()))
        .await
        .unwrap();
    assert_eq!(accepted.operation(), TaskOperation::Decide);

    // A value outside the request's enum never reaches the caller.
    *backend.choice.lock().unwrap() = "extreme".into();
    let rejected = node
        .native_run_task(MODEL, decide(decision_schema()))
        .await
        .unwrap_err();
    assert!(
        rejected.message.contains("extreme"),
        "the error must name the rejected value: {}",
        rejected.message
    );
    assert_eq!(rejected.model.as_deref(), Some(MODEL));

    // A value the schema forbids is a schema violation, not a success.
    *backend.choice.lock().unwrap() = "low".into();
    let violation = node
        .native_run_task(
            MODEL,
            decide(json!({
                "type": "object",
                "required": ["allow", "risk"],
                "properties": {
                    "allow": {"type": "boolean"},
                    "risk": {"type": "string", "enum": ["low", "high"], "maxLength": 2}
                }
            })),
        )
        .await
        .unwrap_err();
    assert_eq!(violation.kind, TaskErrorKind::SchemaViolation);
}

#[tokio::test]
async fn a_model_is_named_with_the_operations_it_does_advertise() {
    let backend = Arc::new(TaskBackend::new());
    let node = task_node(&["embedding"], backend.clone(), None).await;
    let error = node
        .native_run_task(
            MODEL,
            TaskRequest::Rerank {
                query: "alpha".into(),
                documents: vec!["alpha".into()],
                top_n: None,
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::Unsupported);
    assert_eq!(error.model.as_deref(), Some(MODEL));
    assert_eq!(error.operations, vec!["embedding".to_string()]);
    assert!(
        error.message.contains("rerank") && error.message.contains("embedding"),
        "the error must name the operation and the alternatives: {}",
        error.message
    );
    assert!(backend.calls().is_empty());

    let unknown = node
        .native_run_task(
            "no-such-model",
            TaskRequest::Embed {
                input: vec!["alpha".into()],
            },
        )
        .await
        .unwrap_err();
    assert_eq!(unknown.kind, TaskErrorKind::ModelUnavailable);
    assert!(
        unknown.message.contains("no-such-model"),
        "the error must name the model: {}",
        unknown.message
    );
}

#[tokio::test]
async fn a_media_task_never_blames_the_model_for_a_missing_feature() {
    let node = task_node(ALL_OPERATIONS, Arc::new(TaskBackend::new()), None).await;
    let error = node.native_run_task(MODEL, ocr()).await.unwrap_err();
    assert!(
        error.message.contains("document_ocr"),
        "the error must name the operation: {}",
        error.message
    );
    // Which path answers depends on the build. Without the feature no provider
    // could ever run this, so the operation is unsupported and the caller is
    // told which feature to enable. With it, the operation is supported and
    // only this model's instances lack a media executor, which is a statement
    // about availability rather than about the model's capabilities.
    #[cfg(not(feature = "onnx-task-runtime"))]
    {
        assert_eq!(error.kind, TaskErrorKind::Unsupported);
        assert!(
            error.message.contains("onnx-task-runtime"),
            "a build without the feature must name it: {}",
            error.message
        );
    }
    #[cfg(feature = "onnx-task-runtime")]
    {
        assert_eq!(error.kind, TaskErrorKind::ModelUnavailable);
        assert!(
            error.message.contains("no active instance"),
            "a build with the feature blames the instance, not the build: {}",
            error.message
        );
    }
}

/// A lifecycle config that loads its one configured model on demand.
fn on_demand_config() -> crate::plugin::MeshConfig {
    toml::from_str(
        r#"
[[models]]
model = "task-model"
[models.lifecycle]
load = "on_demand"
idle_timeout_secs = 300
prefetch = false
"#,
    )
    .unwrap()
}

#[tokio::test]
async fn an_on_demand_model_holds_residency_for_the_task_and_releases_it() {
    let node = task_node(
        ALL_OPERATIONS,
        Arc::new(TaskBackend::new()),
        Some(Arc::new(MediaRunner::new())),
    )
    .await;
    let config = on_demand_config();
    let (service, _intents, targets) =
        crate::runtime::native_model_lifecycle::NativeModelLifecycle::test_service(&config);
    targets.send_modify(|targets| {
        targets.targets.insert(
            MODEL.into(),
            vec![crate::inference::election::InferenceTarget::Local(PORT)],
        );
    });
    service.record_loaded(MODEL, INSTANCE, MODEL, PORT);
    assert!(node.native_model_lifecycle.set(service.clone()).is_ok());
    assert!(service.manages(MODEL));
    assert!(!service.gate_is_held(MODEL));

    let response = node
        .native_run_task(
            MODEL,
            TaskRequest::Embed {
                input: vec!["alpha".into()],
            },
        )
        .await
        .unwrap();
    assert_eq!(response.operation(), TaskOperation::Embed);
    assert!(
        !service.gate_is_held(MODEL),
        "the task must release its residency lease when it returns"
    );

    // A task parked mid-flight holds the lease, so an unload cannot start.
    let enter = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    // Re-registering the same instance replaces it, so the instance keeps its
    // place in the catalog and gains a backend that parks mid-call.
    node.register_native_backend(
        MODEL,
        INSTANCE,
        PORT,
        Some(Arc::new(TaskBackend::parked(
            enter.clone(),
            release.clone(),
        ))),
        None,
        None,
    )
    .await;
    let task = {
        let node = node.clone();
        tokio::spawn(async move {
            node.native_run_task(
                MODEL,
                TaskRequest::Embed {
                    input: vec!["alpha".into()],
                },
            )
            .await
        })
    };
    tokio::time::timeout(std::time::Duration::from_secs(5), enter.notified())
        .await
        .expect("the parked backend must be reached");
    assert!(
        service.gate_is_held(MODEL),
        "an in-flight task must hold its residency lease"
    );
    release.notify_one();
    let completed = tokio::time::timeout(std::time::Duration::from_secs(5), task)
        .await
        .expect("the parked task must finish")
        .unwrap()
        .unwrap();
    assert_eq!(completed.operation(), TaskOperation::Embed);
    assert!(
        !service.gate_is_held(MODEL),
        "the finished task must release its residency lease"
    );
}

/// Run one task against a model that has to load first, and return the failure
/// the load produced.
async fn cold_load_failure(load_failure: anyhow::Error) -> TaskError {
    let node = task_node(&["embedding"], Arc::new(TaskBackend::new()), None).await;
    let (service, mut intents, _targets) =
        crate::runtime::native_model_lifecycle::NativeModelLifecycle::test_service(
            &on_demand_config(),
        );
    assert!(service.manages(MODEL));
    assert!(node.native_model_lifecycle.set(service).is_ok());

    let task = {
        let node = node.clone();
        tokio::spawn(async move {
            node.native_run_task(
                MODEL,
                TaskRequest::Embed {
                    input: vec!["alpha".into()],
                },
            )
            .await
        })
    };
    let intent = tokio::time::timeout(std::time::Duration::from_secs(5), intents.recv())
        .await
        .expect("a cold task must ask for a load")
        .expect("the lifecycle channel must stay open");
    let crate::runtime::ModelIntent::Load { completion, .. } = intent else {
        panic!("a cold task must ask for a load");
    };
    completion
        .expect("a cold task waits for its load")
        .send(Err(load_failure))
        .expect("the task must still be waiting for its load");
    tokio::time::timeout(std::time::Duration::from_secs(5), task)
        .await
        .expect("a failed load must answer the task")
        .expect("the task must not panic")
        .expect_err("a failed load cannot run the task")
}

#[tokio::test]
async fn a_model_that_does_not_fit_tells_the_task_what_is_short() {
    let error = cold_load_failure(
        crate::runtime::native_model_lifecycle::capacity_load_failure_for_test(MODEL),
    )
    .await;
    assert_eq!(
        error.kind,
        TaskErrorKind::Capacity,
        "a load that was refused for room is not a backend fault: {}",
        error.message
    );
    assert_eq!(error.model.as_deref(), Some(MODEL));
    assert!(
        error.message.contains("exceeds host RAM pool") && error.message.contains("short by"),
        "the caller must learn what did not fit: {}",
        error.message
    );
}

#[tokio::test]
async fn a_load_rejected_by_device_policy_tells_the_task_where_it_can_run() {
    let error = cold_load_failure(anyhow::anyhow!(
        "Skippy ONNX does not support pinned device cuda0; supported accelerated placement is ANE"
    ))
    .await;
    assert_eq!(error.kind, TaskErrorKind::Backend);
    assert_eq!(error.model.as_deref(), Some(MODEL));
    assert!(
        error
            .message
            .contains("supported accelerated placement is ANE"),
        "the caller must learn which placement works: {}",
        error.message
    );
}

#[tokio::test]
async fn dropping_a_task_future_releases_its_admission_slot() {
    let enter = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let node = task_node(
        &["embedding"],
        Arc::new(TaskBackend::parked(enter.clone(), release.clone())),
        None,
    )
    .await;
    let permits = node.native_inference.slots.available_permits();

    let task = {
        let node = node.clone();
        tokio::spawn(async move {
            node.native_run_task(
                MODEL,
                TaskRequest::Embed {
                    input: vec!["alpha".into()],
                },
            )
            .await
        })
    };
    tokio::time::timeout(std::time::Duration::from_secs(5), enter.notified())
        .await
        .expect("the parked backend must be reached");
    assert_eq!(
        node.native_inference.slots.available_permits(),
        permits - 1,
        "a running task holds one admission slot"
    );

    // Dropping the caller's future is the cancellation signal: the provider's
    // work stops and everything the task held is released.
    task.abort();
    let _ = task.await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while node.native_inference.slots.available_permits() != permits {
        assert!(
            std::time::Instant::now() < deadline,
            "a dropped task must release its admission slot"
        );
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn requests_are_validated_before_any_model_is_touched() {
    let backend = Arc::new(TaskBackend::new());
    let (node, _) = full_node(backend.clone()).await;
    let error = node
        .native_run_task(MODEL, TaskRequest::Embed { input: Vec::new() })
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::InvalidRequest);
    let error = node
        .native_run_task(
            MODEL,
            TaskRequest::Ocr {
                document: TaskUpload::new(Vec::new()),
                pages: Some("1-2".into()),
                max_pages: Some(2),
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::InvalidRequest);
    assert!(backend.calls().is_empty());
}

#[tokio::test]
async fn a_backend_failure_names_the_model_it_was_asked_to_run() {
    let (node, _) = full_node(Arc::new(TaskBackend::new().failing_embeddings())).await;
    let error = node
        .native_run_task(
            MODEL,
            TaskRequest::Embed {
                input: vec!["alpha".into()],
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::Backend);
    assert_eq!(error.model.as_deref(), Some(MODEL));
    assert!(error.message.contains("embedding model crashed"));
}

#[tokio::test]
async fn a_provider_out_of_room_reports_capacity_and_keeps_its_admission_slot() {
    let node = task_node(
        &["embedding"],
        Arc::new(TaskBackend::new().embeddings_out_of_capacity()),
        None,
    )
    .await;
    let permits = node.native_inference.slots.available_permits();
    let error = node
        .native_run_task(
            MODEL,
            TaskRequest::Embed {
                input: vec!["alpha".into()],
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::Capacity);
    assert_eq!(error.model.as_deref(), Some(MODEL));
    assert!(error.message.contains("embedding queue is full"));
    assert_eq!(
        node.native_inference.slots.available_permits(),
        permits,
        "a failed task must not leak the admission slot"
    );
}

#[tokio::test]
async fn a_failed_task_returns_its_admission_slot() {
    let node = task_node(&["embedding"], Arc::new(TaskBackend::new()), None).await;
    let permits = node.native_inference.slots.available_permits();
    let error = node
        .native_run_task(
            MODEL,
            TaskRequest::Rerank {
                query: "alpha".into(),
                documents: vec!["alpha".into()],
                top_n: None,
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::Unsupported);
    assert_eq!(node.native_inference.slots.available_permits(), permits);
}

#[tokio::test]
async fn concurrent_tasks_share_the_admission_budget() {
    let node = task_node(&["embedding"], Arc::new(TaskBackend::new()), None).await;
    let embed = || TaskRequest::Embed {
        input: vec!["alpha".into()],
    };
    // Hold the budget the shared admission path uses, then ask for one task.
    let mut held = Vec::new();
    while let Ok(permit) = node.native_inference.slots.clone().try_acquire_owned() {
        held.push(permit);
    }
    let error = node.native_run_task(MODEL, embed()).await.unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::Capacity);
    assert!(
        error.message.contains("capacity"),
        "the error must say what ran out: {}",
        error.message
    );
    drop(held);
    assert_eq!(
        node.native_run_task(MODEL, embed())
            .await
            .unwrap()
            .operation(),
        TaskOperation::Embed
    );
}

#[tokio::test]
async fn a_peer_request_runs_here_and_a_misaddressed_one_executes_nothing() {
    let backend = Arc::new(TaskBackend::new());
    let (provider, _) = full_node(backend.clone()).await;
    let requester = Node::new_for_tests(NodeRole::Client).await.unwrap();
    connect_nodes(&requester, &provider).await;
    let connection = requester.connection_to_peer(provider.id()).await.unwrap();

    let send_call = |call: NativeTaskCall| {
        let connection = connection.clone();
        async move {
            let (mut send, mut recv) = connection.open_bi().await.unwrap();
            send.write_all(&[STREAM_NATIVE_TASK]).await.unwrap();
            write_native_task_frame(
                &mut send,
                crate::proto::node::NativeTaskFrame {
                    generation: 1,
                    payload_json: serde_json::to_vec(&call).unwrap(),
                    error: None,
                },
            )
            .await
            .unwrap();
            send.finish().unwrap();
            read_native_task_frame(&mut recv).await.unwrap()
        }
    };

    // A frame that names the requester instead of the provider is refused
    // before anything executes.
    let frame = send_call(NativeTaskCall {
        target: ModelTarget {
            provider_node_id: requester.id().to_string(),
            serving_id: MODEL.into(),
        },
        request: TaskRequest::Embed {
            input: vec!["alpha".into()],
        },
    })
    .await;
    assert!(
        frame.error.unwrap().contains("different provider"),
        "a misaddressed task must not execute"
    );
    assert!(backend.calls().is_empty());

    // A well-addressed frame executes here, in this process.
    let frame = send_call(NativeTaskCall {
        target: ModelTarget {
            provider_node_id: provider.id().to_string(),
            serving_id: MODEL.into(),
        },
        request: TaskRequest::Embed {
            input: vec!["alpha".into()],
        },
    })
    .await;
    assert!(frame.error.is_none());
    let response: TaskWireResponse = serde_json::from_slice(&frame.payload_json).unwrap();
    assert!(matches!(
        response.into_result().unwrap(),
        TaskResponse::Embed { .. }
    ));
    assert_eq!(backend.calls(), vec!["embedding"]);

    requester.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test]
async fn a_typed_failure_survives_the_mesh_frame() {
    let node = task_node(&["embedding"], Arc::new(TaskBackend::new()), None).await;
    let error = node
        .native_run_task(
            MODEL,
            TaskRequest::Rerank {
                query: "alpha".into(),
                documents: vec!["alpha".into()],
                top_n: None,
            },
        )
        .await
        .unwrap_err();
    let encoded = serde_json::to_vec(&TaskWireResponse::from(Err(error.clone()))).unwrap();
    let decoded: TaskWireResponse = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded.into_result().unwrap_err(), error);
}

#[test]
fn only_media_operations_need_an_executor() {
    for operation in TaskOperation::ALL {
        let media = matches!(
            operation,
            TaskOperation::Ocr
                | TaskOperation::ImageSimilarity
                | TaskOperation::Depth
                | TaskOperation::Classify
        );
        assert_eq!(
            trait_supports(operation),
            !media,
            "{} is a shared-trait operation only when it needs no media router",
            operation.operation_name()
        );
        assert_eq!(instance_can_run(None, operation), !media);
    }
}

#[tokio::test]
async fn an_unregistered_instance_is_unavailable_not_unsupported() {
    let backend = Arc::new(TaskBackend::new());
    let (node, _) = full_node(backend.clone()).await;
    node.unregister_native_backend(MODEL, INSTANCE).await;
    let error = node
        .native_run_task(
            MODEL,
            TaskRequest::Embed {
                input: vec!["alpha".into()],
            },
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::ModelUnavailable);
    assert!(error.message.contains(MODEL));
    assert!(backend.calls().is_empty());
}
