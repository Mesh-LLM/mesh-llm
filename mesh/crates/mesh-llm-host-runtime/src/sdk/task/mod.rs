//! Typed task inference: one request surface over local and mesh execution.
//!
//! Every operation the native model catalog can advertise is callable as one
//! typed request, without a loopback HTTP client. A request names only the
//! model; the provider is resolved from the catalog using the caller's routing policy.
//! Cancellation is structural: dropping the returned future abandons the work
//! and releases the slot, the in-flight count and any on-demand lease.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

mod decide;
mod schema;

/// Controls where a native task can execute.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum TaskRouting {
    /// Prefer a compatible provider on this node and otherwise look for a peer.
    #[default]
    LocalFirst,
    /// Use a compatible provider on this node or return [`TaskErrorKind::ModelUnavailable`].
    LocalOnly,
}

/// The task families one typed request can ask for.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskOperation {
    Embed,
    Rerank,
    Synthesize,
    Decide,
    Transcribe,
    Ocr,
    ImageSimilarity,
    Depth,
    Classify,
}

impl TaskOperation {
    /// Every operation, in the order the catalog publishes them.
    pub const ALL: [Self; 9] = [
        Self::Embed,
        Self::Rerank,
        Self::Synthesize,
        Self::Decide,
        Self::Transcribe,
        Self::Ocr,
        Self::ImageSimilarity,
        Self::Depth,
        Self::Classify,
    ];

    /// The catalog's operation name, which is what a model advertises.
    pub fn operation_name(self) -> &'static str {
        match self {
            Self::Embed => "embedding",
            Self::Rerank => "rerank",
            Self::Synthesize => "speech",
            Self::Decide => "system_one",
            Self::Transcribe => "transcription",
            Self::Ocr => "document_ocr",
            Self::ImageSimilarity => "image_text_similarity",
            Self::Depth => "depth_estimation",
            Self::Classify => "image_classification",
        }
    }

    /// The HTTP path that names this operation in the shared routing table.
    pub fn request_path(self) -> &'static str {
        match self {
            Self::Embed => "/v1/embeddings",
            Self::Rerank => "/v1/rerank",
            Self::Synthesize => "/v1/audio/speech",
            Self::Decide => "/v1/decisions",
            Self::Transcribe => "/v1/audio/transcriptions",
            Self::Ocr => "/v1/documents/ocr",
            Self::ImageSimilarity => "/v1/images/similarity",
            Self::Depth => "/v1/images/depth",
            Self::Classify => "/v1/images/classify",
        }
    }

    /// The workload class a model serving only this operation is advertised as.
    pub fn workload_class(self) -> mesh_llm_types::mesh::ModelWorkloadClass {
        use mesh_llm_types::mesh::ModelWorkloadClass as Class;
        match self {
            Self::Embed => Class::Embedding,
            Self::Rerank => Class::Rerank,
            Self::Synthesize => Class::SpeechSynthesis,
            Self::Decide => Class::Decision,
            Self::Transcribe => Class::Transcription,
            Self::Ocr => Class::DocumentOcr,
            Self::ImageSimilarity => Class::ImageTextSimilarity,
            Self::Depth => Class::DepthEstimation,
            Self::Classify => Class::ImageClassification,
        }
    }
}

/// An opaque upload: a document, image, or audio container.
///
/// The bytes travel inside the typed request, so a mesh peer receives the same
/// payload an in-process caller passes. They are base64 in JSON frames.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TaskUpload {
    #[serde(with = "base64_bytes")]
    pub bytes: Vec<u8>,
    /// The name the provider reports in diagnostics and logs.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub filename: String,
    /// A media type such as `application/pdf` or `audio/wav`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_type: Option<String>,
}

impl TaskUpload {
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self {
            bytes: bytes.into(),
            filename: String::new(),
            content_type: None,
        }
    }

    pub fn filename(mut self, filename: impl Into<String>) -> Self {
        self.filename = filename.into();
        self
    }

    pub fn content_type(mut self, content_type: impl Into<String>) -> Self {
        self.content_type = Some(content_type.into());
        self
    }
}

/// A typed inference request. The model is supplied alongside it, so one
/// request value is reusable across models and providers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "task", rename_all = "snake_case")]
pub enum TaskRequest {
    /// Embed one or more texts.
    Embed { input: Vec<String> },
    /// Rank documents against a query.
    Rerank {
        query: String,
        documents: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_n: Option<usize>,
    },
    /// Synthesize speech from text.
    Synthesize {
        input: String,
        #[serde(default = "default_voice")]
        voice: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        response_format: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        speed: Option<f32>,
    },
    /// Answer a JSON Schema with a decision model.
    ///
    /// The schema must be an object of leaf properties (boolean, string enum,
    /// or bounded number). The answer is a JSON value that conforms to it.
    Decide {
        input: String,
        schema: serde_json::Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        steps: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        samples: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        think: Option<u32>,
    },
    /// Transcribe one audio container to text.
    Transcribe {
        audio: TaskUpload,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        language: Option<String>,
    },
    /// Extract text from one document.
    Ocr {
        document: TaskUpload,
        /// A page selection such as `1-10`; mutually exclusive with `max_pages`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pages: Option<String>,
        /// A cap on the number of pages.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_pages: Option<u32>,
    },
    /// Score one image against candidate labels.
    ImageSimilarity {
        image: TaskUpload,
        labels: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_k: Option<usize>,
    },
    /// Estimate a dense depth map for one image.
    Depth {
        image: TaskUpload,
        /// `input` keeps the input resolution; `native` uses the model's.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_resolution: Option<String>,
        /// Include an 8-bit grayscale preview beside the numeric values.
        #[serde(default)]
        preview: bool,
    },
    /// Classify one image.
    Classify {
        image: TaskUpload,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_k: Option<usize>,
    },
}

fn default_voice() -> String {
    "alloy".to_string()
}

impl TaskRequest {
    pub fn operation(&self) -> TaskOperation {
        match self {
            Self::Embed { .. } => TaskOperation::Embed,
            Self::Rerank { .. } => TaskOperation::Rerank,
            Self::Synthesize { .. } => TaskOperation::Synthesize,
            Self::Decide { .. } => TaskOperation::Decide,
            Self::Transcribe { .. } => TaskOperation::Transcribe,
            Self::Ocr { .. } => TaskOperation::Ocr,
            Self::ImageSimilarity { .. } => TaskOperation::ImageSimilarity,
            Self::Depth { .. } => TaskOperation::Depth,
            Self::Classify { .. } => TaskOperation::Classify,
        }
    }

    /// Declared fields the provider would reject, checked before any work.
    pub fn validate(&self) -> Result<(), TaskError> {
        match self {
            Self::Embed { input } => {
                non_empty_list("input", input)?;
                if input.iter().any(String::is_empty) {
                    return Err(TaskError::invalid_request(
                        "embedding input entries must not be empty",
                    ));
                }
            }
            Self::Rerank {
                query,
                documents,
                top_n,
            } => {
                if query.is_empty() {
                    return Err(TaskError::invalid_request("query must not be empty"));
                }
                non_empty_list("documents", documents)?;
                if documents.iter().any(String::is_empty) {
                    return Err(TaskError::invalid_request(
                        "rerank documents must not be empty",
                    ));
                }
                if *top_n == Some(0) {
                    return Err(TaskError::invalid_request(
                        "top_n must be greater than zero",
                    ));
                }
            }
            Self::Synthesize {
                input,
                voice,
                speed,
                response_format,
            } => {
                if input.is_empty() {
                    return Err(TaskError::invalid_request("input must not be empty"));
                }
                if voice.trim().is_empty() {
                    return Err(TaskError::invalid_request("voice must not be empty"));
                }
                if let Some(speed) = speed
                    && (!speed.is_finite() || !(0.25..=4.0).contains(speed))
                {
                    return Err(TaskError::invalid_request(
                        "speed must be a finite value between 0.25 and 4.0",
                    ));
                }
                if let Some(format) = response_format
                    && !matches!(
                        format.as_str(),
                        "mp3" | "opus" | "aac" | "flac" | "wav" | "pcm"
                    )
                {
                    return Err(TaskError::invalid_request(
                        "response_format must be one of mp3, opus, aac, flac, wav, or pcm",
                    ));
                }
            }
            Self::Decide { input, schema, .. } => {
                if input.is_empty() {
                    return Err(TaskError::invalid_request("input must not be empty"));
                }
                schema::compile(schema).map_err(|error| {
                    TaskError::invalid_request(format!("decide schema: {error}"))
                })?;
            }
            Self::Transcribe { audio, language } => {
                non_empty_upload("audio", audio, max_audio_bytes())?;
                if language
                    .as_ref()
                    .is_some_and(|value| value.trim().is_empty())
                {
                    return Err(TaskError::invalid_request("language must not be empty"));
                }
            }
            Self::Ocr {
                document,
                pages,
                max_pages,
            } => {
                non_empty_upload("document", document, max_document_bytes())?;
                if pages.is_some() && max_pages.is_some() {
                    return Err(TaskError::invalid_request(
                        "`pages` selects a page range and `max_pages` caps the page count; \
                         use one or the other",
                    ));
                }
                if let Some(pages) = pages
                    && pages.trim().is_empty()
                {
                    return Err(TaskError::invalid_request("pages must not be empty"));
                }
                if *max_pages == Some(0) {
                    return Err(TaskError::invalid_request(
                        "max_pages must be greater than zero",
                    ));
                }
            }
            Self::ImageSimilarity {
                image,
                labels,
                top_k,
            } => {
                non_empty_upload("image", image, max_upload_bytes())?;
                non_empty_list("labels", labels)?;
                if labels.iter().any(String::is_empty) {
                    return Err(TaskError::invalid_request("labels must not be empty"));
                }
                check_top_k(*top_k)?;
            }
            Self::Depth { image, .. } => {
                non_empty_upload("image", image, max_upload_bytes())?;
            }
            Self::Classify { image, top_k } => {
                non_empty_upload("image", image, max_upload_bytes())?;
                check_top_k(*top_k)?;
            }
        }
        Ok(())
    }
}

/// The largest document a provider accepts before it must be split.
pub const MAX_DOCUMENT_BYTES: usize = 64 * 1024 * 1024;
/// The largest audio container a provider accepts.
pub const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;
/// The largest image a provider accepts.
pub const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;

fn max_document_bytes() -> usize {
    MAX_DOCUMENT_BYTES
}

fn max_audio_bytes() -> usize {
    MAX_AUDIO_BYTES
}

fn max_upload_bytes() -> usize {
    MAX_IMAGE_BYTES
}

fn non_empty_list(name: &str, values: &[String]) -> Result<(), TaskError> {
    if values.is_empty() {
        return Err(TaskError::invalid_request(format!(
            "{name} must contain at least one item"
        )));
    }
    Ok(())
}

fn non_empty_upload(name: &str, upload: &TaskUpload, limit: usize) -> Result<(), TaskError> {
    if upload.bytes.is_empty() {
        return Err(TaskError::invalid_request(format!(
            "{name} must not be empty"
        )));
    }
    if upload.bytes.len() > limit {
        return Err(TaskError::invalid_request(format!(
            "{name} is {} bytes; the limit is {limit}",
            upload.bytes.len()
        )));
    }
    Ok(())
}

fn check_top_k(top_k: Option<usize>) -> Result<(), TaskError> {
    if top_k.is_some_and(|top_k| top_k == 0 || top_k > 100) {
        return Err(TaskError::invalid_request(
            "top_k must be between 1 and 100",
        ));
    }
    Ok(())
}

/// One ranked document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RankedDocument {
    /// The position of the document in the request.
    pub index: usize,
    pub relevance_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<String>,
}

/// One timed transcript span, when the provider reports timing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub id: u32,
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// One page of extracted document text.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrPage {
    /// The 1-based page number in the source document.
    pub page: u32,
    pub text: String,
    pub markdown: String,
}

/// A label and its score. Scores are not probabilities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LabelScore {
    pub label: String,
    pub score: f32,
}

/// A display-only depth preview. Numeric values remain the source of truth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepthPreview {
    pub width: u32,
    pub height: u32,
    /// `grayscale_u8`, one byte per pixel, row-major.
    pub encoding: String,
    #[serde(with = "base64_bytes")]
    pub pixels: Vec<u8>,
}

/// A typed result. Each variant answers the request that produced it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "task", rename_all = "snake_case")]
pub enum TaskResponse {
    Embed {
        embeddings: Vec<Vec<f32>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<serde_json::Value>,
    },
    Rerank {
        results: Vec<RankedDocument>,
    },
    Synthesize {
        #[serde(with = "base64_bytes")]
        audio: Vec<u8>,
        content_type: String,
    },
    Decide {
        /// A JSON value conforming to the request's schema.
        value: serde_json::Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f32>,
        /// Probability of the selected value, keyed by schema path.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        probabilities: BTreeMap<String, f32>,
    },
    Transcribe {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        language: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        segments: Vec<TranscriptSegment>,
    },
    Ocr {
        /// The selected pages' text, in page order.
        text: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        markdown: String,
        pages: Vec<OcrPage>,
    },
    ImageSimilarity {
        scores: Vec<LabelScore>,
        score_type: String,
    },
    Depth {
        width: u32,
        height: u32,
        /// Relative depth units, not calibrated metric distance.
        units: String,
        values: Vec<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preview: Option<DepthPreview>,
    },
    Classify {
        scores: Vec<LabelScore>,
        score_type: String,
    },
}

impl TaskResponse {
    pub fn operation(&self) -> TaskOperation {
        match self {
            Self::Embed { .. } => TaskOperation::Embed,
            Self::Rerank { .. } => TaskOperation::Rerank,
            Self::Synthesize { .. } => TaskOperation::Synthesize,
            Self::Decide { .. } => TaskOperation::Decide,
            Self::Transcribe { .. } => TaskOperation::Transcribe,
            Self::Ocr { .. } => TaskOperation::Ocr,
            Self::ImageSimilarity { .. } => TaskOperation::ImageSimilarity,
            Self::Depth { .. } => TaskOperation::Depth,
            Self::Classify { .. } => TaskOperation::Classify,
        }
    }
}

/// Why a task request did not produce a response.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskErrorKind {
    /// The request itself is malformed; sending it again cannot help.
    InvalidRequest,
    /// The model does not serve this operation.
    Unsupported,
    /// No eligible provider has an available model for this task.
    ModelUnavailable,
    /// The node has no room for this work right now.
    Capacity,
    /// The work exceeded the provider's request budget.
    Timeout,
    /// The caller cancelled.
    Cancelled,
    /// The provider failed while executing.
    Backend,
    /// A decision answer did not conform to the request's schema.
    SchemaViolation,
}

/// A task failure that names what the caller can change.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TaskError {
    pub kind: TaskErrorKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The operations the selected model does advertise, when known.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operations: Vec<String>,
    pub message: String,
}

impl TaskError {
    pub fn new(kind: TaskErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            model: None,
            operations: Vec::new(),
            message: message.into(),
        }
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(TaskErrorKind::InvalidRequest, message)
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(TaskErrorKind::Unsupported, message)
    }

    pub fn model_unavailable(message: impl Into<String>) -> Self {
        Self::new(TaskErrorKind::ModelUnavailable, message)
    }

    pub fn capacity(message: impl Into<String>) -> Self {
        Self::new(TaskErrorKind::Capacity, message)
    }

    pub fn timeout(message: impl Into<String>) -> Self {
        Self::new(TaskErrorKind::Timeout, message)
    }

    pub fn cancelled() -> Self {
        Self::new(TaskErrorKind::Cancelled, "task request cancelled")
    }

    pub fn backend(message: impl Into<String>) -> Self {
        Self::new(TaskErrorKind::Backend, message)
    }

    pub fn schema_violation(message: impl Into<String>) -> Self {
        Self::new(TaskErrorKind::SchemaViolation, message)
    }

    /// Attach the model the failure is about.
    pub fn for_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Attach the operations the selected model does advertise.
    pub fn with_operations(mut self, operations: impl IntoIterator<Item = String>) -> Self {
        self.operations = operations.into_iter().collect();
        self
    }

    /// The model cannot run this operation; name what it can run instead.
    pub fn unsupported_operation(
        model: impl Into<String>,
        operation: TaskOperation,
        operations: impl IntoIterator<Item = String>,
    ) -> Self {
        let operations: Vec<String> = operations.into_iter().collect();
        Self {
            kind: TaskErrorKind::Unsupported,
            model: Some(model.into()),
            message: format!(
                "model does not serve {}; available operations: {}",
                operation.operation_name(),
                summarize(operations.iter().cloned())
            ),
            operations,
        }
    }

    /// Recover a typed error from an internal `anyhow` failure.
    ///
    /// A `TaskError` in the chain keeps its kind; anything else is a backend
    /// failure with the full context chain rendered.
    pub fn from_anyhow(error: anyhow::Error) -> Self {
        match error.downcast::<Self>() {
            Ok(error) => error,
            Err(error) => Self::backend(format!("{error:#}")),
        }
    }
}

impl std::fmt::Display for TaskError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:?}: {}", self.kind, self.message)?;
        if let Some(model) = &self.model {
            write!(formatter, " (model {model})")?;
        }
        Ok(())
    }
}

impl std::error::Error for TaskError {}

fn summarize(values: impl IntoIterator<Item = String>) -> String {
    let values: Vec<String> = values.into_iter().collect();
    if values.is_empty() {
        "none".to_string()
    } else {
        values.join(", ")
    }
}

/// Ask a decision model to answer `schema`, as the `Decide` task does.
///
/// The host-side task executor calls this so the schema compilation, answer
/// assembly and conformance check live with the request type they serve.
pub(crate) async fn run_decision(
    backend: &dyn skippy_inference_api::InferenceBackend,
    model: &str,
    input: &str,
    schema: &serde_json::Value,
    steps: Option<u8>,
    samples: Option<u8>,
    think: Option<u32>,
) -> Result<TaskResponse, TaskError> {
    decide::Decision {
        model,
        input,
        schema,
        steps,
        samples,
        think,
    }
    .run(backend)
    .await
    .map_err(TaskError::from_anyhow)
}

/// A decision answer did not conform to the request's schema.
pub(crate) fn schema_violation(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(TaskError::schema_violation(message))
}

/// Base64 wire encoding for opaque bytes, so one request shape serves both the
/// in-process API and a JSON mesh frame.
mod base64_bytes {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        bytes: &Vec<u8>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&STANDARD.encode(bytes))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<u8>, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        STANDARD
            .decode(encoded.as_bytes())
            .map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests;
