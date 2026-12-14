//! Typed FFI projection of native Mesh tasks.

use std::sync::Arc;

use mesh_llm_sdk::task::{self, TaskError, TaskErrorKind, TaskRequest, TaskResponse};
use tokio::sync::watch;

use crate::MeshNodeHandle;

#[derive(Clone, Copy, uniffi::Enum)]
pub enum TaskRoutingNative {
    LocalFirst,
    LocalOnly,
}

impl From<TaskRoutingNative> for task::TaskRouting {
    fn from(value: TaskRoutingNative) -> Self {
        match value {
            TaskRoutingNative::LocalFirst => Self::LocalFirst,
            TaskRoutingNative::LocalOnly => Self::LocalOnly,
        }
    }
}

#[derive(uniffi::Record)]
pub struct TaskUploadNative {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub content_type: Option<String>,
}

impl From<TaskUploadNative> for task::TaskUpload {
    fn from(value: TaskUploadNative) -> Self {
        Self {
            bytes: value.bytes,
            filename: value.filename,
            content_type: value.content_type,
        }
    }
}

#[derive(uniffi::Enum)]
pub enum TaskRequestNative {
    Embed {
        input: Vec<String>,
    },
    Rerank {
        query: String,
        documents: Vec<String>,
        top_n: Option<u64>,
    },
    Synthesize {
        input: String,
        voice: String,
        response_format: Option<String>,
        speed: Option<f32>,
    },
    Decide {
        input: String,
        schema_json: String,
        steps: Option<u8>,
        samples: Option<u8>,
        think: Option<u32>,
    },
    Transcribe {
        audio: TaskUploadNative,
        language: Option<String>,
    },
    Ocr {
        document: TaskUploadNative,
        pages: Option<String>,
        max_pages: Option<u32>,
    },
    ImageSimilarity {
        image: TaskUploadNative,
        labels: Vec<String>,
        top_k: Option<u64>,
    },
    Depth {
        image: TaskUploadNative,
        output_resolution: Option<String>,
        preview: bool,
    },
    Classify {
        image: TaskUploadNative,
        top_k: Option<u64>,
    },
}

impl TryFrom<TaskRequestNative> for TaskRequest {
    type Error = TaskError;

    fn try_from(request: TaskRequestNative) -> Result<Self, Self::Error> {
        Ok(match request {
            TaskRequestNative::Embed { input } => Self::Embed { input },
            TaskRequestNative::Rerank {
                query,
                documents,
                top_n,
            } => Self::Rerank {
                query,
                documents,
                top_n: optional_count(top_n, "top_n")?,
            },
            TaskRequestNative::Synthesize {
                input,
                voice,
                response_format,
                speed,
            } => Self::Synthesize {
                input,
                voice,
                response_format,
                speed,
            },
            TaskRequestNative::Decide {
                input,
                schema_json,
                steps,
                samples,
                think,
            } => Self::Decide {
                input,
                schema: serde_json::from_str(&schema_json).map_err(|error| {
                    TaskError::invalid_request(format!("invalid decision schema: {error}"))
                })?,
                steps,
                samples,
                think,
            },
            TaskRequestNative::Transcribe { audio, language } => Self::Transcribe {
                audio: audio.into(),
                language,
            },
            TaskRequestNative::Ocr {
                document,
                pages,
                max_pages,
            } => Self::Ocr {
                document: document.into(),
                pages,
                max_pages,
            },
            TaskRequestNative::ImageSimilarity {
                image,
                labels,
                top_k,
            } => Self::ImageSimilarity {
                image: image.into(),
                labels,
                top_k: optional_count(top_k, "top_k")?,
            },
            TaskRequestNative::Depth {
                image,
                output_resolution,
                preview,
            } => Self::Depth {
                image: image.into(),
                output_resolution,
                preview,
            },
            TaskRequestNative::Classify { image, top_k } => Self::Classify {
                image: image.into(),
                top_k: optional_count(top_k, "top_k")?,
            },
        })
    }
}

fn optional_count(value: Option<u64>, name: &str) -> Result<Option<usize>, TaskError> {
    value
        .map(usize::try_from)
        .transpose()
        .map_err(|_| TaskError::invalid_request(format!("{name} exceeds the platform limit")))
}

#[derive(uniffi::Record)]
pub struct RankedDocumentNative {
    pub index: u64,
    pub relevance_score: f32,
    pub document: Option<String>,
}

#[derive(uniffi::Record)]
pub struct TranscriptSegmentNative {
    pub id: u32,
    pub start: f32,
    pub end: f32,
    pub text: String,
}

#[derive(uniffi::Record)]
pub struct OcrPageNative {
    pub page: u32,
    pub text: String,
    pub markdown: String,
}

#[derive(uniffi::Record)]
pub struct LabelScoreNative {
    pub label: String,
    pub score: f32,
}

impl From<task::LabelScore> for LabelScoreNative {
    fn from(value: task::LabelScore) -> Self {
        Self {
            label: value.label,
            score: value.score,
        }
    }
}

#[derive(uniffi::Record)]
pub struct DepthPreviewNative {
    pub width: u32,
    pub height: u32,
    pub encoding: String,
    pub pixels: Vec<u8>,
}

#[derive(uniffi::Enum)]
pub enum TaskResponseNative {
    Embed {
        embeddings: Vec<Vec<f32>>,
        usage_json: Option<String>,
    },
    Rerank {
        results: Vec<RankedDocumentNative>,
    },
    Synthesize {
        audio: Vec<u8>,
        content_type: String,
    },
    Decide {
        value_json: String,
        confidence: Option<f32>,
        probabilities: std::collections::HashMap<String, f32>,
    },
    Transcribe {
        text: String,
        language: Option<String>,
        segments: Vec<TranscriptSegmentNative>,
    },
    Ocr {
        text: String,
        markdown: String,
        pages: Vec<OcrPageNative>,
    },
    ImageSimilarity {
        scores: Vec<LabelScoreNative>,
        score_type: String,
    },
    Depth {
        width: u32,
        height: u32,
        units: String,
        values: Vec<f32>,
        preview: Option<DepthPreviewNative>,
    },
    Classify {
        scores: Vec<LabelScoreNative>,
        score_type: String,
    },
}

impl From<TaskResponse> for TaskResponseNative {
    fn from(response: TaskResponse) -> Self {
        match response {
            TaskResponse::Embed { embeddings, usage } => Self::Embed {
                embeddings,
                usage_json: usage.map(|value| value.to_string()),
            },
            TaskResponse::Rerank { results } => Self::Rerank {
                results: results
                    .into_iter()
                    .map(|result| RankedDocumentNative {
                        index: result.index as u64,
                        relevance_score: result.relevance_score,
                        document: result.document,
                    })
                    .collect(),
            },
            TaskResponse::Synthesize {
                audio,
                content_type,
            } => Self::Synthesize {
                audio,
                content_type,
            },
            TaskResponse::Decide {
                value,
                confidence,
                probabilities,
            } => Self::Decide {
                value_json: value.to_string(),
                confidence,
                probabilities: probabilities.into_iter().collect(),
            },
            TaskResponse::Transcribe {
                text,
                language,
                segments,
            } => Self::Transcribe {
                text,
                language,
                segments: segments
                    .into_iter()
                    .map(|segment| TranscriptSegmentNative {
                        id: segment.id,
                        start: segment.start,
                        end: segment.end,
                        text: segment.text,
                    })
                    .collect(),
            },
            TaskResponse::Ocr {
                text,
                markdown,
                pages,
            } => Self::Ocr {
                text,
                markdown,
                pages: pages
                    .into_iter()
                    .map(|page| OcrPageNative {
                        page: page.page,
                        text: page.text,
                        markdown: page.markdown,
                    })
                    .collect(),
            },
            TaskResponse::ImageSimilarity { scores, score_type } => Self::ImageSimilarity {
                scores: scores.into_iter().map(Into::into).collect(),
                score_type,
            },
            TaskResponse::Depth {
                width,
                height,
                units,
                values,
                preview,
            } => Self::Depth {
                width,
                height,
                units,
                values,
                preview: preview.map(|preview| DepthPreviewNative {
                    width: preview.width,
                    height: preview.height,
                    encoding: preview.encoding,
                    pixels: preview.pixels,
                }),
            },
            TaskResponse::Classify { scores, score_type } => Self::Classify {
                scores: scores.into_iter().map(Into::into).collect(),
                score_type,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, uniffi::Enum)]
pub enum TaskErrorKindNative {
    InvalidRequest,
    Unsupported,
    ModelUnavailable,
    Capacity,
    Timeout,
    Cancelled,
    Backend,
    SchemaViolation,
}

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum TaskErrorNative {
    #[error("{detail}")]
    Failed {
        kind: TaskErrorKindNative,
        model: Option<String>,
        operations: Vec<String>,
        detail: String,
    },
}

impl From<TaskError> for TaskErrorNative {
    fn from(error: TaskError) -> Self {
        use TaskErrorKindNative as Kind;
        let kind = match error.kind {
            TaskErrorKind::InvalidRequest => Kind::InvalidRequest,
            TaskErrorKind::Unsupported => Kind::Unsupported,
            TaskErrorKind::ModelUnavailable => Kind::ModelUnavailable,
            TaskErrorKind::Capacity => Kind::Capacity,
            TaskErrorKind::Timeout => Kind::Timeout,
            TaskErrorKind::Cancelled => Kind::Cancelled,
            TaskErrorKind::Backend => Kind::Backend,
            TaskErrorKind::SchemaViolation => Kind::SchemaViolation,
        };
        Self::Failed {
            kind,
            model: error.model,
            operations: error.operations,
            detail: error.message,
        }
    }
}

#[derive(uniffi::Object)]
pub struct TaskCancellationNative {
    cancelled: watch::Sender<bool>,
}

#[uniffi::export]
impl TaskCancellationNative {
    #[uniffi::constructor]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            cancelled: watch::channel(false).0,
        })
    }

    pub fn cancel(&self) {
        self.cancelled.send_replace(true);
    }
}

struct CancelTaskOnDrop(Arc<TaskCancellationNative>);

impl Drop for CancelTaskOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

#[uniffi::export]
impl MeshNodeHandle {
    pub async fn run_task_native(
        self: Arc<Self>,
        model: String,
        request: TaskRequestNative,
        routing: TaskRoutingNative,
        cancellation: Arc<TaskCancellationNative>,
    ) -> Result<TaskResponseNative, TaskErrorNative> {
        let mut cancelled = cancellation.cancelled.subscribe();
        if *cancelled.borrow() {
            return Err(TaskError::cancelled().for_model(model).into());
        }
        let request = TaskRequest::try_from(request).map_err(|error| error.for_model(&model))?;
        let dropped = TaskCancellationNative::new();
        let mut dropped_signal = dropped.cancelled.subscribe();
        let stop_on_drop = CancelTaskOnDrop(dropped);
        let mut execution_cancelled = cancelled.clone();
        let preparing_model = model.clone();
        let mut preparation = crate::SDK_RUNTIME.spawn_blocking(move || {
            // Start and stop can hold this lock while running native code.
            // Keep it off the foreign runtime and release it before inference.
            let node = self
                .node
                .lock()
                .map_err(|error| TaskError::backend(error.to_string()).for_model(&model))?;
            if *execution_cancelled.borrow() || *dropped_signal.borrow() {
                return Err(TaskError::cancelled().for_model(&model));
            }
            let node = node.as_ref().ok_or_else(|| {
                TaskError::model_unavailable("node is not running").for_model(&model)
            })?;
            Ok::<_, TaskError>(
                node.task_binding_call(model, request, routing.into(), async move {
                    tokio::select! {
                        _ = execution_cancelled.wait_for(|value| *value) => {}
                        _ = dropped_signal.wait_for(|value| *value) => {}
                    }
                }),
            )
        });
        let operation = tokio::select! {
            biased;
            _ = cancelled.wait_for(|value| *value) => {
                preparation.abort();
                return Err(TaskError::cancelled().for_model(preparing_model).into());
            }
            result = &mut preparation => result.map_err(|error| {
                TaskError::backend(format!("task preparation failed: {error}")).for_model(preparing_model)
            })??,
        };
        let response = crate::SDK_RUNTIME
            .spawn(operation)
            .await
            .map_err(|error| TaskError::backend(format!("native task worker failed: {error}")))??;
        drop(stop_on_drop);
        Ok(response.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancellation_returns_while_node_transition_holds_the_lock() {
        let node = crate::create_node("client".into(), vec![], vec![], false, None, 0, 0).unwrap();
        let (locked, wait_for_lock) = tokio::sync::oneshot::channel();
        let (release, wait_for_release) = tokio::sync::oneshot::channel::<()>();
        let lock_owner = node.clone();
        let transition = tokio::task::spawn_blocking(move || {
            let _guard = lock_owner.node.lock().unwrap();
            locked.send(()).unwrap();
            let _ = wait_for_release.blocking_recv();
        });
        wait_for_lock.await.unwrap();

        let cancellation = TaskCancellationNative::new();
        let operation = node.run_task_native(
            "embedder".into(),
            TaskRequestNative::Embed {
                input: vec!["query".into()],
            },
            TaskRoutingNative::LocalOnly,
            cancellation.clone(),
        );
        tokio::pin!(operation);
        tokio::select! {
            biased;
            _ = &mut operation => panic!("task should wait for the node lock"),
            () = std::future::ready(()) => {}
        }

        cancellation.cancel();
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), operation).await;
        release.send(()).unwrap();
        transition.await.unwrap();
        let Err(TaskErrorNative::Failed { kind, model, .. }) = result.unwrap() else {
            panic!("expected task cancellation");
        };
        assert!(matches!(kind, TaskErrorKindNative::Cancelled));
        assert_eq!(model.as_deref(), Some("embedder"));
    }

    #[test]
    fn uploads_keep_binary_bytes_and_page_selection() {
        let request = TaskRequest::try_from(TaskRequestNative::Ocr {
            document: TaskUploadNative {
                bytes: vec![0, 255, 42],
                filename: "scan.pdf".into(),
                content_type: Some("application/pdf".into()),
            },
            pages: Some("2-4".into()),
            max_pages: None,
        })
        .unwrap();
        let TaskRequest::Ocr {
            document,
            pages,
            max_pages,
        } = request
        else {
            panic!("expected the OCR request");
        };
        assert_eq!(document.bytes, [0, 255, 42]);
        assert_eq!(document.filename, "scan.pdf");
        assert_eq!(document.content_type.as_deref(), Some("application/pdf"));
        assert_eq!(pages.as_deref(), Some("2-4"));
        assert_eq!(max_pages, None);
    }

    #[test]
    fn task_failure_keeps_kind_model_and_operations() {
        let TaskErrorNative::Failed {
            kind,
            model,
            operations,
            detail,
        } = TaskError::unsupported("model does not embed")
            .for_model("ocr-model")
            .with_operations(["ocr".into()])
            .into();
        assert!(matches!(kind, TaskErrorKindNative::Unsupported));
        assert_eq!(model.as_deref(), Some("ocr-model"));
        assert_eq!(operations, ["ocr"]);
        assert_eq!(detail, "model does not embed");
    }
}
