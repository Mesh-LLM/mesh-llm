//! In-process execution of the ONNX task router.
//!
//! The ONNX runtime owns request decoding, model residency and its own upload
//! limits, so a typed task reaches it the way an HTTP caller would: one
//! multipart request into the same router, without a socket in between. The
//! router path is the canonical one, so the typed call and the HTTP mount
//! answer from one table.
//!
//! Cancellation is drop-based on both sides. Dropping the future drops the
//! response future, which drops the router's per-request cancellation flag and
//! lets the blocking worker stop.

use super::*;
use crate::mesh::native_inference::task_executor::{NativeTaskExecutor, TaskFuture};
use crate::sdk::task::{
    DepthPreview, LabelScore, OcrPage, TaskError, TaskErrorKind, TaskOperation, TaskRequest,
    TaskResponse, TaskUpload,
};
use serde::Deserialize;

/// A task router shared with the HTTP mount beside it.
pub(crate) struct OnnxTaskExecutor {
    router: axum::Router,
}

impl OnnxTaskExecutor {
    pub(crate) fn new(router: axum::Router) -> Self {
        Self { router }
    }

    async fn dispatch(
        &self,
        model: &str,
        request: &TaskRequest,
        context: &InferenceRequestContext,
    ) -> Result<TaskResponse, TaskError> {
        let (path, upload, fields) = route(model, request)?;
        let body = multipart_body(model, upload, &fields);
        let http_request = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri(path)
            .header(
                axum::http::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={BOUNDARY}"),
            )
            // JSON is the representation that carries every field the typed
            // response reports; a PNG body would drop the numeric depth map.
            .header(axum::http::header::ACCEPT, "application/json")
            .body(axum::body::Body::from(body))
            .map_err(|error| {
                TaskError::invalid_request(format!("build ONNX task request: {error}"))
            })?;
        let cancellation = context.cancellation_token();
        let response = tokio::select! {
            _ = cancellation.cancelled() => return Err(TaskError::cancelled()),
            response = tower::ServiceExt::oneshot(self.router.clone(), http_request) => response,
        };
        let response = match response {
            Ok(response) => response,
            // The router is infallible; a failure here is the process, not the
            // request.
            Err(never) => match never {},
        };
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), MAX_RESPONSE_BYTES)
            .await
            .map_err(|error| {
                TaskError::backend(format!("read ONNX task response: {error}")).for_model(model)
            })?;
        if !status.is_success() {
            return Err(status_error(model, status, &bytes));
        }
        decode(model, request, &bytes)
    }
}

impl NativeTaskExecutor for OnnxTaskExecutor {
    fn supports(&self, operation: TaskOperation) -> bool {
        matches!(
            operation,
            TaskOperation::Ocr
                | TaskOperation::ImageSimilarity
                | TaskOperation::Depth
                | TaskOperation::Classify
        )
    }

    fn execute<'a>(
        &'a self,
        model: &'a str,
        request: &'a TaskRequest,
        context: &'a InferenceRequestContext,
    ) -> TaskFuture<'a> {
        Box::pin(self.dispatch(model, request, context))
    }
}

const BOUNDARY: &str = "mesh-task-boundary";
/// Depth maps are large: a 4096x4096 map is 64 MiB of numbers as JSON.
const MAX_RESPONSE_BYTES: usize = 512 * 1024 * 1024;

/// The canonical route for a task, the uploaded part, and its control fields.
type TaskRoute<'a> = (&'static str, &'a TaskUpload, Vec<(String, String)>);

/// The canonical route for a task, plus the uploaded part and its control
/// fields. `requests::merge` reads numbers and flags as JSON text.
fn route<'a>(model: &'a str, request: &'a TaskRequest) -> Result<TaskRoute<'a>, TaskError> {
    let (path, upload, fields) = match request {
        TaskRequest::Ocr {
            document,
            pages,
            max_pages,
        } => {
            let mut fields = Vec::new();
            if let Some(pages) = pages {
                // A page selection is a plain string, unlike the numeric caps.
                fields.push(("pages".to_string(), pages.clone()));
            }
            if let Some(max_pages) = max_pages {
                fields.push(("max_pages".to_string(), json_text(max_pages)));
            }
            ("/skippy/v1/documents/ocr", document, fields)
        }
        TaskRequest::ImageSimilarity {
            image,
            labels,
            top_k,
        } => {
            let mut fields = vec![(
                "labels".to_string(),
                serde_json::to_string(labels).unwrap_or_else(|_| "[]".to_string()),
            )];
            if let Some(top_k) = top_k {
                fields.push(("top_k".to_string(), json_text(top_k)));
            }
            ("/skippy/v1/images/similarity", image, fields)
        }
        TaskRequest::Depth {
            image,
            output_resolution,
            preview,
        } => {
            let mut fields = Vec::new();
            if let Some(resolution) = output_resolution {
                fields.push(("output_resolution".to_string(), resolution.clone()));
            }
            fields.push((
                "visualization".to_string(),
                if *preview { "normalized" } else { "none" }.to_string(),
            ));
            ("/skippy/v1/images/depth", image, fields)
        }
        TaskRequest::Classify { image, top_k } => {
            let mut fields = Vec::new();
            if let Some(top_k) = top_k {
                fields.push(("top_k".to_string(), json_text(top_k)));
            }
            ("/skippy/v1/images/classify", image, fields)
        }
        other => {
            return Err(TaskError::unsupported(format!(
                "the ONNX task runtime does not run {}",
                other.operation().operation_name()
            ))
            .for_model(model));
        }
    };
    Ok((path, upload, fields))
}

fn json_text(value: &impl serde::Serialize) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// `model` text part, the spooled `file` part, then the control fields.
fn multipart_body(model: &str, upload: &TaskUpload, fields: &[(String, String)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(upload.bytes.len() + 1024);
    push_text_part(&mut body, "model", model);
    let filename = if upload.filename.is_empty() {
        default_filename(upload)
    } else {
        upload.filename.as_str()
    };
    let content_type = upload
        .content_type
        .as_deref()
        .unwrap_or("application/octet-stream");
    body.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(&upload.bytes);
    body.extend_from_slice(b"\r\n");
    for (name, value) in fields {
        push_text_part(&mut body, name, value);
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

fn push_text_part(body: &mut Vec<u8>, name: &str, value: &str) {
    body.extend_from_slice(
        format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(value.as_bytes());
    body.extend_from_slice(b"\r\n");
}

fn default_filename(upload: &TaskUpload) -> &'static str {
    match upload.content_type.as_deref() {
        Some("application/pdf") => "upload.pdf",
        Some(content_type) if content_type.starts_with("image/") => "upload.png",
        _ => "upload.bin",
    }
}

/// An HTTP failure as a typed task error that names what to change.
fn status_error(model: &str, status: axum::http::StatusCode, body: &[u8]) -> TaskError {
    let kind = match status.as_u16() {
        400 | 401 | 406 | 413 | 415 | 422 => TaskErrorKind::InvalidRequest,
        404 => TaskErrorKind::ModelUnavailable,
        408 => TaskErrorKind::Timeout,
        429 | 503 => TaskErrorKind::Capacity,
        _ => TaskErrorKind::Backend,
    };
    let message = error_message(body).unwrap_or_else(|| status.to_string());
    TaskError::new(kind, message).for_model(model)
}

fn error_message(body: &[u8]) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    value
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            value
                .get("error")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
}

/// Decode the JSON body of the operation that was asked for.
fn decode(model: &str, request: &TaskRequest, body: &[u8]) -> Result<TaskResponse, TaskError> {
    match request {
        TaskRequest::Ocr { .. } => decode_ocr(model, body),
        TaskRequest::ImageSimilarity { .. } => decode_clip(model, body),
        TaskRequest::Classify { .. } => decode_classification(model, body),
        TaskRequest::Depth { .. } => decode_depth(model, body),
        other => Err(TaskError::unsupported(format!(
            "the ONNX task runtime does not run {}",
            other.operation().operation_name()
        ))
        .for_model(model)),
    }
}

fn parse<'a, T: Deserialize<'a>>(model: &str, body: &'a [u8]) -> Result<T, TaskError> {
    serde_json::from_slice(body).map_err(|error| {
        TaskError::backend(format!("decode ONNX task response: {error}")).for_model(model)
    })
}

#[derive(Deserialize)]
struct OcrDocument {
    pages: Vec<OcrWirePage>,
}

#[derive(Deserialize)]
struct OcrWirePage {
    page_index: usize,
    text: String,
    #[serde(default)]
    markdown: String,
}

fn decode_ocr(model: &str, body: &[u8]) -> Result<TaskResponse, TaskError> {
    let document: OcrDocument = parse(model, body)?;
    let pages: Vec<OcrPage> = document
        .pages
        .into_iter()
        .map(|page| OcrPage {
            // The wire reports 0-based indices; the typed API is 1-based like
            // every page selection it accepts.
            page: page.page_index as u32 + 1,
            text: page.text,
            markdown: page.markdown,
        })
        .collect();
    let text = pages
        .iter()
        .map(|page| page.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let markdown = pages
        .iter()
        .map(|page| page.markdown.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    Ok(TaskResponse::Ocr {
        text,
        markdown,
        pages,
    })
}

#[derive(Deserialize)]
struct Scores {
    scores: Vec<ScoreWire>,
    #[serde(default)]
    score_type: String,
}

#[derive(Deserialize)]
struct ScoreWire {
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    index: Option<usize>,
    score: f32,
}

fn decode_clip(model: &str, body: &[u8]) -> Result<TaskResponse, TaskError> {
    let scores: Scores = parse(model, body)?;
    Ok(TaskResponse::ImageSimilarity {
        scores: label_scores(scores.scores),
        score_type: scores.score_type,
    })
}

fn decode_classification(model: &str, body: &[u8]) -> Result<TaskResponse, TaskError> {
    let scores: Scores = parse(model, body)?;
    Ok(TaskResponse::Classify {
        scores: label_scores(scores.scores),
        score_type: scores.score_type,
    })
}

/// Classification reports class indices rather than names, so the index is the
/// label; a caller maps it with its own class list.
fn label_scores(scores: Vec<ScoreWire>) -> Vec<LabelScore> {
    scores
        .into_iter()
        .map(|score| LabelScore {
            label: score
                .label
                .or_else(|| score.index.map(|index| index.to_string()))
                .unwrap_or_default(),
            score: score.score,
        })
        .collect()
}

#[derive(Deserialize)]
struct DepthMap {
    width: u32,
    height: u32,
    #[serde(default)]
    units: String,
    values: Vec<f32>,
    #[serde(default)]
    preview: Option<PreviewWire>,
}

#[derive(Deserialize)]
struct PreviewWire {
    #[serde(default)]
    encoding: String,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

fn decode_depth(model: &str, body: &[u8]) -> Result<TaskResponse, TaskError> {
    let depth: DepthMap = parse(model, body)?;
    Ok(TaskResponse::Depth {
        width: depth.width,
        height: depth.height,
        units: depth.units,
        values: depth.values,
        preview: depth.preview.map(|preview| DepthPreview {
            width: preview.width,
            height: preview.height,
            encoding: preview.encoding,
            pixels: preview.pixels,
        }),
    })
}
