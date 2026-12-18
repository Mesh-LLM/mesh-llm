//! A stage whose downstream peer died keeps its stream open until Skippy's
//! stage reply timeout. These tests hold a stream open on a real embedded
//! Skippy HTTP server and check that a bounded shutdown does not wait for it.
use super::SkippyHttpHandle;
use async_trait::async_trait;
use futures_util::StreamExt;
use skippy_inference_api::{
    InferenceBackend, InferenceRequestContext, InferenceResult, ModelObject, Usage,
    generation::GenerationEvent, generation::GenerationEventStream, generation::GenerationRequest,
    generation::GenerationResponse,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Sends one token, then waits: what stage 0 streams while it waits for a
/// stage that is gone. With a `release`, it sends a second token and ends
/// once released; without one, it never ends.
#[derive(Default)]
struct StalledStream {
    release: Option<Arc<tokio::sync::Notify>>,
}

#[async_trait]
impl InferenceBackend for StalledStream {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("stalled")])
    }

    async fn chat_completion(
        &self,
        request: GenerationRequest,
    ) -> InferenceResult<GenerationResponse> {
        Ok(GenerationResponse::new(request.model, "", Usage::new(1, 0)))
    }

    async fn chat_completion_stream(
        &self,
        request: GenerationRequest,
        _context: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let first = futures_util::stream::iter(vec![Ok(GenerationEvent::delta(
            request.model.clone(),
            "1",
        ))]);
        let Some(release) = self.release.clone() else {
            return Ok(Box::pin(first.chain(futures_util::stream::pending())));
        };
        let rest = futures_util::stream::once(async move {
            release.notified().await;
            futures_util::stream::iter(vec![
                Ok(GenerationEvent::delta(request.model.clone(), "2")),
                Ok(GenerationEvent::done(request.model)),
            ])
        })
        .flatten();
        Ok(Box::pin(first.chain(rest)))
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .expect("pick a free port")
}

/// Starts the server and opens a stream that has delivered its first token.
async fn server_with_stalled_stream(
    backend: StalledStream,
) -> (SkippyHttpHandle, reqwest::Response) {
    let port = free_port();
    let server =
        skippy_serving::start_openai_backend(([127, 0, 0, 1], port).into(), Arc::new(backend));
    let handle = SkippyHttpHandle {
        port,
        server,
        native_backend: None,
        task_executor: None,
    };
    let client = reqwest::Client::new();
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "stalled",
        "stream": true,
        "messages": [{"role": "user", "content": "count"}],
    });
    let started = Instant::now();
    let mut response = loop {
        match client.post(&url).json(&body).send().await {
            Ok(response) => break response,
            Err(_) if started.elapsed() < Duration::from_secs(10) => {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(error) => panic!("embedded server never answered: {error}"),
        }
    };
    assert!(
        response.status().is_success(),
        "stream request failed: {}",
        response.status()
    );
    let first = tokio::time::timeout(Duration::from_secs(10), response.chunk())
        .await
        .expect("first frame in time")
        .expect("read first frame");
    assert!(first.is_some(), "the stream closed before its first frame");
    (handle, response)
}

#[tokio::test]
async fn graceful_shutdown_waits_for_a_stalled_stream() {
    let (handle, _open_stream) = server_with_stalled_stream(StalledStream::default()).await;
    let waited = tokio::time::timeout(Duration::from_secs(1), handle.shutdown()).await;
    assert!(
        waited.is_err(),
        "a graceful shutdown returned while a stream was still open"
    );
}

#[tokio::test]
async fn bounded_shutdown_of_an_idle_server_finishes_in_time() {
    let port = free_port();
    let server = skippy_serving::start_openai_backend(
        ([127, 0, 0, 1], port).into(),
        Arc::new(StalledStream::default()),
    );
    let handle = SkippyHttpHandle {
        port,
        server,
        native_backend: None,
        task_executor: None,
    };
    let draining = handle
        .shutdown_within(Duration::from_secs(5))
        .await
        .expect("the bounded shutdown succeeded");
    assert!(
        draining.is_none(),
        "an idle server stopped within the grace period"
    );
}

#[tokio::test]
async fn bounded_shutdown_returns_and_keeps_serving_the_open_stream() {
    let release = Arc::new(tokio::sync::Notify::new());
    let backend = StalledStream {
        release: Some(release.clone()),
    };
    let (handle, open_stream) = server_with_stalled_stream(backend).await;
    let started = Instant::now();
    let draining = tokio::time::timeout(
        Duration::from_secs(5),
        handle.shutdown_within(Duration::from_millis(200)),
    )
    .await
    .expect("the bounded shutdown returned")
    .expect("the bounded shutdown succeeded")
    .expect("the open stream kept the server draining");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "the bounded shutdown took {:?}",
        started.elapsed()
    );
    // The caller of the open stream still gets the rest of its answer.
    release.notify_one();
    let rest = tokio::time::timeout(Duration::from_secs(10), open_stream.text())
        .await
        .expect("the rest of the stream in time")
        .expect("read the rest of the stream");
    assert!(
        rest.contains("[DONE]"),
        "the open stream did not end cleanly: {rest}"
    );
    let aborted = tokio::time::timeout(
        Duration::from_secs(5),
        draining.finish_within(Duration::from_secs(5)),
    )
    .await
    .expect("the draining server finished");
    assert!(!aborted, "a server whose stream ended had to be aborted");
}

#[tokio::test]
async fn a_draining_server_is_aborted_after_its_linger() {
    let (handle, _open_stream) = server_with_stalled_stream(StalledStream::default()).await;
    let draining = handle
        .shutdown_within(Duration::from_millis(100))
        .await
        .expect("the bounded shutdown succeeded")
        .expect("the open stream kept the server draining");
    let aborted = tokio::time::timeout(
        Duration::from_secs(5),
        draining.finish_within(Duration::from_millis(200)),
    )
    .await
    .expect("finish_within returned");
    assert!(aborted, "a stream that never ends should force an abort");
}
