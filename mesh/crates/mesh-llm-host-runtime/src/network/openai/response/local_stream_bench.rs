use super::common::{ResponseRetryPolicy, RouteAttemptLoggingContext, RouteAttemptResult};
use crate::logging::OpenAiLifecycleAttachment;
use crate::mesh::{self, NodeStartupSpec, ScopedNodeIdentity};
use crate::network::openai::client_stream::ClientStream;
use crate::network::openai::request_normalize::ResponseAdapter;
use crate::network::request_trust::RequestTrust;
use async_trait::async_trait;
use futures_util::stream;
use mesh_llm_events::logging::identifiers::RequestId;
use skippy_inference_api::generation::{
    GenerationEvent, GenerationEventStream, GenerationRequest, GenerationResponse,
};
use skippy_inference_api::{InferenceBackend, LocalStreamMode, ModelObject, Usage};
use skippy_serving::LocalPressurePublisher;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub struct LocalStreamBenchSample {
    pub ttft_us: Option<u64>,
    pub inter_chunk_us: Vec<u64>,
    pub total_us: u64,
    pub chunk_count: u64,
}

#[derive(Clone)]
struct PressureGate {
    semaphore: Arc<Semaphore>,
    active_lanes: Arc<AtomicU32>,
    queued_requests: Arc<AtomicU32>,
    publisher: LocalPressurePublisher,
}

impl PressureGate {
    fn new(lane_limit: usize, publisher: LocalPressurePublisher) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(lane_limit)),
            active_lanes: Arc::new(AtomicU32::new(0)),
            queued_requests: Arc::new(AtomicU32::new(0)),
            publisher,
        }
    }

    fn publish(&self) {
        let now_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        self.publisher.publish_pressure(
            self.active_lanes.load(Ordering::Acquire),
            self.queued_requests.load(Ordering::Acquire),
            now_nanos,
        );
    }

    async fn acquire(&self) -> ActiveLaneGuard {
        self.queued_requests.fetch_add(1, Ordering::AcqRel);
        self.publish();
        let mut queue_guard = QueuedGuard {
            gate: self.clone(),
            armed: true,
        };
        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .expect("bench pressure semaphore open");
        queue_guard.armed = false;
        self.queued_requests.fetch_sub(1, Ordering::AcqRel);
        self.active_lanes.fetch_add(1, Ordering::AcqRel);
        self.publish();
        ActiveLaneGuard {
            gate: self.clone(),
            _permit: permit,
        }
    }
}

struct QueuedGuard {
    gate: PressureGate,
    armed: bool,
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        if self.armed {
            self.gate.queued_requests.fetch_sub(1, Ordering::AcqRel);
            self.gate.publish();
        }
    }
}

struct ActiveLaneGuard {
    gate: PressureGate,
    _permit: OwnedSemaphorePermit,
}

impl Drop for ActiveLaneGuard {
    fn drop(&mut self) {
        self.gate.active_lanes.fetch_sub(1, Ordering::AcqRel);
        self.gate.publish();
    }
}

struct BenchBackend {
    direct_requests: Arc<AtomicU64>,
    chunks: usize,
    chunk_delay: Duration,
    pressure: Option<PressureGate>,
}

#[async_trait]
impl InferenceBackend for BenchBackend {
    async fn models(&self) -> skippy_inference_api::InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new("bench-model")])
    }

    async fn chat_completion(
        &self,
        _request: GenerationRequest,
    ) -> skippy_inference_api::InferenceResult<GenerationResponse> {
        Ok(GenerationResponse::new(
            "bench-model",
            "bench-unary",
            Usage::new(16, self.chunks as u32),
        ))
    }

    async fn chat_completion_stream(
        &self,
        _request: GenerationRequest,
        context: skippy_inference_api::InferenceRequestContext,
    ) -> skippy_inference_api::InferenceResult<GenerationEventStream> {
        if super::local_stream::is_in_local_direct_stream() {
            self.direct_requests.fetch_add(1, Ordering::Relaxed);
        }
        let lane_guard = match &self.pressure {
            Some(gate) => Some(gate.acquire().await),
            None => None,
        };
        let total = self.chunks;
        let delay = self.chunk_delay;
        let stream = stream::unfold((0usize, lane_guard), move |(idx, guard)| {
            let context = context.clone();
            async move {
                if context.is_cancelled() || idx > total + 1 {
                    drop(guard);
                    return None;
                }
                if idx < total {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    Some((
                        Ok(GenerationEvent::delta("bench-model", "tok ")),
                        (idx + 1, guard),
                    ))
                } else if idx == total {
                    Some((Ok(GenerationEvent::done("bench-model")), (idx + 1, guard)))
                } else {
                    Some((
                        Ok(GenerationEvent::usage(
                            "bench-model",
                            Usage::new(16, total as u32),
                        )),
                        (idx + 1, guard),
                    ))
                }
            }
        });
        Ok(Box::pin(stream))
    }
}

pub struct LocalStreamBenchHarness {
    direct_requests: Arc<AtomicU64>,
    node: mesh::Node,
    port: u16,
    server: tokio::task::JoinHandle<()>,
    pressure_subscriber: Option<tokio::task::JoinHandle<()>>,
    pressure_observed: Option<Arc<AtomicU64>>,
    _state_dir: tempfile::TempDir,
}

impl LocalStreamBenchHarness {
    pub async fn new(chunks: usize, delay: Duration, pressure_lanes: Option<usize>) -> Self {
        let (pressure, pressure_subscriber, pressure_observed) = match pressure_lanes {
            Some(lane_limit) => {
                let publisher = LocalPressurePublisher::new();
                let mut subscriber = publisher.subscribe_pressure();
                let observed = Arc::new(AtomicU64::new(0));
                let observed_bg = Arc::clone(&observed);
                let handle = tokio::spawn(async move {
                    while subscriber.changed().await.is_some() {
                        observed_bg.fetch_add(1, Ordering::Relaxed);
                    }
                });
                (
                    Some(PressureGate::new(lane_limit, publisher)),
                    Some(handle),
                    Some(observed),
                )
            }
            None => (None, None, None),
        };

        let direct_requests = Arc::new(AtomicU64::new(0));
        let backend: Arc<dyn InferenceBackend> = Arc::new(BenchBackend {
            direct_requests: direct_requests.clone(),
            chunks,
            chunk_delay: delay,
            pressure,
        });

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind bench");
        let port = listener.local_addr().expect("bench addr").port();
        let router = skippy_inference_api::router_for(backend.clone());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let state_dir = tempfile::TempDir::new().expect("bench state dir");
        let (node, _channels) = mesh::Node::start_with_spec(NodeStartupSpec {
            role: mesh::NodeRole::Host { http_port: 0 },
            relay: mesh::RelayConfig {
                urls: &[],
                auths: &Default::default(),
                policy: mesh::RelayPolicy::Disabled,
            },
            quic_bind: mesh::QuicBindSelection {
                ip: Some(Ipv4Addr::LOCALHOST.into()),
                port: None,
            },
            max_vram_gb: Some(0.0),
            enumerate_host: false,
            owner_config: None,
            config_path: None,
            memory_config_state: Some(Box::default()),
            local_mesh_requirements: crate::MeshRequirements::unrestricted(),
            identity: Some(ScopedNodeIdentity {
                key: iroh::SecretKey::generate(),
                state_dir: state_dir.path().to_path_buf(),
            }),
            stage_device: None,
            local_stream_mode: LocalStreamMode::Legacy,
        })
        .await
        .expect("start bench node");
        node.register_native_backend("bench-model", "inst-bench", port, Some(backend), None, None)
            .await;
        node.register_runtime_instance_lifecycle(
            port,
            Arc::new(tokio::sync::Mutex::new(
                crate::runtime::InstanceLifecycleRecord::new(
                    crate::runtime::InstanceLifecycleState::Serving,
                    4,
                ),
            )),
        );

        Self {
            direct_requests,
            node,
            port,
            server,
            pressure_subscriber,
            pressure_observed,
            _state_dir: state_dir,
        }
    }

    pub fn set_experimental(&self, experimental: bool) {
        self.node.set_local_stream_mode(if experimental {
            LocalStreamMode::ExperimentalStreaming
        } else {
            LocalStreamMode::Legacy
        });
    }

    pub fn pressure_updates_observed(&self) -> u64 {
        self.pressure_observed
            .as_ref()
            .map_or(0, |counter| counter.load(Ordering::Relaxed))
    }

    pub fn make_chat_request(&self) -> Vec<u8> {
        let body = serde_json::json!({
            "model": "bench-model",
            "stream": true,
            "messages": [{"role": "user", "content": "benchmark"}]
        })
        .to_string();
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        )
        .into_bytes()
    }

    pub async fn run_round(
        &self,
        raw_request: &[u8],
        concurrency: usize,
    ) -> (Vec<LocalStreamBenchSample>, f64) {
        let expected_direct = if self.node.local_stream_mode().is_experimental_streaming() {
            concurrency as u64
        } else {
            0
        };
        let before = self.direct_requests.load(Ordering::Relaxed);
        let round_start = Instant::now();
        let mut handles = Vec::with_capacity(concurrency);
        for _ in 0..concurrency {
            let node = self.node.clone();
            let port = self.port;
            let req = raw_request.to_vec();
            handles.push(tokio::spawn(async move {
                run_one_request(&node, port, &req).await
            }));
        }
        let mut samples = Vec::with_capacity(concurrency);
        for handle in handles {
            samples.push(handle.await.expect("benchmark worker joined"));
        }
        let elapsed = round_start.elapsed().as_secs_f64();
        assert_eq!(
            self.direct_requests.load(Ordering::Relaxed) - before,
            expected_direct,
            "benchmark used the wrong transport; check for HTTP fallback (including SKIPPY_AGENT_SESSION_HEADER)"
        );
        (samples, elapsed)
    }

    pub async fn shutdown(self) {
        self.server.abort();
        if let Some(subscriber) = self.pressure_subscriber {
            subscriber.abort();
        }
        self.node.close_endpoint().await;
    }
}

async fn run_one_request(
    node: &mesh::Node,
    port: u16,
    raw_request: &[u8],
) -> LocalStreamBenchSample {
    let (mut client_writer, mut client_reader) = ClientStream::capture_pair(256 * 1024);
    let request_id = RequestId::new();
    let start = Instant::now();

    let server_node = node.clone();
    let req_bytes = raw_request.to_vec();
    let server_task = tokio::spawn(async move {
        let attachment = OpenAiLifecycleAttachment::unowned();
        let logging = RouteAttemptLoggingContext {
            request_id,
            retry_policy: ResponseRetryPolicy::next_target_available(false),
            response_adapter: ResponseAdapter::OpenAiChatCompletionsStream,
            responses_turn: None,
            route_observer: attachment.route_observer(),
            served_by: None,
            peer_served_model_sink: None,
            trust: RequestTrust::UNRESTRICTED,
            receipt_audit: None,
        };
        let result = super::routing::route_local_attempt(
            &server_node,
            &mut client_writer,
            port,
            Some("bench-model"),
            &req_bytes,
            logging,
        )
        .await;
        assert!(
            matches!(
                result,
                RouteAttemptResult::Delivered {
                    status_code: 200,
                    ..
                }
            ),
            "unexpected benchmark route result: {result:?}"
        );
    });

    let sample = read_sse_sample(&mut client_reader, start).await;
    server_task.await.expect("route task joined");
    sample
}

fn is_content_delta_frame(data_payload: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(data_payload) else {
        return false;
    };
    let Some(choices) = value.get("choices").and_then(|c| c.as_array()) else {
        return false;
    };
    choices.iter().any(|choice| {
        let Some(delta) = choice.get("delta") else {
            return false;
        };
        delta
            .get("content")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
            || delta
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty())
            || delta
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| !arr.is_empty())
    })
}

async fn read_sse_sample<R: AsyncReadExt + Unpin>(
    reader: &mut R,
    start: Instant,
) -> LocalStreamBenchSample {
    let mut read_buf = [0u8; 8192];
    let mut pending = Vec::with_capacity(16 * 1024);
    let mut header_skipped = false;
    let mut ttft_us = None;
    let mut prev_chunk_at: Option<Instant> = None;
    let mut inter_chunk_us = Vec::new();
    let mut chunk_count = 0u64;

    loop {
        let n = reader.read(&mut read_buf).await.expect("read sse bytes");
        if n == 0 {
            break;
        }
        let read_at = Instant::now();
        pending.extend_from_slice(&read_buf[..n]);
        if !header_skipped {
            if let Some(end) = pending.windows(4).position(|w| w == b"\r\n\r\n") {
                pending.drain(..end + 4);
                header_skipped = true;
            } else {
                continue;
            }
        }
        while let Some(frame_end) = pending.windows(2).position(|w| w == b"\n\n") {
            let frame_bytes = pending[..frame_end].to_vec();
            pending.drain(..frame_end + 2);
            let frame = String::from_utf8_lossy(&frame_bytes);
            if frame.lines().any(|line| line.trim() == "data: [DONE]") {
                continue;
            }
            for line in frame.lines() {
                if let Some(payload) = line.trim_start().strip_prefix("data:") {
                    let payload = payload.trim_start();
                    if payload == "[DONE]" || !is_content_delta_frame(payload) {
                        continue;
                    }
                    let elapsed = read_at.duration_since(start).as_micros() as u64;
                    if ttft_us.is_none() {
                        ttft_us = Some(elapsed);
                    }
                    if let Some(prev) = prev_chunk_at {
                        inter_chunk_us.push(read_at.duration_since(prev).as_micros() as u64);
                    }
                    prev_chunk_at = Some(read_at);
                    chunk_count += 1;
                }
            }
        }
    }

    LocalStreamBenchSample {
        ttft_us,
        inter_chunk_us,
        total_us: start.elapsed().as_micros() as u64,
        chunk_count,
    }
}
