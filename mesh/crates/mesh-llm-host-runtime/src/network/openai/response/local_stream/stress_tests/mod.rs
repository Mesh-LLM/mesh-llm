mod security;

use super::{
    LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE,
    core::{LocalTurnMeta, execute_local_chat_turn},
    http1_sink::{Http1SseSink, TEST_STREAM_WRITE_TIMEOUT},
    ingress_tests::{closed_loopback_port, header_value, read_via_real_ingress},
    request_parse::parse_http1_chat_request_with_agent_session_header,
    tests::{http_chat_request, sample_timings, start_test_node},
    try_route_local_streaming,
};
use crate::logging::{
    ArtifactUnavailableReason, OpenAiArtifactCapture, OpenAiLifecycleAttachment,
    OpenAiRouteObserver,
};
use crate::mesh;
use crate::network::openai::{
    client_stream::{CapturedResponseStream, ClientStream},
    request_normalize::ResponseAdapter,
    request_parse::{BufferedHttpRequest, read_http_request},
    response::{
        common::{
            CommittedStreamFailureCause, ResponseRetryPolicy, RouteAttemptLoggingContext,
            RouteAttemptResult,
        },
        routing::route_local_attempt,
    },
};
use crate::network::request_trust::RequestTrust;
use crate::plugin::{
    exchange_policy::NodeExchangePolicy, selected_attempt_test_support::attempt_policy_probe,
};
use async_trait::async_trait;
use futures_util::stream::{self, StreamExt};
use mesh_llm_events::logging::identifiers::RequestId;
use serde_json::{Value, json};
use skippy_inference_api::{
    FinishReason, HookedInferenceBackend, InferenceBackend, InferenceError, InferenceErrorKind,
    InferenceRequestContext, InferenceResult, ModelObject, StreamCancelReason, Usage,
    generation::{GenerationEvent, GenerationEventStream, GenerationRequest, GenerationResponse},
};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Notify, Semaphore, oneshot};
use tokio::task::{JoinHandle, JoinSet};

const M: &str = "test-model";

fn delta_ev(text: impl Into<String>) -> InferenceResult<GenerationEvent> {
    Ok(GenerationEvent::delta(M, text))
}

fn range_deltas(r: Range<usize>) -> impl Iterator<Item = InferenceResult<GenerationEvent>> {
    r.map(|i| delta_ev(format!("[{i:02}]")))
}

fn tool_delta_ev(tool_calls: Value) -> InferenceResult<GenerationEvent> {
    let mut ev = GenerationEvent::delta(M, "");
    ev.choices[0].delta.content = None;
    ev.choices[0].delta.tool_calls = Some(tool_calls);
    Ok(ev)
}

fn usage_ev(p: u32, c: u32, cached: u32, timings: bool) -> InferenceResult<GenerationEvent> {
    let u = Usage::new(p, c).with_cached_tokens(cached);
    let mut ev = GenerationEvent::usage(M, u);
    ev.timings = timings.then(sample_timings);
    Ok(ev)
}

fn chat_req(user: &str, stream: bool, opts: Option<Value>) -> Vec<u8> {
    let mut body = json!({
        "model": M,
        "user": user,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}]
    });
    if let Some(o) = opts {
        body["stream_options"] = o;
    }
    http_chat_request(&[], &body)
}

fn parse_sse_payloads(body: &str) -> Vec<&str> {
    body.split("\n\n")
        .filter(|f| !f.is_empty())
        .map(|f| f.strip_prefix("data: ").expect("sse"))
        .collect()
}

fn assert_obfuscated_aligned(json_str: &str) {
    assert_eq!(json_str.len() % 256, 0, "unaligned SSE: {json_str}");
    let v: Value = serde_json::from_str(json_str).expect("SSE json");
    assert!(v["obfuscation"].as_str().is_some_and(|s| !s.is_empty()));
}

fn parse_turn(req: &GenerationRequest) -> usize {
    req.user
        .as_deref()
        .and_then(|u| u.strip_prefix("turn-"))
        .and_then(|n| n.parse().ok())
        .expect("turn-<N>")
}

fn logging_ctx<'a>(
    request_id: RequestId,
    response_adapter: ResponseAdapter,
    retry_policy: ResponseRetryPolicy,
    route_observer: OpenAiRouteObserver<'a>,
) -> RouteAttemptLoggingContext<'a> {
    RouteAttemptLoggingContext {
        request_id,
        retry_policy,
        response_adapter,
        responses_turn: None,
        route_observer,
        served_by: None,
        peer_served_model_sink: None,
        trust: RequestTrust::UNRESTRICTED,
        receipt_audit: None,
    }
}

fn spawn_local_route(
    node: mesh::Node,
    mut stream: ClientStream,
    port: u16,
    b: &BufferedHttpRequest,
    policy: ResponseRetryPolicy,
    write_timeout: Option<Duration>,
) -> JoinHandle<RouteAttemptResult> {
    let (id, model, raw, adapter) = (
        b.request_id,
        b.model_name.clone(),
        b.raw.clone(),
        b.response_adapter,
    );
    tokio::spawn(async move {
        let run = super::request_parse::TEST_AGENT_SESSION_HEADER.scope(None, async move {
            let att = OpenAiLifecycleAttachment::unowned();
            let ctx = logging_ctx(id, adapter, policy, att.route_observer());
            route_local_attempt(&node, &mut stream, port, model.as_deref(), &raw, ctx).await
        });
        match write_timeout {
            Some(t) => TEST_STREAM_WRITE_TIMEOUT.scope(t, run).await,
            None => run.await,
        }
    })
}

async fn read_until_sse_frames<R: AsyncRead + Unpin>(reader: &mut R, target: usize) {
    let (mut buf, mut tmp) = (Vec::new(), [0u8; 512]);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    loop {
        let n = tokio::time::timeout_at(deadline, reader.read(&mut tmp))
            .await
            .expect("timed out waiting for SSE")
            .expect("read sse");
        assert!(n > 0, "EOF before {target} SSE frames");
        buf.extend_from_slice(&tmp[..n]);
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n")
            && buf[end + 4..].windows(2).filter(|w| *w == b"\n\n").count() >= target
        {
            return;
        }
    }
}

enum ClientPeer {
    Tcp(TcpStream),
    Capture(CapturedResponseStream),
}

impl ClientPeer {
    async fn open(use_tcp: bool, raw: &[u8]) -> (Self, ClientStream, BufferedHttpRequest) {
        if use_tcp {
            let l = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let addr = l.local_addr().unwrap();
            let (c, s) = tokio::join!(TcpStream::connect(addr), l.accept());
            let (mut client, (mut server, _)) = (c.unwrap(), s.unwrap());
            client.write_all(raw).await.unwrap();
            let b = read_http_request(&mut server).await.unwrap();
            (Self::Tcp(client), ClientStream::from(server), b)
        } else {
            let b = read_via_real_ingress(raw).await;
            let (writer, reader) = ClientStream::capture_pair(64 * 1024);
            (Self::Capture(reader), writer, b)
        }
    }

    async fn read_frames(&mut self, target: usize) {
        match self {
            Self::Tcp(s) => read_until_sse_frames(s, target).await,
            Self::Capture(s) => read_until_sse_frames(s, target).await,
        }
    }

    async fn read_all(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::Tcp(s) => s.read_to_end(&mut out).await.unwrap(),
            Self::Capture(s) => s.read_to_end(&mut out).await.unwrap(),
        };
        out
    }

    fn abort_rst(self) {
        if let Self::Tcp(s) = self {
            socket2::SockRef::from(&s)
                .set_linger(Some(Duration::ZERO))
                .unwrap();
            drop(s);
        }
    }
}

enum StressMode {
    Storm,
    Chaos(HashMap<usize, Arc<Notify>>),
    SlowConsumer(Mutex<HashMap<usize, oneshot::Receiver<()>>>),
    Burst(Mutex<Option<Vec<InferenceResult<GenerationEvent>>>>),
    FastToggle,
}

struct StressBackend {
    mode: StressMode,
    handled: AtomicUsize,
    contexts: Mutex<HashMap<usize, InferenceRequestContext>>,
}

impl StressBackend {
    fn new(mode: StressMode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            handled: AtomicUsize::new(0),
            contexts: Mutex::new(HashMap::new()),
        })
    }

    fn record(&self, turn: usize, exch: String, ctx: &InferenceRequestContext) {
        ctx.publish_exchange_id(exch);
        self.contexts.lock().unwrap().insert(turn, ctx.clone());
        self.handled.fetch_add(1, Ordering::Relaxed);
    }

    fn storm_unary(
        &self,
        req: &GenerationRequest,
        ctx: &InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        let turn = parse_turn(req);
        self.record(turn, format!("exch-storm-{turn:03}"), ctx);
        match turn % 8 {
            4 => {
                let usage = Usage::new(12, 8).with_cached_tokens(4);
                let mut resp =
                    GenerationResponse::new(M, format!("unary-body-turn-{turn:03}"), usage);
                resp.id = format!("chatcmpl-u-{turn:03}");
                resp.choices[0].message.tool_calls = Some(json!([{
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"}
                }]));
                resp.choices[0].finish_reason = Some(FinishReason::ToolCalls);
                resp.timings = Some(sample_timings());
                Ok(resp)
            }
            5 => Err(InferenceError::from_kind(
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                InferenceErrorKind::RateLimit,
                "busy",
            )
            .with_retry_after_secs(7)),
            6 => Err(InferenceError::from_kind(
                axum::http::StatusCode::PAYMENT_REQUIRED,
                InferenceErrorKind::Permission,
                "gate",
            )),
            7 => Err(InferenceError::internal(format!("error turn-{turn:03}"))),
            _ => Err(InferenceError::internal("bad unary kind")),
        }
    }

    fn storm_stream(
        &self,
        req: &GenerationRequest,
        ctx: &InferenceRequestContext,
    ) -> GenerationEventStream {
        let turn = parse_turn(req);
        self.record(turn, format!("exch-storm-{turn:03}"), ctx);
        let mut evs: Vec<_> = (0..10)
            .map(|c| delta_ev(format!("t{turn:03}-c{c} ")))
            .collect();
        if matches!(turn % 8, 0 | 2) {
            evs.extend([
                tool_delta_ev(json!([{"index": 0, "type": "function", "function": {"name": "ping", "arguments": "{\"i\":"}}])),
                tool_delta_ev(json!([{"index": 0, "function": {"arguments": format!("{turn}}}")}}])),
                Ok(GenerationEvent::done_with_reason(M, FinishReason::ToolCalls)),
            ]);
        } else {
            evs.push(Ok(GenerationEvent::done(M)));
        }
        evs.push(usage_ev(16, 10 + (turn % 5) as u32, 4, true));
        Box::pin(stream::iter(evs))
    }

    async fn chaos_stream(
        &self,
        notifies: &HashMap<usize, Arc<Notify>>,
        req: &GenerationRequest,
        ctx: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        let turn = parse_turn(req);
        self.record(turn, format!("exch-chaos-{turn:02}"), &ctx);
        if turn < 8 {
            notifies[&turn].notify_one();
            let _ = wait_cancelled_ev(ctx, 5).await;
            Err(InferenceError::cancelled("cancelled"))
        } else if turn < 16 {
            let n = 2 + ((turn - 8) % 4);
            let evs: Vec<_> = (0..n).map(|i| delta_ev(format!("c-{i}"))).collect();
            Ok(Box::pin(
                stream::iter(evs).chain(stream::once(wait_cancelled_ev(ctx, 5))),
            ))
        } else {
            let mut evs: Vec<_> = (0..6).map(|i| delta_ev(format!("ok-{i}"))).collect();
            evs.extend([Ok(GenerationEvent::done(M)), usage_ev(8, 6, 0, true)]);
            Ok(Box::pin(stream::iter(evs)))
        }
    }
}

async fn wait_cancelled_ev(
    ctx: InferenceRequestContext,
    secs: u64,
) -> InferenceResult<GenerationEvent> {
    let tok = ctx.cancellation_token();
    let _ = tokio::time::timeout(Duration::from_secs(secs), tok.cancelled()).await;
    Err(InferenceError::cancelled("cancelled"))
}

#[async_trait]
impl InferenceBackend for StressBackend {
    async fn models(&self) -> InferenceResult<Vec<ModelObject>> {
        Ok(vec![ModelObject::new(M)])
    }

    async fn chat_completion(&self, req: GenerationRequest) -> InferenceResult<GenerationResponse> {
        self.chat_completion_with_context(req, InferenceRequestContext::new())
            .await
    }

    async fn chat_completion_with_context(
        &self,
        req: GenerationRequest,
        ctx: InferenceRequestContext,
    ) -> InferenceResult<GenerationResponse> {
        match &self.mode {
            StressMode::Storm => self.storm_unary(&req, &ctx),
            StressMode::FastToggle => {
                tokio::task::yield_now().await;
                Ok(GenerationResponse::new(req.model, "ok", Usage::new(4, 3)))
            }
            _ => Err(InferenceError::internal("unexpected unary")),
        }
    }

    async fn chat_completion_stream(
        &self,
        req: GenerationRequest,
        ctx: InferenceRequestContext,
    ) -> InferenceResult<GenerationEventStream> {
        match &self.mode {
            StressMode::Storm => Ok(self.storm_stream(&req, &ctx)),
            StressMode::Chaos(notifies) => self.chaos_stream(notifies, &req, ctx).await,
            StressMode::SlowConsumer(gates) => {
                let turn = parse_turn(&req);
                self.record(turn, format!("exch-slow-{turn}"), &ctx);
                let gate = gates.lock().unwrap().remove(&turn).expect("gate");
                let burst = (0..16)
                    .map(|_| delta_ev("x".repeat(512)))
                    .collect::<Vec<_>>();
                let s = stream::once(async move { delta_ev(format!("first-{turn}")) })
                    .chain(stream::once(async move {
                        let _ = gate.await;
                        delta_ev("y".repeat(512))
                    }))
                    .chain(stream::iter(burst))
                    .chain(stream::once(wait_cancelled_ev(ctx, 2)));
                Ok(Box::pin(s))
            }
            StressMode::Burst(evs) => {
                Ok(Box::pin(stream::iter(evs.lock().unwrap().take().unwrap())))
            }
            StressMode::FastToggle => {
                tokio::task::yield_now().await;
                Ok(Box::pin(stream::iter([
                    delta_ev("ok"),
                    Ok(GenerationEvent::done(M)),
                    usage_ev(4, 3, 0, false),
                ])))
            }
        }
    }
}

fn verify_storm_stream_frames(
    turn: usize,
    body: &str,
    include_usage: bool,
    obfuscate: bool,
    with_tools: bool,
) {
    let payloads = parse_sse_payloads(body);
    assert_eq!(payloads.last().copied(), Some("[DONE]"));
    let (mut tool_ids, mut joined, mut saw_usage) = (Vec::new(), String::new(), false);
    for p in &payloads[..payloads.len() - 1] {
        if obfuscate {
            assert_obfuscated_aligned(p);
        }
        let v: Value = serde_json::from_str(p).unwrap();
        if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
            joined.push_str(c);
        }
        if let Some(id) = v["choices"][0]["delta"]["tool_calls"][0]["id"].as_str() {
            tool_ids.push(id.to_owned());
        }
        saw_usage |= v["choices"].as_array().is_some_and(Vec::is_empty) && v["usage"].is_object();
    }
    assert!(joined.contains(&format!("t{turn:03}-c0 ")));
    assert!(joined.contains(&format!("t{turn:03}-c9 ")));
    assert_eq!(saw_usage, include_usage);
    if with_tools {
        assert_eq!(tool_ids.len(), 2);
        assert!(tool_ids[0] == tool_ids[1] && tool_ids[0].starts_with("call_mesh_"));
    }
}

fn verify_storm_response(
    turn: usize,
    b: &BufferedHttpRequest,
    res: RouteAttemptResult,
    raw: Vec<u8>,
) {
    let kind = turn % 8;
    if kind == 6 {
        assert!(res == RouteAttemptResult::RetryableGateUnsatisfied && raw.is_empty());
        return;
    }
    let text = String::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let req_id = b.request_id.as_uuid().to_string();
    let exch = format!("exch-storm-{turn:03}");
    assert_eq!(header_value(head, "x-request-id"), Some(req_id.as_str()));
    assert_eq!(header_value(head, "x-exchange-id"), Some(exch.as_str()));
    match kind {
        0..=3 => {
            let tools = matches!(kind, 0 | 2);
            let RouteAttemptResult::Delivered {
                status_code: 200,
                usage: Some(_),
                cache_cost: Some(_),
                output_digests: d,
            } = res
            else {
                panic!("turn {turn}: {res:?}");
            };
            assert!(d.response.is_some() && d.tool_calls.is_some() == tools);
            verify_storm_stream_frames(turn, body, tools, matches!(kind, 0 | 1), tools);
        }
        4 => {
            let RouteAttemptResult::Delivered {
                status_code: 200,
                usage: Some(_),
                cache_cost: Some(_),
                output_digests: d,
            } = res
            else {
                panic!("turn {turn}: {res:?}");
            };
            assert!(d.response.is_some() && d.tool_calls.is_some());
            let v: Value = serde_json::from_str(body).unwrap();
            let msg = &v["choices"][0]["message"];
            assert_eq!(msg["content"], format!("unary-body-turn-{turn:03}"));
            assert!(
                msg["tool_calls"][0]["id"]
                    .as_str()
                    .unwrap()
                    .starts_with("call_mesh_")
            );
        }
        5 => {
            assert!(matches!(
                res,
                RouteAttemptResult::Delivered {
                    status_code: 429,
                    ..
                }
            ));
            assert_eq!(header_value(head, "retry-after"), Some("7"));
        }
        _ => assert!(matches!(
            res,
            RouteAttemptResult::Delivered {
                status_code: 500,
                ..
            }
        )),
    }
}

#[tokio::test]
async fn high_concurrency_mixed_streaming_and_unary_storm() {
    let port = closed_loopback_port().await;
    let backend = StressBackend::new(StressMode::Storm);
    let (node, _dir) = start_test_node(backend.clone(), port).await;
    let (sem, mut set) = (Arc::new(Semaphore::new(32)), JoinSet::new());

    for turn in 0..96usize {
        let (permit, node) = (sem.clone().acquire_owned().await.unwrap(), node.clone());
        set.spawn(async move {
            let _permit = permit;
            let kind = turn % 8;
            let opts = (kind < 4).then(|| {
                json!({
                    "include_usage": matches!(kind, 0 | 2),
                    "include_obfuscation": matches!(kind, 0 | 1)
                })
            });
            let req = chat_req(&format!("turn-{turn:03}"), kind < 4, opts);
            let b = read_via_real_ingress(&req).await;
            let (writer, mut reader) = ClientStream::capture_pair(64 * 1024);
            let policy = ResponseRetryPolicy::next_target_available(kind == 6);
            let task = spawn_local_route(node, writer, port, &b, policy, None);
            let mut raw = Vec::new();
            reader.read_to_end(&mut raw).await.unwrap();
            verify_storm_response(turn, &b, task.await.unwrap(), raw);
        });
    }
    while let Some(j) = set.join_next().await {
        j.unwrap();
    }

    assert_eq!(node.inflight_requests(), 0);
    assert_eq!(backend.handled.load(Ordering::Relaxed), 96);
    {
        let contexts = backend.contexts.lock().unwrap();
        for turn in (0..96usize).filter(|t| matches!(t % 8, 0..=4)) {
            assert!(!contexts[&turn].is_cancelled(), "turn {turn} cancelled");
        }
    }
    node.close_endpoint().await;
}

#[tokio::test]
async fn chaos_mid_prefill_and_mid_stream_disconnect_storm() {
    let port = closed_loopback_port().await;
    let notifies: HashMap<usize, Arc<Notify>> =
        (0..8).map(|i| (i, Arc::new(Notify::new()))).collect();
    let backend = StressBackend::new(StressMode::Chaos(notifies.clone()));
    let (node, _dir) = start_test_node(backend.clone(), port).await;
    let mut set = JoinSet::new();

    for turn in 0..24usize {
        let (node, notify) = (node.clone(), notifies.get(&turn).cloned());
        set.spawn(async move {
            let raw = chat_req(
                &format!("turn-{turn:02}"),
                true,
                Some(json!({"include_usage": true})),
            );
            let policy = ResponseRetryPolicy::next_target_available(false);
            let use_tcp = turn < 8 || turn.is_multiple_of(2);
            let (mut peer, stream, b) = ClientPeer::open(use_tcp, &raw).await;
            let task = spawn_local_route(node, stream, port, &b, policy, None);
            if turn < 8 {
                notify.unwrap().notified().await;
                if cfg!(unix)
                    && let ClientPeer::Tcp(ref mut tcp) = peer
                {
                    tcp.shutdown().await.unwrap();
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
                peer.abort_rst();
                assert_eq!(task.await.unwrap(), RouteAttemptResult::ClientDisconnected);
            } else if turn < 16 {
                peer.read_frames(2 + ((turn - 8) % 4)).await;
                peer.abort_rst();
                assert_eq!(task.await.unwrap(), RouteAttemptResult::ClientDisconnected);
            } else {
                let bytes = peer.read_all().await;
                let res = task.await.unwrap();
                assert!(matches!(
                    res,
                    RouteAttemptResult::Delivered {
                        status_code: 200,
                        ..
                    }
                ));
                assert!(
                    String::from_utf8(bytes)
                        .unwrap()
                        .ends_with("data: [DONE]\n\n")
                );
            }
        });
    }
    tokio::time::timeout(Duration::from_secs(8), async {
        while let Some(j) = set.join_next().await {
            j.unwrap();
        }
    })
    .await
    .expect("chaos storm deadlock");

    assert_eq!(node.inflight_requests(), 0);
    {
        let contexts = backend.contexts.lock().unwrap();
        for turn in 0..16usize {
            assert_eq!(
                contexts[&turn].cancel_reason(),
                Some(StreamCancelReason::ClientDisconnected)
            );
        }
        for turn in 16..24usize {
            assert!(!contexts[&turn].is_cancelled());
        }
    }
    node.close_endpoint().await;
}

#[tokio::test]
async fn slow_consumer_backpressure_cancels_with_downstream_write_timeout() {
    let port = closed_loopback_port().await;
    let mut gate_txs = Vec::new();
    let mut gate_rxs = HashMap::new();
    for turn in 0..4usize {
        let (tx, rx) = oneshot::channel();
        gate_txs.push(tx);
        gate_rxs.insert(turn, rx);
    }

    let backend = StressBackend::new(StressMode::SlowConsumer(Mutex::new(gate_rxs)));
    let (node, _dir) = start_test_node(backend.clone(), port).await;
    let mut set = JoinSet::new();

    for (turn, gate_tx) in gate_txs.into_iter().enumerate() {
        let node = node.clone();
        set.spawn(async move {
            let b = read_via_real_ingress(&chat_req(&format!("turn-{turn}"), true, None)).await;
            let (writer, mut reader) = ClientStream::capture_pair(1024);
            let policy = ResponseRetryPolicy::next_target_available(false);
            let task = spawn_local_route(
                node,
                writer,
                port,
                &b,
                policy,
                Some(Duration::from_millis(50)),
            );
            read_until_sse_frames(&mut reader, 2).await;
            let _ = gate_tx.send(());
            let res = task.await.unwrap();
            drop(reader);
            assert_eq!(
                res,
                RouteAttemptResult::CommittedStreamFailure {
                    status_code: 200,
                    cause: CommittedStreamFailureCause::Truncated,
                }
            );
        });
    }
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(j) = set.join_next().await {
            j.unwrap();
        }
    })
    .await
    .expect("slow consumer tasks timed out");

    assert_eq!(node.inflight_requests(), 0);
    {
        let contexts = backend.contexts.lock().unwrap();
        for turn in 0..4usize {
            assert_eq!(
                contexts[&turn].cancel_reason(),
                Some(StreamCancelReason::DownstreamWriteTimeout)
            );
        }
    }
    node.close_endpoint().await;
}

#[derive(Default)]
struct ArtifactRecorder {
    bodies: Mutex<Vec<Vec<u8>>>,
}

impl OpenAiArtifactCapture for ArtifactRecorder {
    fn capture_body(&self, _: RequestId, _: &'static str, content: &[u8], _: Option<&str>) {
        self.bodies.lock().unwrap().push(content.to_vec());
    }

    fn capture_unavailable(&self, _: RequestId, _: &'static str, _: ArtifactUnavailableReason) {}
}

async fn run_burst_turn(
    events: Vec<InferenceResult<GenerationEvent>>,
) -> (RouteAttemptResult, String, Arc<ArtifactRecorder>) {
    let backend: Arc<dyn InferenceBackend> =
        StressBackend::new(StressMode::Burst(Mutex::new(Some(events))));
    let opts = json!({"include_usage": true, "include_obfuscation": true});
    let input = parse_http1_chat_request_with_agent_session_header(
        &chat_req("burst", true, Some(opts)),
        None,
        None,
    )
    .unwrap();
    let rec = Arc::new(ArtifactRecorder::default());
    let rec_dyn: Arc<dyn OpenAiArtifactCapture> = rec.clone();
    let (mut writer, mut reader) = ClientStream::capture_pair(128 * 1024);

    let server = tokio::spawn(async move {
        let obs = OpenAiRouteObserver::capture_test_observer(RequestId::new(), &rec_dyn);
        let meta = LocalTurnMeta {
            model: Some(M),
            private: false,
            request_id: RequestId::new(),
            response_adapter: ResponseAdapter::OpenAiChatCompletionsStream,
            served_by: None,
            served_model: None,
            retry_policy: ResponseRetryPolicy::next_target_available(false),
            route_observer: obs,
        };
        execute_local_chat_turn(backend, Http1SseSink::new(&mut writer), input, meta)
            .await
            .unwrap()
    });
    let mut raw = Vec::new();
    reader.read_to_end(&mut raw).await.unwrap();
    (server.await.unwrap(), String::from_utf8(raw).unwrap(), rec)
}

fn verify_burst_frames(
    raw: &str,
    delta_count: usize,
    aligned_count: usize,
    usage_idx: usize,
    expected_completion_tokens: u64,
) -> (&str, Vec<&str>, Value) {
    let (_, body) = raw.split_once("\r\n\r\n").unwrap();
    let payloads = parse_sse_payloads(body);
    assert_eq!(payloads.last().copied(), Some("[DONE]"));
    payloads[..aligned_count]
        .iter()
        .for_each(|p| assert_obfuscated_aligned(p));
    let actual: Vec<String> = payloads[1..=delta_count]
        .iter()
        .map(|p| {
            serde_json::from_str::<Value>(p).unwrap()["choices"][0]["delta"]["content"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    let expected: Vec<String> = (0..delta_count).map(|i| format!("[{i:02}]")).collect();
    assert_eq!(actual, expected);
    let usage_frame: Value = serde_json::from_str(payloads[usage_idx]).unwrap();
    assert_eq!(usage_frame["choices"], json!([]));
    assert_eq!(
        usage_frame["usage"]["completion_tokens"],
        expected_completion_tokens
    );
    (body, payloads, usage_frame)
}

#[tokio::test]
async fn burst_coalescing_pending_usage_watermark_and_mid_stream_error_ordering() {
    let clean: Vec<_> = range_deltas(0..10)
        .chain([usage_ev(10, 5, 0, false)])
        .chain(range_deltas(10..20))
        .chain([usage_ev(10, 15, 0, false)])
        .chain(range_deltas(20..24))
        .chain([Ok(GenerationEvent::done(M)), usage_ev(10, 24, 4, true)])
        .collect();
    let (res, raw, rec) = run_burst_turn(clean).await;
    assert!(matches!(
        res,
        RouteAttemptResult::Delivered {
            status_code: 200,
            usage: Some(ref u),
            cache_cost: Some(_),
            ..
        } if u.completion_tokens == Some(24)
    ));
    let (body, payloads, u_frame) = verify_burst_frames(&raw, 24, 27, 26, 24);
    assert_eq!(payloads.len(), 28);
    assert_eq!(
        u_frame["usage"]["prompt_tokens_details"]["cached_tokens"],
        4
    );
    {
        let bodies = rec.bodies.lock().unwrap();
        let cap = std::str::from_utf8(&bodies[0]).unwrap();
        assert!(bodies.len() == 1 && !cap.contains("HTTP/1.1") && !cap.contains("Content-Type:"));
        assert_eq!(cap, body);
    }

    let err_ev: Vec<_> = range_deltas(0..10)
        .chain([usage_ev(10, 10, 0, false)])
        .chain(range_deltas(10..20))
        .chain([
            usage_ev(10, 20, 0, false),
            Err(InferenceError::internal("mid-stream gpu fault")),
        ])
        .collect();
    let (e_res, e_raw, e_rec) = run_burst_turn(err_ev).await;
    assert_eq!(
        e_res,
        RouteAttemptResult::CommittedStreamFailure {
            status_code: 200,
            cause: CommittedStreamFailureCause::BackendError,
        }
    );
    let (_, ep, _) = verify_burst_frames(&e_raw, 20, 22, 21, 20);
    assert_eq!(ep.len(), 24);
    let err_frame: Value = serde_json::from_str(ep[22]).unwrap();
    assert!(
        err_frame["error"]["message"]
            .as_str()
            .unwrap()
            .contains("mid-stream gpu fault")
    );
    assert!(e_rec.bodies.lock().unwrap().is_empty());
}

async fn run_toggle_turn(node: mesh::Node, port: u16, idx: usize) -> bool {
    let is_stream = idx.is_multiple_of(2);
    let raw = chat_req(&format!("r-{idx}"), is_stream, None);
    let adapter = if is_stream {
        ResponseAdapter::OpenAiChatCompletionsStream
    } else {
        ResponseAdapter::OpenAiChatCompletionsJson
    };
    let (mut writer, mut reader) = ClientStream::capture_pair(32 * 1024);
    let task = tokio::spawn(async move {
        let att = OpenAiLifecycleAttachment::unowned();
        let policy = ResponseRetryPolicy::next_target_available(false);
        let ctx = logging_ctx(RequestId::new(), adapter, policy, att.route_observer());
        try_route_local_streaming(&node, &mut writer, port, Some(M), &raw, ctx).await
    });
    let mut out = Vec::new();
    reader.read_to_end(&mut out).await.unwrap();
    match task.await.unwrap() {
        Some(RouteAttemptResult::Delivered {
            status_code: 200, ..
        }) => {
            assert!(out.starts_with(b"HTTP/1.1 200 OK\r\n"));
            true
        }
        None => {
            assert!(out.is_empty());
            false
        }
        other => panic!("unexpected result: {other:?}"),
    }
}

#[tokio::test]
async fn concurrent_exchange_policy_toggle_toctou_storm() {
    let init_port = closed_loopback_port().await;
    let port = closed_loopback_port().await;
    let (node, _dir) = start_test_node(StressBackend::new(StressMode::FastToggle), init_port).await;
    let (probe, _seen) = attempt_policy_probe(None, false).await;
    let hooked: Arc<dyn InferenceBackend> = Arc::new(HookedInferenceBackend::new(
        StressBackend::new(StressMode::FastToggle),
        NodeExchangePolicy::new(node.clone()),
    ));
    node.register_native_backend(M, "inst-toggle", port, Some(hooked), None, None)
        .await;
    super::tests::register_ready_test_lifecycle(&node, port);

    let stop = Arc::new(AtomicBool::new(false));
    let (t_node, t_mgr, t_stop) = (node.clone(), probe.manager.clone(), stop.clone());
    let toggler = tokio::spawn(async move {
        let mut on = false;
        while !t_stop.load(Ordering::Acquire) {
            on = !on;
            if on {
                t_node.set_plugin_manager(t_mgr.clone()).await;
            } else {
                let _ = t_node.take_plugin_manager().await;
            }
            tokio::task::yield_now().await;
        }
    });

    let (sem, mut set) = (Arc::new(Semaphore::new(16)), JoinSet::new());
    for idx in 0..64usize {
        let (permit, node) = (sem.clone().acquire_owned().await.unwrap(), node.clone());
        set.spawn(async move {
            let _permit = permit;
            run_toggle_turn(node, port, idx).await
        });
    }
    let mut total = 0usize;
    while let Some(j) = set.join_next().await {
        let _ = j.unwrap();
        total += 1;
    }

    stop.store(true, Ordering::Release);
    toggler.await.unwrap();
    let _ = node.take_plugin_manager().await;
    probe.manager.shutdown().await;

    assert_eq!((total, node.inflight_requests()), (64, 0));
    for ev in probe.channel.lock().unwrap().iter() {
        let spurious = ev["phase"] == "terminal"
            && (ev["status"] == 503 || ev["reason"] == LOCAL_DIRECT_STREAM_FALLBACK_MESSAGE);
        assert!(!spurious, "spurious 503 Terminal event: {ev}");
    }
    for ev in probe.lifecycle.lock().unwrap().iter() {
        assert_ne!(ev["phase"], "backend_selected");
    }
    for term in probe.terminals.lock().unwrap().iter() {
        assert_ne!(term["execution_outcome"], "internal_hook_failure");
    }

    node.close_endpoint().await;
}
