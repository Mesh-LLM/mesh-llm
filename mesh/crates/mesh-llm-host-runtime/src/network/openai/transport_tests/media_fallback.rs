//! A streamed request with inline media, and two hosts of one model joined over
//! real QUIC. The backend commits its 200 before it reads the media, so the
//! host that might be too small must come last, not first.
use super::duplicate_alias_repro::{duplicate_descriptor, duplicate_peer};
use super::*;
use crate::network::openai::request_parse::read_http_request;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const MODEL: &str = "vision-and-audio";

struct Host {
    node: mesh::Node,
    /// Requests its backend ran.
    requests: Arc<AtomicUsize>,
    backend: tokio::task::JoinHandle<()>,
    _tunnels: TunnelManager,
    _targets: watch::Sender<election::ModelTargets>,
    _config: tempfile::TempDir,
}

impl Host {
    /// Joins `gateway` with a backend that answers every request with `reply`.
    async fn join(gateway: &mesh::Node, context_length: u32, reply: String) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&requests);
        let backend = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                if read_http_request(&mut stream).await.is_ok() {
                    count.fetch_add(1, Ordering::SeqCst);
                    let _ = stream.write_all(reply.as_bytes()).await;
                    let _ = stream.shutdown().await;
                }
            }
        });

        let (node, channels, config) = start_http_tunnel_test_node().await;
        // Its own announcements reach the gateway at any time and replace the
        // record inserted below, so they must say that it is a host too.
        node.set_role(mesh::NodeRole::Host { http_port: 9337 })
            .await;
        node.set_hosted_models(vec![MODEL.to_owned()]).await;
        node.set_served_model_descriptors(vec![duplicate_descriptor(MODEL)])
            .await;
        node.set_model_runtime_context_length(MODEL, Some(context_length))
            .await;
        let (targets_tx, targets) =
            watch::channel(model_targets(vec![election::InferenceTarget::Local(port)]));
        let tunnels =
            TunnelManager::start(node.clone(), channels.rpc, channels.http, channels.stage)
                .await
                .expect("start tunnel manager");
        tunnels.set_http_ingress(targets, AffinityRouter::new());
        node.start_accepting();
        gateway
            .connect_to_peer(node.endpoint_addr_for_advertisement())
            .await
            .expect("join the gateway");
        let mut peer = duplicate_peer(node.id(), MODEL);
        peer.served_model_runtime = vec![mesh::ModelRuntimeDescriptor {
            model_name: MODEL.to_owned(),
            identity_hash: None,
            context_length: Some(context_length),
            ready: true,
        }];
        gateway.insert_test_peer(peer).await;
        Self {
            node,
            requests,
            backend,
            _tunnels: tunnels,
            _targets: targets_tx,
            _config: config,
        }
    }

    async fn stop(self) -> usize {
        self.node.close_endpoint().await;
        self.backend.abort();
        self.requests.load(Ordering::SeqCst)
    }
}

fn model_targets(targets: Vec<election::InferenceTarget>) -> election::ModelTargets {
    let mut model_targets = election::ModelTargets::default();
    model_targets.targets.insert(MODEL.to_owned(), targets);
    model_targets
}

/// The answer to a streamed chat with `content`, asked to `gateway` through its
/// API proxy, or through the proxy it runs while its own model loads.
async fn ask(gateway: &mesh::Node, hosts: [&Host; 2], content: &Value, api_proxy: bool) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let gateway = gateway.clone();
    let hosts = hosts.map(|host| election::InferenceTarget::Remote(host.node.id()));
    let (_targets_tx, targets) = watch::channel(model_targets(hosts.to_vec()));
    let affinity = AffinityRouter::new();
    let proxy = tokio::spawn(async move {
        if api_proxy {
            let listener = Some(listener.into());
            crate::network::openai::ingress::api_proxy(
                gateway, port, targets, listener, false, affinity,
            )
            .await;
        } else {
            let (stream, _) = listener.accept().await.expect("accept client");
            handle_mesh_request(gateway, stream.into(), true, affinity).await;
        }
    });
    let body = json!({
        "model": MODEL,
        "stream": true,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": content}],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let answer = super::trust_policy::client_exchange(port, &request).await;
    proxy.abort();
    answer
}

fn two_images() -> Value {
    let url = format!("data:image/jpeg;base64,{}", "A".repeat(100_000));
    let image = json!({"type": "image_url", "image_url": {"url": url}});
    json!([{"type": "text", "text": "compare"}, image, image])
}

fn streamed(frames: &[Value]) -> String {
    let body: String = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .chain(std::iter::once("data: [DONE]\n\n".to_owned()))
        .collect();
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn delta(delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": "chatcmpl-media",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

fn answer_from(host: &str) -> String {
    streamed(&[
        delta(json!({"role": "assistant"}), None),
        delta(json!({"content": host}), Some("stop")),
    ])
}

#[tokio::test]
async fn a_stream_with_inline_media_goes_to_the_host_with_room_for_it() {
    // What Skippy sends when the media does not fit.
    let too_small = streamed(&[
        delta(json!({"role": "assistant"}), None),
        json!({"error": {"message": "media prefill failed", "type": "server_error"}}),
    ]);
    let (gateway, _channels, _config) = start_http_tunnel_test_node().await;
    gateway.start_accepting();
    let small = Host::join(&gateway, 8_192, too_small).await;
    let large = Host::join(&gateway, 131_072, answer_from("the 128K host")).await;
    let clip = json!([{"type": "input_audio", "input_audio": {
        "data": "A".repeat(500_000), "format": "mp3",
    }}]);

    for content in [two_images(), clip] {
        for api_proxy in [true, false] {
            let answer = ask(&gateway, [&small, &large], &content, api_proxy).await;
            assert!(
                answer.contains("the 128K host"),
                "{}, API proxy {api_proxy}: {answer}",
                content[0]["type"]
            );
        }
    }

    gateway.close_endpoint().await;
    assert_eq!(small.stop().await, 0, "requests that reached the 8K host");
    assert_eq!(large.stop().await, 4, "requests that reached the 128K host");
}

#[tokio::test]
async fn the_small_host_serves_inline_media_when_the_large_one_is_busy() {
    let busy = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    let (gateway, _channels, _config) = start_http_tunnel_test_node().await;
    gateway.start_accepting();
    let small = Host::join(&gateway, 8_192, answer_from("the 8K host")).await;
    let large = Host::join(&gateway, 131_072, busy.to_owned()).await;

    for api_proxy in [true, false] {
        let answer = ask(&gateway, [&small, &large], &two_images(), api_proxy).await;
        assert!(
            answer.contains("the 8K host"),
            "API proxy {api_proxy}: {answer}"
        );
    }

    gateway.close_endpoint().await;
    assert_eq!(small.stop().await, 2);
    assert!(large.stop().await > 0, "the 128K host must be tried first");
}
