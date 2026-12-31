use super::*;
use iroh::endpoint::SendStream;
use mesh_llm_protocol::proto::node::{
    ModelSourceKind, ModelWorkloadClass, ServedModelDescriptor, ServedModelIdentity,
    ServedModelMetadata,
};
use tokio::sync::mpsc;

pub(super) type Incoming = mpsc::UnboundedSender<(SendStream, RecvStream)>;
const ARTIFACT: &str = "org/model:tiny.gguf";
const PATH: &str = "/v1/chat/completions";

async fn serving_session(
    workload: ModelWorkloadClass,
    file: &str,
) -> (
    ClientSession,
    Endpoint,
    mpsc::UnboundedReceiver<(SendStream, RecvStream)>,
) {
    let ep = endpoint().await;
    let (incoming, requests) = mpsc::unbounded_channel();
    let entry = PeerAnnouncement {
        endpoint_id: ep.id().as_bytes().to_vec(),
        serialized_addr: serde_json::to_vec(&ep.addr()).unwrap(),
        role: NodeRole::Host.into(),
        http_port: Some(9337),
        mesh_id: Some("test-mesh".into()),
        serving_models: vec!["local-runtime".into()],
        served_model_descriptors: vec![ServedModelDescriptor {
            identity: Some(ServedModelIdentity {
                model_name: "local-runtime".into(),
                source_kind: ModelSourceKind::HuggingFace.into(),
                repository: Some("org/model".into()),
                artifact: Some(file.into()),
                ..Default::default()
            }),
            metadata: Some(ServedModelMetadata {
                workload_class: Some(workload.into()),
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    serve_peer(
        &ep,
        GossipFrame {
            r#gen: NODE_PROTOCOL_GENERATION,
            sender_id: entry.endpoint_id.clone(),
            peers: vec![entry],
            ..Default::default()
        },
        None,
        Some(incoming),
    );
    let session = join(vec![ep.addr()]).await;
    (session, ep, requests)
}

async fn request_body(
    requests: &mut mpsc::UnboundedReceiver<(SendStream, RecvStream)>,
    stream: bool,
    path: &str,
) -> SendStream {
    let (send, mut recv) = requests.recv().await.unwrap();
    let bytes = recv.read_to_end(8192).await.unwrap();
    let (headers, body) = std::str::from_utf8(&bytes)
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap();
    assert!(headers.starts_with(&format!("POST {path} HTTP/1.1\r\n")));
    let body: Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["model"], "local-runtime");
    assert_eq!(
        body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        stream
    );
    send
}

pub(super) struct Events(pub(super) mpsc::UnboundedSender<OpenAiStreamEvent>);

impl OpenAiStreamListener for Events {
    fn on_event(&self, event: OpenAiStreamEvent) {
        self.0.send(event).unwrap();
    }
}

#[tokio::test]
async fn automatic_and_artifact_requests_use_the_serving_peers_runtime() {
    for (workload, path, file) in [
        (ModelWorkloadClass::CausalGeneration, PATH, "tiny.gguf"),
        (
            ModelWorkloadClass::CausalGeneration,
            "/v1/responses/compact",
            "tiny.gguf",
        ),
        (ModelWorkloadClass::Embedding, "/v1/embeddings", "tiny.gguf"),
        (
            ModelWorkloadClass::Embedding,
            "/v1/embeddings",
            "onnx/model.onnx",
        ),
        (ModelWorkloadClass::Rerank, "/v1/rerank", "tiny.gguf"),
    ] {
        let (client, peer, mut requests) = serving_session(workload, file).await;
        let artifact = format!("org/model:{file}");
        for model in ["auto", "mesh", &artifact] {
            let body = json!({"model": model}).to_string();
            let serve = async {
                let mut send = request_body(&mut requests, false, path).await;
                send.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"ok\":true}").await.unwrap();
                send.finish().unwrap();
            };
            let (result, ()) = tokio::time::timeout(Duration::from_secs(10), async {
                tokio::join!(client.request(path, &body), serve)
            })
            .await
            .unwrap();
            let response = result.unwrap();
            assert_eq!(response.status_code, 200);
            assert_eq!(
                serde_json::from_str::<Value>(&response.body).unwrap(),
                json!({"ok":true})
            );
        }
        assert_eq!(
            client
                .request("/v1/unknown", r#"{"model":"auto"}"#)
                .await
                .unwrap()
                .status_code,
            503
        );
        if workload != ModelWorkloadClass::CausalGeneration {
            assert_eq!(
                client
                    .request(PATH, r#"{"model":"auto"}"#)
                    .await
                    .unwrap()
                    .status_code,
                503
            );
        }
        for suffix in ["@private", "@incognito"] {
            let body = json!({"model": format!("{artifact}{suffix}")}).to_string();
            assert_eq!(client.request(PATH, &body).await.unwrap().status_code, 503);
            let (tx, mut rx) = mpsc::unbounded_channel();
            client.stream(PATH, &body, "id", &Events(tx)).await.unwrap();
            assert!(matches!(
                rx.try_recv().unwrap(),
                OpenAiStreamEvent::Failed {
                    status_code: Some(503),
                    ..
                }
            ));
        }
        assert!(matches!(
            requests.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
        client.close().await;
        peer.close().await;
    }
}

async fn start_sse(requests: &mut mpsc::UnboundedReceiver<(SendStream, RecvStream)>) -> SendStream {
    let mut send = request_body(requests, true, PATH).await;
    send.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\nd\r\ndata: hello\n\n\r\n").await.unwrap();
    send
}

#[tokio::test]
async fn chunked_sse_completes_and_dropping_an_active_stream_stops_the_peer() {
    let (client, peer, mut requests) =
        serving_session(ModelWorkloadClass::CausalGeneration, "tiny.gguf").await;
    let (tx, mut events) = mpsc::unbounded_channel();
    let listener = Events(tx);
    let body = json!({"model": ARTIFACT}).to_string();
    tokio::time::timeout(Duration::from_secs(10), async {
        let serve = async {
            let mut send = start_sse(&mut requests).await;
            send.write_all(b"0\r\n\r\n").await.unwrap();
            send.finish().unwrap();
        };
        let (result, ()) = tokio::join!(client.stream(PATH, &body, "one", &listener), serve);
        result.unwrap();
        assert!(matches!(events.recv().await.unwrap(), OpenAiStreamEvent::Started { status_code: 200, .. }));
        assert!(matches!(events.recv().await.unwrap(), OpenAiStreamEvent::Sse { data, .. } if data == "hello"));
        assert!(matches!(events.recv().await.unwrap(), OpenAiStreamEvent::Completed { .. }));

        let mut stream = Box::pin(client.stream(PATH, &body, "two", &listener));
        let sent = async {
            let send = start_sse(&mut requests).await;
            assert!(matches!(events.recv().await.unwrap(), OpenAiStreamEvent::Started { .. }));
            assert!(matches!(events.recv().await.unwrap(), OpenAiStreamEvent::Sse { .. }));
            send
        };
        let send = tokio::select! {
            send = sent => send,
            result = &mut stream => panic!("stream ended before cancellation: {result:?}"),
        };
        drop(stream);
        assert!(send.stopped().await.unwrap().is_some());
    }).await.unwrap();
    client.close().await;
    peer.close().await;
}
