use super::*;
use iroh::endpoint::SendStream;
use mesh_llm_protocol::proto::node::{self, InferenceAdmissionState};
use tokio::{sync::mpsc, time::timeout};

const CHAT: &str = "/v1/chat/completions";
const AUTO: &str = r#"{"model":"mesh"}"#;
const REFUSED: &str =
    r#"{"error":{"code":"service_unavailable","message":"inference paused: operator"}}"#;
type Requests = mpsc::UnboundedReceiver<(SendStream, RecvStream)>;

fn serve(ep: &Endpoint, frame: GossipFrame) -> Requests {
    let (incoming, requests) = mpsc::unbounded_channel();
    serve_peer(ep, frame, None, Some(incoming));
    requests
}

async fn receive(requests: &mut Requests, model: &str) -> SendStream {
    let (send, mut recv) = requests.recv().await.unwrap();
    let bytes = recv.read_to_end(8192).await.unwrap();
    let (_, body) = std::str::from_utf8(&bytes)
        .unwrap()
        .split_once("\r\n\r\n")
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(body).unwrap()["model"], model);
    send
}

async fn reply(mut send: SendStream, status: u16, body: &str) {
    let mime = if body.starts_with("data:") {
        "text/event-stream"
    } else {
        "application/json"
    };
    let response = format!(
        "HTTP/1.1 {status} Test\r\nContent-Type: {mime}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    send.write_all(response.as_bytes()).await.unwrap();
    send.finish().unwrap();
}

async fn pair() -> (Endpoint, Endpoint) {
    let mut peers = [endpoint().await, endpoint().await];
    peers.sort_by_key(Endpoint::id);
    peers.into()
}

#[tokio::test]
async fn closed_after_selection_opens_the_next_replica_before_writing() {
    let (first, backup) = pair().await;
    let _first = serve(&first, gossip_frame(&first, &[], &["chat"]));
    let mut frame = gossip_frame(&backup, &[], &["chat"]);
    frame.peers[0].inference_admission_state =
        Some(InferenceAdmissionState::AcceptingDeprioritized.into());
    let mut requests = serve(&backup, frame);
    let client = join(vec![first.addr(), backup.addr()]).await;
    client.models().await.unwrap();
    let mut selected = Vec::new();
    for stream in [false, true] {
        let request = super::super::dispatch::Request::new(CHAT, AUTO, stream).unwrap();
        let replicas = client.replicas(&request).await.unwrap().into_iter();
        assert_eq!(replicas.len(), 2);
        selected.push((request, replicas));
    }
    client.directory.lock().await.peers[&first.id()]
        .link
        .connection
        .close(0u32.into(), b"gone");
    for (mut request, mut replicas) in selected {
        let mut recv = request.send_next(&mut replicas).await.unwrap().unwrap();
        assert_eq!(replicas.len(), 0);
        reply(receive(&mut requests, "chat").await, 200, "{}").await;
        let bytes = recv.read_to_end(8192).await.unwrap();
        assert_eq!(parse_openai_response(&bytes).unwrap().status_code, 200);
    }
    client.close().await;
}

#[tokio::test]
async fn discovery_continues_past_unrelated_hosts_on_a_model_miss() {
    let mut others = Vec::new();
    for _ in 0..discovery::MAX_HINTS {
        others.push(gossip_peer(&[], &["other"], None).await);
    }
    let host = endpoint().await;
    let mut requests = serve(&host, gossip_frame(&host, &[], &["wanted"]));
    let mut hints: Vec<_> = others.iter().map(Endpoint::addr).collect();
    hints.push(host.addr());
    let seed = endpoint().await;
    let mut frame = gossip_frame(&seed, &hints, &[]);
    frame.peers.rotate_left(1); // Keep the provider last when the sender is removed.
    serve_peer(&seed, frame, None, None);
    let client = join(vec![seed.addr()]).await;
    assert!(client.get("wanted").await.unwrap().providers[0].available);
    client.close().await;

    let client = join(vec![seed.addr()]).await;
    client.models().await.unwrap();
    let call = client.request(CHAT, r#"{"model":"wanted"}"#);
    let respond = async { reply(receive(&mut requests, "wanted").await, 200, "{}").await };
    let (answer, ()) = timeout(Duration::from_secs(8), async {
        tokio::join!(call, respond)
    })
    .await
    .unwrap();
    assert_eq!(answer.unwrap().status_code, 200);
    client.close().await;
}

#[tokio::test]
async fn mixed_quant_and_filename_share_one_model_and_two_replicas() {
    let (short, file) = pair().await;
    let mut servers = Vec::new();
    for (ep, name, artifact) in [
        (&short, "short", "Q4_K_M"),
        (&file, "file", "x-Q4_K_M.gguf"),
    ] {
        let mut frame = gossip_frame(ep, &[], &[name]);
        frame.peers[0]
            .served_model_identities
            .push(node::ServedModelIdentity {
                model_name: name.into(),
                repository: Some("org/model".into()),
                source_kind: node::ModelSourceKind::HuggingFace.into(),
                artifact: Some(artifact.into()),
                ..Default::default()
            });
        servers.push(serve(ep, frame));
    }
    let client = join(vec![short.addr(), file.addr()]).await;
    let models = client.models().await.unwrap();
    assert_eq!(
        models
            .iter()
            .filter(|m| m.id.starts_with("org/model:"))
            .count(),
        1
    );
    assert_eq!(
        client
            .get("org/model:Q4_K_M")
            .await
            .unwrap()
            .providers
            .len(),
        2
    );
    let exact = client.get("org/model:x-Q4_K_M.gguf").await.unwrap();
    assert_eq!(exact.providers.len(), 1);
    assert_eq!(exact.providers[0].provider_id, file.id().to_string());
    let mut files = servers.pop().unwrap();
    let mut shorts = servers.pop().unwrap();
    let respond = async {
        tokio::select! {
            send = receive(&mut shorts, "org/model:Q4_K_M") => {
                reply(send, 503, REFUSED).await;
                reply(receive(&mut files, "file").await, 200, "{}").await;
            }
            send = receive(&mut files, "file") => {
                reply(send, 503, REFUSED).await;
                reply(receive(&mut shorts, "org/model:Q4_K_M").await, 200, "{}").await;
            }
        }
    };
    let call = client.request(CHAT, r#"{"model":"org/model:Q4_K_M"}"#);
    let (answer, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(call, respond)
    })
    .await
    .unwrap();
    assert_eq!(answer.unwrap().status_code, 200);
    client.close().await;
}

#[tokio::test]
async fn image_requires_a_vision_provider_even_for_a_shared_model() {
    for model in ["z-vision", "a-text"] {
        let (text, vision) = pair().await;
        let mut wrong = serve(&text, gossip_frame(&text, &[], &["a-text"]));
        let mut frame = gossip_frame(&vision, &[], &[model]);
        frame.peers[0].served_model_descriptors = vec![node::ServedModelDescriptor {
            identity: Some(node::ServedModelIdentity {
                model_name: model.into(),
                ..Default::default()
            }),
            capabilities: Some(node::ModelCapabilities {
                vision: node::CapabilityLevel::Supported.into(),
                ..Default::default()
            }),
            metadata: Some(node::ServedModelMetadata {
                workload_class: Some(node::ModelWorkloadClass::CausalGeneration.into()),
                ..Default::default()
            }),
            ..Default::default()
        }];
        let mut right = serve(&vision, frame);
        let client = join(vec![text.addr(), vision.addr()]).await;
        client.models().await.unwrap();
        let mut body = json!({
            "model": "mesh",
            "messages": [{"role":"user", "content":[
                {"type":"image_url", "image_url":{"url":"data:image/png;base64,AA=="}}
            ]}]
        });
        for requested in ["mesh", model] {
            body["model"] = json!(requested);
            let request = body.to_string();
            let provider = async {
                tokio::select! {
                    _ = wrong.recv() => panic!("sent an image to a text-only peer"),
                    send = receive(&mut right, model) => reply(send, 200, "{}").await,
                }
            };
            let (response, ()) = timeout(Duration::from_secs(5), async {
                tokio::join!(client.request(CHAT, &request), provider)
            })
            .await
            .unwrap();
            assert_eq!(response.unwrap().status_code, 200);
        }
        body["messages"][0]["content"] =
            json!([{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]);
        assert_eq!(
            client
                .request(CHAT, &body.to_string())
                .await
                .unwrap()
                .status_code,
            503
        );
        assert!(wrong.try_recv().is_err() && right.try_recv().is_err());
        client.close().await;
    }
}

#[tokio::test]
async fn healthy_replica_first_with_spillover_only_on_explicit_refusal() {
    let (low, high) = pair().await;
    let mut frame = gossip_frame(&low, &[], &["chat"]);
    frame.peers[0].inference_admission_state =
        Some(InferenceAdmissionState::AcceptingDeprioritized.into());
    let mut spillover = serve(&low, frame);
    let mut primary = serve(&high, gossip_frame(&high, &[], &["chat"]));
    let client = join(vec![low.addr(), high.addr()]).await;
    assert_eq!(
        client.get("chat").await.unwrap().providers[0].provider_id,
        low.id().to_string()
    );
    let provider = async {
        for response in ["{}", "data: [DONE]\n\n"] {
            tokio::select! {
                _ = spillover.recv() => panic!("deprioritized replica won by ID"),
                send = receive(&mut primary, "chat") => reply(send, 503, REFUSED).await,
            }
            reply(receive(&mut spillover, "chat").await, 200, response).await;
        }
        reply(
            receive(&mut primary, "chat").await,
            503,
            r#"{"error":{"code":"service_unavailable","message":"execution interrupted"}}"#,
        )
        .await;
        // A truncated response after Started cannot be retried on a second replica.
        let mut send = receive(&mut primary, "chat").await;
        send.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 100\r\n\r\ndata: first\n\n").await.unwrap();
        send.finish().unwrap();
    };
    let requests = async {
        assert_eq!(client.request(CHAT, AUTO).await.unwrap().status_code, 200);
        let (tx, mut rx) = mpsc::unbounded_channel();
        client
            .stream(CHAT, AUTO, "id", &tunnel::Events(tx))
            .await
            .unwrap();
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenAiStreamEvent::Started { .. }
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenAiStreamEvent::Sse { data, .. } if data == "[DONE]"
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenAiStreamEvent::Completed { .. }
        ));
        assert!(rx.try_recv().is_err());
        assert_eq!(client.request(CHAT, AUTO).await.unwrap().status_code, 503);
        let (tx, mut rx) = mpsc::unbounded_channel();
        client
            .stream(CHAT, AUTO, "partial", &tunnel::Events(tx))
            .await
            .unwrap();
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenAiStreamEvent::Started { .. }
        ));
        assert!(
            matches!(rx.try_recv().unwrap(), OpenAiStreamEvent::Sse { data, .. } if data == "first")
        );
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenAiStreamEvent::Failed { .. }
        ));
    };
    timeout(Duration::from_secs(6), async {
        tokio::join!(requests, provider)
    })
    .await
    .unwrap();
    assert!(spillover.try_recv().is_err());
    client.close().await;
}

#[tokio::test]
async fn cached_requests_complete_while_one_optional_probe_is_held() {
    let hint = endpoint().await;
    let known = endpoint().await;
    let mut requests = serve(&known, gossip_frame(&known, &[hint.addr()], &["chat"]));
    let client = join(vec![known.addr()]).await;
    client.directory.lock().await.refreshed = Some(Instant::now() - REFRESH_AFTER);
    let held = async {
        let connection = hint.accept().await.unwrap().await.unwrap();
        let (_send, mut recv) = connection.accept_bi().await.unwrap();
        let mut kind = [0];
        recv.read_exact(&mut kind).await.unwrap();
        assert_eq!(kind, [STREAM_GOSSIP]);
        read_len_prefixed(&mut recv).await.unwrap();
        for _ in 0..2 {
            reply(receive(&mut requests, "chat").await, 200, "{}").await;
        }
        connection
    };
    let calls = async {
        let (first, second) = tokio::join!(client.request(CHAT, AUTO), client.request(CHAT, AUTO));
        assert_eq!(first.unwrap().status_code, 200);
        assert_eq!(second.unwrap().status_code, 200);
    };
    let (connection, ()) = timeout(Duration::from_secs(2), async { tokio::join!(held, calls) })
        .await
        .expect("cached requests waited for optional discovery");
    connection.close(0u32.into(), b"done");
    client.models().await.unwrap();
    assert_eq!(
        client.directory.lock().await.hint_offset,
        discovery::MAX_HINTS
    );
    client.close().await;
}
