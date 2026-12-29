use super::*;
use crate::client::openai_wire::parse_openai_response;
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
    // The inline-image regression sends a 200 KB payload plus the HTTP envelope.
    let bytes = recv.read_to_end(256 * 1024).await.unwrap();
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

fn generation_peer(ep: &Endpoint, model: &str, tools: bool, context: Option<u32>) -> GossipFrame {
    let mut frame = gossip_frame(ep, &[], &[model]);
    let ann = &mut frame.peers[0];
    ann.served_model_descriptors
        .push(node::ServedModelDescriptor {
            identity: Some(node::ServedModelIdentity {
                model_name: model.into(),
                ..Default::default()
            }),
            capabilities: Some(node::ModelCapabilities {
                tool_use: if tools {
                    node::CapabilityLevel::Supported.into()
                } else {
                    node::CapabilityLevel::None.into()
                },
                ..Default::default()
            }),
            metadata: Some(node::ServedModelMetadata {
                workload_class: Some(node::ModelWorkloadClass::CausalGeneration.into()),
                ..Default::default()
            }),
            ..Default::default()
        });
    ann.served_model_runtime.push(node::ModelRuntimeDescriptor {
        model_name: model.into(),
        ready: true,
        context_length: context,
        ..Default::default()
    });
    frame
}

async fn expect_route(client: &ClientSession, body: Value, requests: &mut Requests, model: &str) {
    let body = body.to_string();
    let (response, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(client.request(CHAT, &body), async {
            reply(receive(requests, model).await, 200, "{}").await;
        })
    })
    .await
    .expect("request did not reach the expected peer");
    assert_eq!(response.unwrap().status_code, 200);
}

#[tokio::test]
async fn automatic_prefers_tool_support_across_models_and_replicas() {
    for other in ["z-coder", "a-small"] {
        let (small, coder) = pair().await;
        let mut plain = serve(
            &small,
            generation_peer(&small, "a-small", false, Some(4096)),
        );
        let mut frame = generation_peer(&coder, other, true, Some(32768));
        frame.peers[0].inference_admission_state =
            Some(InferenceAdmissionState::AcceptingDeprioritized.into());
        let mut capable = serve(&coder, frame);
        let client = join(vec![small.addr(), coder.addr()]).await;
        let mut body =
            json!({"model":"mesh","tools":[{"type":"function","function":{"name":"lookup"}}]});
        expect_route(&client, body.clone(), &mut capable, other).await;
        let followup =
            json!({"messages":[{"role":"user","content":[{"type":"tool_result","content":"ok"}]}]});
        expect_route(&client, followup, &mut capable, other).await;
        assert!(plain.try_recv().is_err());
        if other != "a-small" {
            body["model"] = json!("a-small");
            expect_route(&client, body, &mut plain, "a-small").await;
        }
        client.close().await;
    }
}

#[tokio::test]
async fn generation_checks_context_per_provider_and_keeps_legacy_fallback() {
    for other in ["z-large", "a-small"] {
        let (small, large) = pair().await;
        let mut short = serve(&small, generation_peer(&small, "a-small", true, Some(4096)));
        let mut frame = generation_peer(&large, other, false, Some(32768));
        frame.peers[0].inference_admission_state =
            Some(InferenceAdmissionState::AcceptingDeprioritized.into());
        let mut long = serve(&large, frame);
        let client = join(vec![small.addr(), large.addr()]).await;
        let body =
            json!({"model":"auto","messages":[{"role":"user","content":"abc ".repeat(5000)}]});
        expect_route(&client, body.clone(), &mut long, other).await;
        if other == "a-small" {
            let mut named = body.clone();
            named["model"] = json!(other);
            expect_route(&client, named, &mut long, other).await;
        }
        let mut with_tools = body;
        with_tools["tools"] = json!([{"type":"function"}]);
        expect_route(&client, with_tools, &mut long, other).await;
        assert!(short.try_recv().is_err());
        client.close().await;
    }
    let legacy = endpoint().await;
    let mut requests = serve(&legacy, gossip_frame(&legacy, &[], &["legacy"]));
    let client = join(vec![legacy.addr()]).await;
    expect_route(
        &client,
        json!({"tools":[{"type":"function"}]}),
        &mut requests,
        "legacy",
    )
    .await;
    client.close().await;
}

#[tokio::test]
async fn named_model_reports_context_shortfall_before_dispatch() {
    let (first, second) = pair().await;
    let mut small = serve(&first, generation_peer(&first, "acme/m", false, Some(4096)));
    let mut larger = serve(
        &second,
        generation_peer(&second, "acme/m", false, Some(8192)),
    );
    let client = join(vec![first.addr(), second.addr()]).await;
    let body =
        json!({"model":"acme/m","messages":[{"role":"user","content":"abc ".repeat(10000)}]});
    let prompt = body.to_string();
    let tokens = mesh_llm_routing::context::request_budget_tokens(prompt.len(), &body).unwrap();
    assert!(tokens > 8192);
    let message = format!(
        "no context-compatible target for model 'acme/m' can fit approximately {tokens} tokens"
    );
    timeout(Duration::from_secs(5), async {
        let response = client.request(CHAT, &prompt).await.unwrap();
        assert_eq!(response.status_code, 503);
        let error = &serde_json::from_str::<Value>(&response.body).unwrap()["error"];
        assert_eq!(error["message"], message);
        assert_eq!(error["code"], "service_unavailable");
        assert_eq!(error["type"], "server_error");

        let (tx, mut rx) = mpsc::unbounded_channel();
        client
            .stream(CHAT, &prompt, "ctx", &tunnel::Events(tx))
            .await
            .unwrap();
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenAiStreamEvent::Failed { status_code: Some(503), error, body: Some(body), .. }
                if error == message && body == response.body
        ));
        assert!(rx.try_recv().is_err());
    })
    .await
    .expect("oversized request was dispatched");
    assert!(small.try_recv().is_err());
    assert!(larger.try_recv().is_err());
    client.close().await;
}

#[tokio::test]
async fn context_shortfall_requires_an_otherwise_eligible_named_provider() {
    let peer = endpoint().await;
    let mut requests = serve(&peer, generation_peer(&peer, "text", false, Some(4096)));
    let client = join(vec![peer.addr()]).await;
    let text = json!({"type":"text","text":"abc ".repeat(5000)});
    let image = json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}});
    for (model, content) in [
        ("missing", json!([text])),
        ("auto", json!([text])),
        ("text", json!([text, image])),
    ] {
        let body = json!({"model":model,"messages":[{"role":"user","content":content}]});
        let response = timeout(
            Duration::from_secs(5),
            client.request(CHAT, &body.to_string()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status_code, 503);
        let error = &serde_json::from_str::<Value>(&response.body).unwrap()["error"];
        assert_eq!(error["code"], "model_unavailable", "{model}");
        assert_eq!(
            error["message"],
            "no available mesh provider for this model"
        );
    }
    assert!(requests.try_recv().is_err());
    client.close().await;
}

#[tokio::test]
async fn automatic_does_not_send_an_oversized_prompt_or_reject_a_large_output_ceiling() {
    let small = endpoint().await;
    let mut requests = serve(&small, generation_peer(&small, "small", false, Some(4096)));
    let client = join(vec![small.addr()]).await;
    let mut body =
        json!({"model":"auto","messages":[{"role":"user","content":"abc ".repeat(5000)}]});
    let reply = timeout(
        Duration::from_secs(5),
        client.request(CHAT, &body.to_string()),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(reply.status_code, 503);
    assert!(requests.try_recv().is_err());
    body["model"] = json!("small");
    let prompt = body.to_string();
    for (path, eligible) in [
        (CHAT, false),
        ("/v1/messages", false),
        ("/v1/completions", false),
        ("/v1/responses?trace=1", false),
        ("/v1/responses/compact", false),
        ("/v1/messages/count_tokens?trace=1", true),
        ("/v1/tokenize", true),
    ] {
        let request = super::super::dispatch::Request::new(path, &prompt, false).unwrap();
        assert_eq!(
            !client.replicas(&request).await.unwrap().is_empty(),
            eligible,
            "{path}"
        );
    }
    body["model"] = json!("auto");
    body["messages"][0]["content"] = json!("hi");
    body["max_tokens"] = json!(65536);
    expect_route(&client, body, &mut requests, "small").await;
    client.close().await;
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
        let replicas = client.replicas(&request).await.unwrap().targets.into_iter();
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
        let frame = vision_peer(&vision, model, 4096);
        let mut right = serve(&vision, frame);
        let client = join(vec![text.addr(), vision.addr()]).await;
        client.models().await.unwrap();
        let url = format!("data:image/png;base64,{}", "A".repeat(200_000));
        for (path, field, image) in [
            (
                CHAT,
                "messages",
                json!({"type":"image_url","image_url":{"url":url}}),
            ),
            (
                "/v1/responses",
                "input",
                json!({"type":"input_image","image_url":url}),
            ),
        ] {
            let mut body = json!({field: [{"role":"user","content":[image]}]});
            for requested in ["mesh", model] {
                body["model"] = json!(requested);
                let request = body.to_string();
                let provider = async {
                    tokio::select! {
                        _ = wrong.recv() => panic!("{path} sent an image to a text-only peer"),
                        send = receive(&mut right, model) => reply(send, 200, "{}").await,
                    }
                };
                let (response, ()) = timeout(Duration::from_secs(5), async {
                    tokio::join!(client.request(path, &request), provider)
                })
                .await
                .unwrap();
                assert_eq!(response.unwrap().status_code, 200);
            }
            body[field][0]["content"] =
                json!([{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]);
            assert_eq!(
                client
                    .request(path, &body.to_string())
                    .await
                    .unwrap()
                    .status_code,
                503
            );
            assert!(wrong.try_recv().is_err() && right.try_recv().is_err());
        }
        client.close().await;
    }
}

fn vision_peer(ep: &Endpoint, model: &str, context: u32) -> GossipFrame {
    let mut frame = generation_peer(ep, model, false, Some(context));
    let descriptor = &mut frame.peers[0].served_model_descriptors[0];
    descriptor.capabilities.as_mut().unwrap().vision = node::CapabilityLevel::Supported.into();
    frame
}

#[tokio::test]
async fn inline_images_prefer_extra_context_and_keep_the_smaller_replica_as_fallback() {
    let (small, large) = pair().await;
    let model = "vision";
    let mut short = serve(&small, vision_peer(&small, model, 4096));
    let mut frame = vision_peer(&large, model, 8192);
    frame.peers[0].inference_admission_state =
        Some(InferenceAdmissionState::AcceptingDeprioritized.into());
    let mut long = serve(&large, frame);
    let client = join(vec![small.addr(), large.addr()]).await;
    client.models().await.unwrap();
    let body = json!({"model":model, "input":[{"role":"user","content":[
        {"type":"input_image","image_url":"data:image/png;base64,AA=="}
    ]}]})
    .to_string();
    let answer = async {
        reply(receive(&mut long, model).await, 503, REFUSED).await;
        reply(receive(&mut short, model).await, 200, "{}").await;
    };
    let (response, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(client.request("/v1/responses", &body), answer)
    })
    .await
    .unwrap();
    assert_eq!(response.unwrap().status_code, 200);
    client.close().await;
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
async fn a_cut_503_preserves_the_error_without_replaying_the_request() {
    let (first, second) = pair().await;
    let mut primary = serve(&first, gossip_frame(&first, &[], &["chat"]));
    let mut frame = gossip_frame(&second, &[], &["chat"]);
    frame.peers[0].inference_admission_state =
        Some(InferenceAdmissionState::AcceptingDeprioritized.into());
    let mut fallback = serve(&second, frame);
    let client = join(vec![first.addr(), second.addr()]).await;
    assert_eq!(client.get("chat").await.unwrap().providers.len(), 2);
    // The prefix is valid refusal JSON, but the peer did not finish the HTTP body.
    let provider = async {
        for framing in [
            format!("Content-Length: {}\r\n\r\n{REFUSED}", REFUSED.len() + 1),
            format!(
                "Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{REFUSED}\r\n",
                REFUSED.len()
            ),
        ] {
            let mut send = receive(&mut primary, "chat").await;
            let wire = format!("HTTP/1.1 503 Busy\r\n{framing}");
            send.write_all(wire.as_bytes()).await.unwrap();
            send.finish().unwrap();
        }
    };
    let requests = async {
        let response = client.request(CHAT, AUTO).await.unwrap();
        assert_eq!(
            (response.status_code, response.body.as_str()),
            (503, REFUSED)
        );
        let (tx, mut rx) = mpsc::unbounded_channel();
        client
            .stream(CHAT, AUTO, "id", &tunnel::Events(tx))
            .await
            .unwrap();
        assert!(matches!(
            rx.try_recv().unwrap(),
            OpenAiStreamEvent::Failed { status_code: Some(503), body: Some(body), .. } if body == REFUSED
        ));
        assert!(rx.try_recv().is_err());
    };
    tokio::select! {
        _ = fallback.recv() => panic!("retried an incomplete response"),
        result = timeout(Duration::from_secs(6), async { tokio::join!(requests, provider) }) => result.unwrap(),
    };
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
