//! The `openai.exchange.v1` events of one virtual-model request, end to end:
//! a client calls the proxy, the owning plugin calls back into the host for
//! its own inference, and the same plugin reads every event off the channel.

use super::*;
use crate::plugin::openai_exchange::{ExchangeOutputDigests, request_body_digest};
use serde_json::Value;
use std::sync::Mutex as StdMutex;

const VIRTUAL: &str = "committee";
/// The same committee, streaming progress lines while it works.
const DRIPPING: &str = "dripping-committee";
const PLUGIN: &str = "test-committee";
const WORKERS: [&str; 2] = ["worker-a", "worker-b"];
const WORKER_REPLY: &str = r#"{"id":"w","object":"chat.completion","model":"worker","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"draft"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;

type Events = Arc<StdMutex<Vec<Value>>>;

/// A virtual model that asks one worker twice, then answers. The worker is
/// the client's message text. It answers 502 when a worker call failed.
/// `rendezvous` holds each turn until that many are running.
fn committee(
    events: Events,
    subscribed: bool,
    rendezvous: usize,
    answer: Value,
) -> mesh_llm_plugin::SimplePlugin {
    use mesh_llm_plugin as sdk;

    let model = |name| {
        sdk::virtual_model(name, "chat")
            .supports_streaming(true)
            .supports_tools(true)
    };
    let dripping = model(DRIPPING).progress_lines(["asking"]);
    let manifest = if subscribed {
        sdk::plugin_manifest![
            model(VIRTUAL),
            dripping,
            sdk::mesh_channel("openai.exchange.v1")
        ]
    } else {
        sdk::plugin_manifest![model(VIRTUAL), dripping]
    };
    let barrier = Arc::new(tokio::sync::Barrier::new(rendezvous));
    let mut router = sdk::VirtualModelRouter::new();
    router.add_raw(
        sdk::operation_with_schema("chat", "Ask a worker twice", serde_json::Map::new()),
        move |request, context| {
            let barrier = barrier.clone();
            let answer = answer.clone();
            Box::pin(async move {
                let invocation = request.arguments::<sdk::VirtualModelInvocation>()?;
                let text = invocation.request["messages"][0]["content"].to_string();
                let worker = WORKERS.iter().find(|worker| text.contains(**worker));
                barrier.wait().await;
                let mut failed = false;
                for _ in 0..2 {
                    let reply = context
                        .infer(sdk::HostInferenceRequest {
                            model_id: worker.expect("a worker name").to_string(),
                            single_model_only: false,
                            target_node_id: None,
                            request: json!({"messages": [{"role": "user", "content": "draft"}]}),
                            timeout_ms: Some(20_000),
                        })
                        .await;
                    failed |= !reply.is_ok_and(|reply| reply.status_code == 200);
                }
                let status = answer["test_status"].as_u64().unwrap_or(200) as u16;
                let (status_code, body) = if failed {
                    let usage = answer["usage"].clone();
                    let error = json!({"message": "no worker answered"});
                    (502, json!({"error": error, "usage": usage}))
                } else {
                    (status, answer)
                };
                sdk::structured_tool_result(sdk::VirtualModelResponse {
                    status_code,
                    body,
                    headers: Vec::new(),
                    event_stream: false,
                })
            })
        },
    );
    sdk::SimplePlugin::new(sdk::PluginMetadata::new(
        PLUGIN,
        "1.0.0",
        sdk::plugin_server_info(PLUGIN, "1.0.0", "Committee", "Test double", None::<String>),
    ))
    .with_manifest(manifest)
    .with_virtual_model_router(router)
    .on_channel_message(move |message, _| {
        let events = events.clone();
        Box::pin(async move {
            events
                .lock()
                .unwrap()
                .push(serde_json::from_slice(&message.body).unwrap());
            Ok(())
        })
    })
}

fn good_answer() -> Value {
    json!({
        "id": "chatcmpl-committee", "object": "chat.completion", "model": "worker",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "agreed"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    })
}

fn lookup_call() -> Value {
    json!({"id": "call_lookup", "type": "function",
           "function": {"name": "lookup", "arguments": "{\"q\":1}"}})
}

/// A Responses request that declares two tools and allows only `allowed`.
fn responses_with_tools(allowed: &str, stream: bool) -> Value {
    json!({
        "model": VIRTUAL, "input": "worker-a", "stream": stream,
        "tools": [{"type": "function", "name": "safe"}, {"type": "function", "name": "lookup"}],
        "tool_choice": {"type": "allowed_tools",
                        "tools": [{"type": "function", "name": allowed}]},
    })
}

/// A worker that gives every request the same reply, and keeps what it was
/// asked.
async fn worker(
    status: &'static str,
    asked: Arc<StdMutex<Vec<String>>>,
) -> (u16, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let request = read_raw_http_request(&mut stream).await;
            asked
                .lock()
                .unwrap()
                .push(String::from_utf8(request).unwrap());
            let reply = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{WORKER_REPLY}",
                WORKER_REPLY.len()
            );
            let _ = stream.write_all(reply.as_bytes()).await;
            let _ = stream.shutdown().await;
        }
    });
    (port, handle)
}

struct Harness {
    address: SocketAddr,
    events: Events,
    /// The requests the workers received.
    asked: Arc<StdMutex<Vec<String>>>,
    manager: plugin::PluginManager,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Harness {
    async fn start(
        worker_status: &'static str,
        subscribed: bool,
        rendezvous: usize,
        answer: Value,
    ) -> Self {
        let events = Events::default();
        let asked = Arc::default();
        let (port, upstream) = worker(worker_status, Arc::clone(&asked)).await;
        let manager = start_in_process_plugin_manager(
            committee(events.clone(), subscribed, rendezvous, answer),
            mesh_llm_plugin::MeshVisibility::Private,
        )
        .await;
        let (address, proxy) = spawn_api_proxy_test_harness_with_plugin_manager(
            local_targets(&WORKERS.map(|worker| (worker, port))),
            manager.clone(),
        )
        .await;
        crate::network::openai::virtual_model::install_inference_bridge(&manager, address.port())
            .await;
        Self {
            address,
            events,
            asked,
            manager,
            tasks: vec![upstream, proxy],
        }
    }

    async fn post(&self, path: &str, headers: &str, body: &Value) -> String {
        let body = body.to_string();
        let wire = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        tokio::time::timeout(
            Duration::from_secs(60),
            send_request_and_read_response(self.address, vec![wire.into_bytes()]),
        )
        .await
        .expect("the client gets a reply")
    }

    /// Every event, once `terminals` exchanges have ended. A little longer is
    /// allowed for an event that should not be there.
    async fn settled(&self, terminals: usize) -> Vec<Value> {
        let ended = || {
            let events = self.events.lock().unwrap();
            events
                .iter()
                .filter(|event| event["phase"] == "terminal")
                .count()
        };
        tokio::time::timeout(Duration::from_secs(20), async {
            while ended() < terminals {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{} of {terminals} exchanges ended", ended()));
        tokio::time::sleep(Duration::from_millis(200)).await;
        self.events.lock().unwrap().clone()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
    }
}

fn chat(worker: &str, stream: bool) -> Value {
    json!({"model": VIRTUAL, "stream": stream,
           "messages": [{"role": "user", "content": worker}]})
}

/// The one outer terminal among `events`, after checking that the outer
/// exchange has exactly one event of each phase and names no parent.
fn only_outer(events: &[Value]) -> Value {
    let outer: Vec<&Value> = events
        .iter()
        .filter(|event| event["dispatch_path"] == "virtual_model")
        .collect();
    let phases: Vec<&Value> = outer.iter().map(|event| &event["phase"]).collect();
    assert_eq!(phases, ["effective_request", "terminal"], "{events:#?}");
    assert_eq!(outer[0]["exchange_id"], outer[1]["exchange_id"]);
    for event in &outer {
        assert!(event.get("parent_exchange_id").is_none(), "{event}");
        assert_eq!(event["model"], outer[0]["model"]);
        assert!([VIRTUAL, DRIPPING].contains(&event["model"].as_str().unwrap()));
    }
    outer[1].clone()
}

/// Checks that `count` nested exchanges each have both events, and that all of
/// those name `parent`.
fn assert_nested(events: &[Value], parent: &Value, count: usize) {
    let nested: Vec<&Value> = events
        .iter()
        .filter(|event| event["dispatch_path"] == "raw_proxy")
        .collect();
    let [announced, ended] = ["effective_request", "terminal"].map(|phase| {
        nested
            .iter()
            .filter(|event| event["phase"] == phase)
            .map(|event| event["exchange_id"].as_str().unwrap())
            .collect::<std::collections::HashSet<&str>>()
    });
    assert_eq!(announced, ended, "{events:#?}");
    assert_eq!(announced.len(), count, "{events:#?}");
    assert_eq!(nested.len(), 2 * count, "{events:#?}");
    for event in nested {
        assert_eq!(&event["parent_exchange_id"], parent, "{event}");
        assert_ne!(&event["exchange_id"], parent);
    }
}

fn digest_of(message: Value) -> Option<String> {
    ExchangeOutputDigests::from_response_value(
        &json!({"choices": [{"index": 0, "message": message}]}),
    )
    .response
    .map(hex::encode)
}

fn http_body(reply: &str) -> &str {
    reply.split_once("\r\n\r\n").expect("a response head").1
}

#[tokio::test]
async fn every_nested_call_names_the_one_outer_exchange_on_success() {
    for stream in [false, true] {
        let harness = Harness::start("200 OK", true, 1, good_answer()).await;
        let body = chat("worker-a", stream);
        let reply = harness.post("/v1/chat/completions", "", &body).await;
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");

        let events = harness.settled(3).await;
        let outer = only_outer(&events);
        assert_nested(&events, &outer["exchange_id"], 2);
        assert_eq!(outer["status"], 200);
        assert!(outer.get("failure_class").is_none(), "{outer}");
        assert!(outer.get("serving_provenance").is_none(), "{outer}");
        assert_eq!(outer["usage"]["total_tokens"], 5, "{outer}");
        assert_eq!(
            outer["request_digest"].as_str(),
            request_body_digest(&body, None).as_deref()
        );
        // Recomputed from the bytes the client read, not from the plugin's.
        let expected = if stream {
            let mut content = String::new();
            for event in responses_sse_events(&reply) {
                content.push_str(
                    event["choices"][0]["delta"]["content"]
                        .as_str()
                        .unwrap_or(""),
                );
            }
            assert_eq!(content, "agreed");
            digest_of(json!({"role": "assistant", "content": content}))
        } else {
            ExchangeOutputDigests::from_response_body(http_body(&reply).as_bytes())
                .response
                .map(hex::encode)
        };
        assert!(expected.is_some());
        assert_eq!(outer["response_digest"].as_str(), expected.as_deref());
    }
}

#[tokio::test]
async fn every_nested_call_names_the_one_outer_exchange_on_failure() {
    for stream in [false, true] {
        let harness = Harness::start("500 Internal Server Error", true, 1, good_answer()).await;
        let reply = harness
            .post("/v1/chat/completions", "", &chat("worker-a", stream))
            .await;
        assert!(reply.starts_with("HTTP/1.1 502"), "{reply}");

        let events = harness.settled(3).await;
        let outer = only_outer(&events);
        assert_nested(&events, &outer["exchange_id"], 2);
        assert_eq!(outer["status"], 502);
        assert_eq!(outer["failure_class"], "upstream_error");
        assert!(outer["request_digest"].is_string());
        assert_eq!(outer["usage"]["total_tokens"], 5, "{outer}");
    }
}

/// The 200 head is already sent when this turn fails; the failure and the
/// usage the plugin reported are still stated.
#[tokio::test]
async fn a_turn_that_fails_after_its_head_was_sent_keeps_its_usage() {
    let harness = Harness::start("500 Internal Server Error", true, 1, good_answer()).await;
    let mut body = chat("worker-a", true);
    body["model"] = json!(DRIPPING);
    let reply = harness.post("/v1/chat/completions", "", &body).await;
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.contains("no worker answered"), "{reply}");

    let events = harness.settled(3).await;
    let outer = only_outer(&events);
    assert_nested(&events, &outer["exchange_id"], 2);
    assert_eq!(outer["status"], 200);
    assert_eq!(outer["failure_class"], "upstream_error");
    assert_eq!(outer["usage"]["total_tokens"], 5, "{outer}");
}

/// A plugin that answers 200 with an error envelope did not answer.
#[tokio::test]
async fn an_error_envelope_answered_with_200_is_classed_failed() {
    for stream in [false, true] {
        let error = json!({"error": {"message": "no quorum"}});
        let harness = Harness::start("200 OK", true, 1, error).await;
        harness
            .post("/v1/chat/completions", "", &chat("worker-a", stream))
            .await;
        let events = harness.settled(3).await;
        let outer = only_outer(&events);
        assert_nested(&events, &outer["exchange_id"], 2);
        assert_eq!(outer["failure_class"], "upstream_error", "{outer}");
    }
}

/// The host's own refusal of a virtual-model request is still one exchange,
/// and no model call hangs off it.
#[tokio::test]
async fn a_refused_request_has_both_events_and_no_nested_call() {
    let harness = Harness::start("200 OK", true, 1, good_answer()).await;
    let headers = format!("x-mesh-target: {}\r\n", "a".repeat(64));
    let reply = harness
        .post("/v1/chat/completions", &headers, &chat("worker-a", false))
        .await;
    assert!(reply.starts_with("HTTP/1.1 409"), "{reply}");
    let events = harness.settled(1).await;
    let outer = only_outer(&events);
    assert_nested(&events, &outer["exchange_id"], 0);
    assert_eq!(outer["status"], 409);
    assert_eq!(outer["failure_class"], "refused");
    assert!(outer.get("response_digest").is_none(), "{outer}");
}

/// The Responses API goes through the same intercept.
#[tokio::test]
async fn a_responses_request_is_one_outer_exchange() {
    for stream in [false, true] {
        let harness = Harness::start("200 OK", true, 1, good_answer()).await;
        let body = json!({"model": VIRTUAL, "input": "worker-a", "stream": stream});
        let reply = harness.post("/v1/responses", "", &body).await;
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        let events = harness.settled(3).await;
        let outer = only_outer(&events);
        assert_nested(&events, &outer["exchange_id"], 2);
        assert!(outer["response_digest"].is_string(), "{outer}");
    }
}

/// A good streamed Responses reply is digested from the events the client
/// read, and the digest is the one a chat client's copy of the answer has.
#[tokio::test]
async fn a_streamed_responses_reply_is_digested_as_the_client_received_it() {
    let mut answer = good_answer();
    answer["choices"][0]["message"]["reasoning_content"] = json!("because");
    answer["choices"][0]["message"]["tool_calls"] = json!([lookup_call()]);
    answer["choices"][0]["finish_reason"] = json!("tool_calls");
    let harness = Harness::start("200 OK", true, 1, answer).await;
    let reply = harness
        .post("/v1/responses", "", &responses_with_tools("lookup", true))
        .await;
    let events = responses_sse_events(&reply);
    let completed = &events.last().unwrap()["response"];
    assert_eq!(events.last().unwrap()["type"], "response.completed");
    let output = completed["output"].as_array().unwrap();
    let item = |kind: &str| output.iter().find(|item| item["type"] == kind).unwrap();
    let call = item("function_call");
    let message = json!({
        "role": "assistant",
        "content": item("message")["content"][0]["text"],
        "reasoning_content": item("reasoning")["content"][0]["text"],
        "tool_calls": [{"id": call["call_id"], "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]}}],
    });
    let expected = ExchangeOutputDigests::from_response_value(
        &json!({"choices": [{"index": 0, "message": message}]}),
    );

    let outer = only_outer(&harness.settled(3).await);
    assert_eq!(outer["status"], 200);
    assert!(outer.get("failure_class").is_none(), "{outer}");
    for (field, digest) in [
        ("response_digest", expected.response),
        ("tool_calls_digest", expected.tool_calls),
        ("reasoning_digest", expected.reasoning),
    ] {
        let digest = digest.map(hex::encode);
        assert!(digest.is_some(), "{field}");
        assert_eq!(outer[field].as_str(), digest.as_deref(), "{field}");
    }
}

/// The plugin answers 200 with a call to a tool the request did not allow. The
/// client is told the response failed and never sees the call.
#[tokio::test]
async fn a_responses_answer_the_host_rejects_is_classed_failed_without_digests() {
    for stream in [false, true] {
        let mut answer = good_answer();
        answer["choices"][0]["message"]["tool_calls"] = json!([lookup_call()]);
        answer["choices"][0]["finish_reason"] = json!("tool_calls");
        let harness = Harness::start("200 OK", true, 1, answer).await;
        let reply = harness
            .post("/v1/responses", "", &responses_with_tools("safe", stream))
            .await;
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        assert!(reply.contains("tool_choice_violation"), "{reply}");
        assert!(!reply.contains("call_lookup"), "{reply}");
        if stream {
            let events = responses_sse_events(&reply);
            assert_eq!(events.last().unwrap()["type"], "response.failed");
        }

        let events = harness.settled(3).await;
        let outer = only_outer(&events);
        assert_nested(&events, &outer["exchange_id"], 2);
        assert_eq!(outer["status"], 200);
        assert_eq!(outer["failure_class"], "upstream_error", "{outer}");
        assert_eq!(outer["usage"]["total_tokens"], 5, "{outer}");
        for digest in ["response_digest", "tool_calls_digest", "reasoning_digest"] {
            assert!(outer.get(digest).is_none(), "{outer}");
        }
    }
}

/// A stream's head says 200 whichever 2xx the plugin answered with; a buffered
/// reply carries the plugin's own status.
#[tokio::test]
async fn the_status_is_the_one_the_client_received() {
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        for (stream, status) in [(false, 201), (true, 200)] {
            let mut answer = good_answer();
            answer["test_status"] = json!(201);
            let harness = Harness::start("200 OK", true, 1, answer).await;
            let mut body = chat("worker-a", stream);
            body["max_tokens"] = json!(32);
            if path == "/v1/responses" {
                body = json!({"model": VIRTUAL, "input": "worker-a", "stream": stream});
            }
            let reply = harness.post(path, "", &body).await;
            assert!(reply.starts_with(&format!("HTTP/1.1 {status}")), "{reply}");
            let outer = only_outer(&harness.settled(3).await);
            assert_eq!(outer["status"], status, "{path} {outer}");
            assert!(outer.get("failure_class").is_none(), "{outer}");
        }
    }
}

/// A Responses WebSocket client that leaves mid-turn has its turn aborted. The
/// exchange still ends, once.
#[tokio::test]
async fn a_turn_aborted_by_a_disconnect_ends_as_dropped() {
    use futures_util::SinkExt as _;
    use tokio_tungstenite::tungstenite::Message;

    // The turn waits for a second one that never comes.
    let harness = Harness::start("200 OK", true, 2, good_answer()).await;
    let url = format!("ws://{}/v1/responses", harness.address);
    let (mut socket, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    let create = json!({"type": "response.create", "model": VIRTUAL, "store": false,
                        "input": "worker-a"});
    socket
        .send(Message::Text(create.to_string().into()))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(20), async {
        while harness.events.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the turn is announced");
    drop(socket);

    let outer = only_outer(&harness.settled(1).await);
    assert_eq!(outer["failure_class"], "dropped", "{outer}");
    assert!(outer["request_digest"].is_string());
    assert!(outer.get("response_digest").is_none(), "{outer}");
}

/// Two turns of one plugin run at the same time, each asking its own worker.
#[tokio::test]
async fn concurrent_turns_keep_their_own_nested_calls() {
    let harness = Harness::start("200 OK", true, 2, good_answer()).await;
    let bodies = WORKERS.map(|worker| chat(worker, false));
    let (first, second) = tokio::join!(
        harness.post("/v1/chat/completions", "", &bodies[0]),
        harness.post("/v1/chat/completions", "", &bodies[1]),
    );
    assert!(first.starts_with("HTTP/1.1 200"), "{first}");
    assert!(second.starts_with("HTTP/1.1 200"), "{second}");

    let events = harness.settled(6).await;
    for (worker, body) in WORKERS.iter().zip(&bodies) {
        let digest = request_body_digest(body, None).unwrap();
        let outer = events
            .iter()
            .find(|event| event["request_digest"] == digest.as_str())
            .expect("the turn's outer terminal");
        let nested: Vec<Value> = events
            .iter()
            .filter(|event| event["model"] == *worker)
            .cloned()
            .collect();
        assert_nested(&nested, &outer["exchange_id"], 2);
    }
}

/// A client cannot put its own request under another exchange, whatever it
/// sends, nor set the parent the host gives a virtual model's calls.
#[tokio::test]
async fn a_client_cannot_name_a_parent() {
    let harness = Harness::start("200 OK", true, 1, good_answer()).await;
    let forged = "11111111-2222-4333-8444-555555555555";
    let headers = format!(
        "x-parent-exchange-id: {forged}\r\nx-mesh-parent-exchange-id: {forged}\r\nparent_exchange_id: {forged}\r\nx-request-id: {forged}\r\n"
    );
    let with_field = |mut body: Value| {
        body["parent_exchange_id"] = json!(forged);
        body
    };
    let direct = json!({"model": "worker-a", "messages": [{"role": "user", "content": "hi"}]});
    harness
        .post("/v1/chat/completions", &headers, &with_field(direct))
        .await;
    let events = harness.settled(1).await;
    assert_eq!(events.len(), 2, "{events:#?}");
    for event in &events {
        assert!(event.get("parent_exchange_id").is_none(), "{event}");
    }

    harness.events.lock().unwrap().clear();
    harness
        .post(
            "/v1/chat/completions",
            &headers,
            &with_field(chat("worker-a", false)),
        )
        .await;
    let events = harness.settled(3).await;
    assert_nested(&events, &only_outer(&events)["exchange_id"], 2);
}

/// With no subscriber nothing is published, and a nested call is told of no
/// parent exchange. The turn is on record all the same, for its nonce.
#[tokio::test]
async fn nothing_is_published_without_a_subscriber() {
    let harness = Harness::start("200 OK", false, 1, good_answer()).await;
    let reply = harness
        .post("/v1/chat/completions", "", &chat("worker-a", false))
        .await;
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert_eq!(harness.manager.nested_exchanges().recorded(), 1);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(harness.events.lock().unwrap().is_empty());
}

/// A plugin's own calls belong to the request it answers, so they carry its
/// nonce, and say who minted it, whether or not anyone reads the events.
#[tokio::test]
async fn every_nested_call_carries_the_outer_requests_nonce() {
    const NONCE: &str = "11111111-1111-4111-8111-111111111111";
    let carried = |head: &str| {
        ["x-capsule-client-nonce", "x-capsule-nonce-origin"].map(|name| {
            head.lines()
                .take_while(|line| !line.is_empty())
                .filter_map(|line| line.split_once(':'))
                .filter(|(header, _)| header.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.trim().to_owned())
                .collect::<Vec<_>>()
        })
    };
    for subscribed in [true, false] {
        for sent in [Some(NONCE), None] {
            let harness = Harness::start("200 OK", subscribed, 1, good_answer()).await;
            let headers = sent.map_or(String::new(), |nonce| {
                format!("x-capsule-client-nonce: {nonce}\r\n")
            });
            let reply = harness
                .post("/v1/chat/completions", &headers, &chat("worker-a", false))
                .await;
            assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
            let outer = carried(&reply);
            assert_eq!(outer[0].len(), 1, "{reply}");
            assert!(sent.is_none_or(|nonce| outer[0] == [nonce]), "{reply}");
            assert_eq!(outer[1].is_empty(), sent.is_some(), "{reply}");
            let asked = harness.asked.lock().unwrap();
            assert_eq!(asked.len(), 2);
            for request in asked.iter() {
                assert_eq!(carried(request), outer, "{request}");
            }
        }
    }
}
