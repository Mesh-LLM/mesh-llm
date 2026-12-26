//! A plugin's OpenAI endpoint is a native target over the real plugin protocol:
//! listed, sized and answered in process and over a real mesh link, like a
//! native backend.
use super::*;
use crate::plugin::{
    InProcessPlugins, PluginHostMode, PluginManager, ResolvedPlugins, in_process_builtin_spec,
};
use mesh_llm_plugin::{PluginMetadata, PluginRuntime, SimplePlugin};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const MODEL: &str = "plugin-model";

/// A minimal OpenAI server: a listing with context, and a chat that answers in
/// one response or two streamed chunks. Records each chat body.
async fn spawn_upstream() -> (String, Arc<std::sync::Mutex<Vec<serde_json::Value>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}/v1", listener.local_addr().unwrap());
    let bodies: Arc<std::sync::Mutex<Vec<serde_json::Value>>> = Default::default();
    let seen = bodies.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let seen = seen.clone();
            tokio::spawn(async move {
                let mut request = Vec::new();
                let mut buf = [0u8; 8192];
                let (head, body) = loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    request.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&request).to_string();
                    let Some((head, body)) = text.split_once("\r\n\r\n") else {
                        continue;
                    };
                    let length = head
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if body.len() >= length {
                        break (head.to_string(), body.to_string());
                    }
                };
                let (content_type, payload) = if head.starts_with("GET /v1/models") {
                    (
                        "application/json",
                        format!(r#"{{"data":[{{"id":"{MODEL}","context_length":32768}}]}}"#),
                    )
                } else {
                    let body: serde_json::Value = serde_json::from_str(&body).unwrap();
                    let streaming = body["stream"] == true;
                    seen.lock().unwrap().push(body);
                    if streaming {
                        let chunk = |text: &str| {
                            format!(
                                "data: {{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"{MODEL}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}},\"finish_reason\":null}}]}}\n\n"
                            )
                        };
                        (
                            "text/event-stream",
                            format!("{}{}data: [DONE]\n\n", chunk("hel"), chunk("lo")),
                        )
                    } else {
                        (
                            "application/json",
                            format!(
                                r#"{{"id":"c","object":"chat.completion","created":0,"model":"{MODEL}","choices":[{{"index":0,"message":{{"role":"assistant","content":"hello"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}}}"#
                            ),
                        )
                    }
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    (address, bodies)
}

async fn plugin_node(address: String) -> Node {
    let node = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    let runner: crate::plugin::InProcessPluginRunner = Arc::new(move |stream| {
        let manifest = mesh_llm_plugin::plugin_manifest()
            .item(mesh_llm_plugin::openai_http_inference_endpoint(
                "upstream",
                address.clone(),
            ))
            .build();
        let plugin = SimplePlugin::new(
            PluginMetadata::new(
                "engine",
                "1.0.0",
                mesh_llm_plugin::plugin_server_info(
                    "engine",
                    "1.0.0",
                    "Engine",
                    "Serves a model",
                    None::<String>,
                ),
            )
            .with_manifest(manifest),
        );
        Box::pin(PluginRuntime::run_with_stream(plugin, stream))
    });
    let mut spec = in_process_builtin_spec("engine");
    spec.startup.optional = false;
    let (mesh_tx, _mesh_rx) = tokio::sync::mpsc::channel(16);
    let manager = PluginManager::start_with_in_process(
        &ResolvedPlugins {
            externals: vec![spec],
            inactive: Vec::new(),
        },
        PluginHostMode {
            mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
        },
        mesh_tx,
        InProcessPlugins::default().with("engine", runner),
    )
    .await
    .unwrap();
    *node.plugin_manager.lock().await = Some(manager);
    node
}

fn call(provider: &Node, stream: bool) -> NativeChatRequest {
    NativeChatRequest {
        target: ModelTarget {
            provider_node_id: provider.id().to_string(),
            serving_id: MODEL.into(),
        },
        request: serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        }))
        .unwrap(),
    }
}

async fn streamed_text(node: &Node, provider: &Node) -> String {
    let mut stream = node
        .native_chat_completion_stream(call(provider, true))
        .await
        .unwrap();
    let mut text = String::new();
    while let Some(chunk) = stream.next_chunk().await {
        let chunk = chunk.unwrap();
        text.push_str(
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .unwrap_or(""),
        );
    }
    text
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plugin_endpoint_model_is_a_native_target_locally_and_over_real_mesh() {
    let (address, bodies) = spawn_upstream().await;
    let provider = plugin_node(address).await;

    let models = provider.native_models().await.unwrap();
    let local = models
        .iter()
        .find(|model| model.target.serving_id == MODEL)
        .expect("plugin model is listed");
    assert_eq!(local.target.provider_node_id, provider.id().to_string());
    let capacity = provider.plugin_capacity(MODEL).expect("capacity observed");
    assert_eq!(capacity.execution_lanes, 1);
    assert_eq!(capacity.context_tokens_per_lane, 32768);

    let response = provider
        .native_chat_completion(call(&provider, false))
        .await
        .unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "hello");
    assert_eq!(streamed_text(&provider, &provider).await, "hello");
    // The request reaches the plugin under the exact serving ID.
    assert!(bodies.lock().unwrap().iter().all(|b| b["model"] == MODEL));

    let client = Node::new_for_tests(NodeRole::Host { http_port: 9 })
        .await
        .unwrap();
    client.start_accepting();
    provider.start_accepting();
    for node in [client.clone(), provider.clone()] {
        tokio::spawn(async move { node.accept_loop().await });
    }
    client
        .connect_to_peer(provider.endpoint_addr_for_advertisement())
        .await
        .unwrap();
    let response = client
        .native_chat_completion(call(&provider, false))
        .await
        .unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "hello");
    assert_eq!(streamed_text(&client, &provider).await, "hello");
    assert_eq!(bodies.lock().unwrap().len(), 4);

    client.endpoint.close().await;
    provider.endpoint.close().await;
}
