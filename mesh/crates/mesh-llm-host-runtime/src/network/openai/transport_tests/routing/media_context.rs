use super::*;

const MODEL: &str = "vision-model";

async fn chat_request(model: &str, content: serde_json::Value) -> BufferedHttpRequest {
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": content}],
    })
    .to_string();
    let raw = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let (mut client, mut server) = tokio::io::duplex(raw.len());
    client.write_all(raw.as_bytes()).await.unwrap();
    let mut request = read_http_request(&mut server).await.unwrap();
    request.trust = crate::network::request_trust::RequestTrust::UNRESTRICTED;
    request
}

/// A node whose only peer serves `MODEL`, with vision and 8,192 tokens.
async fn node_with_an_8k_vision_peer() -> (mesh::Node, iroh::EndpointId) {
    let peer_id = iroh::EndpointId::from(iroh::SecretKey::generate().public());
    let node = test_node_with_remote_models(&[(MODEL, peer_id)]).await;
    let mut peer = test_peer_serving_model(peer_id, MODEL);
    peer.served_model_descriptors = vec![mesh::ServedModelDescriptor {
        capabilities_known: true,
        capabilities: crate::models::ModelCapabilities {
            multimodal: true,
            vision: crate::models::CapabilityLevel::Supported,
            ..Default::default()
        },
        ..local_gguf_descriptor(MODEL)
    }];
    peer.served_model_runtime = vec![mesh::ModelRuntimeDescriptor {
        model_name: MODEL.to_owned(),
        identity_hash: None,
        context_length: Some(8_192),
        ready: true,
    }];
    node.insert_test_peer(peer).await;
    (node, peer_id)
}

#[tokio::test]
async fn inline_image_keeps_a_remote_host_for_named_and_automatic_models() -> Result<()> {
    let (node, peer_id) = node_with_an_8k_vision_peer().await;
    let affinity = AffinityRouter::new();
    let url = format!("data:image/jpeg;base64,{}", "A".repeat(200_000));

    for model in [MODEL, "auto", "mesh"] {
        let content = serde_json::json!([
            {"type": "text", "text": "describe this image"},
            {"type": "image_url", "image_url": {"url": url}},
        ]);
        let mut request = chat_request(model, content).await;
        let plan = build_mesh_request_plan(&node, &mut request, false, &affinity)
            .await
            .map_err(|_| anyhow::anyhow!("{model}: the image request should resolve"))?;
        assert_eq!(plan.effective_model.as_deref(), Some(MODEL), "{model}");
        assert_eq!(plan.target_hosts, vec![peer_id], "{model}");
    }

    let mut text = chat_request(MODEL, serde_json::json!(url)).await;
    let plan = build_mesh_request_plan(&node, &mut text, false, &affinity)
        .await
        .map_err(|_| anyhow::anyhow!("the text request should resolve"))?;
    assert!(
        plan.target_hosts.is_empty(),
        "the same bytes sent as text do not fit"
    );
    Ok(())
}
