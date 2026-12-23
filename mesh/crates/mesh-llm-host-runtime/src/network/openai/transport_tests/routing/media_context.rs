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

/// Adds a peer that serves `model`, with vision and `context_length` tokens.
async fn insert_vision_peer(
    node: &mesh::Node,
    model: &str,
    context_length: u32,
) -> iroh::EndpointId {
    let peer_id = iroh::EndpointId::from(iroh::SecretKey::generate().public());
    let mut peer = test_peer_serving_model(peer_id, model);
    peer.served_model_descriptors = vec![mesh::ServedModelDescriptor {
        capabilities_known: true,
        capabilities: crate::models::ModelCapabilities {
            multimodal: true,
            vision: crate::models::CapabilityLevel::Supported,
            ..Default::default()
        },
        ..local_gguf_descriptor(model)
    }];
    peer.served_model_runtime = vec![mesh::ModelRuntimeDescriptor {
        model_name: model.to_owned(),
        identity_hash: None,
        context_length: Some(context_length),
        ready: true,
    }];
    node.insert_test_peer(peer).await;
    peer_id
}

/// `images` inline images of 200 KB each, after a line of text.
fn describe_images(images: usize) -> serde_json::Value {
    let url = format!("data:image/jpeg;base64,{}", "A".repeat(200_000));
    let image = serde_json::json!({"type": "image_url", "image_url": {"url": url}});
    let mut content = vec![serde_json::json!({"type": "text", "text": "describe"})];
    content.extend(vec![image; images]);
    content.into()
}

#[tokio::test]
async fn inline_image_keeps_a_remote_host_for_named_and_automatic_models() -> Result<()> {
    let node = test_node_with_remote_models(&[]).await;
    let peer_id = insert_vision_peer(&node, MODEL, 8_192).await;
    let affinity = AffinityRouter::new();

    for model in [MODEL, "auto", "mesh"] {
        // Three images may take more than 8,192 tokens, but no host has more.
        for images in [1, 3] {
            let mut request = chat_request(model, describe_images(images)).await;
            let plan = build_mesh_request_plan(&node, &mut request, false, &affinity)
                .await
                .map_err(|_| anyhow::anyhow!("{model}: the image request should resolve"))?;
            assert_eq!(plan.effective_model.as_deref(), Some(MODEL), "{model}");
            assert_eq!(plan.target_hosts, vec![peer_id], "{model}");
        }
    }

    let mut text = chat_request(MODEL, describe_images(1).to_string().into()).await;
    let plan = build_mesh_request_plan(&node, &mut text, false, &affinity)
        .await
        .map_err(|_| anyhow::anyhow!("the text request should resolve"))?;
    assert!(
        plan.target_hosts.is_empty(),
        "the same bytes sent as text do not fit"
    );
    Ok(())
}

#[tokio::test]
async fn automatic_routing_picks_a_model_with_room_for_the_images() -> Result<()> {
    const LARGE: &str = "large-vision-model";
    let node = test_node_with_remote_models(&[]).await;
    insert_vision_peer(&node, MODEL, 8_192).await;
    insert_vision_peer(&node, LARGE, 131_072).await;

    // The pick between ready models is random.
    for _ in 0..16 {
        let mut request = chat_request("auto", describe_images(3)).await;
        let plan = build_mesh_request_plan(&node, &mut request, false, &AffinityRouter::new())
            .await
            .map_err(|_| anyhow::anyhow!("the image request should resolve"))?;
        assert_eq!(plan.effective_model.as_deref(), Some(LARGE));
    }
    Ok(())
}
