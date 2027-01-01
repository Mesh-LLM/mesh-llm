#[tokio::test]
async fn test_api_status_excludes_mesh_models_and_models_endpoint_serves_them() {
    let state = build_test_mesh_api().await;
    let (status_addr, status_handle) = spawn_management_test_server(state.clone()).await;
    let status_response = send_management_request(
        status_addr,
        "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n".into(),
    )
    .await;
    assert!(status_response.starts_with("HTTP/1.1 200"));
    let status_body = json_body(&status_response);
    assert!(status_body.get("mesh_models").is_none());
    status_handle.abort();

    let (models_addr, models_handle) = spawn_management_test_server(state).await;
    let models_response = send_management_request(
        models_addr,
        "GET /api/models HTTP/1.1\r\nHost: localhost\r\n\r\n".into(),
    )
    .await;
    assert!(models_response.starts_with("HTTP/1.1 200"));
    let models_body = json_body(&models_response);
    assert!(models_body.get("mesh_models").is_some());

    models_handle.abort();
}

fn gguf_catalog_peer(seed: u8, artifact: &str) -> mesh::PeerInfo {
    let runtime = "org/model:Q4_K_M";
    let mut peer = make_test_peer(
        seed,
        mesh::NodeRole::Host { http_port: 9337 },
        vec![runtime],
        vec![runtime],
        true,
    );
    peer.served_model_descriptors
        .push(mesh::ServedModelDescriptor {
            identity: mesh::ServedModelIdentity {
                model_name: runtime.into(),
                source_kind: mesh::ModelSourceKind::HuggingFace,
                repository: Some("org/model".into()),
                artifact: Some(artifact.into()),
                ..Default::default()
            },
            ..Default::default()
        });
    peer
}

#[tokio::test]
async fn console_catalog_shows_one_warm_model_for_a_peer_serving_a_gguf_filename() {
    let state = build_test_mesh_api().await;
    let node = state.inner.lock().await.node.clone();
    let mut peer = gguf_catalog_peer(1, "x-Q4_K_M.gguf");
    peer.available_model_sizes
        .insert("org/model:Q4_K_M".into(), 3_000_000_000);
    node.insert_test_peer(peer).await;

    let response = request_management_json(state, "/api/models").await;
    let models = response["mesh_models"].as_array().unwrap();
    assert_eq!(models.len(), 1);
    let model = &models[0];
    assert_eq!(model["name"], "org/model:x-Q4_K_M.gguf");
    assert_eq!(model["quant_alias"], "org/model:Q4_K_M");
    assert_eq!(model["status"], "warm");
    assert_eq!(model["node_count"], 1);
    assert_eq!(model["source_file"], "x-Q4_K_M.gguf");
    assert_eq!(model["size_gb"], 3.0);
}

#[tokio::test]
async fn console_catalog_keeps_distinct_files_with_the_same_quant_separate() {
    let state = build_test_mesh_api().await;
    let node = state.inner.lock().await.node.clone();
    let files = [(1, "base-Q4_K_M.gguf"), (2, "instruct-Q4_K_M.gguf")];
    for (seed, file) in files {
        let mut peer = gguf_catalog_peer(seed, file);
        peer.available_model_metadata
            .push(crate::proto::node::CompactModelMetadata {
                model_key: "org/model:Q4_K_M".into(),
                context_length: u32::from(seed) * 4096,
                ..Default::default()
            });
        node.insert_test_peer(peer).await;
    }

    let models = state.mesh_models().await;
    assert_eq!(models.len(), 2);
    for (seed, file) in files {
        let name = format!("org/model:{file}");
        let model = models.iter().find(|m| m.name == name).unwrap();
        assert_eq!(model.status, "warm");
        assert_eq!(model.node_count, 1);
        assert_eq!(model.source_file.as_deref(), Some(file));
        assert_eq!(model.context_length, Some(u32::from(seed) * 4096));
    }
}

#[tokio::test]
async fn console_catalog_keeps_the_served_quant_for_replicas_and_unrelated_cold_models() {
    let state = build_test_mesh_api().await;
    let node = state.inner.lock().await.node.clone();
    let mut peer = gguf_catalog_peer(1, "x-Q4_K_M.gguf");
    peer.available_models.push("org/model@v2:Q4_K_M".into());
    node.insert_test_peer(peer).await;
    node.insert_test_peer(gguf_catalog_peer(2, "Q4_K_M")).await;

    let models = state.mesh_models().await;
    assert_eq!(models.len(), 2);
    let warm = models.iter().find(|m| m.status == "warm").unwrap();
    assert_eq!(warm.name, "org/model:Q4_K_M");
    assert_eq!(warm.node_count, 2);
    let cold = models.iter().find(|m| m.status == "cold").unwrap();
    assert_eq!(cold.name, "org/model@v2:Q4_K_M");
    assert_eq!(cold.node_count, 0);
}

#[tokio::test]
#[serial]
async fn test_api_search_catalog_returns_canonical_model_refs() {
    let _catalog_guard = crate::models::remote_catalog::set_catalog_entries_for_test(vec![
        qwen_coder_remote_catalog_entry(),
    ]);
    let state = build_test_mesh_api().await;
    let (addr, handle) = spawn_management_test_server(state).await;

    let response = send_management_request(
            addr,
            "GET /api/search?q=Qwen3-Coder-Next&catalog=true&artifact=gguf&limit=5&sort=trending HTTP/1.1\r\nHost: localhost\r\n\r\n".into(),
        )
        .await;

    assert!(response.starts_with("HTTP/1.1 200"));
    let payload = json_body(&response);
    assert_eq!(payload["source"], json!("catalog"));
    assert_eq!(payload["filter"], json!("gguf"));
    assert_eq!(payload["sort"], json!("trending"));
    assert!(payload.get("machine").is_some());
    let results = payload["results"].as_array().cloned().unwrap_or_default();
    assert!(
        !results.is_empty(),
        "expected at least one catalog result for Qwen3-Coder-Next"
    );
    let catalog_ref = qwen_coder_remote_catalog_ref();
    let hit = results
        .into_iter()
        .find(|entry| entry["ref"] == json!(catalog_ref))
        .expect("canonical catalog model ref present");
    assert_eq!(hit["repo_id"], json!("Qwen/Qwen3-Coder-Next-GGUF"));
    assert_eq!(hit["type"], json!("gguf"));
    assert_eq!(
        hit["show"],
        json!(format!("mesh-llm models show {catalog_ref}"))
    );

    handle.abort();
}

#[tokio::test]
#[serial]
async fn test_api_search_caps_limit_and_uses_canonical_parameter_sort_name() {
    let _catalog_guard =
        crate::models::remote_catalog::set_catalog_entries_for_test(qwen_coder_catalog_entries(60));
    let uncapped_matches = crate::models::search_catalog_models("Qwen3-Coder-Next").unwrap();
    assert!(
        uncapped_matches.len() > 50,
        "test catalog must contain more matches than the API cap"
    );
    let state = build_test_mesh_api().await;
    let (addr, handle) = spawn_management_test_server(state).await;

    let response = send_management_request(
            addr,
            "GET /api/search?q=Qwen3-Coder-Next&catalog=true&artifact=gguf&limit=999&sort=parameters-desc HTTP/1.1\r\nHost: localhost\r\n\r\n".into(),
        )
        .await;

    assert!(response.starts_with("HTTP/1.1 200"));
    let payload = json_body(&response);
    assert_eq!(payload["sort"], json!("parameters-desc"));
    let results = payload["results"].as_array().cloned().unwrap_or_default();
    assert_eq!(results.len(), 50);

    handle.abort();
}

fn qwen_coder_catalog_entries(count: usize) -> Vec<crate::models::remote_catalog::CatalogEntry> {
    (0..count)
        .map(|index| {
            let mut entry = qwen_coder_remote_catalog_entry();
            entry.source_repo = format!("Qwen/Qwen3-Coder-Next-GGUF-{index:03}");
            let mut variant = entry.variants.remove("Qwen3-Coder-Next-Q4_K_M").unwrap();
            variant.source.repo.clone_from(&entry.source_repo);
            variant.source.file = Some(format!("Qwen3-Coder-Next-Q4_K_M-{index:03}.gguf"));
            variant.curated.name = format!("Qwen3-Coder-Next-Q4_K_M-{index:03}");
            entry.variants.insert(variant.curated.name.clone(), variant);
            entry
        })
        .collect()
}

#[tokio::test]
async fn test_api_search_requires_q_query_parameter() {
    let state = build_test_mesh_api().await;
    let (addr, handle) = spawn_management_test_server(state).await;

    let response = send_management_request(
        addr,
        "GET /api/search?catalog=true HTTP/1.1\r\nHost: localhost\r\n\r\n".into(),
    )
    .await;

    assert!(response.starts_with("HTTP/1.1 400"));
    let payload = json_body(&response);
    assert_eq!(
        payload["error"],
        json!("Missing required 'q' query parameter")
    );

    handle.abort();
}

#[tokio::test]
async fn test_api_search_rejects_invalid_sort_value() {
    let state = build_test_mesh_api().await;
    let (addr, handle) = spawn_management_test_server(state).await;

    let response = send_management_request(
        addr,
        "GET /api/search?q=qwen&sort=random HTTP/1.1\r\nHost: localhost\r\n\r\n".into(),
    )
    .await;

    assert!(response.starts_with("HTTP/1.1 400"));
    let payload = json_body(&response);
    assert_eq!(
        payload["error"],
        json!(
            "Invalid 'sort' value 'random'. Expected one of: trending, downloads, likes, created, updated, parameters-desc, parameters-asc"
        )
    );

    handle.abort();
}
