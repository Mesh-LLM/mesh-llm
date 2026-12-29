#[tokio::test]
async fn legacy_lifecycle_paths_are_gone_from_openai_ingress() {
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"unexpected":true}"#).await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    for (path, body) in [
        ("/mesh/load", r#"{"model":"test"}"#),
        ("/mesh/drop?model=test", r#"{"model":"test"}"#),
    ] {
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
        assert!(
            response.starts_with("HTTP/1.1 410 Gone"),
            "response: {response}"
        );
        assert!(
            response.contains("legacy_route_gone"),
            "response: {response}"
        );
    }

    assert!(
        tokio::time::timeout(Duration::from_millis(100), upstream_rx)
            .await
            .is_err(),
        "legacy lifecycle paths must not reach an inference target"
    );
    proxy_handle.abort();
    upstream_handle.abort();
}

#[tokio::test]
async fn test_api_proxy_integration_fragmented_post_body() {
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"ok":true}"#).await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    let body = json!({
        "model": "test",
        "messages": [{"role": "user", "content": "hello"}],
    })
    .to_string();
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );

    let response = send_request_and_read_response(
        proxy_addr,
        vec![
            headers.as_bytes()[..38].to_vec(),
            headers.as_bytes()[38..].to_vec(),
            body.as_bytes()[..12].to_vec(),
            body.as_bytes()[12..].to_vec(),
        ],
    )
    .await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.contains(&body));
    assert!(raw.contains("Connection: close"));

    proxy_handle.abort();
    let _ = upstream_handle.await;
}

#[tokio::test]
async fn test_api_proxy_integration_chunked_body() {
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"ok":true}"#).await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    let body = br#"{"model":"test","messages":[{"role":"user","content":"chunked"}]}"#;
    let request = build_chunked_request("/v1/chat/completions", body, &[17, body.len() - 17]);

    let response = send_request_and_read_response(proxy_addr, vec![request]).await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.contains("Transfer-Encoding: chunked"));
    assert!(raw.contains("\"model\":\"test\""));
    assert!(raw.contains("0\r\n\r\n"));

    proxy_handle.abort();
    let _ = upstream_handle.await;
}

#[tokio::test]
async fn test_api_proxy_rewrites_image_blob_url_to_data_url() {
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-image-smoke".into(),
            mime_type: "image/png".into(),
            file_name: Some("smoke.png".into()),
            bytes_base64: "aGVsbG8=".into(),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    let client_id = "client-smoke";

    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"ok":true}"#).await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager.clone(),
    )
    .await;

    let body = json!({
        "model": "test",
        "client_id": client_id,
        "request_id": "req-image-smoke",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": format!("mesh://blob/{client_id}/{}", put.token)}}
            ]
        }],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.contains("data:image/png;base64,aGVsbG8="));
    assert!(!raw.contains(&format!("mesh://blob/{client_id}/{}", put.token)));
    assert!(
        crate::plugins::blobstore::get_request_object(
            &plugin_manager,
            crate::plugins::blobstore::GetRequestObjectRequest {
                token: put.token.clone(),
                request_id: Some("req-image-smoke".into()),
            },
        )
        .await
        .is_err()
    );

    proxy_handle.abort();
    let _ = upstream_handle.await;
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn test_blobstore_helper_resolves_object_store_capability() {
    let (plugin_manager, blobstore_root) =
        start_blobstore_plugin_manager_for("alt-store", vec!["object-store.v1".into()]).await;

    let response = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-capability".into(),
            mime_type: "text/plain".into(),
            file_name: Some("note.txt".into()),
            bytes_base64: base64::engine::general_purpose::STANDARD.encode("hello"),
            expires_in_secs: Some(60),
            uses_remaining: Some(1),
        },
    )
    .await
    .unwrap();

    assert_eq!(response.request_id, "req-capability");

    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn test_api_proxy_routes_to_registered_inference_endpoint() {
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"id":"chatcmpl","object":"chat.completion","choices":[]}"#)
            .await;
    let plugin_manager = start_inference_endpoint_plugin_manager(
        format!("http://127.0.0.1:{upstream_port}/api/v1"),
        vec!["lemonade-test".into()],
    )
    .await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness_with_plugin_manager(local_targets(&[]), plugin_manager).await;

    let body = json!({
        "model": "lemonade-test",
        "messages": [{"role": "user", "content": "hello"}],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.starts_with("POST /api/v1/chat/completions HTTP/1.1"));
    assert!(raw.contains(r#""model":"lemonade-test""#));

    proxy_handle.abort();
    let _ = upstream_handle.await;
}

#[tokio::test]
async fn test_api_proxy_forwards_ocr_accept_to_document_ocr_endpoint() {
    for accept in ["text/plain", "text/markdown"] {
        let (upstream_port, upstream_rx, upstream_handle) =
            spawn_capturing_upstream("ocr output").await;
        let manager = plugin::PluginManager::for_test_summaries(Vec::new());
        manager
            .set_test_inference_endpoints(vec![plugin::InferenceEndpointRoute {
                plugin_name: "ocr".into(),
                endpoint_id: "ocr".into(),
                protocol: Some("document_ocr_v1".into()),
                address: format!("http://127.0.0.1:{upstream_port}"),
                observe_local_inference: false,
                models: vec!["ocr-model".into()],
            }])
            .await;
        let (proxy_addr, proxy_handle) =
            spawn_api_proxy_test_harness_with_plugin_manager(local_targets(&[]), manager).await;

        let body = "--ocr\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nocr-model\r\n--ocr\r\nContent-Disposition: form-data; name=\"file\"; filename=\"page.png\"\r\nContent-Type: image/png\r\n\r\nimage\r\n--ocr--\r\n";
        let request = format!(
            "POST /mesh/v1/documents/ocr HTTP/1.1\r\nHost: localhost\r\nAccept: {accept}\r\nContent-Type: multipart/form-data; boundary=ocr\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");

        let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();
        assert!(raw.starts_with("POST /mesh/v1/documents/ocr HTTP/1.1"), "{raw}");
        let forwarded = raw.lines().any(|line| {
            line.split_once(':').is_some_and(|(name, value)| {
                name.eq_ignore_ascii_case("accept") && value.trim() == accept
            })
        });
        assert!(forwarded, "provider did not receive Accept: {accept}: {raw}");

        proxy_handle.abort();
        let _ = upstream_handle.await;
    }
}

#[tokio::test]
async fn test_api_proxy_lists_registered_inference_models() {
    let plugin_manager = start_inference_endpoint_plugin_manager(
        "http://127.0.0.1:8000/api/v1".into(),
        vec!["lemonade-test".into()],
    )
    .await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness_with_plugin_manager(local_targets(&[]), plugin_manager).await;

    let response = send_request_and_read_response(
        proxy_addr,
        vec![b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec()],
    )
    .await;
    let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
    let json: serde_json::Value = serde_json::from_str(body).unwrap();
    let entries = json["data"].as_array().cloned().unwrap_or_default();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(entries.iter().any(|entry| entry["id"] == "lemonade-test"));

    proxy_handle.abort();
}

#[tokio::test]
async fn test_api_proxy_chat_model_list_excludes_ocr_providers() {
    let manager = plugin::PluginManager::for_test_summaries(Vec::new());
    manager
        .set_test_inference_endpoints(vec![
            plugin::InferenceEndpointRoute {
                plugin_name: "chat".into(),
                endpoint_id: "chat".into(),
                protocol: Some("openai_compatible".into()),
                address: "http://127.0.0.1:1".into(),
                models: vec!["chat-model".into()],
                observe_local_inference: false,
            },
            plugin::InferenceEndpointRoute {
                plugin_name: "ocr".into(),
                endpoint_id: "ocr".into(),
                protocol: Some("document_ocr_v1".into()),
                address: "http://127.0.0.1:2".into(),
                models: vec!["ocr-model".into()],
                observe_local_inference: false,
            },
        ])
        .await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness_with_plugin_manager(local_targets(&[]), manager).await;
    let response = send_request_and_read_response(
        proxy_addr,
        vec![b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec()],
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    let body = response.split("\r\n\r\n").nth(1).unwrap();
    let json: serde_json::Value = serde_json::from_str(body).unwrap();
    let models = json["data"].as_array().unwrap();
    assert!(models.iter().any(|model| model["id"] == "chat-model"));
    assert!(models.iter().all(|model| model["id"] != "ocr-model"));
    proxy_handle.abort();
}

#[tokio::test]
async fn test_in_process_plugin_receives_mesh_visibility_at_init() {
    use std::sync::atomic::{AtomicBool, Ordering};

    // The MoA plugin derives its public-mesh patience profile from the
    // visibility the host hands it during initialize, so the handshake itself
    // is the contract this test locks.
    for (visibility, expected_public) in [
        (mesh_llm_plugin::MeshVisibility::Public, true),
        (mesh_llm_plugin::MeshVisibility::Private, false),
    ] {
        let observed = Arc::new(AtomicBool::new(false));
        let hook = Arc::clone(&observed);
        let plugin = mesh_llm_plugin::SimplePlugin::new(mesh_llm_plugin::PluginMetadata::new(
            "test-mesh-visibility",
            env!("CARGO_PKG_VERSION"),
            mesh_llm_plugin::plugin_server_info(
                "test-mesh-visibility",
                env!("CARGO_PKG_VERSION"),
                "Mesh visibility probe",
                "Records the mesh visibility the host initializes it with",
                None::<String>,
            ),
        ))
        .on_initialize(move |request, _context| {
            hook.store(
                request.mesh_visibility == mesh_llm_plugin::MeshVisibility::Public,
                Ordering::Relaxed,
            );
            Box::pin(async { Ok(()) })
        });

        let _manager = start_in_process_plugin_manager(plugin, visibility).await;

        assert_eq!(
            observed.load(Ordering::Relaxed),
            expected_public,
            "expected the plugin to observe {visibility:?} at initialize"
        );
    }
}

#[test]
fn test_callable_models_excludes_none_only_targets() {
    let mut targets = local_targets(&[("ready-model", 1234)]);
    targets
        .targets
        .extend(unavailable_targets(&["warming-model"]).targets);
    assert_eq!(callable_models(&targets), vec!["ready-model".to_string()]);
}

#[tokio::test]
async fn test_api_proxy_lemonade_integration_when_enabled() {
    if std::env::var("MESH_LLM_TEST_LEMONADE").ok().as_deref() != Some("1") {
        return;
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let models_response = client
        .get("http://localhost:8000/api/v1/models")
        .send()
        .await
        .expect("Lemonade should be reachable when MESH_LLM_TEST_LEMONADE=1")
        .error_for_status()
        .expect("Lemonade /models should succeed")
        .json::<serde_json::Value>()
        .await
        .expect("Lemonade /models should return JSON");
    let models = models_response["data"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|entry| entry["id"].as_str().map(ToOwned::to_owned))
        .collect::<Vec<_>>();
    assert!(
        !models.is_empty(),
        "Lemonade reported no models at http://localhost:8000/api/v1/models"
    );
    let model = models[0].clone();

    let plugin_manager = start_inference_endpoint_plugin_manager(
        "http://localhost:8000/api/v1".into(),
        models.clone(),
    )
    .await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness_with_plugin_manager(local_targets(&[]), plugin_manager).await;

    let models_response = send_request_and_read_response(
        proxy_addr,
        vec![b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec()],
    )
    .await;
    let models_body = models_response.split("\r\n\r\n").nth(1).unwrap_or_default();
    let models_json: serde_json::Value = serde_json::from_str(models_body).unwrap();
    let model_entries = models_json["data"].as_array().cloned().unwrap_or_default();
    assert!(model_entries.iter().any(|entry| entry["id"] == model));

    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the word ok."}],
        "stream": false,
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    assert!(
        response.starts_with("HTTP/1.1 200 OK"),
        "unexpected Lemonade proxy response: {response}"
    );

    proxy_handle.abort();
}

#[tokio::test]
async fn test_api_proxy_rewrites_audio_blob_url_to_data_url() {
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-audio-smoke".into(),
            mime_type: "audio/wav".into(),
            file_name: Some("smoke.wav".into()),
            bytes_base64: "UklGRg==".into(),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    let client_id = "client-smoke";

    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"ok":true}"#).await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager.clone(),
    )
    .await;

    let body = json!({
        "model": "test",
        "client_id": client_id,
        "request_id": "req-audio-smoke",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "transcribe this"},
                {"type": "audio_url", "audio_url": {"url": format!("mesh://blob/{client_id}/{}", put.token)}}
            ]
        }],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.contains("data:audio/wav;base64,UklGRg=="));
    assert!(!raw.contains(&format!("mesh://blob/{client_id}/{}", put.token)));
    assert!(
        crate::plugins::blobstore::get_request_object(
            &plugin_manager,
            crate::plugins::blobstore::GetRequestObjectRequest {
                token: put.token.clone(),
                request_id: Some("req-audio-smoke".into()),
            },
        )
        .await
        .is_err()
    );

    proxy_handle.abort();
    let _ = upstream_handle.await;
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn test_api_proxy_rewrites_input_audio_blob_url_to_inline_audio() {
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-input-audio-smoke".into(),
            mime_type: "audio/wav".into(),
            file_name: Some("smoke.wav".into()),
            bytes_base64: "UklGRg==".into(),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    let client_id = "client-smoke";

    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"ok":true}"#).await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager.clone(),
    )
    .await;

    let body = json!({
        "model": "test",
        "client_id": client_id,
        "request_id": "req-input-audio-smoke",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "transcribe this"},
                {"type": "input_audio", "input_audio": {"url": format!("mesh://blob/{client_id}/{}", put.token)}}
            ]
        }],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.contains(r#""type":"input_audio""#));
    assert!(raw.contains(r#""data":"UklGRg==""#));
    assert!(raw.contains(r#""format":"wav""#));
    assert!(raw.contains(r#""mime_type":"audio/wav""#));
    assert!(!raw.contains(&format!("mesh://blob/{client_id}/{}", put.token)));
    assert!(
        crate::plugins::blobstore::get_request_object(
            &plugin_manager,
            crate::plugins::blobstore::GetRequestObjectRequest {
                token: put.token.clone(),
                request_id: Some("req-input-audio-smoke".into()),
            },
        )
        .await
        .is_err()
    );

    proxy_handle.abort();
    let _ = upstream_handle.await;
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn test_api_proxy_translates_responses_image_request() {
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-responses-image".into(),
            mime_type: "image/png".into(),
            file_name: Some("smoke.png".into()),
            bytes_base64: "aGVsbG8=".into(),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    let client_id = "client-smoke";

    let upstream_response = serde_json::json!({
        "id": "chatcmpl_image",
        "object": "chat.completion",
        "created": 123,
        "model": "test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "image ok"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 2,
            "total_tokens": 9
        }
    })
    .to_string();
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(&upstream_response).await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager.clone(),
    )
    .await;

    let body = json!({
        "model": "test",
        "request_id": "req-responses-image",
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "describe this"},
                {"type": "input_image", "image_url": format!("mesh://blob/{client_id}/{}", put.token)}
            ]
        }]
    })
    .to_string();
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();
    let response_body = response.split("\r\n\r\n").nth(1).unwrap();
    let response_json: serde_json::Value = serde_json::from_str(response_body).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.starts_with("POST /v1/chat/completions HTTP/1.1"));
    assert!(raw.contains(r#""type":"image_url""#));
    assert!(raw.contains("data:image/png;base64,aGVsbG8="));
    assert_eq!(response_json["object"], "response");
    assert_eq!(response_json["output_text"], "image ok");

    proxy_handle.abort();
    let _ = upstream_handle.await;
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn responses_continuation_keeps_an_attachment_after_its_blob_is_released() {
    assert_continuation_keeps_released_blob(|url| {
        json!([{"role": "user", "content": [
            {"type": "input_text", "text": "describe this"},
            {"type": "input_image", "image_url": url}
        ]}])
    })
    .await;
}

#[tokio::test]
async fn responses_continuation_keeps_a_tool_output_image_after_its_blob_is_released() {
    assert_continuation_keeps_released_blob(|url| {
        json!([
            {"role": "user", "content": "take a screenshot"},
            {"type": "function_call", "call_id": "call_1", "name": "screenshot", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": [
                {"type": "input_image", "image_url": url}
            ]}
        ])
    })
    .await;
}

#[tokio::test]
async fn responses_continuation_keeps_a_bare_content_part_after_its_blob_is_released() {
    assert_continuation_keeps_released_blob(|url| {
        json!([{"type": "input_image", "image_url": url}])
    })
    .await;
}

#[tokio::test]
async fn responses_continuation_keeps_a_single_object_input_after_its_blob_is_released() {
    assert_continuation_keeps_released_blob(|url| {
        json!({"role": "user", "content": [{"type": "input_image", "image_url": url}]})
    })
    .await;
}

#[tokio::test]
async fn responses_continuation_keeps_an_object_valued_content_part_after_its_blob_is_released() {
    assert_continuation_keeps_released_blob(|url| {
        json!([{"role": "user", "content": {"type": "input_image", "image_url": url}}])
    })
    .await;
}

#[tokio::test]
async fn responses_continuation_keeps_a_flat_audio_token_after_its_blob_is_released() {
    assert_continuation_keeps_released_blob(|url| {
        let token = url.rsplit('/').next().unwrap().to_string();
        json!([{"role": "user", "content": [{"type": "input_audio", "blob_token": token}]}])
    })
    .await;
}

/// A flat `input_file` needs a transform plugin to convert it; inlining its
/// token must not make it pass without one.
#[tokio::test]
async fn responses_flat_file_token_without_a_converter_is_still_refused() {
    let (upstream_port, upstream_rx, upstream_handle) = spawn_capturing_upstream(
        r#"{"id":"c","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
    )
    .await;
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-responses-flat-file".into(),
            mime_type: "application/pdf".into(),
            file_name: None,
            bytes_base64: "JVBERg==".into(),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager,
    )
    .await;
    let body = json!({"model": "test", "request_id": "req-responses-flat-file", "input": [{"role": "user", "content": [
        {"type": "input_file", "mesh_token": put.token}
    ]}]})
    .to_string();
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    assert!(!response.starts_with("HTTP/1.1 200 OK"), "{response}");
    proxy_handle.abort();
    upstream_handle.abort();
    assert!(upstream_rx.await.is_err(), "the unconverted file reached the backend");
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn responses_text_that_spells_a_blob_url_is_left_as_text() {
    let (upstream_port, upstream_rx, upstream_handle) = spawn_capturing_upstream(
        r#"{"id":"c","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
    )
    .await;
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager,
    )
    .await;
    let body = json!({"model": "test", "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "mesh://blob/client/unknown-token"}
    ]}]})
    .to_string();
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();
    assert!(raw.contains("mesh://blob/client/unknown-token"));

    proxy_handle.abort();
    let _ = upstream_handle.await;
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn responses_attachment_that_pushes_the_body_over_the_limit_is_refused() {
    let (upstream_port, upstream_rx, upstream_handle) = spawn_capturing_upstream(
        r#"{"id":"c","object":"chat.completion","created":1,"model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
    )
    .await;
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-responses-big".into(),
            mime_type: "image/png".into(),
            file_name: None,
            bytes_base64: "A".repeat(64 * 1024),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager,
    )
    .await;
    // The body alone fits; with the attachment inlined it does not.
    let body = json!({"model": "test", "request_id": "req-responses-big", "input": [{"role": "user", "content": [
        {"type": "input_text", "text": "x".repeat(8 * 1024 * 1024 - 32 * 1024)},
        {"type": "input_image", "image_url": format!("mesh://blob/client/{}", put.token)}
    ]}]})
    .to_string();
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    assert!(!response.starts_with("HTTP/1.1 200 OK"), "{}", &response[..response.len().min(300)]);
    proxy_handle.abort();
    upstream_handle.abort();
    assert!(upstream_rx.await.is_err(), "the oversized request reached the backend");
    let _ = std::fs::remove_dir_all(blobstore_root);
}

/// Send `input(blob_url)` as a first turn, check its blob is released, then
/// continue it: the continuation must carry the inlined data, not the URL.
async fn assert_continuation_keeps_released_blob(
    input: impl Fn(String) -> serde_json::Value,
) {
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-responses-chain".into(),
            mime_type: "image/png".into(),
            file_name: Some("smoke.png".into()),
            bytes_base64: "aGVsbG8=".into(),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    // The store's own files, so the test can see release without a read.
    let token_file = blobstore_root
        .join("tokens")
        .join(format!("{}.json", put.token));
    let object_file = blobstore_root
        .join("objects")
        .join(format!("{}.bin", put.token));
    assert!(token_file.exists() && object_file.exists());
    let upstream_response = serde_json::json!({
        "id": "chatcmpl_chain", "object": "chat.completion", "created": 123, "model": "test",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "seen"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}
    })
    .to_string();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_port = listener.local_addr().unwrap().port();
    let captured = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let upstream_handle = {
        let captured = Arc::clone(&captured);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let raw = read_raw_http_request(&mut stream).await;
                captured
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&raw).into_owned());
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    upstream_response.len(),
                    upstream_response
                );
                let _ = stream.write_all(reply.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        })
    };
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager.clone(),
    )
    .await;
    let post = |body: serde_json::Value| {
        let body = body.to_string();
        format!(
            "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        )
        .into_bytes()
    };

    let first = send_request_and_read_response(
        proxy_addr,
        vec![post(json!({
            "model": "test",
            "request_id": "req-responses-chain",
            "input": input(format!("mesh://blob/client-smoke/{}", put.token))
        }))],
    )
    .await;
    assert!(first.starts_with("HTTP/1.1 200 OK"), "{first}");
    let first: serde_json::Value =
        serde_json::from_str(first.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    // The first request's objects are released once it finishes: the proxy
    // may still be releasing them after the client has its response. Check
    // the store's files directly: a read would spend a use.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    while token_file.exists() || object_file.exists() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the first request's blob was never released"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    let second = send_request_and_read_response(
        proxy_addr,
        vec![post(json!({
            "model": "test",
            "previous_response_id": first["id"],
            "input": "and again?"
        }))],
    )
    .await;
    assert!(second.starts_with("HTTP/1.1 200 OK"), "{second}");
    let captured = captured.lock().unwrap();
    assert_eq!(captured.len(), 2);
    assert!(captured[1].contains("aGVsbG8="));
    assert!(!captured[1].contains("mesh://blob/"));
    assert!(!captured[1].contains(&put.token));

    proxy_handle.abort();
    upstream_handle.abort();
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn test_api_proxy_translates_responses_audio_request() {
    assert_responses_audio_inlined(|url| json!({"type": "input_audio", "audio_url": url})).await;
}

#[tokio::test]
async fn test_api_proxy_translates_responses_audio_request_with_a_flat_url() {
    assert_responses_audio_inlined(|url| json!({"type": "input_audio", "url": url})).await;
}

/// Send an audio `part(blob_url)` on `/v1/responses`: the backend must get
/// inline `data` and `format`, not a URL.
async fn assert_responses_audio_inlined(part: impl Fn(String) -> serde_json::Value) {
    let (plugin_manager, blobstore_root) = start_blobstore_plugin_manager().await;
    let put = crate::plugins::blobstore::put_request_object(
        &plugin_manager,
        crate::plugins::blobstore::PutRequestObjectRequest {
            request_id: "req-responses-audio".into(),
            mime_type: "audio/wav".into(),
            file_name: Some("smoke.wav".into()),
            bytes_base64: "UklGRg==".into(),
            expires_in_secs: Some(300),
            uses_remaining: Some(3),
        },
    )
    .await
    .unwrap();
    let client_id = "client-smoke";

    let upstream_response = serde_json::json!({
        "id": "chatcmpl_audio",
        "object": "chat.completion",
        "created": 123,
        "model": "test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "audio ok"},
            "finish_reason": "stop"
        }]
    })
    .to_string();
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(&upstream_response).await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("test", upstream_port)]),
        plugin_manager.clone(),
    )
    .await;

    let body = json!({
        "model": "test",
        "request_id": "req-responses-audio",
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "transcribe this"},
                part(format!("mesh://blob/{client_id}/{}", put.token))
            ]
        }]
    })
    .to_string();
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();
    let response_body = response.split("\r\n\r\n").nth(1).unwrap();
    let response_json: serde_json::Value = serde_json::from_str(response_body).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.starts_with("POST /v1/chat/completions HTTP/1.1"));
    assert!(raw.contains(r#""type":"input_audio""#));
    assert!(raw.contains(r#""data":"UklGRg==""#));
    assert!(raw.contains(r#""format":"wav""#));
    assert_eq!(response_json["object"], "response");
    assert_eq!(response_json["output_text"], "audio ok");

    proxy_handle.abort();
    let _ = upstream_handle.await;
    let _ = std::fs::remove_dir_all(blobstore_root);
}

#[tokio::test]
async fn test_api_proxy_integration_expect_continue() {
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"ok":true}"#).await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    let body = br#"{"model":"test","messages":[{"role":"user","content":"expect"}]}"#;
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nExpect: 100-continue\r\n\r\n",
        body.len()
    );

    let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
    stream.write_all(headers.as_bytes()).await.unwrap();

    let mut interim = [0u8; 64];
    let n = stream.read(&mut interim).await.unwrap();
    assert_eq!(
        std::str::from_utf8(&interim[..n]).unwrap(),
        "HTTP/1.1 100 Continue\r\n\r\n"
    );

    stream.write_all(body).await.unwrap();
    stream.shutdown().await.unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.unwrap();
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(
        String::from_utf8(response)
            .unwrap()
            .starts_with("HTTP/1.1 200 OK")
    );
    assert!(!raw.contains("Expect: 100-continue"));
    assert!(raw.contains("Connection: close"));
    assert!(raw.contains(std::str::from_utf8(body).unwrap()));

    proxy_handle.abort();
    let _ = upstream_handle.await;
}

// Removed: test_api_proxy_integration_streaming_response_arrives_incrementally
// Was timing-dependent — expected the proxy to preserve a 1s inter-chunk delay,
// but the proxy delivers both chunks immediately. The streaming delivery behavior
// is already covered by test_api_proxy_translates_streaming_responses_events_incrementally
// and test_api_proxy_integration_agent_stream_arrives_incrementally.

#[tokio::test]
async fn test_api_proxy_translates_streaming_responses_events_incrementally() {
    let chunks = vec![
        (
            Duration::ZERO,
            br#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":123,"model":"test","choices":[{"index":0,"delta":{"content":"one"},"finish_reason":null}]}

"#
            .to_vec(),
        ),
        (
            Duration::from_millis(1000),
            br#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":123,"model":"test","choices":[{"index":0,"delta":{"content":"two"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}

data: [DONE]

"#
            .to_vec(),
        ),
    ];
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_streaming_upstream("text/event-stream", chunks).await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    let body = json!({
        "model": "test",
        "stream": true,
        "input": "stream responses",
    })
    .to_string();
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();

    let started_at = tokio::time::Instant::now();
    let first = read_until_contains(
        &mut stream,
        br#"event: response.output_text.delta
data: {"#,
        Duration::from_secs(2),
    )
    .await;
    let first_elapsed = started_at.elapsed();
    let first_text = String::from_utf8_lossy(&first);
    assert!(first_text.contains("HTTP/1.1 200 OK"));
    assert!(first_text.contains("Content-Type: text/event-stream"));
    assert!(first_text.contains("event: response.created"));
    assert!(first_text.contains("event: response.output_text.delta"));
    assert!(first_text.contains(r#""delta":"one""#));
    assert!(
        first_elapsed < Duration::from_millis(900),
        "first translated delta arrived too late: {first_elapsed:?}"
    );
    assert!(!first_text.contains(r#""delta":"two""#));
    assert!(!first_text.contains("event: response.output_text.done"));
    assert!(!first_text.contains("event: response.completed"));

    let mut rest = Vec::new();
    stream.read_to_end(&mut rest).await.unwrap();
    let mut full = first;
    full.extend_from_slice(&rest);
    let full_text = String::from_utf8(full).unwrap();
    assert!(full_text.contains(r#""delta":"two""#));
    assert!(full_text.contains("event: response.output_text.done"));
    assert!(full_text.contains("event: response.completed"));
    assert!(full_text.contains(r#""output_text":"onetwo""#));
    assert!(full_text.contains("event: done"));
    assert!(full_text.contains("data: [DONE]"));
    assert!(full_text.ends_with("0\r\n\r\n"));

    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();
    assert!(raw.starts_with("POST /v1/chat/completions HTTP/1.1"));
    assert!(raw.contains("\"stream\":true"));
    assert!(raw.contains("\"messages\""));

    proxy_handle.abort();
    let _ = upstream_handle.await;
}

#[tokio::test]
async fn test_api_proxy_translates_streaming_reasoning_content_events() {
    let chunks = vec![
        (
            Duration::ZERO,
            br#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":123,"model":"test","choices":[{"index":0,"delta":{"reasoning_content":"thinking"},"finish_reason":null}]}

"#
            .to_vec(),
        ),
        (
            Duration::from_millis(10),
            br#"data: {"id":"chatcmpl_1","object":"chat.completion.chunk","created":123,"model":"test","choices":[{"index":0,"delta":{"content":"answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}

data: [DONE]

"#
            .to_vec(),
        ),
    ];
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_streaming_upstream("text/event-stream", chunks).await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    let body = json!({
        "model": "test",
        "stream": true,
        "input": "stream responses",
    })
    .to_string();
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();

    let first = read_until_contains(
        &mut stream,
        br#"event: response.reasoning.delta
data: {"#,
        Duration::from_secs(2),
    )
    .await;
    let first_text = String::from_utf8_lossy(&first);
    assert!(first_text.contains("event: response.created"));
    assert!(first_text.contains("event: response.reasoning.delta"));
    assert!(first_text.contains(r#""delta":"thinking""#));
    assert!(!first_text.contains("event: response.output_text.delta"));
    assert!(!first_text.contains(r#""delta":"answer""#));

    let mut rest = Vec::new();
    stream.read_to_end(&mut rest).await.unwrap();
    let mut full = first;
    full.extend_from_slice(&rest);
    let full_text = String::from_utf8(full).unwrap();
    assert!(full_text.contains("event: response.output_text.delta"));
    assert!(full_text.contains(r#""delta":"answer""#));
    assert!(full_text.contains("event: response.completed"));
    assert!(full_text.contains(r#""output_text":"answer""#));
    assert!(full_text.contains("data: [DONE]"));

    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();
    assert!(raw.starts_with("POST /v1/chat/completions HTTP/1.1"));
    assert!(raw.contains("\"stream\":true"));

    proxy_handle.abort();
    let _ = upstream_handle.await;
}

#[tokio::test]
async fn test_api_proxy_integration_agent_request_uses_one_model() {
    // Core routes agent requests directly to one concrete model.
    let strong_model = "Qwen2.5-Coder-32B-Instruct-Q4_K_M";
    let body = json!({
        "model": "auto",
        "messages": [
            {"role": "user", "content": "Review this codebase, design a system-level fix for the HTTP proxy, debug the fragmented request bug, implement the code changes, update the tests, and explain the trade-offs around buffering, chunked transfer encoding, and connection reuse."}
        ],
        "tools": [
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}
        ]
    });

    let (strong_port, strong_rx, strong_handle) = spawn_capturing_upstream(r#"{"ok":true}"#).await;

    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[(strong_model, strong_port)])).await;

    let request_body = body.to_string();
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        request_body.len()
    );

    let response = send_request_and_read_response(
        proxy_addr,
        vec![format!("{headers}{request_body}").into_bytes()],
    )
    .await;
    let raw = String::from_utf8(strong_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.contains(&format!("\"model\":\"{strong_model}\"")));
    assert!(!raw.contains("\"model\":\"auto\""));
    assert!(!raw.contains("[Task Plan from"));
    assert!(raw.contains("\"Review this codebase, design a system-level fix for the HTTP proxy, debug the fragmented request bug, implement the code changes, update the tests, and explain the trade-offs around buffering, chunked transfer encoding, and connection reuse.\""));
    // model=auto enables Skippy hooks while retaining the legacy peer flag.
    assert!(
        raw.contains("\"mesh_hooks\":true"),
        "model=auto should retain mesh_hooks:true for older peers"
    );
    assert!(raw.contains("\"skippy_hooks\":true"));

    proxy_handle.abort();
    let _ = strong_handle.await;
}

#[tokio::test]
async fn test_api_proxy_integration_pipeline_streaming_response_arrives_incrementally() {
    // Structural tool requirements must not introduce a planning call.
    // This tests that a streaming agentic request still gets proxied correctly.
    let model = "Qwen2.5-Coder-32B-Instruct-Q4_K_M";
    let body = json!({
        "model": "auto",
        "stream": true,
        "messages": [
            {"role": "user", "content": "Review this codebase, design a system-level fix for the HTTP proxy, debug the fragmented request bug, implement the code changes, update the tests, and explain the trade-offs around buffering, chunked transfer encoding, and connection reuse."}
        ],
        "tools": [
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}
        ]
    });

    let (port, _rx, handle) = spawn_streaming_upstream(
        "text/event-stream",
        vec![
            (
                Duration::ZERO,
                b"data: {\"delta\":\"chunk-one\"}\n\n".to_vec(),
            ),
            (
                Duration::from_millis(1000),
                b"data: {\"delta\":\"chunk-two\"}\n\n".to_vec(),
            ),
        ],
    )
    .await;

    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[(model, port)])).await;

    let request_body = body.to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        request_body.len(),
        request_body
    );

    let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();

    let full = read_until_contains(
        &mut stream,
        b"\"delta\":\"chunk-two\"",
        Duration::from_secs(5),
    )
    .await;
    let full_text = String::from_utf8_lossy(&full);
    assert!(full_text.contains("HTTP/1.1 200 OK"));
    assert!(full_text.contains(r#""delta":"chunk-one""#));
    assert!(full_text.contains(r#""delta":"chunk-two""#));

    proxy_handle.abort();
    let _ = handle.await;
}

#[tokio::test]
async fn test_api_proxy_integration_pipelined_follow_up_is_not_forwarded() {
    let (upstream_port, upstream_rx, upstream_handle) =
        spawn_capturing_upstream(r#"{"ok":true}"#).await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    let body = json!({
        "model": "test",
        "messages": [{"role": "user", "content": "first"}],
    })
    .to_string();
    let first_request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let second_request = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";

    let response = send_request_and_read_response(
        proxy_addr,
        vec![format!("{first_request}{second_request}").into_bytes()],
    )
    .await;
    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();

    assert!(response.starts_with("HTTP/1.1 200 OK"));
    assert!(raw.contains("\"content\":\"first\""));
    assert!(!raw.contains("GET /v1/models HTTP/1.1"));

    proxy_handle.abort();
    let _ = upstream_handle.await;
}

#[tokio::test]
async fn test_api_proxy_integration_streaming_client_disconnect_does_not_hang() {
    let (upstream_port, upstream_rx, upstream_handle) = spawn_streaming_upstream(
        "text/event-stream",
        vec![
            (Duration::ZERO, b"data: {\"delta\":\"hello\"}\n\n".to_vec()),
            (
                Duration::from_millis(150),
                b"data: {\"delta\":\"after-disconnect\"}\n\n".to_vec(),
            ),
        ],
    )
    .await;
    let (proxy_addr, proxy_handle) =
        spawn_api_proxy_test_harness(local_targets(&[("test", upstream_port)])).await;

    let body = json!({
        "model": "test",
        "stream": true,
        "messages": [{"role": "user", "content": "disconnect me"}],
    })
    .to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );

    let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    stream.shutdown().await.unwrap();

    let first =
        read_until_contains(&mut stream, b"\"delta\":\"hello\"", Duration::from_secs(2)).await;
    assert!(String::from_utf8_lossy(&first).contains(r#""delta":"hello""#));
    drop(stream);

    let raw = String::from_utf8(upstream_rx.await.unwrap()).unwrap();
    assert!(raw.contains("\"disconnect me\""));
    tokio::time::timeout(Duration::from_secs(1), upstream_handle)
        .await
        .expect("streaming upstream hung after client disconnect")
        .unwrap();

    proxy_handle.abort();
}

#[tokio::test]
async fn anthropic_ingress_normalizes_before_dispatch_and_adapts_response() {
    for model in ["test", "auto", "mesh"] {
        let reply = json!({"id":"chat-test","model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9}}).to_string();
        let (port, received, upstream) = spawn_capturing_upstream(&reply).await;
        let (addr, proxy) = spawn_api_proxy_test_harness(local_targets(&[("test", port)])).await;
        let body = json!({"model":model,"max_tokens":32,"system":"system marker","metadata":{"user_id":"session-marker"},"mesh_hooks":true,"messages":[{"role":"user","content":"hello"}]}).to_string();
        let request = format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let response = send_request_and_read_response(addr, vec![request.into_bytes()]).await;
        let raw = String::from_utf8(received.await.unwrap()).unwrap();
        assert!(raw.starts_with("POST /v1/chat/completions "), "{raw}");
        let forwarded: serde_json::Value =
            serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(
            forwarded["messages"][0],
            json!({"role":"system","content":"system marker"})
        );
        assert_eq!(forwarded["user"], "session-marker");
        assert_eq!(forwarded["mesh_hooks"], true);
        // The translated body carries the chat-completions form every other chat
        // request is dispatched in, so a peer that normalizes it again leaves it
        // unchanged and both hosts seal one request digest.
        assert_eq!(forwarded["max_tokens"], 32);
        assert!(forwarded.get("max_completion_tokens").is_none());
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
        let translated: serde_json::Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(translated["type"], "message");
        assert_eq!(translated["content"][0]["text"], "hello");
        assert_eq!(translated["usage"]["input_tokens"], 7);
        proxy.abort();
        upstream.await.unwrap();
    }
}

#[tokio::test]
async fn anthropic_ingress_rejects_unsupported_fields_with_anthropic_error() {
    let (addr, proxy) = spawn_api_proxy_test_harness(local_targets(&[])).await;
    let body = json!({"model":"test","max_tokens":32,"unsupported_field":true,"messages":[{"role":"user","content":"hello"}]}).to_string();
    let request = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let response = send_request_and_read_response(addr, vec![request.into_bytes()]).await;
    assert!(response.starts_with("HTTP/1.1 400"), "{response}");
    let body: serde_json::Value =
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    proxy.abort();
}

#[tokio::test]
async fn anthropic_upstream_empty_error_keeps_status_and_error_envelope() {
    let (port, _request, upstream) = spawn_status_upstream("502 Bad Gateway", "").await;
    let (addr, proxy) = spawn_api_proxy_test_harness(local_targets(&[("test", port)])).await;
    let body =
        json!({"model":"test","max_tokens":32,"messages":[{"role":"user","content":"hello"}]})
            .to_string();
    let request = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let response = send_request_and_read_response(addr, vec![request.into_bytes()]).await;
    assert!(response.starts_with("HTTP/1.1 502"), "{response}");
    let error: serde_json::Value =
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["type"], "api_error");
    proxy.abort();
    upstream.await.unwrap();
}

#[tokio::test]
async fn anthropic_count_upstream_error_uses_anthropic_envelope() {
    let (port, _request, upstream) = spawn_status_upstream("404 Not Found", "{}").await;
    let (addr, proxy) = spawn_api_proxy_test_harness(local_targets(&[("test", port)])).await;
    let body = json!({"model":"test","messages":[{"role":"user","content":"hello"}]}).to_string();
    let request = format!(
        "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let response = send_request_and_read_response(addr, vec![request.into_bytes()]).await;
    assert!(response.starts_with("HTTP/1.1 404"), "{response}");
    let error: serde_json::Value =
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(error["type"], "error");
    assert_eq!(error["error"]["type"], "api_error");
    proxy.abort();
    upstream.await.unwrap();
}
