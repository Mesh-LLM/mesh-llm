// Built-in Mixture-of-Agents plugin, started explicitly by these tests: the
// runtime registers it only when `[[plugin]] name = "mesh-moa"` is configured.

#[tokio::test]
async fn test_builtin_moa_all_small_pool_routes_direct_through_plugin_api() {
    let worker_response = json!({
        "id": "chatcmpl-worker",
        "object": "chat.completion",
        "model": "worker-a",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "plugin end-to-end"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    })
    .to_string();
    let (worker_a_port, worker_a_requests, worker_a_handle) =
        spawn_repeating_upstream(&worker_response).await;
    let (worker_b_port, worker_b_requests, worker_b_handle) =
        spawn_repeating_upstream(&worker_response).await;
    let plugin_manager = start_moa_plugin_manager().await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("worker-a", worker_a_port), ("worker-b", worker_b_port)]),
        plugin_manager.clone(),
    )
    .await;
    crate::network::openai::virtual_model::install_inference_bridge(
        &plugin_manager,
        proxy_addr.port(),
    )
    .await;

    let models_response = send_request_and_read_response(
        proxy_addr,
        vec![b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec()],
    )
    .await;
    let models_body = models_response.split("\r\n\r\n").nth(1).unwrap_or_default();
    let models_json: serde_json::Value = serde_json::from_str(models_body).unwrap();
    let mesh_model = models_json["data"]
        .as_array()
        .and_then(|models| models.iter().find(|model| model["id"] == "mesh"))
        .unwrap_or_else(|| panic!("virtual model missing from /v1/models: {models_response}"));
    assert_eq!(mesh_model["owned_by"], "mesh-llm");
    assert!(mesh_model.get("virtual_model").is_none());
    let catalog_response = send_request_and_read_response(
        proxy_addr,
        vec![b"GET /mesh/v1/models/lookup?id=mesh HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec()],
    )
    .await;
    let (_, catalog_body) = catalog_response.split_once("\r\n\r\n").unwrap();
    let catalog_model: serde_json::Value = serde_json::from_str(catalog_body).unwrap();
    assert_eq!(catalog_model["virtual_model"]["supports_tools"], true);
    assert_eq!(catalog_model["virtual_model"]["supports_streaming"], true);

    let body = json!({
        "model": "mesh",
        "messages": [{"role": "user", "content": "answer briefly"}],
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
        "unexpected virtual-model response: {response}"
    );
    assert!(response.contains("plugin end-to-end"));
    assert!(
        !response.to_ascii_lowercase().contains("x-moa-turn:"),
        "metadata-free workers are conservatively small, so the gateway must not convene the measured-regressive all-small committee"
    );
    assert!(
        worker_a_requests.load(std::sync::atomic::Ordering::Relaxed)
            + worker_b_requests.load(std::sync::atomic::Ordering::Relaxed)
            >= 1,
        "the MoA plugin must call at least one concrete model through host inference"
    );

    proxy_handle.abort();
    worker_a_handle.abort();
    worker_b_handle.abort();
}

#[tokio::test]
async fn test_builtin_moa_all_small_falls_back_through_host_inference() {
    for model in ["mesh", "auto"] {
        for disappeared in [false, true] {
            let failed_upstream = if disappeared {
                None
            } else {
                Some(spawn_status_upstream("503 Service Unavailable", r#"{"error":"busy"}"#).await)
            };
            let failed_port = if let Some((port, _, _)) = &failed_upstream {
                *port
            } else {
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let port = listener.local_addr().unwrap().port();
                drop(listener);
                port
            };
            let healthy_body = json!({
                "id": "chatcmpl-healthy",
                "object": "chat.completion",
                "model": "worker-b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "healthy fallback"}, "finish_reason": "stop"}]
            }).to_string();
            let (healthy_port, healthy_requests, healthy_handle) =
                spawn_repeating_upstream(&healthy_body).await;
            let plugin_manager = start_moa_plugin_manager().await;
            let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
                local_targets(&[("worker-a", failed_port), ("worker-b", healthy_port)]),
                plugin_manager.clone(),
            )
            .await;
            crate::network::openai::virtual_model::install_inference_bridge(
                &plugin_manager,
                proxy_addr.port(),
            )
            .await;
            let body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "answer briefly"}],
                "stream": false,
            })
            .to_string();
            let request = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let response =
                send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
            assert!(
                response.starts_with("HTTP/1.1 200 OK") && response.contains("healthy fallback"),
                "{model} disappeared={disappeared}: {response}"
            );
            assert_eq!(
                healthy_requests.load(std::sync::atomic::Ordering::Relaxed),
                1
            );
            if let Some((_, failed_requests, failed_handle)) = failed_upstream {
                assert!(
                    tokio::time::timeout(Duration::from_secs(5), failed_requests)
                        .await
                        .is_ok(),
                    "the first placement must be tried"
                );
                failed_handle.abort();
            }
            proxy_handle.abort();
            healthy_handle.abort();
        }
    }
}

#[tokio::test]
async fn test_builtin_moa_rejects_malformed_messages_before_dispatch() {
    let worker_response = json!({
        "id": "chatcmpl-worker",
        "object": "chat.completion",
        "model": "worker-a",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "should never run"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    })
    .to_string();
    let (worker_port, worker_requests, worker_handle) =
        spawn_repeating_upstream(&worker_response).await;
    let plugin_manager = start_moa_plugin_manager().await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[("worker-a", worker_port)]),
        plugin_manager.clone(),
    )
    .await;
    crate::network::openai::virtual_model::install_inference_bridge(
        &plugin_manager,
        proxy_addr.port(),
    )
    .await;

    for body in [
        json!({"model": "mesh"}),
        json!({"model": "mesh", "messages": []}),
        json!({"model": "mesh", "messages": "not-an-array"}),
    ] {
        let body = body.to_string();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let response = send_request_and_read_response(proxy_addr, vec![request.into_bytes()]).await;
        assert!(
            response.starts_with("HTTP/1.1 400 Bad Request"),
            "a malformed chat envelope must be a contract error: {response}"
        );
        assert!(
            response.contains("MoA requires a non-empty `messages` array"),
            "unexpected contract error body: {response}"
        );
    }
    assert_eq!(
        worker_requests.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "a malformed chat request must not reach a worker"
    );

    proxy_handle.abort();
    worker_handle.abort();
}

#[tokio::test]
async fn test_builtin_moa_is_not_advertised_before_a_candidate_is_ready() {
    let plugin_manager = start_moa_plugin_manager().await;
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
    assert!(
        entries.iter().all(|entry| entry["id"] != "mesh"),
        "candidate-backed virtual models must not signal readiness early: {response}"
    );

    proxy_handle.abort();
}

#[tokio::test]
async fn test_builtin_moa_uses_plugin_inference_model_as_its_only_candidate() {
    let worker_response = json!({
        "id": "chatcmpl-plugin-worker",
        "object": "chat.completion",
        "model": "plugin-worker",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "plugin candidate"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
    })
    .to_string();
    let (worker_port, worker_requests, worker_handle) =
        spawn_repeating_upstream(&worker_response).await;
    let plugin_manager = start_moa_plugin_manager().await;
    plugin_manager
        .set_test_inference_endpoints(vec![plugin::InferenceEndpointRoute {
            plugin_name: "endpoint-plugin".into(),
            endpoint_id: "endpoint-plugin".into(),
            protocol: None,
            address: format!("http://127.0.0.1:{worker_port}/api/v1"),
            observe_local_inference: false,
            models: vec!["plugin-worker".into()],
        }])
        .await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[]),
        plugin_manager.clone(),
    )
    .await;
    crate::network::openai::virtual_model::install_inference_bridge(
        &plugin_manager,
        proxy_addr.port(),
    )
    .await;

    let models_response = send_request_and_read_response(
        proxy_addr,
        vec![b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n".to_vec()],
    )
    .await;
    assert!(
        models_response.contains(r#""id":"mesh""#),
        "plugin inference candidates must make candidate-backed virtual models ready: {models_response}"
    );

    let body = json!({
        "model": "mesh",
        "messages": [{"role": "user", "content": "Say hi."}],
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
        "response: {response}"
    );
    assert!(
        response.contains("plugin candidate"),
        "response: {response}"
    );
    assert!(
        worker_requests.load(std::sync::atomic::Ordering::Relaxed) >= 1,
        "the virtual model must receive and invoke plugin inference candidates"
    );

    proxy_handle.abort();
    worker_handle.abort();
}

#[tokio::test]
async fn test_builtin_moa_convenes_plugin_models_that_state_their_size() {
    let draft_a = json!({
        "id": "chatcmpl-plugin-a-draft",
        "object": "chat.completion",
        "model": "plugin-large-a",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Draft from plugin A."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11}
    })
    .to_string();
    let synthesized = json!({
        "id": "chatcmpl-plugin-a-synth",
        "object": "chat.completion",
        "model": "plugin-large-a",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Synthesized answer from both plugin models."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 24, "completion_tokens": 7, "total_tokens": 31}
    })
    .to_string();
    let draft_b = json!({
        "id": "chatcmpl-plugin-b-draft",
        "object": "chat.completion",
        "model": "plugin-large-b",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Draft from plugin B."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11}
    })
    .to_string();
    let (port_a, requests_a, handle_a) =
        spawn_reducer_aware_upstream(&draft_a, &synthesized, "Draft from plugin B.").await;
    let (port_b, requests_b, handle_b) = spawn_repeating_upstream(&draft_b).await;

    let plugin_manager = start_moa_plugin_manager().await;
    let mut routes = Vec::new();
    for (endpoint_id, model, port, size) in [
        ("large-a", "plugin-large-a", port_a, 32.0),
        ("large-b", "plugin-large-b", port_b, 14.0),
    ] {
        routes.push(plugin::InferenceEndpointRoute {
            plugin_name: "endpoint-plugin".into(),
            endpoint_id: endpoint_id.into(),
            protocol: None,
            address: format!("http://127.0.0.1:{port}/api/v1"),
            observe_local_inference: false,
            models: vec![model.into()],
        });
        // The only size evidence: what the endpoint's /v1/models stated.
        plugin_manager
            .set_test_endpoint_parameter_counts_b(
                "endpoint-plugin",
                endpoint_id,
                std::collections::BTreeMap::from([(model.to_string(), size)]),
            )
            .await;
    }
    plugin_manager.set_test_inference_endpoints(routes).await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager(
        local_targets(&[]),
        plugin_manager.clone(),
    )
    .await;
    crate::network::openai::virtual_model::install_inference_bridge(
        &plugin_manager,
        proxy_addr.port(),
    )
    .await;

    let body = json!({
        "model": "mesh",
        "messages": [{"role": "user", "content": "Explain ownership in Rust."}],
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
        "unexpected committee response: {response}"
    );
    let lower = response.to_ascii_lowercase();
    assert!(
        lower.contains("x-moa-turn: fanout") && lower.contains("x-moa-reducer: true"),
        "sized plugin models must convene a committee, not the all-small direct route: {response}"
    );
    assert!(
        response.contains("Synthesized answer from both plugin models."),
        "expected the reducer's answer: {response}"
    );
    assert!(
        requests_a.load(std::sync::atomic::Ordering::Relaxed) >= 2,
        "the 32B plugin model should draft and reduce"
    );
    assert!(
        requests_b.load(std::sync::atomic::Ordering::Relaxed) >= 1,
        "the 14B plugin model should draft"
    );

    proxy_handle.abort();
    handle_a.abort();
    handle_b.abort();
}

#[tokio::test]
async fn test_builtin_moa_single_model_preserves_small_context_request() {
    let worker_response = json!({
        "id": "chatcmpl-worker",
        "object": "chat.completion",
        "model": "worker-a",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    })
    .to_string();
    let (worker_port, worker_requests, worker_handle) =
        spawn_repeating_upstream(&worker_response).await;
    let plugin_manager = start_moa_plugin_manager().await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager_and_contexts(
        local_targets(&[("worker-a", worker_port)]),
        plugin_manager.clone(),
        &[("worker-a", 256)],
    )
    .await;
    crate::network::openai::virtual_model::install_inference_bridge(
        &plugin_manager,
        proxy_addr.port(),
    )
    .await;

    let body = json!({
        "model": "mesh",
        "messages": [{"role": "user", "content": "Say hi."}],
        "max_tokens": 4,
        "temperature": 0,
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
        "unexpected single-model virtual response: {response}"
    );
    assert!(response.contains("\"content\":\"hi\""));
    assert_eq!(
        worker_requests.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "a one-model pool should dispatch the original request exactly once"
    );

    proxy_handle.abort();
    worker_handle.abort();
}

const MOA_CAPTURE_EXPECT_FILE_ENV: &str = "MESH_LLM_TEST_MOA_CAPTURE_EXPECT_FILE";

async fn spawn_reducer_aware_upstream(
    draft_body: &str,
    synthesized_body: &str,
    reducer_marker: &str,
) -> (
    u16,
    Arc<std::sync::atomic::AtomicUsize>,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let draft = draft_body.to_string();
    let synthesized = synthesized_body.to_string();
    let marker = reducer_marker.as_bytes().to_vec();
    let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let request_count = Arc::clone(&requests);
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let draft = draft.clone();
            let synthesized = synthesized.clone();
            let marker = marker.clone();
            let request_count = Arc::clone(&request_count);
            tokio::spawn(async move {
                let raw = read_raw_http_request(&mut stream).await;
                request_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let body = if contains_bytes(&raw, &marker) {
                    synthesized
                } else {
                    draft
                };
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(reply.as_bytes()).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    (port, requests, handle)
}

#[test]
fn test_builtin_moa_committee_captures_synthesized_turn_to_jsonl() {
    let dir = tempfile::tempdir().expect("tempdir");
    let capture_path = dir.path().join("moa-turns.jsonl");

    // Capture path is cached in a OnceLock, so run the full proxy + built-in
    // MoA committee in a child test process with the env var set.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "runtime::proxy::tests::test_builtin_moa_committee_capture_child",
            "--nocapture",
        ])
        .env(MOA_CAPTURE_EXPECT_FILE_ENV, "1")
        .env(
            mesh_llm_moa_plugin::capture::CAPTURE_PATH_ENV,
            &capture_path,
        )
        .output()
        .expect("spawn built-in MoA capture child");
    assert!(
        output.status.success(),
        "built-in MoA capture child failed:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "child test filter must execute its assertion"
    );

    let raw = std::fs::read_to_string(&capture_path).expect("read capture jsonl");
    let lines: Vec<&str> = raw.lines().collect();
    assert_eq!(lines.len(), 1, "expected exactly one captured turn: {raw}");
    let entry: serde_json::Value = serde_json::from_str(lines[0]).expect("valid capture json");

    assert_eq!(
        entry["messages"][0]["content"],
        "Explain ownership in Rust."
    );
    assert_eq!(entry["synthesized"], true);
    assert_eq!(entry["refined"], false);
    assert_eq!(entry["reducer_used"], true);
    assert_eq!(entry["turn_kind"], "fanout");
    assert_eq!(
        entry["final"]["content"],
        "Synthesized answer combining worker A and worker B."
    );

    let drafts = entry["drafts"].as_array().expect("drafts array");
    assert_eq!(drafts.len(), 2, "expected both committee drafts: {entry}");
    let mut draft_pairs: Vec<(&str, &str)> = drafts
        .iter()
        .map(|draft| {
            (
                draft["model"].as_str().expect("draft model"),
                draft["text"].as_str().expect("draft text"),
            )
        })
        .collect();
    draft_pairs.sort_unstable();
    assert_eq!(
        draft_pairs,
        vec![
            ("worker-a", "Draft from worker A."),
            ("worker-b", "Draft from worker B."),
        ]
    );

    let workers = entry["workers"].as_array().expect("workers array");
    assert_eq!(workers.len(), 2);
    assert!(workers.iter().all(|worker| worker["succeeded"] == true));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mode = std::fs::metadata(&capture_path)
            .expect("capture file metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "capture file must be owner-only (0600)");
    }

    // Verify an empty capture path leaves capture disabled without breaking the turn.
    let disabled_output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "runtime::proxy::tests::test_builtin_moa_committee_capture_child",
            "--nocapture",
        ])
        .env_remove(MOA_CAPTURE_EXPECT_FILE_ENV)
        .env(mesh_llm_moa_plugin::capture::CAPTURE_PATH_ENV, "")
        .output()
        .expect("spawn built-in MoA capture-disabled child");
    assert!(
        disabled_output.status.success(),
        "capture-disabled child failed:\n{}{}",
        String::from_utf8_lossy(&disabled_output.stdout),
        String::from_utf8_lossy(&disabled_output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&disabled_output.stdout).contains("1 passed"),
        "capture-disabled child filter must execute its assertion"
    );

    // Verify a failing capture append (missing parent dir) never fails the turn.
    let missing_parent_path = dir.path().join("missing-parent").join("turns.jsonl");
    let unwritable_output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "runtime::proxy::tests::test_builtin_moa_committee_capture_child",
            "--nocapture",
        ])
        .env_remove(MOA_CAPTURE_EXPECT_FILE_ENV)
        .env(
            mesh_llm_moa_plugin::capture::CAPTURE_PATH_ENV,
            &missing_parent_path,
        )
        .output()
        .expect("spawn built-in MoA unwritable-capture child");
    assert!(
        unwritable_output.status.success(),
        "unwritable-capture child failed:\n{}{}",
        String::from_utf8_lossy(&unwritable_output.stdout),
        String::from_utf8_lossy(&unwritable_output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&unwritable_output.stdout).contains("1 passed"),
        "unwritable-capture child filter must execute its assertion"
    );
    assert!(!missing_parent_path.exists());
}

#[tokio::test]
#[ignore = "invoked with controlled temp paths by test_builtin_moa_committee_captures_synthesized_turn_to_jsonl"]
async fn test_builtin_moa_committee_capture_child() {
    let draft_a = json!({
        "id": "chatcmpl-worker-a-draft",
        "object": "chat.completion",
        "model": "worker-a",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Draft from worker A."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11}
    })
    .to_string();
    let synthesized = json!({
        "id": "chatcmpl-worker-a-synth",
        "object": "chat.completion",
        "model": "worker-a",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Synthesized answer combining worker A and worker B."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 24, "completion_tokens": 9, "total_tokens": 33}
    })
    .to_string();
    let draft_b = json!({
        "id": "chatcmpl-worker-b-draft",
        "object": "chat.completion",
        "model": "worker-b",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Draft from worker B."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11}
    })
    .to_string();

    let (worker_a_port, worker_a_requests, worker_a_handle) =
        spawn_reducer_aware_upstream(&draft_a, &synthesized, "Draft from worker B.").await;
    let (worker_b_port, worker_b_requests, worker_b_handle) =
        spawn_repeating_upstream(&draft_b).await;

    let plugin_manager = start_moa_plugin_manager().await;
    let (proxy_addr, proxy_handle) = spawn_api_proxy_test_harness_with_plugin_manager_and_params(
        local_targets(&[("worker-a", worker_a_port), ("worker-b", worker_b_port)]),
        plugin_manager.clone(),
        &[("worker-a", 32.0), ("worker-b", 14.0)],
    )
    .await;
    crate::network::openai::virtual_model::install_inference_bridge(
        &plugin_manager,
        proxy_addr.port(),
    )
    .await;

    let body = json!({
        "model": "mesh",
        "messages": [{"role": "user", "content": "Explain ownership in Rust."}],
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
        "unexpected committee response: {response}"
    );
    assert!(
        response.contains("Synthesized answer combining worker A and worker B."),
        "expected synthesized reducer answer: {response}"
    );
    let lower = response.to_ascii_lowercase();
    assert!(
        lower.contains("x-moa-turn: fanout"),
        "expected fanout turn header: {response}"
    );
    assert!(
        lower.contains("x-moa-reducer: true"),
        "expected reducer header: {response}"
    );
    assert!(
        worker_a_requests.load(std::sync::atomic::Ordering::Relaxed) >= 2,
        "worker-a (32B) should serve both a worker draft and the reducer call"
    );
    assert!(
        worker_b_requests.load(std::sync::atomic::Ordering::Relaxed) >= 1,
        "worker-b (14B) should serve a worker draft"
    );

    if std::env::var_os(MOA_CAPTURE_EXPECT_FILE_ENV).is_some()
        && let Some(capture_path) = std::env::var_os(mesh_llm_moa_plugin::capture::CAPTURE_PATH_ENV)
            .filter(|v| !v.is_empty())
    {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(content) = std::fs::read_to_string(&capture_path)
                && content.ends_with('\n')
                && !content.trim().is_empty()
            {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for async MoA capture write to {:?}",
                capture_path
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    proxy_handle.abort();
    worker_a_handle.abort();
    worker_b_handle.abort();
}
