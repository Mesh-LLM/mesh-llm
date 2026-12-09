#[tokio::test]
async fn mesh_guardrails_runtime_mode_accepts_loopback_callers() {
    let state = build_test_mesh_api().await;
    seed_owner_control_token(&state).await;
    let (control_tx, mut control_rx) = mpsc::unbounded_channel();
    state.set_runtime_control(control_tx).await;
    let (addr, handle) = spawn_management_test_server(state).await;
    let control_handle = tokio::spawn(async move {
        match control_rx.recv().await {
            Some(RuntimeControlRequest::SetOpenAiGuardrailMode { mode, resp }) => {
                assert_eq!(mode, skippy_inference_api::GuardrailMode::Enforce);
                let _ = resp.send(Ok(OpenAiGuardrailModeUpdateResponse {
                    mode: "enforce",
                    updated_models: 1,
                    status: None,
                }));
            }
            _ => panic!("expected SetOpenAiGuardrailMode request"),
        }
    });
    let body = r#"{"mode":"enforce"}"#;

    let response = send_management_request(
        addr,
        format!(
            "POST /api/runtime/mesh-guardrails HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {TEST_OWNER_CONTROL_TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        ),
    )
    .await;

    assert!(
        response.starts_with("HTTP/1.1 200 OK"),
        "response was {response:?}"
    );
    assert_eq!(
        json_body(&response)["mode"],
        serde_json::Value::String("enforce".to_string())
    );
    handle.await.unwrap().unwrap();
    control_handle.await.unwrap();
}

#[tokio::test]
async fn unchanged_status_does_not_emit_peer_churn() {
    let state = build_test_mesh_api().await;
    let (addr, handle) = spawn_management_test_server(state.clone()).await;

    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(b"GET /api/events HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();

    let initial = read_until_contains(&mut stream, b"data: {", Duration::from_secs(2)).await;
    let initial_text = String::from_utf8_lossy(&initial);
    assert!(initial_text.contains("\"peers\":"));
    assert!(!initial_text.contains("control-endpoint-token"));

    state.push_status().await;

    assert_no_stream_bytes_within(&mut stream, Duration::from_millis(250)).await;

    state.update(true, true).await;
    let updated =
        read_until_contains(&mut stream, b"\"llama_ready\":true", Duration::from_secs(2)).await;
    let updated_text = String::from_utf8_lossy(&updated);
    assert!(updated_text.contains("\"llama_ready\":true"));
    assert!(updated_text.contains("\"is_host\":true"));

    drop(stream);
    handle.abort();
}
