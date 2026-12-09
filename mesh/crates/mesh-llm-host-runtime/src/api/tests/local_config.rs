use super::*;

async fn config_request(state: MeshApi, method: &str, authenticated: bool, body: &str) -> String {
    let (addr, server) = spawn_management_test_server(state).await;
    let authorization = if authenticated {
        format!("Authorization: Bearer {TEST_OWNER_CONTROL_TOKEN}\r\n")
    } else {
        String::new()
    };
    let response = send_management_request(
        addr,
        format!(
            "{method} /api/runtime/config HTTP/1.1\r\nHost: localhost\r\n{authorization}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
    .await;
    server.await.unwrap().unwrap();
    response
}

#[tokio::test]
async fn local_config_requires_a_credential_for_reads_and_writes() {
    let state = build_test_mesh_api().await;
    seed_owner_control_token(&state).await;
    for method in ["GET", "PUT"] {
        let response = config_request(state.clone(), method, false, "").await;
        assert!(response.starts_with("HTTP/1.1 401"), "{response}");
    }
}

#[tokio::test]
async fn local_config_round_trips_without_a_control_endpoint() {
    let state = build_test_mesh_api().await;
    seed_owner_control_token(&state).await;
    let directory = tempfile::tempdir().unwrap();
    let config_path = directory.path().join("config.toml");
    state
        .node()
        .await
        .replace_config_state_for_test(&config_path)
        .await
        .unwrap();

    let snapshot = config_request(state.clone(), "GET", true, "").await;
    assert!(snapshot.starts_with("HTTP/1.1 200"), "{snapshot}");
    let snapshot = json_body(&snapshot);
    let mut config = snapshot["config"].clone();
    config["version"] = json!(1);
    let body = json!({"expected_revision": snapshot["revision"], "config": config}).to_string();
    let applied = config_request(state.clone(), "PUT", true, &body).await;
    assert!(applied.starts_with("HTTP/1.1 200"), "{applied}");
    assert_eq!(json_body(&applied)["current_revision"], 1);
    assert!(
        std::fs::read_to_string(&config_path)
            .unwrap()
            .contains("version = 1")
    );

    let stale = config_request(state, "PUT", true, &body).await;
    assert!(stale.starts_with("HTTP/1.1 409"), "{stale}");
    assert_eq!(json_body(&stale)["current_revision"], 1);
}

#[tokio::test]
async fn removed_remote_configuration_routes_return_not_found() {
    let state = build_test_mesh_api().await;
    seed_owner_control_token(&state).await;
    for (method, route) in [
        ("GET", "/api/runtime/control-bootstrap"),
        ("POST", "/api/runtime/control/get-config"),
        ("POST", "/api/runtime/control/apply-config"),
    ] {
        let (addr, server) = spawn_management_test_server(state.clone()).await;
        let response = send_management_request(
            addr,
            format!(
                "{method} {route} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {TEST_OWNER_CONTROL_TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n"
            ),
        )
        .await;
        server.await.unwrap().unwrap();
        assert!(response.starts_with("HTTP/1.1 404"), "{response}");
    }
}
