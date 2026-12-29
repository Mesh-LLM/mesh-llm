//! Private identity RPCs never reach the node from an unverified connection.

use super::*;

#[tokio::test]
async fn unverified_identity_requests_are_rejected_without_forwarding_to_mesh() {
    let (mesh_tx, mut mesh_rx) = mpsc::channel(4);
    let (outbound, mut replies) = mpsc::channel(4);
    for (method, authenticated) in [
        ("ReadIdentityBundle", false),
        ("DelegatePluginSigningKey", false),
        ("ReadIdentityBundle", true),
        ("DelegatePluginSigningKey", true),
    ] {
        forward_plugin_request(
            "impersonated-installed-plugin".into(),
            123,
            proto::RpcRequest {
                invocation_id: None,
                method: method.into(),
                params_json: "{}".into(),
            },
            mesh_tx.clone(),
            Arc::new(Mutex::new(None)),
            outbound.clone(),
            PluginRequestPeer {
                authenticated,
                runtime: Arc::new(Mutex::new(None)),
                generation: 1,
            },
        );
        let reply = tokio::time::timeout(Duration::from_secs(1), replies.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(reply.request_id, 123);
        let Some(proto::envelope::Payload::ErrorResponse(error)) = reply.payload else {
            panic!("unverified peer received an identity response");
        };
        assert!(
            error
                .message
                .contains("OS-authenticated launched plugin process")
        );
        assert!(matches!(
            mesh_rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }
}

#[tokio::test(start_paused = true)]
async fn runtime_control_preserves_the_generation_and_the_scan_timeout_response() {
    let (mesh_tx, mut events) = mpsc::channel(1);
    let (outbound, mut replies) = mpsc::channel(1);
    forward_plugin_runtime_control_request(
        "operator".into(),
        42,
        123,
        proto::RuntimeControlRequest {
            operation: Some(proto::runtime_control_request::Operation::ScanInventory(
                proto::ScanModelInventoryRequest {},
            )),
        },
        mesh_tx,
        outbound,
    );
    let Some(PluginMeshEvent::RuntimeControl {
        generation,
        response_tx,
        ..
    }) = events.recv().await
    else {
        panic!("expected runtime control");
    };
    assert_eq!(generation, 42);
    tokio::time::advance(Duration::from_secs(31)).await;
    tokio::task::yield_now().await;
    response_tx
        .send(Ok(proto::RuntimeControlResponse {
            status: 503,
            ..Default::default()
        }))
        .expect("a slow scan must still be able to report its own deadline");
    let reply = replies.recv().await.unwrap();
    assert_eq!(reply.request_id, 123);
    assert!(matches!(
        reply.payload,
        Some(proto::envelope::Payload::RuntimeControlResponse(response)) if response.status == 503
    ));
}
