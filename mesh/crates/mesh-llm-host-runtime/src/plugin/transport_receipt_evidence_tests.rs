//! The control-connection side of a receipt evidence request: who may ask,
//! how many requests a connection holds open, and what ends the wait.

use super::*;

fn asking() -> proto::ReceiptEvidenceRequest {
    proto::ReceiptEvidenceRequest {
        digest: "a".repeat(64),
        stream_id: "s".into(),
        transport_kind: proto::StreamTransportKind::StreamUnixSocket as i32,
        endpoint: "/tmp/evidence.sock".into(),
    }
}

fn forward(
    request: proto::ReceiptEvidenceRequest,
    authenticated: bool,
    capacity: &Arc<tokio::sync::Semaphore>,
    mesh_tx: &mpsc::Sender<PluginMeshEvent>,
    outbound: &mpsc::Sender<proto::Envelope>,
) {
    forward_plugin_receipt_evidence_request(
        "capsules".into(),
        7,
        request,
        authenticated,
        capacity.clone(),
        mesh_tx.clone(),
        outbound.clone(),
    );
}

async fn refusal(replies: &mut mpsc::Receiver<proto::Envelope>) -> String {
    match replies.recv().await.unwrap().payload {
        Some(proto::envelope::Payload::ErrorResponse(error)) => error.message,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[tokio::test]
async fn an_unauthenticated_connection_is_refused_without_reaching_the_mesh() {
    let (mesh_tx, mut mesh_rx) = mpsc::channel(4);
    let (outbound, mut replies) = mpsc::channel(4);
    let capacity = Arc::new(tokio::sync::Semaphore::new(2));
    forward(asking(), false, &capacity, &mesh_tx, &outbound);
    assert!(refusal(&mut replies).await.contains("authenticated"));
    assert!(mesh_rx.try_recv().is_err());
    assert_eq!(capacity.available_permits(), 2);
}

#[tokio::test]
async fn an_oversized_field_is_refused_without_reaching_the_mesh() {
    let (mesh_tx, mut mesh_rx) = mpsc::channel(4);
    let (outbound, mut replies) = mpsc::channel(4);
    let capacity = Arc::new(tokio::sync::Semaphore::new(2));
    let mut request = asking();
    request.endpoint = "/".repeat(RECEIPT_EVIDENCE_FIELD_MAX + 1);
    forward(request, true, &capacity, &mesh_tx, &outbound);
    assert!(refusal(&mut replies).await.contains("too long"));
    assert!(mesh_rx.try_recv().is_err());
}

#[tokio::test]
async fn an_authenticated_request_is_named_by_the_connection_and_answered() {
    let (mesh_tx, mut mesh_rx) = mpsc::channel(4);
    let (outbound, mut replies) = mpsc::channel(4);
    let capacity = Arc::new(tokio::sync::Semaphore::new(2));
    forward(asking(), true, &capacity, &mesh_tx, &outbound);
    let Some(PluginMeshEvent::ReceiptEvidence {
        plugin_id,
        response_tx,
        ..
    }) = mesh_rx.recv().await
    else {
        panic!("the request never reached the mesh");
    };
    assert_eq!(plugin_id, "capsules");
    response_tx
        .send(Ok(proto::ReceiptEvidenceResponse { size_bytes: 12 }))
        .ok();
    let reply = replies.recv().await.unwrap();
    assert_eq!(reply.request_id, 7);
    assert!(matches!(
        reply.payload,
        Some(proto::envelope::Payload::ReceiptEvidenceResponse(
            proto::ReceiptEvidenceResponse { size_bytes: 12 }
        ))
    ));
}

#[tokio::test]
async fn a_connection_holds_only_so_many_requests_open() {
    let (mesh_tx, mut mesh_rx) = mpsc::channel(8);
    let (outbound, mut replies) = mpsc::channel(8);
    let capacity = Arc::new(tokio::sync::Semaphore::new(RECEIPT_EVIDENCE_IN_FLIGHT));
    for _ in 0..RECEIPT_EVIDENCE_IN_FLIGHT {
        forward(asking(), true, &capacity, &mesh_tx, &outbound);
    }
    forward(asking(), true, &capacity, &mesh_tx, &outbound);
    assert!(refusal(&mut replies).await.contains("too many"));
    // the open ones were handed to the mesh and still wait for their answers
    let mut open = Vec::new();
    for _ in 0..RECEIPT_EVIDENCE_IN_FLIGHT {
        open.push(mesh_rx.recv().await.unwrap());
    }
    assert!(mesh_rx.try_recv().is_err());
}

#[tokio::test]
async fn the_handler_is_told_when_the_plugin_connection_ends() {
    let (mesh_tx, mut mesh_rx) = mpsc::channel(4);
    let (outbound, replies) = mpsc::channel(4);
    let capacity = Arc::new(tokio::sync::Semaphore::new(2));
    forward(asking(), true, &capacity, &mesh_tx, &outbound);
    let Some(PluginMeshEvent::ReceiptEvidence {
        mut response_tx, ..
    }) = mesh_rx.recv().await
    else {
        panic!("the request never reached the mesh");
    };
    drop(replies);
    tokio::time::timeout(Duration::from_secs(5), response_tx.closed())
        .await
        .expect("the handler kept waiting after the connection ended");
}
