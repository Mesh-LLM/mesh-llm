use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_only_model_requires_peer_routing() {
    let provider_backend = Arc::new(TaskBackend::new());
    let provider_media = Arc::new(MediaRunner::new());
    let provider = task_node(
        ALL_OPERATIONS,
        provider_backend.clone(),
        Some(provider_media.clone()),
    )
    .await;
    let requester = Node::new_for_tests(NodeRole::Client).await.unwrap();
    connect_nodes(&requester, &provider).await;

    let error = requester
        .native_run_task(MODEL, TaskRouting::LocalOnly, embedding())
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::ModelUnavailable);
    assert_eq!(error.model.as_deref(), Some(MODEL));
    assert!(error.operations.is_empty());
    assert!(error.message.contains("no local provider"));
    assert!(provider_backend.calls().is_empty());

    // A peer can read this document only when the caller permits forwarding.
    let error = requester
        .native_run_task(MODEL, TaskRouting::LocalOnly, ocr())
        .await
        .unwrap_err();
    #[cfg(feature = "onnx-task-runtime")]
    assert_eq!(error.kind, TaskErrorKind::ModelUnavailable);
    #[cfg(not(feature = "onnx-task-runtime"))]
    assert_eq!(error.kind, TaskErrorKind::Unsupported);
    assert!(provider_media.runs().is_empty());

    let embedded = requester
        .native_run_task(MODEL, TaskRouting::default(), embedding())
        .await
        .unwrap();
    assert!(matches!(embedded, TaskResponse::Embed { .. }));
    assert_eq!(
        requester
            .native_run_task(MODEL, TaskRouting::default(), ocr())
            .await
            .unwrap()
            .operation(),
        TaskOperation::Ocr
    );

    // The provider executed the task, and the requester holds no backend of its
    // own.
    assert_eq!(provider_backend.calls(), vec!["embedding"]);
    assert_eq!(provider_media.runs(), vec![TaskOperation::Ocr]);
    assert!(
        requester.native_inference.backends.read().await.is_empty(),
        "the requester must not register a backend it does not serve"
    );

    requester.endpoint.close().await;
    provider.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_only_requires_a_matching_local_operation() {
    let local_backend = Arc::new(TaskBackend::new());
    let peer_backend = Arc::new(TaskBackend::new());
    let local = task_node(&["rerank"], local_backend.clone(), None).await;
    let peer = task_node(&["embedding"], peer_backend.clone(), None).await;
    connect_nodes(&local, &peer).await;

    let error = local
        .native_run_task(MODEL, TaskRouting::LocalOnly, embedding())
        .await
        .unwrap_err();
    assert_eq!(error.kind, TaskErrorKind::ModelUnavailable);
    assert_eq!(error.model.as_deref(), Some(MODEL));
    assert_eq!(error.operations, ["rerank"]);
    assert!(local_backend.calls().is_empty());
    assert!(peer_backend.calls().is_empty());

    let remote_result = local
        .native_run_task(MODEL, TaskRouting::LocalFirst, embedding())
        .await
        .unwrap();
    assert_eq!(remote_result.operation(), TaskOperation::Embed);
    assert!(local_backend.calls().is_empty());
    assert_eq!(peer_backend.calls(), ["embedding"]);

    local.endpoint.close().await;
    peer.endpoint.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_matching_local_provider_handles_both_routing_policies() {
    let local_backend = Arc::new(TaskBackend::new());
    let peer_backend = Arc::new(TaskBackend::new());
    let local = task_node(&["embedding"], local_backend.clone(), None).await;
    let peer = task_node(&["embedding"], peer_backend.clone(), None).await;
    connect_nodes(&local, &peer).await;

    for routing in [TaskRouting::LocalFirst, TaskRouting::LocalOnly] {
        let response = local
            .native_run_task(MODEL, routing, embedding())
            .await
            .unwrap();
        assert_eq!(response.operation(), TaskOperation::Embed);
    }
    assert_eq!(local_backend.calls(), ["embedding", "embedding"]);
    assert!(peer_backend.calls().is_empty());

    local.endpoint.close().await;
    peer.endpoint.close().await;
}

fn embedding() -> TaskRequest {
    TaskRequest::Embed {
        input: vec!["alpha".into()],
    }
}
