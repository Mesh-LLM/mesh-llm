//! The served-model identity `backend_selected` and the peer response headers
//! report: which descriptor, on which runtime instance, for which request.
use super::routing::test_peer_serving_model;
use super::*;

/// `backend_selected` reads the model identity from the target that routing
/// actually selected: this node's own descriptor for a local target, and the
/// named peer's gossiped descriptor for a remote one, never another node's
/// same-named model.
#[tokio::test]
async fn backend_selected_identity_comes_from_the_selected_target() -> Result<()> {
    use crate::network::openai::exchange_admission::selected_model_identity;

    let model = "shared-model";
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker).await?;
    *node.served_model_descriptors.lock().await = vec![mesh::ServedModelDescriptor {
        identity: mesh::ServedModelIdentity {
            model_name: model.to_owned(),
            canonical_ref: Some("local-ref".to_owned()),
            ..Default::default()
        },
        ..Default::default()
    }];
    node.load_model_for_tests(model, 1, "local-digest").await;
    let peer_a = iroh::SecretKey::generate().public();
    let peer_b = iroh::SecretKey::generate().public();
    for (peer_id, canonical_ref) in [(peer_a, "peer-a-ref"), (peer_b, "peer-b-ref")] {
        let mut peer = test_peer_serving_model(peer_id, model);
        peer.served_model_descriptors[0].identity.canonical_ref = Some(canonical_ref.to_owned());
        node.insert_test_peer(peer).await;
    }

    let local = selected_model_identity(&node, &election::InferenceTarget::Local(1), model, CHAT)
        .await
        .expect("local descriptor");
    assert_eq!(local.canonical_ref.as_deref(), Some("local-ref"));
    assert_eq!(local.weights_digest.as_deref(), Some("local-digest"));

    let remote = selected_model_identity(
        &node,
        &election::InferenceTarget::Remote(peer_b),
        model,
        CHAT,
    )
    .await
    .expect("peer B descriptor");
    assert_eq!(remote.canonical_ref.as_deref(), Some("peer-b-ref"));
    assert_eq!(remote.weights_digest, None, "gossip never carries a digest");

    let unknown_peer = iroh::SecretKey::generate().public();
    assert!(
        selected_model_identity(
            &node,
            &election::InferenceTarget::Remote(unknown_peer),
            model,
            CHAT
        )
        .await
        .is_none()
    );
    assert!(
        selected_model_identity(
            &node,
            &election::InferenceTarget::Remote(peer_a),
            "other-model",
            CHAT
        )
        .await
        .is_none()
    );
    assert!(
        selected_model_identity(&node, &election::InferenceTarget::None, model, CHAT)
            .await
            .is_none()
    );
    node.endpoint.close().await;
    Ok(())
}

const CHAT: &str = "/v1/chat/completions";

/// A node can advertise a native embedding model and a chat model under one
/// name. A chat request is attributed to the chat descriptor only, and an
/// endpoint that matches both (or neither) reports no identity at all.
#[tokio::test]
async fn backend_selected_identity_matches_the_requests_workload_or_reports_none() -> Result<()> {
    use crate::network::openai::exchange_admission::selected_model_identity;

    let model = "shared-name";
    let descriptor = |canonical_ref: &str, workload_class: Option<mesh::ModelWorkloadClass>| {
        mesh::ServedModelDescriptor {
            identity: mesh::ServedModelIdentity {
                model_name: model.to_owned(),
                canonical_ref: Some(canonical_ref.to_owned()),
                ..Default::default()
            },
            metadata: workload_class.map(|workload_class| mesh::ServedModelMetadata {
                workload_class: Some(workload_class),
                ..Default::default()
            }),
            ..Default::default()
        }
    };
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker).await?;
    let peer_id = iroh::SecretKey::generate().public();
    let mut peer = test_peer_serving_model(peer_id, model);
    peer.served_model_descriptors = vec![
        descriptor("embedding-ref", Some(mesh::ModelWorkloadClass::Embedding)),
        descriptor("chat-ref", None),
    ];
    node.insert_test_peer(peer).await;
    let target = election::InferenceTarget::Remote(peer_id);

    let chat = selected_model_identity(&node, &target, model, CHAT)
        .await
        .expect("the chat descriptor is the only one serving chat");
    assert_eq!(chat.canonical_ref.as_deref(), Some("chat-ref"));
    let embedding = selected_model_identity(&node, &target, model, "/v1/embeddings")
        .await
        .expect("the embedding descriptor is the only one serving embeddings");
    assert_eq!(embedding.canonical_ref.as_deref(), Some("embedding-ref"));

    let mut ambiguous = test_peer_serving_model(peer_id, model);
    ambiguous.served_model_descriptors = vec![
        descriptor("first-chat", None),
        descriptor("second-chat", None),
    ];
    node.insert_test_peer(ambiguous).await;
    assert!(
        selected_model_identity(&node, &target, model, CHAT)
            .await
            .is_none(),
        "two chat descriptors under one name are ambiguous"
    );
    node.endpoint.close().await;
    Ok(())
}

/// The node-wide descriptor keeps one digest per model name. A request that
/// reaches an older runtime instance of that name (its file replaced between
/// loads) is not told the newer file's digest, in the exchange event or in
/// the headers returned to a peer.
#[tokio::test]
async fn a_weights_digest_is_reported_only_for_the_instance_it_was_computed_for() -> Result<()> {
    use crate::network::openai::ServedModelHeaders;
    use crate::network::openai::exchange_admission::selected_model_identity;

    let model = "reloaded";
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker).await?;
    *node.served_model_descriptors.lock().await = vec![mesh::ServedModelDescriptor {
        identity: mesh::ServedModelIdentity {
            model_name: model.to_owned(),
            canonical_ref: Some("org/repo@main:Q4_K_M".to_owned()),
            ..Default::default()
        },
        ..Default::default()
    }];
    let digest_on = |port| {
        let node = &node;
        async move {
            selected_model_identity(node, &election::InferenceTarget::Local(port), model, CHAT)
                .await
                .and_then(|identity| identity.weights_digest)
        }
    };

    node.load_model_for_tests(model, 1, "old-bytes").await;
    assert_eq!(digest_on(1).await.as_deref(), Some("old-bytes"));

    node.load_model_for_tests(model, 2, "new-bytes").await;
    assert_eq!(digest_on(2).await.as_deref(), Some("new-bytes"));
    assert_eq!(
        digest_on(1).await,
        None,
        "the older instance's bytes are unknown"
    );
    assert_eq!(
        ServedModelHeaders::for_served_model(&node, model, Some(1)).await,
        Some(ServedModelHeaders {
            weights_digest: None,
            canonical_ref: Some("org/repo@main:Q4_K_M".to_owned()),
        })
    );
    node.endpoint.close().await;
    Ok(())
}

#[tokio::test]
async fn short_quant_alias_requires_one_artifact_across_eligible_peers() -> Result<()> {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client).await?;
    let first = iroh::SecretKey::generate().public();
    let second = iroh::SecretKey::generate().public();
    let peer = |id, name: &str, artifact: &str| {
        let mut peer = test_peer_serving_model(id, name);
        peer.served_model_descriptors[0].identity = mesh::ServedModelIdentity {
            model_name: name.into(),
            repository: Some("org/model".into()),
            artifact: Some(artifact.into()),
            source_kind: mesh::ModelSourceKind::HuggingFace,
            ..Default::default()
        };
        peer
    };
    let alias = "org/model:Q4_K_M";
    node.insert_test_peer(peer(first, "base", "base-Q4_K_M.gguf"))
        .await;
    node.insert_test_peer(peer(second, "instruct", "instruct-Q4_K_M.gguf"))
        .await;
    assert!(node.hosts_for_model(alias).await.is_empty());
    assert!(
        node.placements_for_models(&[alias.into()]).await[alias]
            .remote
            .is_empty()
    );
    assert_eq!(
        node.hosts_for_model("org/model:base-Q4_K_M.gguf").await,
        [first]
    );
    let mut paused = peer(second, "instruct", "instruct-Q4_K_M.gguf");
    paused.inference_admission_state = Some(crate::proto::node::InferenceAdmissionState::AllPaused);
    node.insert_test_peer(paused).await;
    assert_eq!(node.hosts_for_model(alias).await, [first]);
    node.insert_test_peer(peer(second, "replica", "base-Q4_K_M.gguf"))
        .await;
    assert_eq!(node.hosts_for_model(alias).await.len(), 2);
    node.insert_test_peer(peer(second, "short", "Q4_K_M")).await;
    assert_eq!(node.hosts_for_model(alias).await.len(), 2);
    assert_eq!(
        node.placements_for_models(&[alias.into()]).await[alias]
            .remote
            .len(),
        2
    );
    assert_eq!(node.models_being_served().await, [alias]);
    assert_eq!(
        node.hosts_for_model("org/model:base-Q4_K_M.gguf").await,
        [first]
    );
    let models = crate::models::discovery::collect(&node).await?;
    let model = crate::models::discovery::lookup(models, alias)?;
    assert_eq!(model.providers.len(), 2);

    // A second distinct file makes the shorthand ambiguous. The peer
    // explicitly advertising the shorthand remains directly addressable.
    let third = iroh::SecretKey::generate().public();
    node.insert_test_peer(peer(third, "other", "other-Q4_K_M.gguf"))
        .await;
    assert_eq!(node.hosts_for_model(alias).await, [second]);
    assert_eq!(node.models_being_served().await.len(), 3);
    node.close_endpoint().await;
    Ok(())
}

#[tokio::test]
async fn peer_wire_model_selects_a_ready_runtime_for_the_operation() -> Result<()> {
    use crate::network::openai::model_names::peer_wire_model;
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client).await?;
    let id = iroh::SecretKey::generate().public();
    let mut peer = test_peer_serving_model(id, "embed#small");
    peer.hosted_models = ["embed#small", "starting#small", "chat#small"]
        .map(str::to_owned)
        .to_vec();
    peer.served_model_descriptors = peer
        .hosted_models
        .iter()
        .map(|name| mesh::ServedModelDescriptor {
            identity: mesh::ServedModelIdentity {
                model_name: name.clone(),
                source_kind: mesh::ModelSourceKind::HuggingFace,
                repository: Some("org/model".into()),
                artifact: Some("file.gguf".into()),
                ..Default::default()
            },
            metadata: Some(mesh::ServedModelMetadata {
                workload_class: Some(if name == "embed#small" {
                    mesh::ModelWorkloadClass::Embedding
                } else {
                    mesh::ModelWorkloadClass::CausalGeneration
                }),
                ..Default::default()
            }),
            ..Default::default()
        })
        .collect();
    peer.served_model_runtime = vec![mesh::ModelRuntimeDescriptor {
        model_name: "starting#small".into(),
        ready: false,
        ..Default::default()
    }];
    node.insert_test_peer(peer).await;
    let full = "org/model:file.gguf#small";
    for (path, expected) in [
        (CHAT, Some("chat#small")),
        ("/v1/embeddings", Some("embed#small")),
        ("/v1/rerank", None),
    ] {
        assert_eq!(
            peer_wire_model(&node, id, full, path).await.as_deref(),
            expected
        );
    }
    node.close_endpoint().await;
    Ok(())
}

#[tokio::test]
async fn onnx_artifact_routes_only_to_the_advertised_task_runtime() -> Result<()> {
    use crate::network::openai::model_names::peer_wire_model;
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client).await?;
    let id = iroh::SecretKey::generate().public();
    let mut peer = test_peer_serving_model(id, "encoder");
    let descriptor = &mut peer.served_model_descriptors[0];
    descriptor.identity.source_kind = mesh::ModelSourceKind::HuggingFace;
    descriptor.identity.repository = Some("org/model".into());
    descriptor.identity.revision = Some("v1".into());
    descriptor.identity.artifact = Some("onnx/model.onnx".into());
    descriptor.metadata = Some(mesh::ServedModelMetadata {
        workload_class: Some(mesh::ModelWorkloadClass::Embedding),
        ..Default::default()
    });
    node.insert_test_peer(peer).await;
    let full = "org/model@v1:onnx/model.onnx";
    assert_eq!(
        peer_wire_model(&node, id, full, "/v1/embeddings")
            .await
            .as_deref(),
        Some("encoder")
    );
    assert_eq!(peer_wire_model(&node, id, full, CHAT).await, None);
    node.close_endpoint().await;
    Ok(())
}

#[tokio::test]
async fn public_profile_uses_its_own_advertised_context_limit() -> Result<()> {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Client).await?;
    let id = iroh::SecretKey::generate().public();
    let mut peer = test_peer_serving_model(id, "runtime#small");
    peer.hosted_models.push("runtime#large".into());
    peer.served_model_descriptors[0].identity = mesh::ServedModelIdentity {
        model_name: "runtime".into(),
        repository: Some("org/model".into()),
        artifact: Some("base-Q4_K_M.gguf".into()),
        source_kind: mesh::ModelSourceKind::HuggingFace,
        ..Default::default()
    };
    peer.served_model_runtime = [("runtime#small", 1024), ("runtime#large", 8192)]
        .into_iter()
        .map(|(name, n)| mesh::ModelRuntimeDescriptor {
            model_name: name.into(),
            context_length: Some(n),
            ready: true,
            ..Default::default()
        })
        .collect();
    node.insert_test_peer(peer).await;
    for (profile, expected) in [
        ("small", Some(1024)),
        ("large", Some(8192)),
        ("missing", None),
    ] {
        let model = format!("org/model:base-Q4_K_M.gguf#{profile}");
        assert_eq!(node.peer_model_context_length(id, &model).await, expected);
    }
    node.close_endpoint().await;
    Ok(())
}

/// A request may name a model by its public ID, which routing accepts as
/// well as the runtime `model_name`. `backend_selected` and the served-model
/// headers resolve that alias to the same descriptor routing selected.
#[tokio::test]
async fn backend_selected_identity_resolves_the_public_model_id() -> Result<()> {
    use crate::network::openai::ServedModelHeaders;
    use crate::network::openai::exchange_admission::selected_model_identity;

    let runtime_name = "Qwen3-8B-Q4_K_M";
    let public_id = "Qwen/Qwen3-8B-GGUF@revabc:Q4_K_M";
    let identity = |canonical_ref: &str, weights_digest: Option<&str>| mesh::ServedModelIdentity {
        model_name: runtime_name.to_owned(),
        source_kind: mesh::ModelSourceKind::HuggingFace,
        repository: Some("Qwen/Qwen3-8B-GGUF".to_owned()),
        revision: Some("revabc".to_owned()),
        artifact: Some("Qwen3-8B-Q4_K_M.gguf".to_owned()),
        canonical_ref: Some(canonical_ref.to_owned()),
        weights_digest: weights_digest.map(str::to_owned),
        ..Default::default()
    };
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker).await?;
    *node.served_model_descriptors.lock().await = vec![mesh::ServedModelDescriptor {
        identity: identity("local-ref", None),
        ..Default::default()
    }];
    node.load_model_for_tests(runtime_name, 1, "local-digest")
        .await;
    let peer_id = iroh::SecretKey::generate().public();
    let mut peer = test_peer_serving_model(peer_id, runtime_name);
    peer.served_model_descriptors[0].identity = identity("peer-ref", None);
    assert!(
        crate::mesh::routes_model(&peer, public_id),
        "routing accepts the public ID"
    );
    node.insert_test_peer(peer).await;

    let local =
        selected_model_identity(&node, &election::InferenceTarget::Local(1), public_id, CHAT)
            .await
            .expect("local descriptor by public ID");
    assert_eq!(local.canonical_ref.as_deref(), Some("local-ref"));
    assert_eq!(local.weights_digest.as_deref(), Some("local-digest"));

    let remote = selected_model_identity(
        &node,
        &election::InferenceTarget::Remote(peer_id),
        public_id,
        CHAT,
    )
    .await
    .expect("peer descriptor by public ID");
    assert_eq!(remote.canonical_ref.as_deref(), Some("peer-ref"));
    assert_eq!(remote.weights_digest, None, "gossip never carries a digest");

    assert_eq!(
        ServedModelHeaders::for_served_model(&node, public_id, Some(1)).await,
        Some(ServedModelHeaders {
            weights_digest: Some("local-digest".to_owned()),
            canonical_ref: Some("local-ref".to_owned()),
        })
    );
    node.endpoint.close().await;
    Ok(())
}
