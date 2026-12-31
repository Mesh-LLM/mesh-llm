use super::super::*;
use crate::plugin::{BridgeFuture, PluginManager, PluginRpcBridge, RpcResult, proto};
use mesh_llm_types::models::discovery::MeshModelAvailability;
use std::{collections::BTreeMap, sync::Arc};

struct NoRpc;
impl PluginRpcBridge for NoRpc {
    fn handle_request(
        &self,
        _: String,
        _: String,
        _: String,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        Box::pin(async { unreachable!("channel declarations need no RPC") })
    }
    fn handle_notification(&self, _: String, _: String, _: String) -> BridgeFuture<()> {
        Box::pin(async {})
    }
}
async fn manager() -> PluginManager {
    let manager = PluginManager::for_test_bridge(&["gate"], Arc::new(NoRpc));
    manager
        .set_test_manifests(BTreeMap::from([(
            "gate".into(),
            mesh_llm_plugin::plugin_manifest![mesh_llm_plugin::mesh_channel("fixture.v1")],
        )]))
        .await;
    manager
}
fn request(terms: Vec<u8>) -> proto::ModelRequirementRequest {
    proto::ModelRequirementRequest {
        model: "gated".into(),
        requires: vec![proto::ChannelRequirement {
            channel: "fixture.v1".into(),
            terms,
        }],
    }
}

/// Model IDs the chat-compatible `/v1/models` offers on `node`.
async fn listed_llms(node: &super::Node) -> Vec<String> {
    let models = crate::models::discovery::collect(node).await.unwrap();
    let (status, body) = crate::network::openai::models_response(&models, "/v1/models", false);
    assert_eq!(status, 200);
    let mut ids: Vec<String> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    ids.sort();
    ids
}

/// The catalog's availability for `model` and the `requires` of its first provider.
async fn catalog_entry(
    node: &super::Node,
    model: &str,
) -> (MeshModelAvailability, Vec<serde_json::Value>) {
    let models = crate::models::discovery::collect(node).await.unwrap();
    let entry = models.into_iter().find(|m| m.id == model).unwrap();
    let requires = entry.providers[0]
        .requires
        .as_ref()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    (entry.availability, requires)
}

#[tokio::test]
async fn requirements_round_trip_announce_gate_withdraw_and_local_bypass() {
    let seller = super::make_test_node(NodeRole::Worker).await.unwrap();
    *seller.plugin_manager.lock().await = Some(manager().await);
    seller
        .set_hosted_models(vec!["gated".into(), "free".into()])
        .await;
    seller
        .apply_model_requirement("gate", request(vec![0, 255, 13]))
        .await
        .unwrap();
    let ann = seller.build_local_announcement(seller.snapshot_local_announcement_data().await);
    let descriptors = ann.served_model_descriptors;
    assert_eq!(
        descriptors
            .iter()
            .find(|d| d.identity.model_name == "gated")
            .unwrap()
            .requires[0]
            .terms,
        vec![0, 255, 13]
    );
    // Exercise the actual protobuf codec and host descriptor conversions.
    let ann = seller.build_local_announcement(seller.snapshot_local_announcement_data().await);
    let encoded = crate::protocol::local_ann_to_proto_ann(&ann);
    let bytes = prost::Message::encode_to_vec(&encoded);
    let decoded =
        <crate::proto::node::PeerAnnouncement as prost::Message>::decode(bytes.as_slice()).unwrap();
    let (_, ann) = crate::protocol::proto_ann_to_local(&decoded).unwrap();
    let buyer = super::make_test_node(NodeRole::Worker).await.unwrap();
    let mut peer = super::make_test_peer_info(seller.id());
    peer.role = NodeRole::Host { http_port: 9337 };
    peer.hosted_models_known = true;
    peer.hosted_models = vec!["gated".into(), "free".into()];
    // A profile-suffixed hosted/served name rides its base descriptor.
    peer.hosted_models.push("gated#alternate".into());
    peer.serving_models = peer.hosted_models.clone();
    peer.served_model_descriptors = ann.served_model_descriptors;
    // The catalog lists a provider as an LLM only with a chat workload class.
    for descriptor in &mut peer.served_model_descriptors {
        descriptor
            .metadata
            .get_or_insert_with(Default::default)
            .workload_class = Some(mesh_llm_types::mesh::ModelWorkloadClass::CausalGeneration);
    }
    let gated = peer
        .served_model_descriptors
        .iter_mut()
        .find(|d| d.identity.model_name == "gated")
        .unwrap();
    gated.capabilities.vision = crate::models::capabilities::CapabilityLevel::Supported;
    gated.capabilities.audio = crate::models::capabilities::CapabilityLevel::Supported;
    peer.rtt_ms = Some(1);
    buyer.state.lock().await.test_peer_liveness.insert(peer.id);
    buyer.state.lock().await.peers.insert(peer.id, peer.clone());
    assert!(!buyer.models_being_served().await.contains(&"gated".into()));
    assert!(buyer.hosts_for_model("gated").await.is_empty());
    assert!(
        buyer
            .routable_peers()
            .await
            .iter()
            .all(|p| !routes_model(p, "gated"))
    );
    assert!(
        buyer
            .routing_table()
            .await
            .hosts
            .iter()
            .all(|r| r.model != "gated")
    );
    assert!(buyer.models_being_served().await.contains(&"free".into()));
    assert!(
        buyer.peers().await[0]
            .hosted_models
            .contains(&"gated".into()),
        "raw advertisement retained"
    );
    // Listing follows routing: the chat-compatible list drops the gated
    // model, while the catalog keeps it as unavailable with its `requires`.
    // The automatic directive is listed because `free` can serve it.
    assert_eq!(
        listed_llms(&buyer).await,
        vec!["free".to_string(), "mesh".to_string()]
    );
    let (availability, requires) = catalog_entry(&buyer, "gated").await;
    assert_eq!(availability, MeshModelAvailability::Unavailable);
    assert_eq!(requires[0]["channel"], "fixture.v1");
    assert_eq!(
        catalog_entry(&buyer, "gated#alternate").await.0,
        MeshModelAvailability::Unavailable,
        "a profile-suffixed alias of a gated base is unavailable too"
    );
    assert_eq!(
        catalog_entry(&buyer, "free").await.0,
        MeshModelAvailability::Available
    );
    assert!(
        crate::inference::consult::find_vision_peer(&buyer, "")
            .await
            .is_none()
    );
    assert!(
        crate::inference::consult::find_audio_peer(&buyer, "")
            .await
            .is_none()
    );
    assert!(
        buyer.routable_peers().await[0]
            .served_model_descriptors
            .iter()
            .all(|d| d.identity.model_name != "gated")
    );
    buyer.set_hosted_models(vec!["gated".into()]).await;
    assert!(
        buyer.models_being_served().await.contains(&"gated".into()),
        "local target unaffected"
    );
    buyer.set_hosted_models(Vec::new()).await;
    *buyer.plugin_manager.lock().await = Some(manager().await);
    assert!(buyer.models_being_served().await.contains(&"gated".into()));
    assert_eq!(buyer.hosts_for_model("gated").await, vec![seller.id()]);
    assert_eq!(
        listed_llms(&buyer).await,
        vec![
            "free".to_string(),
            "gated".to_string(),
            "gated#alternate".to_string(),
            "mesh".to_string()
        ],
        "declaring the channel restores the suffixed alias as well"
    );
    assert_eq!(
        catalog_entry(&buyer, "gated").await.0,
        MeshModelAvailability::Available
    );
    assert_eq!(
        crate::inference::consult::find_vision_peer(&buyer, "").await,
        Some(seller.id())
    );
    assert_eq!(
        crate::inference::consult::find_audio_peer(&buyer, "").await,
        Some(seller.id())
    );
    *buyer.plugin_manager.lock().await = None;
    assert!(
        !buyer.models_being_served().await.contains(&"gated".into()),
        "plugin removal is immediately reflected"
    );
    seller
        .apply_model_requirement(
            "gate",
            proto::ModelRequirementRequest {
                model: "gated".into(),
                requires: Vec::new(),
            },
        )
        .await
        .unwrap();
    assert!(
        seller
            .build_local_announcement(seller.snapshot_local_announcement_data().await)
            .served_model_descriptors
            .iter()
            .all(|d| d.requires.is_empty())
    );
    seller.close_endpoint().await;
    buyer.close_endpoint().await;
}

#[tokio::test]
async fn requirement_owner_validation_size_limit_and_exit() {
    let node = super::make_test_node(NodeRole::Worker).await.unwrap();
    *node.plugin_manager.lock().await = Some(manager().await);
    assert!(
        node.apply_model_requirement("impostor", request(Vec::new()))
            .await
            .is_err()
    );
    assert!(
        node.apply_model_requirement("gate", request(vec![0; 1025]))
            .await
            .is_err()
    );
    let mut oversized = request(vec![0; 512]);
    oversized.requires = vec![oversized.requires[0].clone(); 9];
    assert!(
        node.apply_model_requirement("gate", oversized.clone())
            .await
            .is_err()
    );
    oversized.requires.truncate(8);
    oversized.requires[0].terms.push(0);
    assert!(
        node.apply_model_requirement("gate", oversized)
            .await
            .is_err()
    );
    node.apply_model_requirement("gate", request(vec![0; 1024]))
        .await
        .unwrap();
    let mut invalid = request(Vec::new());
    invalid.requires[0].channel = "undeclared.v1".into();
    assert!(node.apply_model_requirement("gate", invalid).await.is_err());
    assert_eq!(
        node.model_requirements.lock().await["gate"]["gated"][0]
            .terms
            .len(),
        1024
    );
    node.forward_plugin_event(crate::plugin::PluginMeshEvent::ModelRequirementsWithdraw {
        plugin_id: "gate".into(),
    })
    .await
    .unwrap();
    assert!(node.model_requirements.lock().await.is_empty());
    node.close_endpoint().await;
}

#[tokio::test]
async fn requirement_attaches_by_public_model_id() {
    let node = super::make_test_node(NodeRole::Worker).await.unwrap();
    *node.plugin_manager.lock().await = Some(manager().await);
    let descriptor = ServedModelDescriptor {
        identity: ServedModelIdentity {
            model_name: "local-gguf/sha256-adc287a9".into(),
            source_kind: ModelSourceKind::HuggingFace,
            repository: Some("unsloth/Qwen3-0.6B-GGUF".into()),
            artifact: Some("Qwen3-0.6B-Q4_K_M.gguf".into()),
            ..Default::default()
        },
        ..Default::default()
    };
    let public_id = public_model_id_from_identity(&descriptor.identity).unwrap();
    node.upsert_served_model_descriptor(descriptor).await;
    node.set_hosted_models(vec!["local-gguf/sha256-adc287a9".into()])
        .await;
    let mut requirement = request(vec![42]);
    assert_eq!(public_id, "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf");
    let quant_alias = "unsloth/Qwen3-0.6B-GGUF:Q4_K_M";
    requirement.model = quant_alias.into();
    node.apply_model_requirement("gate", requirement)
        .await
        .unwrap();
    let descriptors = node
        .descriptors_with_requirements(&["local-gguf/sha256-adc287a9".into()])
        .await;
    assert_eq!(descriptors[0].requires.len(), 1);
    assert_eq!(descriptors[0].requires[0].terms, vec![42]);
    let mut peer = super::make_test_peer_info(node.id());
    peer.hosted_models = vec!["local-gguf/sha256-adc287a9".into()];
    peer.serving_models = peer.hosted_models.clone();
    peer.served_model_descriptors = descriptors;
    let mut projected = vec![peer.clone()];
    *node.plugin_manager.lock().await = None;
    assert!(node.model_channels_unavailable(&peer, &public_id).await);
    assert!(node.model_channels_unavailable(&peer, quant_alias).await);
    node.filter_model_requirements(&mut projected).await;
    assert!(projected[0].served_model_descriptors.is_empty());
    assert!(projected[0].hosted_models.is_empty());
    node.close_endpoint().await;
}

#[tokio::test]
async fn unmatched_requirement_warning_resets_after_match_or_withdrawal() {
    let node = super::make_test_node(NodeRole::Worker).await.unwrap();
    *node.plugin_manager.lock().await = Some(manager().await);
    node.apply_model_requirement("gate", request(Vec::new()))
        .await
        .unwrap();
    let key = ("gate".to_string(), "gated".to_string());
    for _ in 0..2 {
        node.descriptors_with_requirements(&[]).await;
        assert_eq!(node.unmatched_model_requirements.lock().await.len(), 1);
        assert!(
            node.unmatched_model_requirements
                .lock()
                .await
                .contains(&key)
        );
    }
    node.descriptors_with_requirements(&["gated".into()]).await;
    assert!(node.unmatched_model_requirements.lock().await.is_empty());
    node.descriptors_with_requirements(&[]).await;
    assert!(
        node.unmatched_model_requirements
            .lock()
            .await
            .contains(&key)
    );
    node.forward_plugin_event(crate::plugin::PluginMeshEvent::ModelRequirementsWithdraw {
        plugin_id: "gate".into(),
    })
    .await
    .unwrap();
    node.descriptors_with_requirements(&[]).await;
    assert!(node.unmatched_model_requirements.lock().await.is_empty());
    node.close_endpoint().await;
}

#[tokio::test]
async fn profiled_gate_preserves_the_other_hosted_route() {
    use crate::proto::node::LegacyModelGate;
    use mesh_llm_membership::model_descriptors::restore_legacy_gates;
    use prost::Message;

    let node = super::make_test_node(NodeRole::Worker).await.unwrap();
    let mut peer = super::make_test_peer_info(node.id());
    peer.hosted_models_known = true;
    peer.hosted_models = vec!["runtime#small".into(), "runtime#large".into()];
    peer.serving_models = peer.hosted_models.clone();
    peer.served_model_descriptors = vec![ServedModelDescriptor {
        identity: ServedModelIdentity {
            model_name: "runtime".into(),
            source_kind: ModelSourceKind::HuggingFace,
            repository: Some("org/model".into()),
            artifact: Some("model-Q4_K_M.gguf".into()),
            ..Default::default()
        },
        ..Default::default()
    }];
    let gate = LegacyModelGate {
        model: "org/model:Q4_K_M#small".into(),
    }
    .encode_to_vec();
    restore_legacy_gates(&[gate], &mut peer.served_model_descriptors).unwrap();
    for base in ["runtime", "org/model:model-Q4_K_M.gguf", "org/model:Q4_K_M"] {
        assert!(!node.model_channels_unavailable(&peer, base).await);
        assert!(
            node.model_channels_unavailable(&peer, &format!("{base}#small"))
                .await
        );
        assert!(
            !node
                .model_channels_unavailable(&peer, &format!("{base}#large"))
                .await
        );
    }
    node.filter_model_requirements(std::slice::from_mut(&mut peer))
        .await;
    assert_eq!(peer.hosted_models, ["runtime#large"]);
    assert!(routes_model(&peer, "org/model:model-Q4_K_M.gguf#large"));
    assert!(!routes_model(&peer, "org/model:model-Q4_K_M.gguf#small"));
    node.close_endpoint().await;
}
