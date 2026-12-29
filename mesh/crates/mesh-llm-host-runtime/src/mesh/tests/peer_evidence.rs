//! Provider eligibility over loopback gossip with a deterministic verifier.
use super::*;
use crate::mesh::NodeRole as LocalRole;
use crate::plugin::{BridgeFuture, PluginManager, PluginRpcBridge, RpcResult, proto};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MESH: &str = "evidence-mesh";

/// Accepts evidence that names the verified node and the local mesh.
struct Verifier(Arc<AtomicUsize>);

impl PluginRpcBridge for Verifier {
    fn handle_request(
        &self,
        _: String,
        _: String,
        params: String,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            let input: Value = serde_json::from_str(&params).unwrap();
            let arguments = &input["arguments"];
            let accepted = arguments["evidence"]["host"] == arguments["node_id"]
                && arguments["evidence"]["mesh"] == arguments["mesh_id"];
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            let result = json!({"accepted": accepted, "valid_until": now.as_secs() + 3600});
            Ok(RpcResult {
                result_json: result.to_string(),
            })
        })
    }
    fn handle_notification(&self, _: String, _: String, _: String) -> BridgeFuture<()> {
        Box::pin(async {})
    }
}

/// A host that publishes evidence naming `host`.
async fn provider(host: Option<&str>) -> Result<Node> {
    let node = make_test_node(LocalRole::Host { http_port: 9337 }).await?;
    node.set_mesh_id(MESH.into()).await;
    let host = host.map_or_else(|| node.id().to_string(), str::to_owned);
    let evidence = json!({"host": host, "mesh": MESH});
    let manager =
        PluginManager::for_test_peer_evidence(Arc::new(Verifier(Arc::default())), Some(evidence));
    *node.plugin_manager.lock().await = Some(manager);
    node.start_accepting();
    Ok(node)
}

async fn observer(calls: &Arc<AtomicUsize>) -> Result<(Node, PluginManager)> {
    let node = make_test_node(LocalRole::Client).await?;
    node.set_mesh_id(MESH.into()).await;
    let manager = PluginManager::for_test_peer_evidence(Arc::new(Verifier(calls.clone())), None);
    *node.plugin_manager.lock().await = Some(manager.clone());
    node.start_accepting();
    Ok((node, manager))
}

/// Makes `provider`'s entry on `observer` serve `model` as a chat model.
async fn serve_model(observer: &Node, provider: &Node, model: &str) {
    provider.set_hosted_models(vec![model.into()]).await;
    let ann = provider.build_local_announcement(provider.snapshot_local_announcement_data().await);
    let mut state = observer.state.lock().await;
    state.test_peer_liveness.insert(provider.id());
    let peer = state.peers.get_mut(&provider.id()).unwrap();
    peer.hosted_models_known = true;
    peer.hosted_models = vec![model.into()];
    peer.serving_models = peer.hosted_models.clone();
    peer.served_model_descriptors = ann.served_model_descriptors;
    for descriptor in &mut peer.served_model_descriptors {
        descriptor
            .metadata
            .get_or_insert_with(Default::default)
            .workload_class = Some(mesh_llm_types::mesh::ModelWorkloadClass::CausalGeneration);
    }
}

/// Model IDs the chat-compatible `/v1/models` offers on `node`.
async fn listed_llms(node: &Node) -> Vec<String> {
    let models = crate::models::discovery::collect(node).await.unwrap();
    let (_, body) = crate::network::openai::models_response(&models, "/v1/models", false);
    body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["id"].as_str().unwrap().to_string())
        .collect()
}

async fn is_routable(node: &Node, target: iroh::EndpointId) -> bool {
    node.routable_peers()
        .await
        .iter()
        .any(|peer| peer.id == target)
}

async fn wait_for_routable(node: &Node, target: iroh::EndpointId) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while !is_routable(node, target).await {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("provider did not become routable within 30 s");
}

#[tokio::test]
async fn peer_evidence_gates_relay_and_routing_to_providers() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let (observer, manager) = observer(&calls).await?;
    let accepted = provider(None).await?;
    let rejected = provider(Some("someone-else")).await?;
    let maintain = || {
        let observer = observer.clone();
        tokio::spawn(async move { observer.maintain_peer_evidence().await })
    };
    let maintenance = maintain();
    for node in [&accepted, &rejected] {
        observer
            .connect_to_peer(node.endpoint_addr_for_advertisement())
            .await?;
    }
    wait_for_routable(&observer, accepted.id()).await;

    // The rejected provider is connected and rejected, so never routable.
    let evidence = rejected
        .plugin_manager()
        .await
        .unwrap()
        .peer_evidence()
        .publications();
    let rejected_node = rejected.id().to_string();
    tokio::time::timeout(Duration::from_secs(30), async {
        while manager
            .peer_evidence()
            .provider_decision(MESH, &rejected_node, &evidence)
            != Some(false)
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("rejected provider was not verified within 30 s");
    assert!(
        observer
            .state
            .lock()
            .await
            .peers
            .contains_key(&rejected.id())
    );
    assert!(!is_routable(&observer, rejected.id()).await);

    // The model list follows routing: only the accepted provider's model is offered.
    serve_model(&observer, &accepted, "accepted-model").await;
    serve_model(&observer, &rejected, "rejected-model").await;
    let listed = listed_llms(&observer).await;
    assert!(listed.contains(&"accepted-model".to_string()), "{listed:?}");
    assert!(
        !listed.contains(&"rejected-model".to_string()),
        "{listed:?}"
    );

    // Gossip relays the accepted provider but not the rejected one.
    let (accepted_record, rejected_record) = {
        let state = observer.state.lock().await;
        let now = crate::mesh::requirements::current_time_unix_ms();
        let signature = |id| {
            state
                .node_records
                .fresh(&id, now)
                .unwrap()
                .signature()
                .to_vec()
        };
        (signature(accepted.id()), signature(rejected.id()))
    };
    let gossip = observer.collect_outbound_gossip().await;
    let relayed = |id| gossip.announcements.iter().any(|ann| ann.addr.id == id);
    let signed = |signature: &[u8]| {
        gossip
            .signed_records
            .iter()
            .any(|record| record.signature == signature)
    };
    assert!(relayed(accepted.id()) && signed(&accepted_record));
    assert!(!relayed(rejected.id()) && !signed(&rejected_record));

    // Its signed record still decides when its own entry claims a client.
    if let Some(peer) = observer.state.lock().await.peers.get_mut(&rejected.id()) {
        peer.role = LocalRole::Client;
        peer.serving_models.clear();
        peer.hosted_models.clear();
        peer.served_model_descriptors.clear();
    }
    let gossip = observer.collect_outbound_gossip().await;
    assert!(
        !gossip
            .signed_records
            .iter()
            .any(|r| r.signature == rejected_record)
    );
    assert!(
        !gossip
            .announcements
            .iter()
            .any(|a| a.addr.id == rejected.id())
    );
    assert!(!is_routable(&observer, rejected.id()).await);

    // Routing reads cached verdicts without calling the verifier again.
    let verified = calls.load(Ordering::SeqCst);
    for _ in 0..3 {
        assert!(is_routable(&observer, accepted.id()).await);
    }
    assert!(!observer.verify_undecided_providers(&manager).await);
    assert_eq!(calls.load(Ordering::SeqCst), verified);

    // A retry using the previously selected provider must recheck the verdict
    // immediately before dispatch, even though the peer is still connected.
    let previously_selected = accepted.id();
    observer
        .open_inference_http_tunnel(previously_selected)
        .await?;

    // A verifier restart withdraws eligibility until the provider is
    // verified again.
    maintenance.abort();
    let _ = maintenance.await;
    manager.peer_evidence().invalidate("evidence");
    assert!(
        observer
            .open_inference_http_tunnel(previously_selected)
            .await
            .unwrap_err()
            .to_string()
            .contains("no current provider verdict")
    );
    assert!(!is_routable(&observer, accepted.id()).await);
    let maintenance = maintain();
    wait_for_routable(&observer, accepted.id()).await;
    assert!(calls.load(Ordering::SeqCst) > verified);

    maintenance.abort();
    for node in [&observer, &accepted, &rejected] {
        node.close_endpoint().await;
    }
    Ok(())
}

/// A buyer with a fresh identity reaches only the peers it connects to: a
/// node with a verifier relays accepted providers, never clients.
#[tokio::test]
async fn a_verifier_relays_accepted_providers_but_no_clients() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let (observer, _) = observer(&calls).await?;
    let accepted = provider(None).await?;
    let buyer = make_test_node(LocalRole::Client).await?;
    buyer.set_mesh_id(MESH.into()).await;
    buyer.start_accepting();
    let maintenance = {
        let observer = observer.clone();
        tokio::spawn(async move { observer.maintain_peer_evidence().await })
    };
    for node in [&accepted, &buyer] {
        observer
            .connect_to_peer(node.endpoint_addr_for_advertisement())
            .await?;
    }
    wait_for_routable(&observer, accepted.id()).await;
    assert!(
        observer
            .peers()
            .await
            .iter()
            .any(|peer| peer.id == buyer.id()),
        "the buyer is a direct peer of the observer"
    );

    let buyer_record = {
        let state = observer.state.lock().await;
        let now = crate::mesh::requirements::current_time_unix_ms();
        state
            .node_records
            .fresh(&buyer.id(), now)
            .expect("the observer holds the buyer's own signed record")
            .signature()
            .to_vec()
    };
    let gossip = observer.collect_outbound_gossip().await;
    let relayed = |id| gossip.announcements.iter().any(|ann| ann.addr.id == id);
    assert!(relayed(accepted.id()));
    assert!(!relayed(buyer.id()));
    assert!(
        !gossip
            .signed_records
            .iter()
            .any(|record| record.signature == buyer_record),
        "the buyer's signed record is not relayed either"
    );
    // The same verdict decides who may move the mesh ID.
    assert!(observer.relays_peer(accepted.id()).await);
    assert!(!observer.relays_peer(buyer.id()).await);

    maintenance.abort();
    for node in [&observer, &accepted, &buyer] {
        node.close_endpoint().await;
    }
    Ok(())
}

/// A worker with a verifier, directly connected to a provider it has
/// accepted and to a client, with its verification loop running.
struct VerifyingWorker {
    worker: Node,
    accepted: Node,
    buyer: Node,
    maintenance: tokio::task::JoinHandle<()>,
}

impl VerifyingWorker {
    async fn start() -> Result<Self> {
        let worker = make_test_node(LocalRole::Worker).await?;
        worker.set_mesh_id(MESH.into()).await;
        *worker.plugin_manager.lock().await = Some(PluginManager::for_test_peer_evidence(
            Arc::new(Verifier(Arc::default())),
            None,
        ));
        worker.start_accepting();
        let accepted = provider(None).await?;
        let buyer = make_test_node(LocalRole::Client).await?;
        buyer.set_mesh_id(MESH.into()).await;
        buyer.start_accepting();
        let maintenance = {
            let worker = worker.clone();
            tokio::spawn(async move { worker.maintain_peer_evidence().await })
        };
        for node in [&accepted, &buyer] {
            worker
                .connect_to_peer(node.endpoint_addr_for_advertisement())
                .await?;
        }
        wait_for_routable(&worker, accepted.id()).await;
        Ok(Self {
            worker,
            accepted,
            buyer,
            maintenance,
        })
    }

    async fn close(self) {
        self.maintenance.abort();
        for node in [&self.worker, &self.accepted, &self.buyer] {
            node.close_endpoint().await;
        }
    }
}

/// Under a verifier, only a provider a node accepts may make it claim or
/// load a stage, so a client cannot make it fetch a model, start a stage or
/// contact the peers a topology names. Reads stay open for planning, and
/// stop stays open so a coordinator whose verdict lapsed can tear down.
#[tokio::test]
async fn under_a_verifier_only_accepted_providers_start_stages() -> Result<()> {
    use crate::inference::skippy::{StageControlRequest, StageStopRequest};
    let setup = VerifyingWorker::start().await?;
    let (worker, accepted, buyer) = (&setup.worker, &setup.accepted, &setup.buyer);
    let starts = [
        StageControlRequest::Claim(identity_test_claim(buyer.id(), 1)),
        StageControlRequest::Load(identity_test_load_request()),
        StageControlRequest::LoadLocal(identity_test_load_request()),
    ];

    for request in &starts {
        let refused = worker
            .authorize_remote_stage_control_request(buyer.id(), request)
            .await
            .expect_err("a client must not make a node claim or load a stage")
            .to_string();
        assert!(refused.contains("evidence"), "{refused}");
    }
    worker
        .authorize_remote_stage_control_request(accepted.id(), &starts[1])
        .await?;
    for request in [
        StageControlRequest::Inventory(identity_test_inventory_request()),
        StageControlRequest::Stop(StageStopRequest {
            topology_id: "topology-a".into(),
            run_id: "run-a".into(),
            stage_id: "stage-1".into(),
            shutdown_generation: 1,
            coordinator_term: 1,
        }),
    ] {
        worker
            .authorize_remote_stage_control_request(buyer.id(), &request)
            .await?;
    }

    setup.close().await;
    Ok(())
}

/// Under a verifier, a client cannot make a node dial back the addresses it
/// advertised, which could be anyone's; an accepted provider still can.
#[tokio::test]
async fn under_a_verifier_only_accepted_providers_get_direct_path_dial_backs() -> Result<()> {
    let setup = VerifyingWorker::start().await?;
    let (worker, accepted, buyer) = (&setup.worker, &setup.accepted, &setup.buyer);
    let advertised = |id| async move { worker.state.lock().await.peers[&id].addr.clone() };

    assert!(
        worker
            .direct_path_request_addr_for_peer(buyer.id(), advertised(buyer.id()).await)
            .await
            .is_none(),
        "a client got a dial-back"
    );
    assert!(
        worker
            .direct_path_request_addr_for_peer(accepted.id(), advertised(accepted.id()).await)
            .await
            .is_some()
    );

    setup.close().await;
    Ok(())
}

/// A public node converges on the lowest mesh ID it hears. Under a
/// verifier, a client announcing a lower ID cannot move it there.
#[tokio::test]
async fn under_a_verifier_a_client_cannot_rename_a_public_mesh() -> Result<()> {
    const LOWER: &str = "0000000000000000";
    let buyer = make_test_node(LocalRole::Client).await?;
    buyer.set_mesh_id_force(LOWER.into()).await;
    buyer.start_accepting();
    for verifier in [true, false] {
        let node = make_configured_test_node(
            LocalRole::Worker,
            crate::MeshRequirements::unrestricted(),
            |node| node.public_mesh = true,
        )
        .await?;
        node.set_mesh_id(MESH.into()).await;
        if verifier {
            let manager =
                PluginManager::for_test_peer_evidence(Arc::new(Verifier(Arc::default())), None);
            *node.plugin_manager.lock().await = Some(manager);
        }
        node.start_accepting();
        node.connect_to_peer(buyer.endpoint_addr_for_advertisement())
            .await?;
        // Without a verifier the node moves, which shows the buyer's ID
        // reached it.
        let expected = if verifier { MESH } else { LOWER };
        assert_eq!(node.mesh_id().await.as_deref(), Some(expected));
        node.close_endpoint().await;
    }
    buyer.close_endpoint().await;
    Ok(())
}

/// Under a verifier, a seller on a lower mesh ID still moves a public node
/// there once its evidence is accepted.
#[tokio::test]
async fn under_a_verifier_an_accepted_provider_moves_a_public_mesh() -> Result<()> {
    const LOWER: &str = "0000000000000000";
    let node = make_configured_test_node(
        LocalRole::Worker,
        crate::MeshRequirements::unrestricted(),
        |node| node.public_mesh = true,
    )
    .await?;
    node.set_mesh_id(MESH.into()).await;
    *node.plugin_manager.lock().await = Some(PluginManager::for_test_peer_evidence(
        Arc::new(Verifier(Arc::default())),
        None,
    ));
    node.start_accepting();
    let maintenance = {
        let node = node.clone();
        tokio::spawn(async move { node.maintain_peer_evidence().await })
    };
    // The node judges evidence under its current mesh ID, which the
    // seller's evidence names.
    let seller = make_test_node(LocalRole::Host { http_port: 9337 }).await?;
    seller.set_mesh_id_force(LOWER.into()).await;
    let evidence = json!({"host": seller.id().to_string(), "mesh": MESH});
    *seller.plugin_manager.lock().await = Some(PluginManager::for_test_peer_evidence(
        Arc::new(Verifier(Arc::default())),
        Some(evidence),
    ));
    seller.start_accepting();

    node.connect_to_peer(seller.endpoint_addr_for_advertisement())
        .await?;
    tokio::time::timeout(Duration::from_secs(30), async {
        while node.mesh_id().await.as_deref() != Some(LOWER) {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("the accepted seller did not move the node to its mesh ID within 30 s");

    maintenance.abort();
    for node in [&node, &seller] {
        node.close_endpoint().await;
    }
    Ok(())
}

#[tokio::test]
async fn peer_evidence_ignores_providers_without_a_signed_record() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let (observer, manager) = observer(&calls).await?;
    let id = make_test_endpoint_id(0x76);
    let mut peer = make_test_peer(id, None, 0);
    peer.role = LocalRole::Host { http_port: 9337 };
    peer.mesh_id = Some(MESH.into());
    peer.serving_models = vec!["forged".into()];
    observer.state.lock().await.peers.insert(id, peer);

    assert!(!observer.verify_undecided_providers(&manager).await);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(!is_routable(&observer, id).await);
    assert!(observer.hosts_for_model("forged").await.is_empty());
    observer.close_endpoint().await;
    Ok(())
}

/// Under a verifier, a client cannot plant peers in this node's table for
/// it to dial and report on: records about other nodes are taken only from
/// a peer this node would relay, while the client's own record still counts.
#[tokio::test]
async fn under_a_verifier_only_accepted_providers_describe_other_nodes() -> Result<()> {
    let calls = Arc::new(AtomicUsize::new(0));
    let (observer, _) = observer(&calls).await?;
    let accepted = provider(None).await?;
    let buyer = make_test_node(LocalRole::Client).await?;
    buyer.set_mesh_id(MESH.into()).await;
    buyer.start_accepting();
    let maintenance = {
        let observer = observer.clone();
        tokio::spawn(async move { observer.maintain_peer_evidence().await })
    };
    for node in [&accepted, &buyer] {
        observer
            .connect_to_peer(node.endpoint_addr_for_advertisement())
            .await?;
    }
    wait_for_routable(&observer, accepted.id()).await;

    // A self-signed record for an identity the sender made up.
    let planted = |seed: u8| {
        let secret = iroh::SecretKey::from_bytes(&[seed; 32]);
        let body = crate::proto::node::NodeRecord {
            role: crate::proto::node::NodeRole::Worker as i32,
            version: crate::VERSION.to_string(),
            serving_models: vec![format!("planted-model-{seed}")],
            hosted_models: vec![format!("planted-model-{seed}")],
            ..Default::default()
        }
        .encode_to_vec();
        let record = mesh_llm_membership::signed_record::VerifiedRecord::sign(
            mesh_llm_membership::signed_record::NODE_RECORD,
            &ed25519_dalek::SigningKey::from_bytes(&secret.to_bytes()),
            1,
            crate::mesh::requirements::current_time_unix_ms(),
            &body,
        );
        let wire = crate::proto::node::SignedNodeRecord {
            signed: record.signed_bytes().to_vec(),
            signature: record.signature().to_vec(),
            hop: None,
        };
        (secret.public(), wire)
    };
    let takes_from = |node: Node, sender: iroh::EndpointId, seed: u8, mut records: Vec<_>| async move {
        let (planted_id, wire) = planted(seed);
        records.push(wire);
        let gossip = crate::protocol::InboundGossip {
            announcements: Vec::new(),
            signed_records: records,
            signed_cache_affinity: Vec::new(),
            peer_index: None,
        };
        node.resolve_inbound_gossip(sender, gossip)
            .await
            .0
            .iter()
            .any(|(addr, _)| addr.id == planted_id)
    };

    // The client sends its own current record along with the planted one,
    // to a verifying node that has held no record of it before.
    let (newcomer, _) = self::observer(&calls).await?;
    let buyer_own = buyer.collect_outbound_gossip().await.signed_records;
    assert!(
        !takes_from(newcomer.clone(), buyer.id(), 0x71, buyer_own).await,
        "a client planted a peer"
    );
    let now = crate::mesh::requirements::current_time_unix_ms();
    assert!(
        newcomer
            .state
            .lock()
            .await
            .node_records
            .fresh(&buyer.id(), now)
            .is_some(),
        "the client's own record still counts"
    );
    assert!(takes_from(observer.clone(), accepted.id(), 0x72, Vec::new()).await);
    // Without a verifier, any peer still describes others.
    let plain = make_test_node(LocalRole::Client).await?;
    assert!(takes_from(plain.clone(), buyer.id(), 0x73, Vec::new()).await);

    maintenance.abort();
    for node in [&observer, &accepted, &buyer, &plain, &newcomer] {
        node.close_endpoint().await;
    }
    Ok(())
}

#[tokio::test]
async fn a_verifier_takes_third_party_descriptions_only_from_signed_records() -> Result<()> {
    let describe = |seed: u8| {
        let id = make_test_endpoint_id(seed);
        let mut ann = super::peer_state_test_announcement(iroh::EndpointAddr {
            id,
            addrs: Default::default(),
        });
        ann.version = Some(crate::VERSION.to_string());
        ann.serving_models = vec!["unsigned-model".into()];
        (ann.addr.clone(), ann)
    };
    let relay = make_test_endpoint_id(0x62);
    let third_party = make_test_endpoint_id(0x61);
    let resolved_ids = |node: Node| async move {
        let gossip = crate::protocol::InboundGossip {
            peer_index: None,
            announcements: vec![describe(0x62), describe(0x61)],
            signed_records: Vec::new(),
            signed_cache_affinity: Vec::new(),
        };
        let ids: Vec<_> = node
            .resolve_inbound_gossip(relay, gossip)
            .await
            .0
            .iter()
            .map(|(addr, _)| addr.id)
            .collect();
        node.close_endpoint().await;
        ids
    };

    // Without a verifier, a relay may still describe a third party unsigned.
    let plain = resolved_ids(make_test_node(LocalRole::Client).await?).await;
    assert!(plain.contains(&relay) && plain.contains(&third_party));

    // With one, only the relay's description of itself is taken.
    let (observer, _) = observer(&Arc::default()).await?;
    let verifying = resolved_ids(observer).await;
    assert!(verifying.contains(&relay));
    assert!(!verifying.contains(&third_party));
    Ok(())
}
