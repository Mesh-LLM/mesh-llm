use crate::protocol::InboundGossip;
use mesh_llm_membership::signed_record::{CACHE_AFFINITY_RECORD, NODE_RECORD, VerifiedRecord};
use prost::Message;

mod strict_policy {
    use super::*;
    include!("strict_signed_records.rs");
}

mod compatibility {
    use super::*;
    include!("signed_record_compatibility.rs");
}

#[path = "bounded_exchange.rs"]
mod bounded_exchange;
#[path = "compact_exchange.rs"]
mod compact_exchange;
#[cfg(unix)]
#[path = "exchange_cost.rs"]
mod exchange_cost;
mod unadmitted_decodes;

fn signing_key(seed: u8) -> ed25519_dalek::SigningKey {
    ed25519_dalek::SigningKey::from_bytes(&[seed; 32])
}

/// A worker's signed record, with a field this build does not know appended
/// to show relays keep bytes they cannot interpret.
fn signed_worker_record(seed: u8, seq: u64, model: &str) -> crate::proto::node::SignedNodeRecord {
    let mut body = crate::proto::node::NodeRecord {
        role: crate::proto::node::NodeRole::Worker as i32,
        version: crate::VERSION.to_string(),
        serving_models: vec![model.to_string()],
        hosted_models: vec![model.to_string()],
        ..Default::default()
    }
    .encode_to_vec();
    body.extend_from_slice(&[0x9a, 0x06, 0x03, b'n', b'e', b'w']);
    let record = VerifiedRecord::sign(
        NODE_RECORD,
        &signing_key(seed),
        seq,
        current_time_unix_ms(),
        &body,
    );
    crate::proto::node::SignedNodeRecord {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
        hop: None,
    }
}

/// Cache-affinity evidence for `model`, tagged with `epoch` so tests can
/// tell which copy was applied.
fn cache_advertisement(model: &str, epoch: u64) -> crate::proto::node::CacheAffinityAdvertisement {
    crate::proto::node::CacheAffinityAdvertisement {
        salt: vec![3; 32],
        epoch,
        generated_at_unix_ms: current_time_unix_ms(),
        ttl_ms: 120_000,
        entries: vec![crate::proto::node::CacheAffinityEntry {
            model_name: model.to_string(),
            prefix_digest: vec![7; 16],
            matched_tokens: 64,
            suffix_prefill_tokens: 8,
            tier: crate::proto::node::CacheTier::L1 as i32,
            ..Default::default()
        }],
    }
}

fn signed_cache_affinity(
    seed: u8,
    seq: u64,
    model: &str,
    epoch: u64,
) -> crate::proto::node::SignedCacheAffinity {
    let record = VerifiedRecord::sign(
        CACHE_AFFINITY_RECORD,
        &signing_key(seed),
        seq,
        current_time_unix_ms(),
        &cache_advertisement(model, epoch).encode_to_vec(),
    );
    crate::proto::node::SignedCacheAffinity {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
    }
}

fn unsigned_worker(seed: u8, model: &str) -> (EndpointAddr, PeerAnnouncement) {
    let mut ann = test_announcement(None);
    ann.addr = test_addr(seed);
    ann.version = Some(crate::VERSION.to_string());
    ann.serving_models = vec![model.to_string()];
    ann.hosted_models = Some(vec![model.to_string()]);
    (ann.addr.clone(), ann)
}

fn unsigned_cache_affinity(
    model: &str,
    epoch: u64,
) -> Option<mesh_llm_routing::cache_inventory::CacheAffinityAdvertisement> {
    crate::protocol::proto_cache_affinity_to_local(&cache_advertisement(model, epoch))
}

async fn receive_frame(
    node: &Node,
    relay_seed: u8,
    mut frame: InboundGossip,
) -> Vec<(EndpointAddr, PeerAnnouncement)> {
    let relay = test_endpoint_id(relay_seed);
    if frame.announcements.iter().all(|(addr, _)| addr.id != relay) {
        frame
            .announcements
            .push(unsigned_worker(relay_seed, "relay-model"));
    }
    let (resolved, _) = node.resolve_inbound_gossip(relay, frame).await;
    node.apply_announced_peers(relay, &resolved, None, None, true)
        .await
        .expect("gossip applies");
    resolved
}

async fn receive(
    node: &Node,
    relay_seed: u8,
    announcements: Vec<(EndpointAddr, PeerAnnouncement)>,
    signed_records: Vec<crate::proto::node::SignedNodeRecord>,
) -> Vec<(EndpointAddr, PeerAnnouncement)> {
    receive_frame(
        node,
        relay_seed,
        InboundGossip {
            peer_index: None,
            announcements,
            signed_records,
            signed_cache_affinity: Vec::new(),
        },
    )
    .await
}

fn ids(resolved: &[(EndpointAddr, PeerAnnouncement)]) -> Vec<EndpointId> {
    resolved.iter().map(|(addr, _)| addr.id).collect()
}

async fn serving_models(node: &Node, seed: u8) -> Option<Vec<String>> {
    node.state
        .lock()
        .await
        .peers
        .get(&test_endpoint_id(seed))
        .map(|peer| peer.serving_models.clone())
}

async fn cache_epoch(node: &Node, seed: u8) -> Option<u64> {
    node.state
        .lock()
        .await
        .peers
        .get(&test_endpoint_id(seed))
        .and_then(|peer| peer.cache_affinity.as_ref())
        .map(|advertisement| advertisement.epoch)
}

#[tokio::test]
async fn outbound_gossip_carries_signed_records_of_this_node() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();

    let first = node.collect_outbound_gossip().await;
    let second = node.collect_outbound_gossip().await;

    let [own] = first.signed_records.as_slice() else {
        panic!("expected only this node's record");
    };
    let verified = VerifiedRecord::verify(NODE_RECORD, &own.signed, &own.signature).unwrap();
    assert_eq!(verified.endpoint_id(), node.id());
    assert_eq!(
        crate::proto::node::NodeRecord::decode(verified.body())
            .unwrap()
            .version,
        crate::VERSION.to_string()
    );
    assert_eq!(
        second.signed_records, first.signed_records,
        "an unchanged record is not re-signed"
    );
    let [own_cache] = first.signed_cache_affinity.as_slice() else {
        panic!("expected only this node's cache affinity");
    };
    let verified = VerifiedRecord::verify(
        CACHE_AFFINITY_RECORD,
        &own_cache.signed,
        &own_cache.signature,
    )
    .unwrap();
    assert_eq!(verified.endpoint_id(), node.id());
    assert!(
        first
            .announcements
            .iter()
            .any(|ann| ann.addr.id == node.id() && ann.cache_affinity.is_some()),
        "older nodes still get the unsigned announcement and cache affinity"
    );
}

#[tokio::test]
async fn relayed_record_is_applied_and_forwarded_byte_for_byte() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let record = signed_worker_record(0x61, 1, "signed-model");

    let resolved = receive(&node, 0x62, Vec::new(), vec![record.clone()]).await;

    assert!(ids(&resolved).contains(&test_endpoint_id(0x61)));
    assert_eq!(
        serving_models(&node, 0x61).await,
        Some(vec!["signed-model".to_string()])
    );
    let outbound = node.collect_outbound_gossip().await;
    let forwarded = outbound
        .signed_records
        .iter()
        .find(|wire| wire.signed == record.signed)
        .expect("record is forwarded with its original bytes");
    assert_eq!(forwarded.signature, record.signature);
    assert!(forwarded.hop.is_some(), "the relay adds its own hop view");
}

#[tokio::test]
async fn a_relayed_record_sets_no_requested_models_or_interests() {
    // Signed bytes are relayed unchanged, so the receiver is the one that
    // keeps a third party's requested models and model interests to that
    // party's direct peers.
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let body = crate::proto::node::NodeRecord {
        role: crate::proto::node::NodeRole::Worker as i32,
        version: crate::VERSION.to_string(),
        serving_models: vec!["signed-model".to_string()],
        hosted_models: vec!["signed-model".to_string()],
        requested_models: vec!["wanted-model".to_string()],
        explicit_model_interests: vec!["org/interesting@main:Q4".to_string()],
        ..Default::default()
    }
    .encode_to_vec();
    let record = VerifiedRecord::sign(
        NODE_RECORD,
        &signing_key(0x61),
        1,
        current_time_unix_ms(),
        &body,
    );
    let wire = crate::proto::node::SignedNodeRecord {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
        hop: None,
    };

    receive(&node, 0x62, Vec::new(), vec![wire]).await;

    assert_eq!(
        serving_models(&node, 0x61).await,
        Some(vec!["signed-model".to_string()])
    );
    let state = node.state.lock().await;
    let peer = &state.peers[&test_endpoint_id(0x61)];
    assert!(peer.requested_models.is_empty());
    assert!(peer.explicit_model_interests.is_empty());
}

#[tokio::test]
async fn record_replaces_its_unsigned_twin_but_keeps_its_cache_affinity() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let mut twin = unsigned_worker(0x61, "relay-view-model");
    twin.1.cache_affinity = Some(
        mesh_llm_routing::cache_inventory::CacheAffinityAdvertisement {
            salt: [3; mesh_llm_routing::cache_inventory::CACHE_AFFINITY_SALT_BYTES],
            epoch: 7,
            generated_at_unix_ms: current_time_unix_ms(),
            ttl_ms: 120_000,
            entries: Vec::new(),
        },
    );

    receive(
        &node,
        0x62,
        vec![twin],
        vec![signed_worker_record(0x61, 1, "signed-model")],
    )
    .await;

    let state = node.state.lock().await;
    let peer = state
        .peers
        .get(&test_endpoint_id(0x61))
        .expect("peer added");
    assert_eq!(peer.serving_models, vec!["signed-model".to_string()]);
    assert_eq!(
        peer.cache_affinity
            .as_ref()
            .map(|advertisement| advertisement.epoch),
        Some(7)
    );
}

#[tokio::test]
async fn unsigned_announcements_from_older_relays_still_apply() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    receive(
        &node,
        0x62,
        Vec::new(),
        vec![signed_worker_record(0x61, 1, "signed-model")],
    )
    .await;

    // A relay that predates signed records only sends unsigned entries.
    let resolved = receive(
        &node,
        0x63,
        vec![unsigned_worker(0x61, "unsigned-model")],
        Vec::new(),
    )
    .await;

    assert!(ids(&resolved).contains(&test_endpoint_id(0x61)));
    assert_eq!(
        serving_models(&node, 0x61).await,
        Some(vec!["unsigned-model".to_string()])
    );
}

#[tokio::test]
async fn relays_can_only_move_a_record_forward() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    receive(
        &node,
        0x62,
        Vec::new(),
        vec![signed_worker_record(0x61, 5, "newer-model")],
    )
    .await;

    receive(
        &node,
        0x63,
        Vec::new(),
        vec![signed_worker_record(0x61, 4, "older-model")],
    )
    .await;

    assert_eq!(
        serving_models(&node, 0x61).await,
        Some(vec!["newer-model".to_string()])
    );
}

#[tokio::test]
async fn forged_record_is_dropped_and_its_unsigned_twin_applies() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let mut forged = signed_worker_record(0x61, 1, "forged-model");
    let last = forged.signed.len() - 1;
    forged.signed[last] ^= 0x01;

    receive(
        &node,
        0x62,
        vec![unsigned_worker(0x61, "relay-view-model")],
        vec![forged],
    )
    .await;

    assert_eq!(
        serving_models(&node, 0x61).await,
        Some(vec!["relay-view-model".to_string()])
    );
    assert!(
        !node
            .state
            .lock()
            .await
            .node_records
            .contains(&test_endpoint_id(0x61)),
        "a forged record is never held or relayed"
    );
}

#[tokio::test]
async fn unsigned_announcements_still_work_for_nodes_without_records() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();

    let resolved = receive(
        &node,
        0x62,
        vec![unsigned_worker(0x64, "legacy-model")],
        Vec::new(),
    )
    .await;

    assert!(ids(&resolved).contains(&test_endpoint_id(0x64)));
    assert_eq!(
        serving_models(&node, 0x64).await,
        Some(vec!["legacy-model".to_string()])
    );
}

#[tokio::test]
async fn signed_cache_affinity_replaces_the_unsigned_copy_and_is_forwarded() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let mut twin = unsigned_worker(0x61, "signed-model");
    twin.1.cache_affinity = unsigned_cache_affinity("signed-model", 1);
    let signed = signed_cache_affinity(0x61, 1, "signed-model", 2);

    receive_frame(
        &node,
        0x62,
        InboundGossip {
            peer_index: None,
            announcements: vec![twin],
            signed_records: vec![signed_worker_record(0x61, 1, "signed-model")],
            signed_cache_affinity: vec![signed.clone()],
        },
    )
    .await;

    assert_eq!(cache_epoch(&node, 0x61).await, Some(2));
    let outbound = node.collect_outbound_gossip().await;
    assert!(
        outbound
            .signed_cache_affinity
            .iter()
            .any(|wire| wire.signed == signed.signed && wire.signature == signed.signature),
        "cache affinity is forwarded with its original bytes"
    );
}

/// Rejected relayed versions preserve a live direct peer and its signed records.
#[tokio::test]
async fn rejected_transitive_version_preserves_fresh_direct_peer_and_signed_records() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let peer_seed = 0x67;
    let peer_id = test_endpoint_id(peer_seed);
    let addr = test_addr(peer_seed);
    let bridge_seed = 0x68;
    let mut direct = unsigned_worker(peer_seed, "direct-model").1;

    receive_frame(
        &node,
        bridge_seed,
        InboundGossip {
            peer_index: None,
            announcements: vec![(addr.clone(), direct.clone())],
            signed_records: vec![signed_worker_record(peer_seed, 1, "direct-model")],
            signed_cache_affinity: vec![signed_cache_affinity(peer_seed, 1, "direct-model", 7)],
        },
    )
    .await;
    node.add_peer(peer_id, addr.clone(), &direct, None).await;

    let (direct_seen, admitted_count) = {
        let state = node.state.lock().await;
        let peer = state.peers.get(&peer_id).expect("direct peer");
        assert!(peer.is_admitted());
        assert!(state.node_records.contains(&peer_id));
        assert!(state.cache_affinity_records.contains(&peer_id));
        (peer.last_seen, state.admitted_peer_count())
    };

    direct.version = Some("0.57.0".to_string());
    node.update_transitive_peer(peer_id, &addr, &direct, test_endpoint_id(bridge_seed))
        .await;

    let state = node.state.lock().await;
    let peer = state
        .peers
        .get(&peer_id)
        .expect("unsupported relayed version must not remove a fresh direct peer");
    assert!(peer.is_admitted());
    assert_eq!(peer.last_seen, direct_seen);
    assert_eq!(peer.serving_models, vec!["direct-model".to_string()]);
    assert_eq!(state.admitted_peer_count(), admitted_count);
    assert!(state.node_records.contains(&peer_id));
    assert!(state.cache_affinity_records.contains(&peer_id));
    drop(state);

    {
        let mut state = node.state.lock().await;
        state
            .peers
            .get_mut(&peer_id)
            .expect("direct peer")
            .last_seen = std::time::Instant::now()
            - std::time::Duration::from_secs(mesh_llm_membership::peer_state::PEER_STALE_SECS + 1);
    }
    node.update_transitive_peer(peer_id, &addr, &direct, test_endpoint_id(bridge_seed))
        .await;

    let state = node.state.lock().await;
    assert!(!state.peers.contains_key(&peer_id));
    assert!(!state.node_records.contains(&peer_id));
    assert!(!state.cache_affinity_records.contains(&peer_id));
}

#[tokio::test]
async fn signed_cache_affinity_applies_to_peers_known_only_by_unsigned_entries() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();

    receive_frame(
        &node,
        0x62,
        InboundGossip {
            peer_index: None,
            announcements: vec![unsigned_worker(0x61, "legacy-model")],
            signed_records: Vec::new(),
            signed_cache_affinity: vec![signed_cache_affinity(0x61, 1, "legacy-model", 5)],
        },
    )
    .await;

    assert_eq!(cache_epoch(&node, 0x61).await, Some(5));
}

#[tokio::test]
async fn forged_cache_affinity_falls_back_to_the_unsigned_copy() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let mut twin = unsigned_worker(0x61, "legacy-model");
    twin.1.cache_affinity = unsigned_cache_affinity("legacy-model", 1);
    let mut forged = signed_cache_affinity(0x61, 1, "legacy-model", 9);
    let last = forged.signed.len() - 1;
    forged.signed[last] ^= 0x01;

    receive_frame(
        &node,
        0x62,
        InboundGossip {
            peer_index: None,
            announcements: vec![twin],
            signed_records: Vec::new(),
            signed_cache_affinity: vec![forged],
        },
    )
    .await;

    assert_eq!(cache_epoch(&node, 0x61).await, Some(1));
    assert!(
        !node
            .state
            .lock()
            .await
            .cache_affinity_records
            .contains(&test_endpoint_id(0x61))
    );
}

#[tokio::test]
async fn cache_affinity_for_models_the_peer_does_not_route_is_dropped() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();

    receive_frame(
        &node,
        0x62,
        InboundGossip {
            peer_index: None,
            announcements: vec![unsigned_worker(0x61, "served-model")],
            signed_records: Vec::new(),
            signed_cache_affinity: vec![signed_cache_affinity(0x61, 1, "other-model", 5)],
        },
    )
    .await;

    let state = node.state.lock().await;
    let advertisement = state
        .peers
        .get(&test_endpoint_id(0x61))
        .and_then(|peer| peer.cache_affinity.as_ref())
        .expect("advertisement kept");
    assert!(advertisement.entries.is_empty());
}

async fn reply(node: &Node, remote: EndpointId) -> crate::protocol::OutboundGossip {
    let scope = node.reply_scope(remote).await;
    node.collect_gossip_reply(remote, scope, None).await
}

#[tokio::test]
async fn repeat_inbound_gossip_gets_own_announcement_only_until_the_interval_passes() {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    receive(
        &node,
        0x62,
        vec![unsigned_worker(0x61, "third-party-model")],
        vec![signed_worker_record(0x63, 1, "signed-model")],
    )
    .await;
    let stranger = test_endpoint_id(0x70);
    let other = test_endpoint_id(0x71);

    let first = reply(&node, stranger).await;
    assert!(first.announcements.len() > 1, "first reply is the full table");
    assert!(first.signed_records.len() > 1);
    // A restart or a retry inside the window still gets the table.
    for _ in 1..3 {
        let retry = reply(&node, stranger).await;
        assert!(retry.announcements.len() > 1, "allowance covers retries");
    }

    let repeat = reply(&node, stranger).await;
    assert_eq!(repeat.announcements.len(), 1);
    assert_eq!(repeat.announcements[0].addr.id, node.id());
    assert_eq!(repeat.signed_records.len(), 1, "only our own signed record");

    let unrelated = reply(&node, other).await;
    assert!(unrelated.announcements.len() > 1, "limit is per remote");

    // Rewind the recorded reply past the interval instead of sleeping.
    node.gossip_reply_limiter.age_for_tests(
        stranger,
        crate::mesh::gossip::reply_limit::FULL_REPLY_INTERVAL,
    );
    let after = reply(&node, stranger).await;
    assert!(after.announcements.len() > 1, "full table again after the interval");
}
