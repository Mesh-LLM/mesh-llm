use super::*;
use crate::types::NodeRole;
use iroh::SecretKey;
use mesh_llm_types::mesh::AdvertisedMemory;
use std::collections::HashMap;

mod peer_capacity;

pub(crate) fn test_endpoint_id(seed: u8) -> EndpointId {
    EndpointId::from(SecretKey::from_bytes(&[seed; 32]).public())
}

pub(crate) fn test_addr(seed: u8) -> EndpointAddr {
    EndpointAddr {
        id: test_endpoint_id(seed),
        addrs: Default::default(),
    }
}

pub(crate) fn test_announcement(ts: Option<u64>) -> PeerAnnouncement {
    PeerAnnouncement {
        peer_rtt_ms: Default::default(),
        addr: test_addr(0x11),
        role: NodeRole::Worker,
        first_joined_mesh_ts: ts,
        models: vec![],
        vram_bytes: 0,
        model_source: None,
        serving_models: vec![],
        hosted_models: None,
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec![],
        version: None,
        model_demand: HashMap::new(),
        mesh_id: None,
        mesh_policy_hash: None,
        gpu_name: None,
        hostname: None,
        is_soc: None,
        gpu_vram: None,
        gpu_reserved_bytes: None,
        memory: None,
        gpu_mem_bandwidth_gbps: None,
        gpu_compute_tflops_fp32: None,
        gpu_compute_tflops_fp16: None,
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![],
        owner_attestation: None,
        genesis_policy: None,
        release_attestation: None,
        direct_admission_proof: None,
        artifact_transfer_supported: true,
        stage_protocol_generation_supported: true,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: true,
        local_gguf_content_id_supported: true,
        decode_batch_policy_supported: true,
        plugin_origin_signature_supported: false,
        private_routing_supported: false,
        persistent_lane_marker_supported: false,
        refuses_peer_model_downloads: false,
        advertised_model_throughput: vec![],
        cache_affinity: None,
        latency_ms: None,
        latency_source: None,
        latency_age_ms: None,
        latency_observer_id: None,
        inference_admission_state: None,
        claimed_log_head: None,
    }
}

const NOW: u64 = 1_800_000_000_000;

fn apply(state: &mut MembershipState, ann: &PeerAnnouncement) -> TransitivePeerUpdate {
    state.apply_accepted_transitive_peer(
        test_endpoint_id(1),
        ann.addr.id,
        &ann.addr,
        ann,
        TransitiveMention {
            bridge_id: test_endpoint_id(2),
            owner_summary: OwnershipSummary::default(),
            now_unix_ms: NOW,
        },
    )
}

#[test]
fn bridge_cannot_admit_peer_or_refresh_direct_liveness() {
    let mut state = MembershipState::default();
    let mut ann = test_announcement(None);
    ann.persistent_lane_marker_supported = true;
    let TransitivePeerUpdate::Added(peer) = apply(&mut state, &ann) else {
        panic!("expected new peer")
    };
    assert!(!peer.is_admitted());
    assert!(!peer.local_gguf_content_id_supported);
    assert!(!peer.stage_protocol_generation_supported);
    assert!(!peer.persistent_lane_marker_supported);
    assert!(peer.last_seen.elapsed() >= Duration::from_secs(PEER_STALE_SECS * 2));
    let last_seen = peer.last_seen;
    let TransitivePeerUpdate::Updated {
        peer,
        changed,
        admitted_count,
    } = apply(&mut state, &ann)
    else {
        panic!("expected existing peer")
    };
    assert_eq!(peer.last_seen, last_seen);
    assert!(!peer.is_admitted());
    assert!(!peer.local_gguf_content_id_supported);
    assert!(!peer.stage_protocol_generation_supported);
    assert!(!changed);
    assert_eq!(admitted_count, None);
    assert_eq!(state.admitted_peer_count(), 0);
}

#[test]
fn requested_models_and_interests_reach_only_direct_peers() {
    let mut state = MembershipState::default();
    let mut ann = test_announcement(None);
    ann.requested_models = vec!["wanted-model".to_string()];
    ann.explicit_model_interests = vec!["org/interesting@main:Q4".to_string()];
    let wants = |peer: &PeerInfo| {
        (
            peer.requested_models.clone(),
            peer.explicit_model_interests.clone(),
        )
    };
    let announced = (
        ann.requested_models.clone(),
        ann.explicit_model_interests.clone(),
    );
    let nothing = (Vec::new(), Vec::new());

    // A relay's copy sets nothing, whether it adds the peer or rewrites it.
    let TransitivePeerUpdate::Added(peer) = apply(&mut state, &ann) else {
        panic!("expected new peer")
    };
    assert_eq!(wants(&peer), nothing);
    let stale = state.peers.get_mut(&ann.addr.id).unwrap();
    stale.requested_models = vec!["stale-model".to_string()];
    stale.explicit_model_interests = vec!["org/stale@main:Q4".to_string()];
    let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &ann) else {
        panic!("expected existing peer")
    };
    assert_eq!(wants(&peer), nothing);

    // A direct peer's own lists are kept, on first contact and on update.
    let mut direct_state = MembershipState::default();
    let (mut direct, _) = direct_state.insert_new_direct_peer(
        ann.addr.id,
        ann.addr.clone(),
        &ann,
        OwnershipSummary::default(),
    );
    assert_eq!(wants(&direct), announced);
    direct.requested_models.clear();
    direct.explicit_model_interests.clear();
    let (direct, ..) = crate::announcements::update_existing_direct_peer(
        &mut direct,
        ann.addr.clone(),
        &ann,
        OwnershipSummary::default(),
        Instant::now(),
    );
    assert_eq!(wants(&direct), announced);

    // ...but they are not passed on.
    let relayed = crate::announcements::announcement_from_peer(&direct);
    assert!(relayed.requested_models.is_empty());
    assert!(relayed.explicit_model_interests.is_empty());
}

#[test]
fn dead_peer_quarantine_expires_but_local_peer_is_always_ignored() {
    let mut state = MembershipState::default();
    let mut ann = test_announcement(None);
    state.dead_peers.insert(ann.addr.id, Instant::now());
    assert!(matches!(
        apply(&mut state, &ann),
        TransitivePeerUpdate::Ignored
    ));
    assert!(state.peers.is_empty());
    state
        .dead_peers
        .insert(ann.addr.id, Instant::now() - DEAD_PEER_TTL);
    assert!(matches!(
        apply(&mut state, &ann),
        TransitivePeerUpdate::Added(_)
    ));
    ann.addr = test_addr(1);
    assert!(matches!(
        apply(&mut state, &ann),
        TransitivePeerUpdate::Ignored
    ));
    assert_eq!(state.peers.len(), 1);
}

#[test]
fn direct_admission_promotes_transitive_peer_and_clears_policy_rejection() {
    let mut state = MembershipState::default();
    let mut ann = test_announcement(None);
    ann.persistent_lane_marker_supported = true;
    apply(&mut state, &ann);
    state
        .policy_rejected_peers
        .insert(ann.addr.id, Default::default());
    let now = Instant::now();
    let update = state
        .upsert_existing_direct_peer(
            ann.addr.id,
            ann.addr.clone(),
            &ann,
            OwnershipSummary::default(),
            now,
        )
        .expect("existing transitive peer");
    assert!(update.peer.is_admitted());
    assert!(update.publish_count);
    assert!(update.peer.local_gguf_content_id_supported);
    assert!(update.peer.persistent_lane_marker_supported);
    assert_eq!(update.peer.last_seen, now);
    assert_eq!(update.admitted_count, 1);
    assert!(!state.policy_rejected_peers.contains_key(&ann.addr.id));
}

#[test]
fn transitive_serving_update_preserves_live_direct_state_and_proof() {
    let mut state = MembershipState::default();
    let mut ann = test_announcement(None);
    let (direct, count) = state.insert_new_direct_peer(
        ann.addr.id,
        ann.addr.clone(),
        &ann,
        OwnershipSummary {
            owner_id: Some("direct-owner".into()),
            verified: true,
            ..Default::default()
        },
    );
    assert_eq!(count, 1);
    ann.serving_models.push("model".into());
    let TransitivePeerUpdate::Updated {
        peer,
        changed,
        admitted_count,
    } = apply(&mut state, &ann)
    else {
        panic!("expected update")
    };
    assert!(!changed);
    assert_eq!(admitted_count, None);
    assert_eq!(peer.serving_models, direct.serving_models);
    assert_eq!(peer.owner_summary, direct.owner_summary);
    assert_eq!(peer.last_seen, direct.last_seen);
    assert!(peer.is_admitted());
}

#[test]
fn a_relay_cannot_restore_v17_after_a_direct_withdrawal_goes_stale() {
    let mut state = MembershipState::default();
    let mut relayed = test_announcement(None);
    relayed.stage_protocol_v17_supported = true;
    let id = relayed.addr.id;
    let TransitivePeerUpdate::Added(peer) = apply(&mut state, &relayed) else {
        panic!("expected new peer");
    };
    assert!(peer.stage_protocol_v17_supported);

    // A relay can lower a known, unpinned budget, so the VRAM assertion
    // below proves that the stale record was actually refreshed.
    let mut direct = test_announcement(None);
    direct.vram_bytes = 2048;
    direct.memory = Some(AdvertisedMemory {
        total_bytes: direct.vram_bytes,
        usable_bytes: direct.vram_bytes,
        ..Default::default()
    });
    let stale = Instant::now() - Duration::from_secs(PEER_STALE_SECS + 1);
    state
        .upsert_existing_direct_peer(
            id,
            direct.addr.clone(),
            &direct,
            OwnershipSummary::default(),
            stale,
        )
        .unwrap();
    assert!(!state.has_fresh_direct_admission(&id));

    // The bridge can refresh the stale record but cannot restore V17.
    relayed.vram_bytes = 1024;
    let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &relayed) else {
        panic!("expected existing peer");
    };
    assert_eq!(peer.vram_bytes, 1024);
    assert_eq!(peer.memory, None);
    assert!(peer.stage_protocol_generation_supported);
    assert!(!peer.stage_protocol_v17_supported);
}

#[test]
fn a_stale_direct_budget_cannot_be_raised_or_replaced_when_hidden() {
    let mut state = MembershipState::default();
    let mut direct = test_announcement(None);
    let id = direct.addr.id;
    state.insert_new_direct_peer(
        id,
        direct.addr.clone(),
        &direct,
        OwnershipSummary::default(),
    );
    let stale = Instant::now() - Duration::from_secs(PEER_STALE_SECS + 1);
    for (budget, disclosed, offered) in [(0, false, 1024), (2048, false, 1024), (1024, true, 2048)]
    {
        direct.vram_bytes = budget;
        direct.memory = disclosed.then_some(AdvertisedMemory {
            total_bytes: budget,
            usable_bytes: budget,
            ..Default::default()
        });
        state
            .upsert_existing_direct_peer(
                id,
                direct.addr.clone(),
                &direct,
                OwnershipSummary::default(),
                stale,
            )
            .unwrap();
        let mut relayed = test_announcement(None);
        relayed.vram_bytes = offered;
        relayed.hostname = Some("refreshed".into());
        let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &relayed) else {
            panic!("expected existing peer");
        };
        assert_eq!(peer.hostname, relayed.hostname);
        assert_eq!(peer.vram_bytes, budget);
        assert_eq!(peer.memory, direct.memory);
    }
}

#[test]
fn disallowed_removal_preserves_quarantine_and_rejection_records() {
    let mut state = MembershipState::default();
    let ann = test_announcement(None);
    state.insert_new_direct_peer(
        ann.addr.id,
        ann.addr.clone(),
        &ann,
        OwnershipSummary::default(),
    );
    state.dead_peers.insert(ann.addr.id, Instant::now());
    state.requirement_rejected_peers.insert(ann.addr.id);
    state
        .policy_rejected_peers
        .insert(ann.addr.id, Default::default());
    assert_eq!(state.remove_disallowed_peer(ann.addr.id), Some(0));
    assert_eq!(state.remove_disallowed_peer(ann.addr.id), None);
    assert!(state.dead_peers.contains_key(&ann.addr.id));
    assert!(state.requirement_rejected_peers.contains(&ann.addr.id));
    assert!(state.policy_rejected_peers.contains_key(&ann.addr.id));
}

#[test]
fn full_removal_clears_rejections_even_without_a_peer() {
    let mut state = MembershipState::default();
    let ann = test_announcement(None);
    let id = ann.addr.id;
    state.insert_new_direct_peer(id, ann.addr.clone(), &ann, OwnershipSummary::default());
    state.dead_peers.insert(id, Instant::now());
    state.requirement_rejected_peers.insert(id);
    state.policy_rejected_peers.insert(id, Default::default());
    let removed = state.remove_peer(id).expect("peer removal");
    assert_eq!(removed.peer.id, id);
    assert_eq!(removed.admitted_count, 0);
    assert_eq!(removed.remaining_count, 0);
    assert!(state.dead_peers.contains_key(&id));
    assert!(!state.requirement_rejected_peers.contains(&id));
    assert!(!state.policy_rejected_peers.contains_key(&id));
    state.requirement_rejected_peers.insert(id);
    state.policy_rejected_peers.insert(id, Default::default());
    assert!(state.remove_peer(id).is_none());
    assert!(!state.requirement_rejected_peers.contains(&id));
    assert!(!state.policy_rejected_peers.contains_key(&id));
}

#[test]
fn pruning_requires_both_direct_and_transitive_contact_to_be_stale() {
    let mut state = MembershipState::default();
    let ann = test_announcement(None);
    let id = ann.addr.id;
    state.insert_new_direct_peer(id, ann.addr.clone(), &ann, OwnershipSummary::default());
    let cutoff = Instant::now() - Duration::from_secs(10);
    let peer = state.peers.get_mut(&id).unwrap();
    peer.last_seen = cutoff - Duration::from_secs(1);
    assert!(state.stale_peers(cutoff).is_empty());
    state.peers.get_mut(&id).unwrap().last_mentioned = cutoff - Duration::from_secs(1);
    assert_eq!(state.stale_peers(cutoff), vec![id]);
    state.peers.get_mut(&id).unwrap().last_seen = Instant::now();
    assert!(state.stale_peers(cutoff).is_empty());
}

#[test]
fn heartbeat_gc_expires_each_cooldown_without_removing_peer_records() {
    let mut state = MembershipState::default();
    let ann = test_announcement(None);
    let expired_id = ann.addr.id;
    let live_id = test_endpoint_id(2);
    state.insert_new_direct_peer(
        expired_id,
        ann.addr.clone(),
        &ann,
        OwnershipSummary::default(),
    );
    let now = Instant::now();
    state.dead_peers.insert(expired_id, now - DEAD_PEER_TTL);
    state.dead_peers.insert(live_id, now);
    state.peer_down_rejections.insert(
        (live_id, expired_id),
        now - Duration::from_secs(PEER_DOWN_REPORTER_COOLDOWN_SECS),
    );
    state
        .peer_down_rejections
        .insert((expired_id, live_id), now);
    state
        .direct_path_request_last_at
        .insert(expired_id, now - Duration::from_secs(120));
    state.direct_path_request_last_at.insert(live_id, now);
    assert_eq!(
        state.retain_live_heartbeat_state(Duration::from_secs(120)),
        vec![expired_id]
    );
    assert_eq!(state.dead_peers.len(), 1);
    assert!(state.dead_peers.contains_key(&live_id));
    assert_eq!(state.peer_down_rejections.len(), 1);
    assert!(
        state
            .peer_down_rejections
            .contains_key(&(expired_id, live_id))
    );
    assert_eq!(state.direct_path_request_last_at.len(), 1);
    assert!(state.direct_path_request_last_at.contains_key(&live_id));
    assert!(state.peers.contains_key(&expired_id));
}

#[test]
fn the_last_certificate_of_a_peer_outlives_its_entry_for_a_while() {
    let owner = mesh_llm_identity::OwnerKeypair::generate();
    let mut ann = test_announcement(None);
    let id = ann.addr.id;
    let mut state = MembershipState::default();
    for removal in [
        |state: &mut MembershipState, id| state.remove_peer(id).is_some(),
        |state: &mut MembershipState, id| state.remove_disallowed_peer(id).is_some(),
    ] {
        let certificate =
            mesh_llm_identity::sign_node_ownership(&owner, id.as_bytes(), u64::MAX, None, None)
                .unwrap();
        ann.owner_attestation = Some(certificate.clone());
        state.insert_new_direct_peer(id, ann.addr.clone(), &ann, OwnershipSummary::default());
        assert_eq!(state.latest_certificate(&id), Some(&certificate));
        assert!(removal(&mut state, id));
        state.retain_live_heartbeat_state(Duration::ZERO);
        assert_eq!(state.latest_certificate(&id), Some(&certificate));
    }

    let left = &mut state.departed_certificates.get_mut(&id).unwrap().0;
    *left -= DEAD_PEER_TTL;
    state.retain_live_heartbeat_state(Duration::ZERO);
    assert_eq!(state.latest_certificate(&id), None);
}

fn receipt_descriptors(peer: &PeerInfo) -> Vec<bool> {
    peer.served_model_descriptors
        .iter()
        .map(|descriptor| descriptor.receipts)
        .collect()
}

#[test]
fn only_the_peer_itself_can_say_it_issues_receipts() {
    let mut ann = test_announcement(None);
    ann.served_model_descriptors = vec![mesh_llm_types::mesh::ServedModelDescriptor {
        receipts: true,
        ..Default::default()
    }];
    // a peer this node learns of through a bridge
    let mut state = MembershipState::default();
    let TransitivePeerUpdate::Added(peer) = apply(&mut state, &ann) else {
        panic!("expected new peer")
    };
    assert_eq!(receipt_descriptors(&peer), [false]);
    // a direct peer that has gone stale, whose record a bridge may rewrite
    let mut state = MembershipState::default();
    let id = ann.addr.id;
    let (direct, _) =
        state.insert_new_direct_peer(id, ann.addr.clone(), &ann, OwnershipSummary::default());
    assert_eq!(receipt_descriptors(&direct), [true]);
    if let Some(peer) = state.peers.get_mut(&id) {
        peer.last_seen = Instant::now() - Duration::from_secs(PEER_STALE_SECS * 2);
    }
    let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &ann) else {
        panic!("expected update")
    };
    assert_eq!(receipt_descriptors(&peer), [false]);
    // its own announcement says it again
    let update = state
        .upsert_existing_direct_peer(
            id,
            ann.addr.clone(),
            &ann,
            OwnershipSummary::default(),
            Instant::now(),
        )
        .expect("known peer");
    assert_eq!(receipt_descriptors(&update.peer), [true]);
}
