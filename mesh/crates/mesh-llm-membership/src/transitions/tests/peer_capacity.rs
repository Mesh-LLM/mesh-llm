use super::*;
use crate::announcements::announcement_from_peer;
use crate::peer_state::AdvertisedGpuBandwidth;

fn direct_peer() -> PeerInfo {
    let ann = test_announcement(None);
    MembershipState::default()
        .insert_new_direct_peer(
            ann.addr.id,
            ann.addr.clone(),
            &ann,
            OwnershipSummary::default(),
        )
        .0
}

fn memory() -> AdvertisedMemory {
    AdvertisedMemory {
        total_bytes: 12_000_000_000,
        configured_reserve_bytes: 2_000_000_000,
        usable_bytes: 10_000_000_000,
        ..Default::default()
    }
}

#[test]
fn transitive_peer_update_refreshes_memory_only_when_advertised() {
    let advertised = memory();
    let mut existing = direct_peer();
    existing.vram_bytes = advertised.usable_bytes;
    existing.memory = Some(advertised);

    let mut ann = test_announcement(None);
    ann.vram_bytes = existing.vram_bytes;
    apply_transitive_ann(&mut existing, &ann.addr, &ann, test_endpoint_id(0xee), NOW);
    assert_eq!(
        existing.memory,
        Some(advertised),
        "a relay without the block keeps the last advertised one"
    );

    let refreshed = AdvertisedMemory {
        configured_reserve_bytes: 3_000_000_000,
        usable_bytes: 9_000_000_000,
        ..advertised
    };
    ann.vram_bytes = refreshed.usable_bytes;
    ann.memory = Some(refreshed);
    apply_transitive_ann(&mut existing, &ann.addr, &ann, test_endpoint_id(0xee), NOW);
    assert_eq!(existing.memory, Some(refreshed));
}

#[test]
fn a_relay_cannot_assert_or_remove_a_direct_worker_device_pin() {
    let mut peer = direct_peer();
    let mut ann = test_announcement(None);
    ann.vram_bytes = peer.vram_bytes;
    for pinned in [false, true] {
        peer.memory = Some(AdvertisedMemory {
            worker_device_pinned: pinned,
            ..Default::default()
        });
        ann.memory = Some(AdvertisedMemory {
            worker_device_pinned: !pinned,
            ..Default::default()
        });
        apply_transitive_ann(&mut peer, &ann.addr, &ann, test_endpoint_id(0xee), NOW);
        assert_eq!(peer.memory.unwrap().worker_device_pinned, pinned);
    }
}

#[test]
fn only_a_direct_update_can_release_a_pinned_budget_or_raise_capacity() {
    let mut peer = direct_peer();
    let mut ann = test_announcement(None);
    let gb = 1_000_000_000_u64;
    peer.memory = Some(AdvertisedMemory {
        worker_device_pinned: true,
        total_bytes: 9 * gb,
        reserved_bytes: gb,
        usable_bytes: 8 * gb,
        ..Default::default()
    });
    peer.vram_bytes = 8 * gb;
    peer.gpu_vram = Some((9 * gb).to_string());
    peer.gpu_reserved_bytes = Some(gb.to_string());
    let direct = peer.clone();
    ann.gpu_vram = Some((24 * gb).to_string());
    ann.gpu_reserved_bytes = Some("0".into());
    for capacity in [24 * gb, 4 * gb, 8 * gb] {
        ann.vram_bytes = capacity;
        for memory in [Some(AdvertisedMemory::default()), None] {
            ann.memory = memory;
            apply_transitive_ann(&mut peer, &ann.addr, &ann, test_endpoint_id(0xee), NOW);
            assert_eq!(peer.memory, direct.memory);
            assert_eq!(peer.gpu_vram, direct.gpu_vram);
            assert_eq!(peer.gpu_reserved_bytes, direct.gpu_reserved_bytes);
            assert_eq!(peer.vram_bytes, direct.vram_bytes);
        }
    }
    ann.vram_bytes = 24 * gb;
    for memory in [None, Some(AdvertisedMemory::default())] {
        peer.memory = memory;
        apply_transitive_ann(&mut peer, &ann.addr, &ann, test_endpoint_id(0xee), NOW);
        assert_eq!(peer.vram_bytes, direct.vram_bytes);
        assert_eq!(peer.gpu_vram, direct.gpu_vram);
    }
    peer.memory = direct.memory;
    update_existing_direct_peer(
        &mut peer,
        ann.addr.clone(),
        &ann,
        direct.owner_summary,
        Instant::now(),
    );
    assert_eq!(peer.memory, None);
    assert_eq!(peer.vram_bytes, 24 * gb);
    assert_eq!(peer.gpu_vram, ann.gpu_vram);
}

#[test]
fn transitive_peer_update_drops_the_cached_memory_when_the_capacity_moves() {
    let advertised = memory();
    let mut existing = direct_peer();
    existing.vram_bytes = 10_000_000_000;
    existing.memory = Some(advertised);

    // An older relay strips the block and carries a new cap: the cached block
    // explained the old budget, so it must not travel with the new one.
    let mut ann = test_announcement(None);
    ann.vram_bytes = 8_000_000_000;
    apply_transitive_ann(&mut existing, &ann.addr, &ann, test_endpoint_id(0xee), NOW);
    assert_eq!(existing.vram_bytes, 8_000_000_000);
    assert_eq!(
        existing.memory, None,
        "a stale breakdown must not be paired with a new capacity"
    );

    // The same relay with the unchanged capacity keeps the block.
    existing.memory = Some(advertised);
    existing.vram_bytes = advertised.usable_bytes;
    ann.vram_bytes = advertised.usable_bytes;
    apply_transitive_ann(&mut existing, &ann.addr, &ann, test_endpoint_id(0xee), NOW);
    assert_eq!(existing.memory, Some(advertised));
}

#[test]
fn peer_meaningfully_changed_detects_memory_updates() {
    let mut old_peer = direct_peer();
    let mut new_peer = old_peer.clone();

    let advertised = memory();
    old_peer.memory = Some(advertised);
    new_peer.memory = Some(AdvertisedMemory {
        configured_reserve_bytes: 3_000_000_000,
        usable_bytes: 9_000_000_000,
        ..advertised
    });

    assert!(peer_meaningfully_changed(&old_peer, &new_peer));
    assert!(!peer_meaningfully_changed(&old_peer, &old_peer.clone()));
}

fn two_gpus() -> PeerAnnouncement {
    let mut ann = test_announcement(None);
    ann.vram_bytes = 11_700_000_000;
    ann.memory = Some(AdvertisedMemory {
        total_bytes: 12_000_000_000,
        reserved_bytes: 300_000_000,
        usable_bytes: ann.vram_bytes,
        ..Default::default()
    });
    ann.gpu_name = Some("A,B".into());
    ann.gpu_vram = Some("4000000000,8000000000".into());
    ann.gpu_reserved_bytes = Some("100000000,200000000".into());
    ann.gpu_mem_bandwidth_gbps = Some(AdvertisedGpuBandwidth {
        csv: "50,300".into(),
        measured_at_unix_secs: Some(NOW / 1000 - 1),
    });
    ann.gpu_compute_tflops_fp32 = Some("2,8".into());
    ann.gpu_compute_tflops_fp16 = Some("4,16".into());
    ann
}

fn stale_worker(direct: &PeerAnnouncement) -> MembershipState {
    let mut state = MembershipState::default();
    let id = direct.addr.id;
    state.insert_new_direct_peer(id, direct.addr.clone(), direct, OwnershipSummary::default());
    state.peers.get_mut(&id).unwrap().last_seen =
        Instant::now() - Duration::from_secs(PEER_STALE_SECS + 1);
    state
}

#[test]
fn a_relay_can_lower_usable_memory_but_cannot_replace_hardware_or_host_limits() {
    let gb = 1_000_000_000;
    for (system_ram, offload, relayed_offload) in [
        (Some(8 * gb), 2 * gb, 0),
        (Some(8 * gb), 2 * gb, 12 * gb),
        (None, 0, 12 * gb),
    ] {
        let mut direct = two_gpus();
        let hardware = AdvertisedMemory {
            system_ram_bytes: system_ram,
            ram_offload_bytes: offload,
            ..direct.memory.unwrap()
        };
        direct.memory = Some(hardware);
        let mut state = stale_worker(&direct);
        let mut relay = test_announcement(None);
        relay.gpu_vram = Some((24 * gb).to_string());
        for budget in [direct.vram_bytes, 7 * gb] {
            relay.vram_bytes = budget;
            relay.memory = Some(AdvertisedMemory {
                total_bytes: 24 * gb,
                reserved_bytes: gb,
                platform_reserve_bytes: gb,
                configured_reserve_bytes: 22 * gb - budget,
                usable_bytes: budget,
                system_ram_bytes: Some(32 * gb),
                ram_offload_bytes: relayed_offload,
                ..Default::default()
            });
            let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &relay) else {
                panic!("expected a stale peer update");
            };
            let forwarded = announcement_from_peer(&peer);
            assert_eq!(forwarded.gpu_vram, direct.gpu_vram);
            assert_eq!(forwarded.vram_bytes, budget);
            assert_eq!(
                forwarded.memory,
                Some(AdvertisedMemory {
                    usable_bytes: budget,
                    configured_reserve_bytes: direct.vram_bytes - budget,
                    ..hardware
                })
            );
        }
    }
}

#[test]
fn a_relay_cannot_restore_a_reduced_usable_share_at_the_same_vram_budget() {
    let direct = two_gpus();
    let mut state = stale_worker(&direct);
    let mut relay = direct.clone();
    let mut reduced = direct.memory.unwrap();
    reduced.usable_bytes -= 500_000_000;
    reduced.configured_reserve_bytes += 500_000_000;
    for reported in [Some(reduced), Some(reduced), direct.memory, None] {
        relay.memory = reported;
        let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &relay) else {
            panic!("expected a stale peer update");
        };
        assert_eq!(peer.vram_bytes, direct.vram_bytes);
        assert_eq!(peer.memory, Some(reduced));
    }
}

#[test]
fn a_relay_cannot_reorder_measured_gpus_after_direct_contact_expires() {
    let direct = two_gpus();
    let mut state = stale_worker(&direct);
    let id = direct.addr.id;

    let mut relay = direct.clone();
    relay.gpu_name = Some("B,A".into());
    relay.gpu_vram = Some("8000000000,4000000000".into());
    relay.gpu_reserved_bytes = Some("200000000,100000000".into());
    relay.gpu_mem_bandwidth_gbps = Some(AdvertisedGpuBandwidth {
        csv: "300,50".into(),
        measured_at_unix_secs: Some(NOW / 1000),
    });
    relay.gpu_compute_tflops_fp32 = Some("8,2".into());
    relay.gpu_compute_tflops_fp16 = Some("16,4".into());
    for budget in [direct.vram_bytes, direct.vram_bytes / 2] {
        relay.vram_bytes = budget;
        let memory = relay.memory.as_mut().unwrap();
        memory.usable_bytes = budget;
        memory.configured_reserve_bytes = direct.vram_bytes - budget;
        let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &relay) else {
            panic!("expected a stale peer update");
        };
        let forwarded = announcement_from_peer(&peer);
        assert_eq!(forwarded.vram_bytes, budget);
        assert_eq!(forwarded.gpu_name, direct.gpu_name);
        assert_eq!(forwarded.gpu_vram, direct.gpu_vram);
        assert_eq!(forwarded.gpu_reserved_bytes, direct.gpu_reserved_bytes);
        assert_eq!(
            forwarded.gpu_mem_bandwidth_gbps,
            direct.gpu_mem_bandwidth_gbps
        );
        assert_eq!(
            forwarded.gpu_compute_tflops_fp32,
            direct.gpu_compute_tflops_fp32
        );
        assert_eq!(
            forwarded.gpu_compute_tflops_fp16,
            direct.gpu_compute_tflops_fp16
        );
    }
    let update = state
        .upsert_existing_direct_peer(
            id,
            relay.addr.clone(),
            &relay,
            OwnershipSummary::default(),
            Instant::now(),
        )
        .unwrap();
    assert_eq!(update.peer.gpu_name, relay.gpu_name);
    assert_eq!(update.peer.gpu_reserved_bytes, relay.gpu_reserved_bytes);
    assert_eq!(
        update.peer.gpu_mem_bandwidth_gbps,
        relay.gpu_mem_bandwidth_gbps
    );
}

#[test]
fn a_relay_only_peer_cannot_keep_rates_from_a_previous_inventory() {
    let mut state = MembershipState::default();
    let mut ann = two_gpus();
    assert!(matches!(
        apply(&mut state, &ann),
        TransitivePeerUpdate::Added(_)
    ));
    ann.gpu_name = Some("B,A".into());
    ann.gpu_vram = Some("8000000000,4000000000".into());
    ann.gpu_reserved_bytes = None;
    ann.memory = None;
    ann.gpu_mem_bandwidth_gbps = None;
    ann.gpu_compute_tflops_fp32 = None;
    ann.gpu_compute_tflops_fp16 = None;
    let TransitivePeerUpdate::Updated { peer, .. } = apply(&mut state, &ann) else {
        panic!("expected a relay-only peer update");
    };
    assert_eq!(peer.gpu_name, ann.gpu_name);
    assert_eq!(peer.gpu_vram, ann.gpu_vram);
    assert!(peer.memory.is_none());
    assert!(peer.gpu_reserved_bytes.is_none());
    assert!(peer.gpu_mem_bandwidth_gbps.is_none());
    assert!(peer.gpu_compute_tflops_fp32.is_none());
    assert!(peer.gpu_compute_tflops_fp16.is_none());
}
