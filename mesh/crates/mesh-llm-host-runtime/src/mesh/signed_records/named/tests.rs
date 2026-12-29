use super::*;
use crate::mesh::requirements::current_time_unix_ms;
use mesh_llm_membership::signed_record::{
    CACHE_AFFINITY_RECORD, NODE_RECORD, RecordAdmission, RecordKind,
};

fn endpoint_id(seed: u8) -> EndpointId {
    let key = ed25519_dalek::SigningKey::from_bytes(&[seed; 32]);
    EndpointId::from_bytes(key.verifying_key().as_bytes()).unwrap()
}

fn hold(held: &mut HeldRecords, kind: RecordKind, seed: u8, seq: u64, bytes: usize) {
    let key = ed25519_dalek::SigningKey::from_bytes(&[seed; 32]);
    let record = VerifiedRecord::sign(kind, &key, seq, seq, &vec![0; bytes]);
    let (local, relay) = (endpoint_id(0xf0), endpoint_id(0xf1));
    let admission = held.admit_verified(local, relay, record, (), seq);
    assert!(matches!(admission, RecordAdmission::Accepted { .. }));
}

/// Names every node record in `state`, as a peer with the same ones would, in a
/// frame that brought every cache record.
fn name_all(state: &MembershipState, now: u64) -> NamedRecords {
    let held = &state.node_records;
    let entries = held.iter_fresh(now).map(|it| PeerEntry::new(it, 0, None));
    let index = PeerIndex::complete(entries.collect());
    let mut named = NamedRecords::find(endpoint_id(0xf1), &index, &HashSet::new(), held, now);
    let caches = &state.cache_affinity_records;
    named.settle(
        |_| false,
        |id| {
            caches
                .fresh(id, now)
                .map_or(0, |it| it.signed_bytes().len())
        },
    );
    named
}

fn copied_bytes(copies: &[HeldCopy]) -> usize {
    let records = copies
        .iter()
        .flat_map(|it| [Some(&it.node), it.cache.as_ref()]);
    records.flatten().map(|it| it.signed_bytes().len()).sum()
}

#[test]
fn named_records_stay_within_the_size_of_one_frame_and_take_turns() {
    let now = current_time_unix_ms();
    let mut state = MembershipState::default();
    for seed in 1..=40 {
        hold(&mut state.node_records, NODE_RECORD, seed, now, 250_000);
    }

    let mut named = HashSet::new();
    for _ in 0..200 {
        let once = name_all(&state, now);
        assert_eq!(once.len(), 16);
        assert!(once.bytes() <= MAX_NAMED_RECORDS_BYTES);
        named.extend(once.records.into_iter().map(|record| record.id));
    }
    assert_eq!(named.len(), 40, "no peer is left out for good");
}

/// The cache records are copied and decoded in the same turn.
#[test]
fn the_cache_records_of_named_peers_count_too() {
    let now = current_time_unix_ms();
    let mut state = MembershipState::default();
    for seed in 1..=80 {
        hold(&mut state.node_records, NODE_RECORD, seed, now, 10);
        let caches = &mut state.cache_affinity_records;
        hold(caches, CACHE_AFFINITY_RECORD, seed, now, 60_000);
    }

    let named = name_all(&state, now);
    let counted = named.bytes();
    let copies = named.copy_from(&state, now);

    assert_eq!(copies.len(), 69);
    assert_eq!(copied_bytes(&copies), counted);
    assert!(counted <= MAX_NAMED_RECORDS_BYTES, "{counted}");
}

#[test]
fn a_cache_record_that_grew_before_its_turn_is_not_used() {
    let now = current_time_unix_ms();
    let mut state = MembershipState::default();
    hold(&mut state.node_records, NODE_RECORD, 1, now, 10);
    let caches = &mut state.cache_affinity_records;
    hold(caches, CACHE_AFFINITY_RECORD, 1, now, 10);
    let named = name_all(&state, now);

    let caches = &mut state.cache_affinity_records;
    hold(caches, CACHE_AFFINITY_RECORD, 1, now + 1, 60_000);

    let copies = named.copy_from(&state, now + 1);
    assert!(copies[0].cache.is_none());
}

/// Its turn was as large as the record that was held when the frame came.
#[test]
fn a_record_that_was_replaced_before_its_turn_is_not_used() {
    let now = current_time_unix_ms();
    let mut state = MembershipState::default();
    for seed in [1, 2] {
        hold(&mut state.node_records, NODE_RECORD, seed, now, 10);
    }
    let named = name_all(&state, now);

    hold(&mut state.node_records, NODE_RECORD, 2, now + 1, 250_000);

    let copies = named.copy_from(&state, now + 1);
    let ids: Vec<_> = copies.iter().map(|copy| copy.node.endpoint_id()).collect();
    assert_eq!(ids, [endpoint_id(1)]);
}
