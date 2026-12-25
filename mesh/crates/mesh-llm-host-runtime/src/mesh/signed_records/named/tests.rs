use super::*;
use crate::mesh::requirements::current_time_unix_ms;
use mesh_llm_membership::signed_record::{NODE_RECORD, RecordAdmission};

fn endpoint_id(seed: u8) -> EndpointId {
    let key = ed25519_dalek::SigningKey::from_bytes(&[seed; 32]);
    EndpointId::from_bytes(key.verifying_key().as_bytes()).unwrap()
}

fn hold(held: &mut HeldRecords, seed: u8, seq: u64, bytes: usize) {
    let key = ed25519_dalek::SigningKey::from_bytes(&[seed; 32]);
    let record = VerifiedRecord::sign(NODE_RECORD, &key, seq, seq, &vec![0; bytes]);
    let (local, relay) = (endpoint_id(0xf0), endpoint_id(0xf1));
    let admission = held.admit_verified(local, relay, record, (), seq);
    assert!(matches!(admission, RecordAdmission::Accepted { .. }));
}

/// Names everything in `held`, as a peer with the same records would.
fn name_all(held: &HeldRecords, now: u64) -> NamedRecords {
    let entries = held.iter_fresh(now).map(|it| PeerEntry::new(it, 0, None));
    let index = PeerIndex::complete(entries.collect());
    NamedRecords::find(endpoint_id(0xf1), &index, &HashSet::new(), held, now)
}

#[test]
fn named_records_stay_within_the_size_of_one_frame_and_take_turns() {
    let now = current_time_unix_ms();
    let mut held = HeldRecords::new(NODE_RECORD);
    for seed in 1..=40 {
        hold(&mut held, seed, now, 250_000);
    }

    let mut named = HashSet::new();
    for _ in 0..200 {
        let once = name_all(&held, now);
        assert_eq!(once.len(), 16);
        assert!(once.bytes() <= MAX_NAMED_RECORDS_BYTES);
        named.extend(once.records.into_iter().map(|record| record.id));
    }
    assert_eq!(named.len(), 40, "no peer is left out for good");
}

/// Its turn was as large as the record that was held when the frame came.
#[test]
fn a_record_that_was_replaced_before_its_turn_is_not_used() {
    let now = current_time_unix_ms();
    let mut state = MembershipState::default();
    for seed in [1, 2] {
        hold(&mut state.node_records, seed, now, 10);
    }
    let named = name_all(&state.node_records, now);

    hold(&mut state.node_records, 2, now + 1, 250_000);

    let copies = named.copy_from(&state, now + 1);
    let ids: Vec<_> = copies.iter().map(|copy| copy.node.endpoint_id()).collect();
    assert_eq!(ids, [endpoint_id(1)]);
}
