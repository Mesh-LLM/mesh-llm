use super::*;
use crate::signed_record::{CACHE_AFFINITY_RECORD, NODE_RECORD};
use ed25519_dalek::SigningKey;

fn record(seed: u8, seq: u64, body: &[u8]) -> VerifiedRecord {
    VerifiedRecord::sign(
        NODE_RECORD,
        &SigningKey::from_bytes(&[seed; 32]),
        seq,
        1_000,
        body,
    )
}

fn wire(record: &VerifiedRecord) -> SignedNodeRecord {
    SignedNodeRecord {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
        hop: None,
    }
}

#[test]
fn an_index_survives_the_wire_and_is_sorted_by_id() {
    let (a, b) = (record(1, 7, b"a"), record(2, u64::MAX, b"b"));
    let index = PeerIndex::complete(vec![
        PeerEntry::new(&a, 0, Some((12, 3_400))),
        PeerEntry::new(&b, 99, None),
    ]);

    let bytes = index.encode();
    let decoded = PeerIndex::decode(&bytes).unwrap();

    assert_eq!(bytes.len(), 1 + 2 * 64);
    assert_eq!(decoded, index);
    assert!(decoded.is_complete());
    let entry = decoded.find(&PeerEntry::new(&a, 0, None)).unwrap();
    assert_eq!((entry.seq, entry.cache_seq), (7, 0));
    let hop = entry.hop().unwrap();
    assert_eq!(
        (hop.latency_ms, hop.latency_age_ms),
        (Some(12), Some(3_400))
    );
    assert_eq!(hop.latency_source, Some(LatencySource::Direct as i32));
    let entry = decoded.find(&PeerEntry::new(&b, 0, None)).unwrap();
    assert_eq!((entry.seq, entry.cache_seq), (u64::MAX, 99));
    assert_eq!(entry.hop(), None);
    assert!(
        decoded
            .find(&PeerEntry::new(&record(3, 1, b""), 0, None))
            .is_none()
    );
}

#[test]
fn a_malformed_index_counts_as_none() {
    let entries = [1, 2].map(|seed| PeerEntry::new(&record(seed, 1, b""), 0, None));
    let good = PeerIndex::partial(entries.to_vec()).encode();
    let swapped = [&good[..1], &good[65..], &good[1..65]].concat();
    let repeated = [&good[..65], &good[1..65]].concat();

    assert!(PeerIndex::decode(&good).is_some());
    assert!(PeerIndex::decode(&[0]).unwrap().is_empty());
    for bad in [
        &[][..],
        &good[..64],
        &good[..good.len() - 1],
        &swapped,
        &repeated,
    ] {
        assert_eq!(PeerIndex::decode(bad), None);
    }
}

#[test]
fn an_entry_names_one_exact_record() {
    let held = PeerEntry::new(&record(1, 7, b"content"), 0, None);

    let cache_and_latency_differ = PeerEntry::new(&record(1, 7, b"content"), 5, Some((1, 1)));
    assert!(held.names_same_record(&cache_and_latency_differ));
    for other in [
        record(1, 8, b"content"),
        record(1, 7, b"other"),
        record(2, 7, b"content"),
    ] {
        assert!(!held.names_same_record(&PeerEntry::new(&other, 0, None)));
    }
    // The nonce half of a signature may repeat, so it must not decide.
    let mut same_nonce_half = wire(&record(1, 7, b"content"));
    same_nonce_half.signature[32] ^= 1;
    let forged = PeerIndex::of_records(&[same_nonce_half], &[]);
    assert!(!held.names_same_record(forged.find(&held).unwrap()));
}

#[test]
fn records_in_a_frame_name_the_same_peers_as_an_index() {
    let node = record(1, 7, b"content");
    let cache = VerifiedRecord::sign(
        CACHE_AFFINITY_RECORD,
        &SigningKey::from_bytes(&[1; 32]),
        41,
        1_000,
        b"cache",
    );
    let truncated = SignedNodeRecord {
        signed: vec![0; 39],
        ..wire(&node)
    };
    let unsigned = SignedNodeRecord {
        signature: vec![0; 39],
        ..wire(&record(2, 1, b""))
    };

    let index = PeerIndex::of_records(
        &[truncated, unsigned, wire(&node)],
        &[SignedCacheAffinity {
            signed: cache.signed_bytes().to_vec(),
            signature: cache.signature().to_vec(),
        }],
    );

    assert_eq!(
        index,
        PeerIndex::partial(vec![PeerEntry::new(&node, 41, None)])
    );
    assert!(!index.is_complete());
}

#[test]
fn more_entries_than_a_node_sends_leave_an_empty_incomplete_index() {
    let entry = PeerEntry::new(&record(1, 1, b""), 0, None);
    let entries = |count: usize| -> Vec<_> {
        (0..count)
            .map(|i| {
                let mut id = [0; 32];
                id[..8].copy_from_slice(&(i as u64).to_be_bytes());
                PeerEntry { id, ..entry }
            })
            .collect()
    };

    let largest = PeerIndex::complete(entries(MAX_SENT_ENTRIES));
    assert!(largest.is_complete() && !largest.is_empty());
    let too_many = PeerIndex::complete(entries(MAX_SENT_ENTRIES + 1));
    assert!(!too_many.is_complete() && too_many.is_empty());
    assert_eq!(too_many.encode(), [0]);
}

/// `GossipFrame` as v0.81.0 defines it, with nested messages left as bytes.
#[derive(Clone, PartialEq, prost::Message)]
struct FrameV0_81 {
    #[prost(uint32, tag = "1")]
    generation: u32,
    #[prost(bytes = "vec", repeated, tag = "2")]
    peers: Vec<Vec<u8>>,
    #[prost(bytes = "vec", tag = "3")]
    sender_id: Vec<u8>,
    #[prost(bytes = "vec", repeated, tag = "4")]
    signed_records: Vec<Vec<u8>>,
    #[prost(bytes = "vec", repeated, tag = "5")]
    signed_cache_affinity: Vec<Vec<u8>>,
}

#[test]
fn an_older_node_reads_a_frame_with_an_index_as_before() {
    use mesh_llm_protocol::proto::node::GossipFrame;
    use prost::Message;

    let record = record(1, 7, b"content");
    let without = GossipFrame {
        r#gen: 1,
        sender_id: vec![9; 32],
        signed_records: vec![wire(&record)],
        ..Default::default()
    };
    let with = GossipFrame {
        peer_index: Some(PeerIndex::complete(vec![PeerEntry::new(&record, 0, None)]).encode()),
        ..without.clone()
    };

    let old = FrameV0_81::decode(with.encode_to_vec().as_slice()).unwrap();

    assert_eq!(old.encode_to_vec(), without.encode_to_vec());
    let from_old = GossipFrame::decode(old.encode_to_vec().as_slice()).unwrap();
    assert_eq!(from_old.peer_index, None);
}

#[test]
fn only_entries_for_older_records_are_raised() {
    let other = [1, 2, 3, 4].map(|seed| PeerEntry::new(&record(seed, 5, b"new"), 0, None));
    let of = |record: &VerifiedRecord| PeerEntry::new(record, 9, Some((12, 3_400)));
    let newer = of(&record(2, 6, b"newer"));
    let conflicting = of(&record(3, 5, b"other"));
    let mut index = PeerIndex::partial(vec![of(&record(1, 4, b"older")), newer, conflicting]);

    index.raise_older_to(&PeerIndex::complete(other.to_vec()));

    let raised = of(&record(1, 5, b"new"));
    assert_eq!(index, PeerIndex::partial(vec![raised, newer, conflicting]));
}
