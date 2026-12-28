use super::*;
use ed25519_dalek::SigningKey;
use mesh_llm_membership::signed_record::{NODE_RECORD, VerifiedRecord};

const REFRESH: u64 = CACHE_AFFINITY_RECORD.refresh_ms;

fn entry(seq: u64, content: &str, cache_seq: u64) -> PeerEntry {
    let key = SigningKey::from_bytes(&[1; 32]);
    let record = VerifiedRecord::sign(NODE_RECORD, &key, seq, 1_000, content.as_bytes());
    PeerEntry::new(&record, cache_seq, None)
}

fn sent(copies: &Copies) -> (bool, bool) {
    (copies.signed, copies.unsigned)
}

#[test]
fn only_an_exact_match_leaves_out_the_unsigned_copy() {
    let mine = entry(5, "a", 0);
    let cases = [
        ("same record", Some(entry(5, "a", 0)), (false, false)),
        ("absent", None, (true, true)),
        ("older", Some(entry(4, "a", 0)), (true, true)),
        ("newer", Some(entry(6, "a", 0)), (false, true)),
        (
            "same number, other content",
            Some(entry(5, "b", 0)),
            (false, true),
        ),
    ];
    for (name, theirs, expected) in cases {
        let theirs = PeerIndex::complete(theirs.into_iter().collect());
        let nothing = PeerIndex::default();
        let reply = Detail::Missing { theirs: &theirs }.copies(&mine, None);
        assert_eq!(
            (sent(&reply), reply.listed),
            (expected, true),
            "reply: {name}"
        );
        let push = Detail::Push {
            theirs: &theirs,
            sent: &nothing,
        };
        assert_eq!(sent(&push.copies(&mine, None)), expected, "push: {name}");
    }
}

#[test]
fn a_push_lists_only_a_peer_the_first_frame_could_not_vouch_for() {
    let mine = entry(5, "a", 0);
    let theirs = PeerIndex::complete(vec![mine]);
    let listed = |sent: Vec<PeerEntry>, cache| {
        let sent = PeerIndex::complete(sent);
        Detail::Push {
            theirs: &theirs,
            sent: &sent,
        }
        .copies(&mine, cache)
        .listed
    };

    assert!(!listed(vec![mine], None), "already counted as a mention");
    assert!(!listed(vec![], None), "this node just learned of it");
    assert!(
        listed(vec![entry(4, "a", 0)], None),
        "listed another record"
    );
    let cache = HeldCache {
        seq: REFRESH,
        has_entries: true,
    };
    assert!(
        listed(vec![mine], Some(cache)),
        "its cache record needs a peer"
    );
}

#[test]
fn a_cache_record_is_sent_once_it_is_a_refresh_behind() {
    let base = 10 * REFRESH;
    let cases = [
        ("nothing held", None, base, false),
        ("same", Some((base, true)), base, false),
        (
            "almost a refresh",
            Some((base + REFRESH - 1, true)),
            base,
            false,
        ),
        ("a refresh", Some((base + REFRESH, true)), base, true),
        ("they list none", Some((base, true)), 0, true),
        ("both empty", Some((base, false)), 0, false),
        (
            "mine was cleared",
            Some((base + REFRESH, false)),
            base,
            true,
        ),
        (
            "their number is the maximum",
            Some((base, true)),
            u64::MAX,
            false,
        ),
        (
            "both have the maximum",
            Some((u64::MAX, true)),
            u64::MAX,
            false,
        ),
    ];
    for (name, mine, their_seq, expected) in cases {
        let mine = mine.map(|(seq, has_entries)| HeldCache { seq, has_entries });
        let theirs = PeerIndex::complete(vec![entry(5, "a", their_seq)]);
        let copies = Detail::Missing { theirs: &theirs }.copies(&entry(5, "a", 0), mine);
        assert_eq!(copies.cache, expected, "{name}");
    }
}
