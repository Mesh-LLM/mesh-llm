//! The compact exchange with peers that send wrong, old, or false data.

use super::*;
use crate::mesh::gossip::reply_limit::FULL_REPLY_INTERVAL;
use crate::mesh::pre_admission::MAX_NAMED_RECORDS_BYTES;
use crate::proto::node::GossipFrame;
use mesh_llm_membership::peer_index::PeerEntry;
use tokio::sync::OwnedSemaphorePermit;

/// A push that also describes its sender, as a confused or hostile one would.
async fn push_with_own_entry(sender: &SimNode, push: Option<Vec<u8>>) -> Vec<u8> {
    let own = sender.node.collect_own_outbound_gossip().await;
    let mut push = crate::proto::node::GossipFrame::decode(push.unwrap().as_slice()).unwrap();
    push.peers.extend(
        own.announcements
            .iter()
            .map(crate::protocol::local_ann_to_proto_ann),
    );
    push.signed_records.extend(own.signed_records);
    push.encode_to_vec()
}

#[tokio::test(start_paused = true)]
async fn a_push_cannot_bring_back_a_sender_that_left_after_the_reply() {
    let [a, b] = acquainted_pair().await;
    relay_to(&a, 0x30, vec![worker(0x20, 0, "third-party")]).await;
    let frames = exchange_without_push(&a, &b).await;
    let push = push_with_own_entry(&a, frames.push).await;
    let scope = frames.scope;

    let reason = crate::mesh::operational_logging::MeshPeerRemovalReason::CleanShutdown;
    b.node.handle_peer_death_with_reason(a.id(), reason).await;
    b.node
        .receive_push(a.id(), V1, &push, scope)
        .await
        .unwrap();

    assert!(!b.knows(a.id()).await);
    assert!(!b.knows(test_endpoint_id(0x20)).await, "a stranger's news");
    assert!(
        b.node
            .state
            .lock()
            .await
            .departed_peers
            .contains_key(&a.id())
    );
    assert!(!b.node.state.lock().await.node_records.contains(&a.id()));
}

#[tokio::test(start_paused = true)]
async fn a_push_does_not_touch_its_senders_own_liveness() {
    let pair = acquainted_pair().await;
    let [a, b] = &pair;
    relay_to(a, 0x30, vec![worker(0x20, 0, "third-party")]).await;
    let frames = exchange_without_push(a, b).await;
    let push = push_with_own_entry(a, frames.push).await;
    advance(&pair, Duration::from_secs(100)).await;

    b.use_clock();
    b.node
        .receive_push(a.id(), V1, &push, frames.scope)
        .await
        .unwrap();

    assert!(b.knows(test_endpoint_id(0x20)).await);
    let state = b.node.state.lock().await;
    let sender = &state.peers[&a.id()];
    assert!(sender.last_seen.elapsed() >= Duration::from_secs(100));
    assert!(
        state.node_records.contains(&a.id()),
        "still relayed as signed"
    );
}

/// Each entry stands for a whole record, and the limit on gossip from peers that
/// aren't admitted counts only the bytes they send.
#[tokio::test(start_paused = true)]
async fn entries_of_a_sender_that_is_not_let_in_do_nothing() {
    let mut pair = acquainted_pair().await;
    for sim in &pair {
        relay_to(sim, 0x30, vec![worker(0x20, 0, "third-party")]).await;
    }
    // `b` removed `a` and now requires an owner, which `a` doesn't have.
    pair[1].node.handle_peer_death(pair[0].id()).await;
    pair[1].node.trust_policy = TrustPolicy::RequireOwned;
    advance(&pair, Duration::from_secs(100)).await;
    let [a, b] = &pair;
    let first = a.first_frame(b.id()).await;
    assert!(first.peer_index.as_ref().is_some_and(PeerIndex::is_complete));
    let first = encode(&a.node, &first, b.id());

    b.use_clock();
    let received = b.node.receive_first_gossip(a.id(), 1, V1, &first).await;

    assert!(received.is_err(), "nothing of it is applied");
    assert!(!b.knows(a.id()).await);
    assert!(last_mentioned(b, 0x20).await >= Duration::from_secs(100));
}

/// Its frame is no error, so the rest of it goes on after the sender is refused.
#[tokio::test(start_paused = true)]
async fn entries_of_a_sender_below_the_version_floor_do_nothing() {
    let pair = acquainted_pair().await;
    for sim in &pair {
        relay_to(sim, 0x30, vec![worker(0x20, 0, "third-party")]).await;
    }
    advance(&pair, Duration::from_secs(100)).await;
    let [a, b] = &pair;
    let mut first = a.first_frame(b.id()).await;
    let own = first.announcements.iter_mut().find(|ann| ann.addr.id == a.id());
    own.unwrap().version = Some("0.1.0".into());

    b.answer(a.id(), &encode(&a.node, &first, b.id())).await;

    assert!(!b.knows(a.id()).await);
    assert!(last_mentioned(b, 0x20).await >= Duration::from_secs(100));
}

#[tokio::test(start_paused = true)]
async fn entries_past_the_reply_limit_do_no_work_in_a_strict_mesh() {
    let pair = [SimNode::new(1, false).await, SimNode::new(2, false).await];
    let member = require_signed_gossip(&pair).await;
    exchange(&pair[0], &pair[1]).await;
    exchange(&pair[1], &pair[0]).await;
    for sim in &pair {
        let peer = Peer {
            seed: 0x20,
            seq_age_ms: 0,
            model: "third-party",
        };
        relay_to(sim, 0x30, vec![third_party(peer, &member)]).await;
    }
    advance(&pair, Duration::from_secs(100)).await;
    let [a, b] = &pair;
    let first = a.first_frame(b.id()).await;
    let first = encode(&a.node, &first, b.id());

    for _ in 0..3 {
        assert_eq!(b.answer(a.id(), &first).await.1, ReplyScope::Full);
    }
    assert!(last_mentioned(b, 0x20).await < Duration::from_secs(50));
    {
        let mut state = b.node.state.lock().await;
        let peer = state.peers.get_mut(&test_endpoint_id(0x20)).unwrap();
        peer.last_mentioned -= Duration::from_secs(100);
    }
    for _ in 0..20 {
        use_up_full_replies(b, a.id()).await;
        let (reply, scope) = b.answer(a.id(), &first).await;
        assert_eq!(scope, ReplyScope::PastLimit);
        let reply = GossipFrame::decode(reply.as_slice()).unwrap();
        assert_eq!(reply.signed_records.len(), 1);
        let push = GossipFrame {
            peers: Vec::new(),
            signed_records: Vec::new(),
            ..GossipFrame::decode(first.as_slice()).unwrap()
        };
        b.node
            .receive_push(a.id(), V1, &push.encode_to_vec(), scope)
            .await
            .unwrap();
    }
    assert!(last_mentioned(b, 0x20).await >= Duration::from_secs(100));
}

/// In a new interval, so that the time the test has taken doesn't matter.
async fn use_up_full_replies(responder: &SimNode, remote: EndpointId) {
    let limiter = &responder.node.gossip_reply_limiter;
    limiter.age_for_tests(remote, FULL_REPLY_INTERVAL);
    while responder.node.reply_scope(remote).await == ReplyScope::Full {}
}

/// Without the index, the limit cuts only the reply.
#[tokio::test(start_paused = true)]
async fn past_the_reply_limit_the_responder_still_learns_everything() {
    let pair = acquainted_pair().await;
    let [a, b] = &pair;
    for sim in &pair {
        relay_to(sim, 0x30, vec![worker(0x20, 0, "known-to-both")]).await;
    }
    advance(&pair, Duration::from_secs(100)).await;
    relay_to(a, 0x30, vec![worker(0x21, 0, "news")]).await;
    use_up_full_replies(b, a.id()).await;

    let frames = exchange(a, b).await;

    assert_eq!(frames.scope, ReplyScope::PastLimit);
    assert!(b.knows(test_endpoint_id(0x21)).await);
    assert!(last_mentioned(b, 0x20).await < Duration::from_secs(50));
}

#[tokio::test(start_paused = true)]
async fn a_peer_that_is_turned_away_uses_up_no_full_reply() {
    let mut pair = acquainted_pair().await;
    pair[1].node.handle_peer_death(pair[0].id()).await;
    pair[1].node.trust_policy = TrustPolicy::RequireOwned;
    let a = pair[0].id();
    for _ in 0..10 {
        let scope = pair[1].node.reply_scope(a).await;
        assert_eq!(scope, ReplyScope::NotAdmitted);
    }

    pair[1].node.trust_policy = TrustPolicy::Off;

    assert_eq!(pair[1].node.reply_scope(a).await, ReplyScope::Full);
}

/// Where anyone may join, one small frame gets its sender in, and the entries in
/// it stand for records of any size. They need a turn, and nothing else waits for
/// it: a reconnect that takes too long costs a healthy peer its place.
#[tokio::test(start_paused = true)]
async fn an_exchange_never_waits_for_the_turn_of_the_records_it_names() {
    let pair = pair_that_names_a_third_party().await;
    let [a, b] = &pair;
    relay_to(a, 0x30, vec![worker(0x21, 0, "news")]).await;
    let others = pair.each_ref().map(|sim| occupy_named_records(sim, true));
    let start = tokio::time::Instant::now();

    exchange(a, b).await;

    assert_eq!(start.elapsed(), Duration::ZERO);
    assert!(b.knows(test_endpoint_id(0x21)).await, "the push counts");
    for sim in &pair {
        assert!(last_mentioned(sim, 0x20).await >= Duration::from_secs(100));
    }
    drop(others);
    tokio::time::sleep(Duration::from_secs(1)).await;
    for sim in &pair {
        assert!(last_mentioned(sim, 0x20).await < Duration::from_secs(50));
    }
}

#[tokio::test(start_paused = true)]
async fn named_records_whose_turn_does_not_come_are_dropped() {
    let pair = pair_that_names_a_third_party().await;
    let [a, b] = &pair;
    let others = pair.each_ref().map(|sim| occupy_named_records(sim, true));
    exchange(a, b).await;

    tokio::time::sleep(Duration::from_secs(11)).await;
    drop(others);
    tokio::time::sleep(Duration::from_secs(1)).await;

    for sim in &pair {
        assert!(last_mentioned(sim, 0x20).await >= Duration::from_secs(100));
    }
}

/// Anyone may send first frames. Whom this node asks is its own choice.
#[tokio::test(start_paused = true)]
async fn a_crowd_of_strangers_cannot_keep_an_answer_from_mentioning_peers() {
    let pair = pair_that_names_a_third_party().await;
    let [a, b] = &pair;
    let _crowd = pair.each_ref().map(|sim| occupy_named_records(sim, false));

    exchange(a, b).await;

    assert!(last_mentioned(a, 0x20).await < Duration::from_secs(50));
    assert!(last_mentioned(b, 0x20).await >= Duration::from_secs(100));
}

#[tokio::test(start_paused = true)]
async fn named_records_do_nothing_if_their_sender_left_while_they_waited() {
    let pair = pair_that_names_a_third_party().await;
    let [a, b] = &pair;
    let others = occupy_named_records(b, false);
    exchange(a, b).await;

    b.node.handle_peer_death(a.id()).await;
    drop(others);
    tokio::time::sleep(Duration::from_secs(1)).await;

    assert!(last_mentioned(b, 0x20).await >= Duration::from_secs(100));
}

/// Both hold the same record of peer 0x20, and nobody mentioned it for a while.
async fn pair_that_names_a_third_party() -> [SimNode; 2] {
    let pair = acquainted_pair().await;
    for sim in &pair {
        relay_to(sim, 0x30, vec![worker(0x20, 0, "third-party")]).await;
    }
    advance(&pair, Duration::from_secs(100)).await;
    pair
}

/// As others do whose records are being processed.
fn occupy_named_records(sim: &SimNode, answers_too: bool) -> Vec<OwnedSemaphorePermit> {
    let decodes = &sim.node.unadmitted_decodes;
    let answer = [false, true].into_iter().filter(|it| answers_too || !it);
    answer
        .map(|it| decodes.try_claim_named_records(MAX_NAMED_RECORDS_BYTES, it))
        .collect::<Option<_>>()
        .unwrap()
}

/// Gossip can't bring back a peer that was given up in the last hour, but it's
/// worth a dial once a few minutes have passed.
#[tokio::test(start_paused = true)]
async fn an_exchange_with_the_index_leads_to_a_new_dial_of_a_peer_given_up() {
    let pair = acquainted_pair().await;
    let [a, b] = &pair;
    for sim in &pair {
        relay_to(sim, 0x30, vec![worker(0x20, 0, "third-party")]).await;
    }
    let peer = test_endpoint_id(0x20);
    b.node.handle_peer_death(peer).await;
    b.node.state.lock().await.dead_peers.remove(&peer);

    exchange(a, b).await;

    assert!(!b.knows(peer).await);
    let mut queue = b.node.peer_discovery.lock().await;
    assert_eq!(queue.begin_next(), Some(peer));
}

#[tokio::test(start_paused = true)]
async fn entries_for_other_records_and_unknown_peers_do_nothing() {
    let pair = acquainted_pair().await;
    let [a, b] = &pair;
    relay_to(
        b,
        0x31,
        vec![worker(0x20, 0, "held"), worker(0x21, 0, "held")],
    )
    .await;
    advance(&pair, Duration::from_secs(100)).await;
    let outbound = a.node.collect_own_outbound_gossip().await;
    let held = {
        let state = b.node.state.lock().await;
        let now = current_time_unix_ms();
        [0x20, 0x21].map(|seed| {
            let record = state.node_records.fresh(&test_endpoint_id(seed), now);
            mesh_llm_membership::peer_index::PeerEntry::new(record.unwrap(), 0, None)
        })
    };
    let index = PeerIndex::complete(held.to_vec()).encode();
    let mut entries: Vec<[u8; 64]> = index[1..].as_chunks().0.to_vec();
    // The second entry gets another tag. Ids, and so the order, stay the same.
    entries[1][40] ^= 1;
    entries.extend((0..130_000u32).map(|unknown| {
        let mut entry = [0xff; 64];
        entry[..4].copy_from_slice(&unknown.to_be_bytes());
        entry
    }));
    entries.sort_unstable();
    let forged = PeerIndex::decode(&[&[1][..], entries.as_flattened()].concat()).unwrap();
    let forged_seed = [0x20, 0x21]
        .into_iter()
        .zip(&held)
        .find(|(_, held)| !forged.find(held).unwrap().names_same_record(held))
        .unwrap()
        .0;
    let peers_before = b.node.state.lock().await.peers.len();
    let frame = OutboundGossip {
        peer_index: Some(forged),
        ..outbound
    };
    let frame = encode(&a.node, &frame, b.id());

    b.answer(a.id(), &frame).await;

    assert_eq!(b.node.state.lock().await.peers.len(), peers_before);
    for seed in [0x20, 0x21] {
        let age = last_mentioned(b, seed).await;
        let mentioned = age < Duration::from_secs(50);
        assert_eq!(mentioned, seed != forged_seed, "age: {age:?}");
    }
}

/// What `sim` would list about this peer.
async fn entry(sim: &SimNode, seed: u8) -> PeerEntry {
    let state = sim.node.state.lock().await;
    let record = state
        .node_records
        .fresh(&test_endpoint_id(seed), current_time_unix_ms());
    PeerEntry::new(record.unwrap(), 0, None)
}

fn describes(frame: &GossipFrame, seed: u8) -> [bool; 2] {
    let id = test_endpoint_id(seed);
    let signed = |record: &crate::proto::node::SignedNodeRecord| {
        record.signed.starts_with(id.as_bytes())
    };
    [
        frame.signed_records.iter().any(signed),
        frame.peers.iter().any(|peer| peer.endpoint_id == id.as_bytes()),
    ]
}

/// The largest sequence claims a record that is newer than any other. It has to
/// neither count as a mention nor hide the peer from the one that claims it.
#[tokio::test(start_paused = true)]
async fn an_entry_with_the_largest_sequence_is_not_believed() {
    for strict in [false, true] {
        let pair = [SimNode::new(1, false).await, SimNode::new(2, false).await];
        let member = if strict {
            Some(require_signed_gossip(&pair).await)
        } else {
            None
        };
        let [a, b] = &pair;
        exchange(a, b).await;
        exchange(b, a).await;
        let peer = Peer {
            seed: 0x20,
            seq_age_ms: 0,
            model: "held",
        };
        let relayed = third_party(peer, |body| {
            if let Some(member) = &member {
                member(body);
            }
        });
        relay_to(b, 0x31, vec![relayed]).await;
        advance(&pair, Duration::from_secs(100)).await;
        b.use_clock();
        let mut index = PeerIndex::complete(vec![entry(b, 0x20).await]).encode();
        // The sequence of the node record and that of the cache record.
        index[33..41].fill(0xff);
        index[49..57].fill(0xff);
        let index = PeerIndex::decode(&index).unwrap();
        assert_eq!(
            index.find(&entry(b, 0x20).await).unwrap().seq,
            u64::MAX
        );
        a.use_clock();
        let mut first = a.node.collect_own_outbound_gossip().await;
        first.peer_index = Some(index.clone());
        let first = encode(&a.node, &first, b.id());

        let (reply, _) = b.answer(a.id(), &first).await;

        let age = last_mentioned(b, 0x20).await;
        assert!(age >= Duration::from_secs(100), "strict: {strict}, {age:?}");
        let reply = GossipFrame::decode(reply.as_slice()).unwrap();
        // An unsigned copy goes only where unsigned gossip is allowed.
        assert_eq!(describes(&reply, 0x20), [false, !strict]);
        // The same claim in a reply gets the same push.
        b.use_clock();
        let own = PeerIndex::complete(vec![entry(b, 0x20).await]);
        let push = b.node.collect_push(a.id(), &own, &index).await;
        assert_eq!(push.is_none(), strict);
        // An honest exchange isn't affected.
        exchange(a, b).await;
        assert!(a.knows(test_endpoint_id(0x20)).await);
    }
}

/// Replay the same index and signed records. The relay is still live, so renew
/// only its own admission proof after advancing the simulated clock.
pub(super) async fn replay(sender: &SimNode, receiver: &SimNode, frame: &mut OutboundGossip) {
    sender.use_clock();
    let own = frame
        .announcements
        .iter_mut()
        .find(|ann| ann.addr.id == sender.id())
        .unwrap();
    if let Some(proof) = &mut own.direct_admission_proof {
        *proof = sender
            .node
            .build_self_direct_admission_proof(
                &proof.mesh_id,
                &proof.policy_hash,
                own.release_attestation.as_ref(),
            )
            .unwrap();
    }
    let bytes = encode(&sender.node, frame, receiver.id());
    receiver.answer(sender.id(), &bytes).await;
}

#[tokio::test(start_paused = true)]
async fn replaying_the_entire_frame_rejects_the_stale_direct_proof() {
    let pair = strict_pair_with_news(false).await;
    let [a, b] = &pair;
    b.use_clock();
    let first = b.first_frame(a.id()).await;
    let bytes = encode(&b.node, &first, a.id());
    advance(&pair, Duration::from_secs(60)).await;

    a.use_clock();
    let error = a
        .node
        .receive_first_gossip(b.id(), 1, V1, &bytes)
        .await
        .err()
        .expect("a stale direct proof must be rejected");
    assert!(
        error.to_string().contains("direct_proof_stale"),
        "{error:#}"
    );
}

/// Whoever repeats old records, over any number of connections, keeps a peer
/// that crashed no longer with the index than with the copies.
#[tokio::test(start_paused = true)]
async fn a_replayed_index_keeps_a_crashed_peer_no_longer_than_replayed_copies() {
    let mut listed_for = Vec::new();
    for (strict, indexed) in [(false, false), (false, true), (true, false), (true, true)] {
        let pair = [SimNode::new(1, false).await, SimNode::new(2, false).await];
        let member = if strict {
            Some(require_signed_gossip(&pair).await)
        } else {
            None
        };
        let [a, b] = &pair;
        exchange(a, b).await;
        exchange(b, a).await;
        for sim in &pair {
            let peer = Peer {
                seed: 0x20,
                seq_age_ms: 0,
                model: "crashed",
            };
            let relayed = third_party(peer, |body| {
                if let Some(member) = &member {
                    member(body);
                }
            });
            relay_to(sim, 0x30, vec![relayed]).await;
        }
        a.use_clock();
        let mut frame = if indexed {
            a.first_frame(b.id()).await
        } else {
            a.node.collect_full_gossip().await
        };
        let mut minutes = 0;
        // A signed record expires after an hour.
        while b.knows(test_endpoint_id(0x20)).await && minutes < 90 {
            minutes += 1;
            advance(&pair, Duration::from_secs(60)).await;
            replay(a, b, &mut frame).await;
            b.node.prune_stale_heartbeat_peers().await;
            b.node.gc_heartbeat_state().await;
        }
        listed_for.push(minutes);
    }
    let [copies, index, strict_copies, strict_index] = listed_for[..] else {
        unreachable!()
    };
    assert!(index <= copies, "{listed_for:?}");
    assert!(strict_index <= strict_copies, "{listed_for:?}");
    assert!(index < 90 && strict_index < 90, "{listed_for:?}");
}

/// An index that claims to be complete, and isn't, gets what a node without the
/// index gets, and no more.
#[tokio::test(start_paused = true)]
async fn a_false_claim_to_know_no_peer_gets_no_more_than_the_full_table() {
    let pair = acquainted_pair().await;
    let peers = || (0x40..0x80).map(|seed| worker(seed, 0, "third-party"));
    for sim in &pair {
        relay_to(sim, 0x30, peers().collect()).await;
    }
    let [a, b] = &pair;
    let nothing = PeerIndex::complete(Vec::new());
    a.use_clock();
    let sent = a.first_frame(b.id()).await;
    let full = a.node.collect_full_gossip().await;
    let full = encode(&a.node, &full, b.id());
    let mut claim = b.node.collect_own_outbound_gossip().await;
    claim.peer_index = Some(nothing.clone());
    let claim = encode(&b.node, &claim, a.id());

    let push = a
        .node
        .collect_push(b.id(), sent.peer_index.as_ref().unwrap(), &nothing)
        .await
        .unwrap();
    let push = encode(&a.node, &push, b.id());
    let (reply, _) = a.answer(b.id(), &claim).await;

    // Only the index of the relayed peers comes on top.
    let index = 64 * 70;
    for frame in [&push, &reply] {
        assert!(describes(&GossipFrame::decode(frame.as_slice()).unwrap(), 0x40)[0]);
        assert!(frame.len() <= full.len() + index);
    }
    let before = a.node.state.lock().await.peers.len();
    assert!(before > 0x40, "the claim removes nobody");
}
