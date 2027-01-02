//! The compact exchange on real QUIC streams, against ends that misbehave.

use super::*;
use crate::mesh::gossip::reply_limit::FULL_REPLY_INTERVAL;
use crate::mesh::pre_admission::MAX_SMALL_MESSAGE_BYTES;
use crate::protocol::{STREAM_GOSSIP, read_len_prefixed, write_len_prefixed};
use iroh::endpoint::{Connection, RecvStream, SendStream};
use mesh_llm_membership::state::MembershipState;

const WAIT: Duration = Duration::from_secs(60);

async fn within<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(WAIT, future).await.expect("in time")
}

async fn connect(from: &Node, to: &Node) -> Connection {
    let socket = to
        .endpoint
        .bound_sockets()
        .into_iter()
        .find(|addr| addr.is_ipv4())
        .unwrap();
    let address = EndpointAddr::new(to.id()).with_ip_addr(socket);
    within(from.endpoint.connect(address, crate::protocol::ALPN_V1))
        .await
        .unwrap()
}

fn listen(node: &Node) -> tokio::task::JoinHandle<()> {
    let accepting = node.clone();
    let listener = tokio::spawn(async move { accepting.accept_loop().await });
    node.start_accepting();
    listener
}

async fn until(node: &Node, what: &str, condition: impl Fn(&MembershipState) -> bool) {
    let started = Instant::now();
    while !condition(&*node.state.lock().await) {
        assert!(started.elapsed() < WAIT, "{what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Both nodes hold each other's record, so either may start with the index.
async fn acquaint(a: &Node, b: &Node) {
    for (from, to) in [(a, b), (b, a)] {
        let own = from.collect_own_outbound_gossip().await;
        let inbound = InboundGossip {
            announcements: own
                .announcements
                .into_iter()
                .map(|ann| (ann.addr.clone(), ann))
                .collect(),
            signed_records: own.signed_records,
            signed_cache_affinity: own.signed_cache_affinity,
            peer_index: None,
        };
        let (resolved, _) = to.resolve_inbound_gossip(from.id(), inbound).await;
        to.apply_announced_peers(from.id(), &resolved, None, None, true)
            .await
            .unwrap();
    }
}

async fn read_frame(recv: &mut RecvStream) -> crate::proto::node::GossipFrame {
    let bytes = within(read_len_prefixed(recv)).await.unwrap();
    crate::proto::node::GossipFrame::decode(bytes.as_slice()).unwrap()
}

/// Opens an exchange as `initiator` and sends its first frame with an index.
async fn open_compact(
    initiator: &Node,
    connection: &Connection,
    remote: EndpointId,
) -> (SendStream, RecvStream) {
    let (mut send, recv) = connection.open_bi().await.unwrap();
    send.write_all(&[STREAM_GOSSIP]).await.unwrap();
    let first = initiator.collect_first_gossip(remote).await;
    assert!(
        first
            .peer_index
            .as_ref()
            .is_some_and(PeerIndex::is_complete)
    );
    let first = encode(initiator, &first, remote);
    write_len_prefixed(&mut send, &first).await.unwrap();
    (send, recv)
}

#[tokio::test]
async fn both_ends_learn_what_only_the_other_held() {
    let a = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let b = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let listener = listen(&b);
    acquaint(&a, &b).await;
    receive(&a, 0x30, Vec::new(), vec![worker(0x20, 0, "only-a").0]).await;
    receive(&b, 0x31, Vec::new(), vec![worker(0x21, 0, "only-b").0]).await;
    let connection = connect(&a, &b).await;

    within(a.initiate_gossip_inner(connection, b.id(), false))
        .await
        .unwrap();

    assert!(
        a.state
            .lock()
            .await
            .node_records
            .contains(&test_endpoint_id(0x21))
    );
    until(&b, "the push is applied", |state| {
        state.peers.contains_key(&test_endpoint_id(0x20))
            && state.node_records.contains(&test_endpoint_id(0x20))
    })
    .await;
    a.close_endpoint().await;
    b.close_endpoint().await;
    within(listener).await.unwrap();
}

#[tokio::test]
async fn past_the_reply_limit_the_push_brings_what_the_reply_asked_for() {
    let a = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let b = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let listener = listen(&b);
    acquaint(&a, &b).await;
    receive(&a, 0x30, Vec::new(), vec![worker(0x20, 0, "only-a").0]).await;
    receive(&b, 0x31, Vec::new(), vec![worker(0x21, 0, "only-b").0]).await;
    let connection = connect(&a, &b).await;
    let started = Instant::now();
    while b.reply_scope(a.id()).await == ReplyScope::Full {}

    within(a.initiate_gossip_inner(connection, b.id(), false))
        .await
        .unwrap();

    if started.elapsed() < FULL_REPLY_INTERVAL {
        let state = a.state.lock().await;
        let learned = state.peers.contains_key(&test_endpoint_id(0x21));
        assert!(!learned, "the limit applied");
    }
    until(&b, "the push is applied", |state| {
        state.node_records.contains(&test_endpoint_id(0x20))
    })
    .await;
    a.close_endpoint().await;
    b.close_endpoint().await;
    within(listener).await.unwrap();
}

#[tokio::test]
async fn a_stalled_push_delays_neither_admission_nor_the_next_exchange() {
    let a = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let b = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let listener = listen(&b);
    acquaint(&a, &b).await;
    // `b` pronounced `a` dead, and `a` reconnects.
    b.handle_peer_death(a.id()).await;
    let connection = connect(&a, &b).await;

    let (stalled, mut recv) = open_compact(&a, &connection, b.id()).await;
    assert!(read_frame(&mut recv).await.peer_index.is_some());
    until(&b, "the first frame alone admits its sender", |state| {
        state.peers.get(&a.id()).is_some_and(PeerInfo::is_admitted)
    })
    .await;
    // Nor does the wait keep the turn that `a` had as a stranger.
    let small = MAX_SMALL_MESSAGE_BYTES;
    let mut turns = Vec::new();
    for _ in 0..2 * 1024 * 1024 / small {
        turns.push(b.unadmitted_decodes.claim(small, false).await.unwrap());
    }

    within(a.initiate_gossip_inner(connection.clone(), b.id(), false))
        .await
        .unwrap();
    let gave_up = tokio::time::timeout(Duration::ZERO, stalled.stopped()).await;
    assert!(gave_up.is_err(), "all of this while the push was awaited");
    drop(stalled);
    a.close_endpoint().await;
    b.close_endpoint().await;
    within(listener).await.unwrap();
}

/// Two nodes that know each other, and then `a` starts to require an owner,
/// which `b` doesn't have.
async fn pair_with_unadmitted_b() -> (Node, Node) {
    let mut a = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let b = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    acquaint(&a, &b).await;
    receive(&a, 0x30, Vec::new(), vec![worker(0x20, 0, "third-party").0]).await;
    a.trust_policy = TrustPolicy::RequireOwned;
    (a, b)
}

#[tokio::test]
async fn a_peer_that_is_not_admitted_gets_no_reply() {
    let (a, b) = pair_with_unadmitted_b().await;
    let listener = listen(&a);
    let indexed = b.collect_first_gossip(a.id()).await;
    assert!(
        indexed
            .peer_index
            .as_ref()
            .is_some_and(PeerIndex::is_complete)
    );
    for first in [
        indexed,
        b.collect_full_gossip().await,
        b.collect_outbound_gossip().await,
    ] {
        let connection = connect(&b, &a).await;
        let (mut send, mut recv) = connection.open_bi().await.unwrap();
        send.write_all(&[STREAM_GOSSIP]).await.unwrap();
        let first = encode(&b, &first, a.id());
        write_len_prefixed(&mut send, &first).await.unwrap();
        assert!(within(read_len_prefixed(&mut recv)).await.is_err());
    }
    a.close_endpoint().await;
    b.close_endpoint().await;
    within(listener).await.unwrap();
}

#[tokio::test]
async fn a_peer_that_is_not_admitted_gets_nothing_after_its_reply() {
    // A reply with an index asks for a push, and one without for every copy.
    for reply_has_index in [true, false] {
        let (a, b) = pair_with_unadmitted_b().await;
        let accept = tokio::spawn({
            let b = b.clone();
            async move { b.endpoint.accept().await.unwrap().await.unwrap() }
        });
        let at_a = connect(&a, &b).await;
        let at_b = within(accept).await.unwrap();
        let exchange = tokio::spawn({
            let (a, at_a, b_id) = (a.clone(), at_a.clone(), b.id());
            async move { a.gossip_round_trip(&at_a, b_id).await.map(|_| ()) }
        });

        let (mut send, mut recv) = within(at_b.accept_bi()).await.unwrap();
        within(recv.read_exact(&mut [0])).await.unwrap();
        let first = read_frame(&mut recv).await;
        assert_eq!(first.signed_records.len(), 1, "it starts with the index");
        let mut reply = b.collect_full_gossip().await;
        reply.peer_index = reply_has_index.then(|| PeerIndex::complete(Vec::new()));
        let reply = encode(&b, &reply, a.id());
        write_len_prefixed(&mut send, &reply).await.unwrap();
        send.finish().unwrap();

        assert!(within(exchange).await.unwrap().is_err());
        let rest = within(recv.read_to_end(usize::MAX)).await.unwrap();
        assert!(rest.is_empty(), "no push");
        a.close_endpoint().await;
        assert!(
            within(at_b.accept_bi()).await.is_err(),
            "no second exchange"
        );
        b.close_endpoint().await;
    }
}

#[tokio::test]
async fn a_malformed_index_costs_a_full_exchange_and_never_a_heartbeat() {
    let a = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let b = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    acquaint(&a, &b).await;
    receive(&a, 0x30, Vec::new(), vec![worker(0x20, 0, "third-party").0]).await;
    let accept = tokio::spawn({
        let b = b.clone();
        async move { b.endpoint.accept().await.unwrap().await.unwrap() }
    });
    let at_a = connect(&a, &b).await;
    let at_b = within(accept).await.unwrap();
    // Answers two exchanges with an index that is one byte short, and later
    // ones with the index of a node that has too many peers to list.
    let (frames, mut received) = tokio::sync::mpsc::unbounded_channel();
    let responder = tokio::spawn({
        let (b, a_id) = (b.clone(), a.id());
        async move {
            let mut exchanges = 0;
            while let Ok((mut send, mut recv)) = at_b.accept_bi().await {
                let mut kind = [0];
                recv.read_exact(&mut kind).await.unwrap();
                frames.send(read_frame(&mut recv).await).unwrap();
                let reply = b.collect_outbound_gossip().await;
                let reply = encode(&b, &reply, a_id);
                let mut reply = crate::proto::node::GossipFrame::decode(reply.as_slice()).unwrap();
                exchanges += 1;
                reply.peer_index = Some(if exchanges <= 4 { vec![1; 64] } else { vec![0] });
                write_len_prefixed(&mut send, &reply.encode_to_vec())
                    .await
                    .unwrap();
                send.finish().unwrap();
            }
        }
    });

    for heartbeat in 1..=2 {
        within(a.initiate_gossip_inner(at_a.clone(), b.id(), false))
            .await
            .unwrap();
        let first = within(received.recv()).await.unwrap();
        assert_eq!(
            first.signed_records.len(),
            1,
            "heartbeat {heartbeat}: index only"
        );
        let second = within(received.recv()).await.unwrap();
        assert!(
            second.signed_records.len() > 1,
            "heartbeat {heartbeat}: every copy"
        );
        assert_eq!(second.peer_index.as_deref(), Some(&[0][..]));
    }
    for _ in 0..2 {
        within(a.initiate_gossip_inner(at_a.clone(), b.id(), false))
            .await
            .unwrap();
    }
    // By now, a second exchange after the first of these heartbeats would show.
    while let Ok(only) = received.try_recv() {
        assert_eq!(only.signed_records.len(), 1, "no second exchange");
    }
    a.close_endpoint().await;
    b.close_endpoint().await;
    responder.abort();
}

#[tokio::test]
async fn replacing_a_connection_allows_a_sequence_reset_and_ignores_its_draining_streams() {
    let sender = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let receiver = Node::new_for_tests(NodeRole::Client).await.unwrap();
    let listener = listen(&sender);
    let conn = connect(&receiver, &sender).await;
    let old_id = conn.stable_id().wrapping_add(1);
    let id = sender.id();
    // The restarted peer has a lower sequence than its previous process.
    let restart = route_order::snapshot(&sender, &receiver, false).await;
    let old = route_order::snapshot(&sender, &receiver, true).await;
    let (delayed, _) = receiver
        .receive_gossip_reply(id, old_id, V1, &old)
        .await
        .unwrap();
    receiver.remember_incoming_connection(id, &conn).await;
    let (first, _) = receiver
        .receive_first_gossip(id, conn.stable_id(), V1, &restart)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, first).await.unwrap();
    receiver
        .apply_gossip_reply(id, delayed, 5, false)
        .await
        .unwrap();
    route_order::assert_route(&receiver, &sender, false).await;
    let (another, _) = receiver
        .receive_first_gossip(id, old_id, V1, &old)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, another).await.unwrap();
    route_order::assert_route(&receiver, &sender, false).await;

    let (next, _) = receiver
        .receive_first_gossip(id, conn.stable_id(), V1, &old)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, next).await.unwrap();
    route_order::assert_route(&receiver, &sender, true).await;
    receiver.close_endpoint().await;
    sender.close_endpoint().await;
    within(listener).await.unwrap();
}

#[tokio::test]
async fn a_draining_stream_stays_retired_after_its_replacement_disconnects() {
    let sender = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let receiver = Node::new_for_tests(NodeRole::Client).await.unwrap();
    let (old, _old_peer) = pair(&receiver, &sender).await;
    let (new, _new_peer) = pair(&receiver, &sender).await;
    let id = sender.id();
    let withdrawal = route_order::snapshot(&sender, &receiver, false).await;
    let stale = route_order::snapshot(&sender, &receiver, true).await;
    receiver.remember_incoming_connection(id, &old).await;
    let (delayed, _) = receiver
        .receive_gossip_reply(id, old.stable_id(), V1, &stale)
        .await
        .unwrap();
    receiver.remember_incoming_connection(id, &new).await;
    let (first, _) = receiver
        .receive_first_gossip(id, new.stable_id(), V1, &withdrawal)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, first).await.unwrap();
    route_order::assert_route(&receiver, &sender, false).await;

    new.close(0u32.into(), b"test disconnect");
    receiver.remove_closed_connection(id, new.stable_id()).await;
    receiver
        .apply_gossip_reply(id, delayed, 5, false)
        .await
        .unwrap();
    route_order::assert_route(&receiver, &sender, false).await;
    let (late, _) = receiver
        .receive_first_gossip(id, old.stable_id(), V1, &stale)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, late).await.unwrap();
    route_order::assert_route(&receiver, &sender, false).await;
    {
        let state = receiver.state.lock().await;
        let record = NodeRecord::decode(state.node_records.get(&id).unwrap().body()).unwrap();
        assert!(record.hosted_models.is_empty());
    }
    receiver.close_endpoint().await;
    sender.close_endpoint().await;
}

async fn pair(receiver: &Node, sender: &Node) -> (Connection, Connection) {
    let accept = async { sender.endpoint.accept().await.unwrap().await.unwrap() };
    tokio::join!(connect(receiver, sender), within(accept))
}

async fn assert_direct_and_relay_routes(receiver: &Node, sender: &Node, hosting: bool) {
    route_order::assert_route(receiver, sender, hosting).await;
    let state = receiver.state.lock().await;
    let record = NodeRecord::decode(state.node_records.get(&sender.id()).unwrap().body()).unwrap();
    assert_eq!(
        record.hosted_models.iter().any(|model| model == "model"),
        hosting
    );
    assert_eq!(
        record.role == crate::proto::node::NodeRole::Host as i32,
        hosting
    );
}

#[tokio::test]
async fn heartbeat_keeps_the_newest_direct_frame_until_the_first_listing() {
    let sender = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let receiver = Node::new_for_tests(NodeRole::Client).await.unwrap();
    let (conn, _peer) = pair(&receiver, &sender).await;
    let id = sender.id();
    receiver.remember_incoming_connection(id, &conn).await;
    let old = route_order::snapshot(&sender, &receiver, true).await;
    let current = route_order::snapshot(&sender, &receiver, false).await;
    let (delayed, _) = receiver
        .receive_gossip_reply(id, conn.stable_id(), V1, &old)
        .await
        .unwrap();
    let (first, _) = receiver
        .receive_first_gossip(id, conn.stable_id(), V1, &current)
        .await
        .unwrap();
    assert!(!receiver.state.lock().await.peers.contains_key(&id));
    receiver.retain_live_heartbeat_state().await;
    receiver.apply_first_gossip(id, first).await.unwrap();
    receiver
        .apply_gossip_reply(id, delayed, 5, false)
        .await
        .unwrap();
    assert_direct_and_relay_routes(&receiver, &sender, false).await;
    receiver.close_endpoint().await;
    sender.close_endpoint().await;
}

#[tokio::test]
async fn a_removed_peer_cannot_return_on_a_delayed_reply_from_its_open_connection() {
    let sender = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let receiver = Node::new_for_tests(NodeRole::Client).await.unwrap();
    let (conn, _peer) = pair(&receiver, &sender).await;
    let id = sender.id();
    receiver.remember_incoming_connection(id, &conn).await;
    let host = route_order::snapshot(&sender, &receiver, true).await;
    let (delayed, _) = receiver
        .receive_gossip_reply(id, conn.stable_id(), V1, &host)
        .await
        .unwrap();
    let withdrawal = route_order::snapshot(&sender, &receiver, false).await;
    let (first, _) = receiver
        .receive_first_gossip(id, conn.stable_id(), V1, &withdrawal)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, first).await.unwrap();
    assert_direct_and_relay_routes(&receiver, &sender, false).await;

    receiver.handle_peer_death(id).await;
    receiver.retain_live_heartbeat_state().await;
    {
        let state = receiver.state.lock().await;
        assert_eq!(state.connections[&id].stable_id(), conn.stable_id());
        assert!(!state.peers.contains_key(&id));
        assert!(!state.node_records.contains(&id));
    }
    receiver
        .apply_gossip_reply(id, delayed, 5, false)
        .await
        .unwrap();
    assert!(!receiver.state.lock().await.peers.contains_key(&id));
    let (late, _) = receiver
        .receive_gossip_reply(id, conn.stable_id(), V1, &host)
        .await
        .unwrap();
    receiver
        .apply_gossip_reply(id, late, 5, false)
        .await
        .unwrap();
    {
        let state = receiver.state.lock().await;
        assert!(!state.peers.contains_key(&id));
        assert!(!state.node_records.contains(&id));
    }

    // Heartbeat intentionally leaves this connection open for a real recovery.
    let fresh = route_order::snapshot(&sender, &receiver, true).await;
    let (next, _) = receiver
        .receive_first_gossip(id, conn.stable_id(), V1, &fresh)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, next).await.unwrap();
    assert_direct_and_relay_routes(&receiver, &sender, true).await;
    receiver.close_endpoint().await;
    sender.close_endpoint().await;
}

enum Swap {
    Online,
    FirstConnectionBack,
    LostRace,
}

async fn establish_route(receiver: &Node, sender: &Node, conn: &Connection, hosting: bool) {
    let id = sender.id();
    receiver.remember_incoming_connection(id, conn).await;
    let before = route_order::snapshot(sender, receiver, hosting).await;
    let (first, _) = receiver
        .receive_first_gossip(id, conn.stable_id(), V1, &before)
        .await
        .unwrap();
    receiver.apply_first_gossip(id, first).await.unwrap();
    assert_direct_and_relay_routes(receiver, sender, hosting).await;
}

// Control the replacement's only reply so a later heartbeat cannot mask a lost update.
async fn exchange_replacement(
    receiver: &Node,
    sender: &Node,
    old: &Connection,
    reverse_dial: bool,
    lose_race: bool,
) {
    let id = sender.id();
    let (replacement, responder) = pair(receiver, sender).await;
    let after = route_order::snapshot(sender, receiver, reverse_dial).await;
    let answer = async {
        let (mut send, mut recv) = responder.accept_bi().await.unwrap();
        let mut kind = [0];
        recv.read_exact(&mut kind).await.unwrap();
        assert_eq!(kind, [STREAM_GOSSIP]);
        read_frame(&mut recv).await;
        let winner = if lose_race {
            let (conn, other) = pair(receiver, sender).await;
            receiver.remember_incoming_connection(id, &conn).await;
            Some((conn, other))
        } else {
            None
        };
        write_len_prefixed(&mut send, &after).await.unwrap();
        send.finish().unwrap();
        winner
    };
    let install = async {
        if reverse_dial {
            receiver
                .install_direct_path_request_connection(id, replacement.clone())
                .await;
        } else {
            let installed = receiver
                .validate_and_install_relay_health_replacement(
                    id,
                    old.stable_id(),
                    None,
                    replacement.clone(),
                )
                .await;
            assert_eq!(installed, !lose_race);
        }
    };
    let (winner, ()) = tokio::join!(within(answer), within(install));
    let expected = winner.as_ref().map_or(&replacement, |(conn, _)| conn);
    assert_eq!(
        receiver.state.lock().await.connections[&id].stable_id(),
        expected.stable_id()
    );
    let hosting = if lose_race {
        !reverse_dial
    } else {
        reverse_dial
    };
    assert_direct_and_relay_routes(receiver, sender, hosting).await;
    // The test calls the guarded swap directly, without the relay monitor
    // that normally closes its previous connection on success.
    if !reverse_dial && !lose_race {
        within(old.closed()).await;
    }
}

async fn replace_route(reverse_dial: bool, swap: Swap) {
    let sender = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let receiver = Node::new_for_tests(NodeRole::Client).await.unwrap();
    let (old, _previous_peer) = pair(&receiver, &sender).await;
    establish_route(&receiver, &sender, &old, !reverse_dial).await;
    let offline = matches!(swap, Swap::FirstConnectionBack);
    if offline {
        old.close(0u32.into(), b"test offline");
        within(old.closed()).await;
    }
    let failed = test_endpoint_id(0x26);
    let departed = test_endpoint_id(0x27);
    {
        let mut state = receiver.state.lock().await;
        state.dead_peers.insert(failed, Instant::now());
        state.departed_peers.insert(departed, Instant::now());
    }
    let lose_race = matches!(swap, Swap::LostRace);
    exchange_replacement(&receiver, &sender, &old, reverse_dial, lose_race).await;
    {
        let state = receiver.state.lock().await;
        assert_eq!(state.dead_peers.contains_key(&failed), !offline);
        assert!(state.departed_peers.contains_key(&departed));
    }
    receiver.close_endpoint().await;
    sender.close_endpoint().await;
}

#[tokio::test]
async fn a_reverse_dial_applies_the_replacements_load() {
    replace_route(true, Swap::Online).await;
}

#[tokio::test]
async fn a_relay_refresh_applies_the_replacements_withdrawal() {
    replace_route(false, Swap::Online).await;
}

#[tokio::test]
async fn a_reverse_dial_clears_only_failed_redials_after_going_offline() {
    replace_route(true, Swap::FirstConnectionBack).await;
}

#[tokio::test]
async fn a_relay_refresh_clears_only_failed_redials_after_going_offline() {
    replace_route(false, Swap::FirstConnectionBack).await;
}

#[tokio::test]
async fn a_replacement_losing_the_swap_cannot_apply_its_reply() {
    for reverse_dial in [true, false] {
        replace_route(reverse_dial, Swap::LostRace).await;
    }
}
