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
    let accept = || async { sender.endpoint.accept().await.unwrap().await.unwrap() };
    let (old, _old_peer) = tokio::join!(connect(&receiver, &sender), within(accept()));
    let (new, _new_peer) = tokio::join!(connect(&receiver, &sender), within(accept()));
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
