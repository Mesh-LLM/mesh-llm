//! The node-wide limit on decoding gossip from peers that aren't admitted.

use super::*;
use crate::mesh::pre_admission::MAX_SMALL_MESSAGE_BYTES;
use crate::protocol::{MAX_CONTROL_FRAME_BYTES, STREAM_GOSSIP, connection_protocol};
use iroh::endpoint::Connection;
use std::time::Duration;

/// Only ends a test that hangs.
const PATIENCE: Duration = Duration::from_secs(30);

async fn within<T>(what: &str, wait: impl Future<Output = T>) -> T {
    tokio::time::timeout(PATIENCE, wait)
        .await
        .unwrap_or_else(|_| panic!("timed out: {what}"))
}

async fn listening_node() -> Node {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let accepting = node.clone();
    tokio::spawn(async move { accepting.accept_loop().await });
    node.start_accepting();
    node
}

/// A node whose gossip counts as a large message.
async fn node_with_a_large_table() -> Node {
    let node = listening_node().await;
    let body = crate::proto::node::NodeRecord {
        role: crate::proto::node::NodeRole::Worker as i32,
        version: crate::VERSION.to_string(),
        serving_models: (0..250)
            .map(|index| format!("{index:03}-{}", "model".repeat(80)))
            .collect(),
        ..Default::default()
    }
    .encode_to_vec();
    assert!(body.len() > MAX_SMALL_MESSAGE_BYTES);
    let record =
        VerifiedRecord::sign(NODE_RECORD, &signing_key(1), 1, current_time_unix_ms(), &body);
    let record = crate::proto::node::SignedNodeRecord {
        signed: record.signed_bytes().to_vec(),
        signature: record.signature().to_vec(),
        hop: None,
    };
    receive(&node, 0xf0, Vec::new(), vec![record]).await;
    node
}

async fn connect(from: &Node, to: &Node) -> Connection {
    let sockets = to.endpoint.bound_sockets();
    let socket = sockets.into_iter().find(|addr| addr.is_ipv4()).unwrap();
    let address = EndpointAddr::new(to.id()).with_ip_addr(socket);
    let connecting = from.endpoint.connect(address, crate::protocol::ALPN_V1);
    within("connect", connecting).await.unwrap()
}

async fn is_admitted(node: &Node, id: EndpointId) -> bool {
    let state = node.state.lock().await;
    state.peers.get(&id).is_some_and(|peer| peer.is_admitted())
}

async fn admission(node: &Node, id: EndpointId) {
    let mut changes = node.peer_change_tx.subscribe();
    while !is_admitted(node, id).await {
        changes.changed().await.unwrap();
    }
}

#[tokio::test]
async fn a_peer_that_never_takes_its_reply_does_not_hold_the_memory() {
    let (stranger, node) = (node_with_a_large_table().await, listening_node().await);
    let connection = connect(&stranger, &node).await;
    let (mut send, _recv) = connection.open_bi().await.unwrap();
    send.write_all(&[STREAM_GOSSIP]).await.unwrap();
    crate::protocol::write_gossip_payload(
        &mut send,
        connection_protocol(&connection),
        &stranger.collect_outbound_gossip().await,
        stranger.id(),
        &stranger.plugin_keys.own_announced(),
        &stranger.gossip_encoder,
        node.id(),
    )
    .await
    .unwrap();

    // The stream is never finished, so the node's handler can't end.
    within("the message is applied", admission(&node, stranger.id())).await;
    let next = node.unadmitted_decodes.claim(MAX_CONTROL_FRAME_BYTES, false);
    let turn = within("the next large message gets its turn", next).await;
    drop(turn.unwrap());

    drop(send);
    stranger.close_endpoint().await;
    node.close_endpoint().await;
}

#[tokio::test]
async fn large_messages_from_strangers_wait_and_a_small_join_does_not() {
    const STRANGERS: usize = 4;
    let node = listening_node().await;
    let turn = node.unadmitted_decodes.claim(MAX_CONTROL_FRAME_BYTES, false);
    let turn = turn.await.unwrap();

    let mut strangers = Vec::new();
    let mut exchanges = tokio::task::JoinSet::new();
    for _ in 0..STRANGERS {
        let stranger = node_with_a_large_table().await;
        let connection = connect(&stranger, &node).await;
        let (from, to) = (stranger.clone(), node.id());
        exchanges.spawn(async move {
            // On a slow machine its turn can take longer than a node waits.
            while from
                .initiate_gossip_inner(connection.clone(), to, false)
                .await
                .is_err()
            {
                tokio::task::yield_now().await;
            }
        });
        strangers.push(stranger);
    }
    within("every large message has arrived", async {
        while node.unadmitted_decodes.large_claims_for_tests() <= STRANGERS {
            tokio::task::yield_now().await;
        }
    })
    .await;

    let small = listening_node().await;
    let connection = connect(&small, &node).await;
    let join = small.initiate_gossip_inner(connection, node.id(), false);
    within("a small join", join).await.unwrap();
    within("the small peer is admitted", admission(&node, small.id())).await;
    for stranger in &strangers {
        assert!(!is_admitted(&node, stranger.id()).await);
    }

    // A large answer this node asked for doesn't wait behind the strangers.
    let bootstrap = node_with_a_large_table().await;
    let connection = connect(&node, &bootstrap).await;
    let join = node.initiate_gossip_inner(connection, bootstrap.id(), false);
    within("this node joins", join).await.unwrap();
    assert!(is_admitted(&node, bootstrap.id()).await);

    drop(turn);
    while let Some(exchange) = within("the strangers get their turn", exchanges.join_next()).await {
        exchange.unwrap();
    }
    for stranger in &strangers {
        within("a stranger is admitted", admission(&node, stranger.id())).await;
        stranger.close_endpoint().await;
    }
    small.close_endpoint().await;
    bootstrap.close_endpoint().await;
    node.close_endpoint().await;
}

#[tokio::test]
async fn an_admitted_peer_never_waits() {
    let (peer, node) = (node_with_a_large_table().await, listening_node().await);
    let connection = connect(&peer, &node).await;
    let exchange = || peer.initiate_gossip_inner(connection.clone(), node.id(), false);
    within("the peer joins", exchange()).await.unwrap();
    within("the peer is admitted", admission(&node, peer.id())).await;

    let _everything = node.unadmitted_decodes.claim_everything_for_tests();
    within("the next exchange", exchange()).await.unwrap();

    peer.close_endpoint().await;
    node.close_endpoint().await;
}
