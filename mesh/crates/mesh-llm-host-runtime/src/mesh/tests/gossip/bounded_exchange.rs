use super::*;

/// Enough for three exchanges, so the receiver also replies from an oversized snapshot.
const ORIGIN_COUNT: u8 = 30;

async fn snapshot_is_oversized(node: &Node) -> bool {
    let outbound = node.collect_outbound_gossip().await;
    let mut frame = crate::protocol::build_gossip_frame(&outbound.announcements, node.id());
    frame.signed_records = outbound.signed_records;
    frame.encoded_len() > crate::protocol::MAX_CONTROL_FRAME_BYTES
}

#[tokio::test]
async fn oversized_snapshots_complete_real_quic_exchanges_in_both_directions() {
    let sender = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let receiver = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let body = crate::proto::node::NodeRecord {
        role: crate::proto::node::NodeRole::Worker as i32,
        version: crate::VERSION.to_string(),
        serving_models: (0..250)
            .map(|index| format!("{index:03}-{}", "model".repeat(80)))
            .collect(),
        ..Default::default()
    }
    .encode_to_vec();
    let records = (1..=ORIGIN_COUNT)
        .map(|seed| {
            let record = VerifiedRecord::sign(
                NODE_RECORD,
                &signing_key(seed),
                1,
                current_time_unix_ms(),
                &body,
            );
            crate::proto::node::SignedNodeRecord {
                signed: record.signed_bytes().to_vec(),
                signature: record.signature().to_vec(),
                hop: None,
            }
        })
        .collect();
    receive(&sender, 0xf0, Vec::new(), records).await;
    assert!(snapshot_is_oversized(&sender).await);
    // Unit-test nodes do not start background accept loops automatically.
    let mut listeners = Vec::new();
    for node in [&sender, &receiver] {
        let accepting = node.clone();
        listeners.push(tokio::spawn(async move { accepting.accept_loop().await }));
        node.start_accepting();
    }
    // Test endpoints bind loopback explicitly; use that socket rather than
    // waiting for iroh's asynchronously discovered advertisement addresses.
    let socket = receiver
        .endpoint
        .bound_sockets()
        .into_iter()
        .find(|addr| addr.is_ipv4())
        .unwrap();
    assert!(socket.ip().is_loopback());
    let address = EndpointAddr::new(receiver.id()).with_ip_addr(socket);
    let connection = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        sender.endpoint.connect(address, crate::protocol::ALPN_V1),
    )
    .await
    .unwrap()
    .unwrap();
    // Compatibility announcements expand model descriptions, so the frame's
    // capacity cannot be inferred from the signed bytes alone. Require every
    // exchange to make progress; at least one new origin per exchange bounds
    // the round count without assuming a particular encoded record size.
    let mut progress = Vec::new();
    let mut oversized_reply = false;
    for _ in 0..ORIGIN_COUNT {
        oversized_reply |= snapshot_is_oversized(&receiver).await;
        // Each page is a full reply; the responder spaces those by the
        // reply interval (#3070), so rewind it instead of sleeping.
        for (responder, remote) in [(&receiver, &sender), (&sender, &receiver)] {
            responder.gossip_reply_limiter.age_for_tests(
                remote.id(),
                crate::mesh::gossip::reply_limit::FULL_REPLY_INTERVAL,
            );
        }
        // Only stops a hang: a debug build on a busy machine can need over 10 seconds.
        tokio::time::timeout(
            std::time::Duration::from_secs(60),
            sender.initiate_gossip_inner(connection.clone(), receiver.id(), false),
        )
        .await
        .unwrap()
        .unwrap();
        // Once both nodes know each other, a page follows the reply in a push.
        let waiting = std::time::Instant::now();
        let received = loop {
            let state = receiver.state.lock().await;
            let received = (1..=ORIGIN_COUNT)
                .filter(|seed| state.node_records.contains(&test_endpoint_id(*seed)))
                .count();
            drop(state);
            if received > progress.last().copied().unwrap_or(0) {
                break received;
            }
            assert!(
                waiting.elapsed() < std::time::Duration::from_secs(60),
                "every exchange must advance delivery; previous counts: {progress:?}, received: {received}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        };
        progress.push(received);
        if received == usize::from(ORIGIN_COUNT) {
            break;
        }
    }
    assert!(
        oversized_reply,
        "the receiver must reply from an oversized snapshot too; received origin counts: {progress:?}"
    );
    let state = receiver.state.lock().await;
    for seed in 1..=ORIGIN_COUNT {
        assert!(
            state.node_records.contains(&test_endpoint_id(seed)),
            "origin {seed} must eventually arrive; received origin counts: {progress:?}"
        );
    }
    assert!(
        state.peers.contains_key(&sender.id()),
        "inbound handler must apply the direct sender"
    );
    drop(state);
    assert!(sender.state.lock().await.peers.contains_key(&receiver.id()));
    sender.close_endpoint().await;
    receiver.close_endpoint().await;
    for listener in listeners {
        tokio::time::timeout(std::time::Duration::from_secs(2), listener)
            .await
            .unwrap()
            .unwrap();
    }
}

#[tokio::test]
async fn inbound_gossip_repeats_get_own_announcement_only_over_real_quic() {
    let sender = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let receiver = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    receive(&receiver, 0xf1, vec![unsigned_worker(0xf2, "third-party")], Vec::new()).await;
    let mut listeners = Vec::new();
    let accepting = receiver.clone();
    listeners.push(tokio::spawn(async move { accepting.accept_loop().await }));
    receiver.start_accepting();
    let socket = receiver
        .endpoint
        .bound_sockets()
        .into_iter()
        .find(|addr| addr.is_ipv4())
        .unwrap();
    let address = EndpointAddr::new(receiver.id()).with_ip_addr(socket);
    let connection = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        sender.endpoint.connect(address, crate::protocol::ALPN_V1),
    )
    .await
    .unwrap()
    .unwrap();
    let mut replies = Vec::new();
    for _ in 0..4 {
        let (reply, _) = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            sender.gossip_round_trip(&connection, receiver.id()),
        )
        .await
        .unwrap()
        .unwrap();
        replies.push(reply.announcements.len());
    }
    assert!(
        replies[..3].iter().all(|count| *count > 1),
        "the first replies in the window are the full table: {replies:?}"
    );
    assert_eq!(replies[3], 1, "past the allowance: own announcement only: {replies:?}");
    sender.close_endpoint().await;
    receiver.close_endpoint().await;
    for listener in listeners {
        tokio::time::timeout(std::time::Duration::from_secs(2), listener)
            .await
            .unwrap()
            .unwrap();
    }
}
