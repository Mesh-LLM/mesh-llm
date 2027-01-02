//! A load or final unload can be announced while an older reply is still in flight.
use super::*;
use crate::mesh::routes_http_model;

pub(super) async fn snapshot(sender: &Node, receiver: &Node, hosting: bool) -> Vec<u8> {
    let (role, models) = if hosting {
        (NodeRole::Host { http_port: 9337 }, vec!["model".into()])
    } else {
        (NodeRole::Worker, Vec::new())
    };
    sender.set_role(role).await;
    sender.set_serving_models(models.clone()).await;
    sender.set_hosted_models(models).await;
    let frame = sender.collect_own_outbound_gossip().await;
    encode(sender, &frame, receiver.id())
}

pub(super) async fn assert_route(receiver: &Node, sender: &Node, hosting: bool) {
    let state = receiver.state.lock().await;
    let peer = &state.peers[&sender.id()];
    assert_eq!(matches!(peer.role, NodeRole::Host { .. }), hosting);
    assert_eq!(routes_http_model(peer, "model"), hosting);
}

#[tokio::test]
async fn a_delayed_reply_cannot_undo_a_load_or_final_unload() {
    for hosting in [true, false] {
        let sender = SimNode::new(1, false).await.node;
        let receiver = SimNode::new(2, false).await.node;
        let remote = sender.id();
        let old = snapshot(&sender, &receiver, !hosting).await;
        let (reply, _) = receiver
            .receive_gossip_reply(remote, 1, V1, &old)
            .await
            .unwrap();
        let current = snapshot(&sender, &receiver, hosting).await;
        let (first, _) = receiver
            .receive_first_gossip(remote, 1, V1, &current)
            .await
            .unwrap();
        receiver.apply_first_gossip(remote, first).await.unwrap();
        assert_route(&receiver, &sender, hosting).await;
        receiver
            .apply_gossip_reply(remote, reply, 5, false)
            .await
            .unwrap();
        assert_route(&receiver, &sender, hosting).await;
    }
}

#[tokio::test]
async fn a_delayed_first_frame_cannot_undo_a_more_recent_reply() {
    let sender = SimNode::new(1, false).await.node;
    let receiver = SimNode::new(2, false).await.node;
    let remote = sender.id();
    let old = snapshot(&sender, &receiver, true).await;
    let current = snapshot(&sender, &receiver, false).await;
    let (reply, _) = receiver
        .receive_gossip_reply(remote, 1, V1, &current)
        .await
        .unwrap();
    receiver
        .apply_gossip_reply(remote, reply, 5, false)
        .await
        .unwrap();
    assert_route(&receiver, &sender, false).await;
    let (first, _) = receiver
        .receive_first_gossip(remote, 1, V1, &old)
        .await
        .unwrap();
    receiver.apply_first_gossip(remote, first).await.unwrap();
    assert_route(&receiver, &sender, false).await;
}

#[tokio::test]
async fn an_older_frame_admitted_before_peer_application_cannot_replace_the_relay_copy() {
    let sender = SimNode::new(1, false).await.node;
    let receiver = SimNode::new(2, false).await.node;
    let remote = sender.id();
    let old = snapshot(&sender, &receiver, true).await;
    let current = snapshot(&sender, &receiver, false).await;
    let (reply, _) = receiver
        .receive_gossip_reply(remote, 1, V1, &current)
        .await
        .unwrap();
    let (first, _) = receiver
        .receive_first_gossip(remote, 1, V1, &old)
        .await
        .unwrap();
    receiver
        .apply_gossip_reply(remote, reply, 5, false)
        .await
        .unwrap();
    receiver.apply_first_gossip(remote, first).await.unwrap();

    assert_route(&receiver, &sender, false).await;
    let state = receiver.state.lock().await;
    let record = NodeRecord::decode(state.node_records.get(&remote).unwrap().body()).unwrap();
    assert_eq!(record.role, crate::proto::node::NodeRole::Worker as i32);
    assert!(record.hosted_models.is_empty());
}

#[tokio::test]
async fn an_unsigned_downgrade_can_still_withdraw_the_route() {
    let sender = SimNode::new(1, false).await.node;
    let receiver = SimNode::new(2, false).await.node;
    let remote = sender.id();
    let current = snapshot(&sender, &receiver, true).await;
    let (first, _) = receiver
        .receive_first_gossip(remote, 1, V1, &current)
        .await
        .unwrap();
    receiver.apply_first_gossip(remote, first).await.unwrap();
    assert_route(&receiver, &sender, true).await;

    let next = snapshot(&sender, &receiver, false).await;
    let mut legacy = crate::proto::node::GossipFrame::decode(next.as_slice()).unwrap();
    legacy.signed_records.clear();
    legacy.signed_cache_affinity.clear();
    let (reply, _) = receiver
        .receive_gossip_reply(remote, 2, V1, &legacy.encode_to_vec())
        .await
        .unwrap();
    receiver
        .apply_gossip_reply(remote, reply, 5, false)
        .await
        .unwrap();
    assert_route(&receiver, &sender, false).await;
    let state = receiver.state.lock().await;
    assert!(!state.node_records.contains(&remote));
    assert!(!state.direct_snapshots.contains_key(&remote));
}
