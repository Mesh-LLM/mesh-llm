//! Which connections get this node's mesh data before their peer is admitted.

use super::trust_reload::{
    announcement, certified_peer, joined_peer, node_allowing, wait_until_tracked,
};
use super::*;
use std::collections::HashSet;

/// A stream type no mesh stream has.
const MARKER: u8 = 0xff;

/// The types of the streams `node` opens to a peer that only connected, among
/// them the gossip a returning peer gets: at least `expected`, and all that come
/// before the marker the node sends last.
async fn streams_before_admission(node: &Node, expected: usize) -> Result<Vec<u8>> {
    node.start_accepting();
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    node.state
        .lock()
        .await
        .dead_peers
        .insert(remote.id(), std::time::Instant::now());
    let connection = connect_mesh(&remote.endpoint, node.endpoint_addr_for_advertisement()).await?;
    wait_until_tracked(node, remote.id(), true).await;

    node.regossip().await;
    let refreshing = node.clone();
    tokio::spawn(async move { refreshing.gossip_one_peer().await });
    node.broadcast_plugin_channel_frame(&Default::default(), None)
        .await?;
    node.broadcast_plugin_bulk_frame(&Default::default(), None)
        .await?;
    node.broadcast_peer_down(node.id()).await;
    // The broadcasts run in tasks of their own, which this one queues behind.
    let marking = node.state.lock().await.connections[&remote.id()].clone();
    let marked = tokio::spawn(async move {
        let mut stream = marking.open_bi().await?;
        stream.0.write_all(&[MARKER]).await?;
        anyhow::Ok(stream)
    });

    let mut kinds = Vec::new();
    let mut open = Vec::new();
    let mut at_marker = false;
    while !at_marker || kinds.len() < expected {
        let next = async {
            let mut stream = connection.accept_bi().await?;
            let mut kind = [0];
            stream.1.read_exact(&mut kind).await?;
            open.push(stream);
            anyhow::Ok(kind[0])
        };
        match tokio::time::timeout(std::time::Duration::from_secs(60), next).await?? {
            MARKER => at_marker = true,
            kind => kinds.push(kind),
        }
    }
    marked.await??;
    kinds.sort_unstable();
    Ok(kinds)
}

#[tokio::test]
async fn an_open_mesh_sends_to_every_connection() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    assert_eq!(
        streams_before_admission(&node, 6).await?,
        [
            STREAM_GOSSIP,
            STREAM_GOSSIP,
            STREAM_GOSSIP,
            STREAM_PEER_DOWN,
            STREAM_PLUGIN_CHANNEL,
            STREAM_PLUGIN_BULK_TRANSFER,
        ]
    );
    Ok(())
}

#[tokio::test]
async fn a_mesh_with_an_owner_policy_sends_to_admitted_peers() -> Result<()> {
    for policy in [TrustPolicy::RequireOwned, TrustPolicy::Allowlist] {
        let node = make_configured_test_node(
            super::super::NodeRole::Worker,
            crate::MeshRequirements::unrestricted(),
            |node| node.trust_policy = policy,
        )
        .await?;
        assert_eq!(streams_before_admission(&node, 0).await?, [0u8; 0]);
    }
    Ok(())
}

#[tokio::test]
async fn a_mesh_with_requirements_sends_to_admitted_peers() -> Result<()> {
    let node = make_test_node_with_requirements(
        super::super::NodeRole::Worker,
        crate::MeshRequirements {
            require_signed_gossip: true,
            ..Default::default()
        },
    )
    .await?;
    assert_eq!(streams_before_admission(&node, 0).await?, [0u8; 0]);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_first_gossip_to_a_dialled_peer_describes_only_this_node() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x71, 0x72);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let _known = joined_peer(&node, &owner).await?;
    let dialled = make_test_node(super::super::NodeRole::Worker).await?;
    let token = dialled.invite_token().await;

    let first_gossip = async {
        let connection = dialled.endpoint.accept().await.expect("open").await?;
        let (_send, mut recv) = connection.accept_bi().await?;
        recv.read_exact(&mut [0]).await?;
        read_len_prefixed(&mut recv).await
    };
    let (frame, joined) = tokio::join!(first_gossip, node.join(&token));
    joined.expect_err("the dialled peer never answers");
    let (gossip, _) =
        decode_gossip_frame_and_plugin_keys(ControlProtocol::ProtoV1, node.id(), &frame?)?;
    let described: Vec<_> = gossip
        .announcements
        .iter()
        .map(|(addr, _)| addr.id)
        .collect();
    assert_eq!(described, [node.id()]);
    Ok(())
}

/// Sends `announcements` as the first gossip of a peer, as a node of any version
/// may, but doesn't finish the stream.
async fn send_first_gossip(
    node: &Node,
    peer: &Node,
    announcements: Vec<crate::mesh::PeerAnnouncement>,
) -> Result<(Connection, crate::mesh::stage_transport::MeshBiStream)> {
    let connection = connect_mesh(&peer.endpoint, node.endpoint_addr_for_advertisement()).await?;
    let (mut send, recv) = connection.open_bi().await?;
    send.write_all(&[STREAM_GOSSIP]).await?;
    let gossip = crate::protocol::OutboundGossip {
        announcements,
        signed_records: Vec::new(),
        signed_cache_affinity: Vec::new(),
        peer_index: None,
    };
    crate::protocol::write_gossip_payload(
        &mut send,
        ControlProtocol::ProtoV1,
        &gossip,
        peer.id(),
        &peer.plugin_keys.own_announced(),
        &peer.gossip_encoder,
        node.id(),
    )
    .await?;
    Ok((connection, (send, recv)))
}

/// Whom `node` describes in its answer to the first gossip of a peer.
async fn first_answer(
    node: &Node,
    peer: &Node,
    announcements: Vec<crate::mesh::PeerAnnouncement>,
) -> Result<HashSet<EndpointId>> {
    let (_connection, (mut send, mut recv)) = send_first_gossip(node, peer, announcements).await?;
    send.finish()?;
    let frame = read_len_prefixed(&mut recv).await?;
    let (answer, _) =
        decode_gossip_frame_and_plugin_keys(ControlProtocol::ProtoV1, node.id(), &frame)?;
    Ok(answer
        .announcements
        .iter()
        .map(|(addr, _)| addr.id)
        .collect())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_an_admitted_peer_gets_the_peer_table_in_the_answer() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x75, 0x76);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let known = joined_peer(&node, &owner).await?;

    // An older node, which describes others in its first gossip too, still joins
    // in one exchange.
    let newcomer = certified_peer(&owner).await?;
    let sent = vec![announcement(&newcomer).await, announcement(&known).await];
    let described = first_answer(&node, &newcomer, sent).await?;
    assert!(described.is_superset(&HashSet::from([node.id(), known.id()])));

    // The owner is trusted, but the node takes in no version this old.
    let outdated = certified_peer(&owner).await?;
    let mut sent = announcement(&outdated).await;
    sent.version = Some("0.1.0".into());
    assert_eq!(
        first_answer(&node, &outdated, vec![sent]).await?,
        HashSet::from([node.id()])
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_peer_that_never_takes_its_answer_does_not_hold_the_memory() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x77, 0x78);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let newcomer = certified_peer(&owner).await?;
    let mut sent = announcement(&newcomer).await;
    // Enough to count as a large message.
    sent.serving_models = (0..250)
        .map(|index| format!("{index:03}-{}", "model".repeat(80)))
        .collect();
    let _never_finished = send_first_gossip(&node, &newcomer, vec![sent]).await?;

    wait_for_peer(&node, newcomer.id()).await;
    let next = node
        .unadmitted_decodes
        .claim(crate::protocol::MAX_CONTROL_FRAME_BYTES, false);
    drop(next.await.expect("the next large message gets its turn"));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_evicted_peer_that_is_still_trusted_comes_back() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x73, 0x74);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = joined_peer(&node, &owner).await?;

    // Only the node gave up: the peer's next heartbeat reaches it.
    node.handle_peer_death(peer.id()).await;
    assert!(node.peers().await.is_empty());
    peer.run_heartbeat_cycle(&mut HashMap::new()).await;
    wait_for_peer(&node, peer.id()).await;

    // Both gave up: the peer joins by its token again, as it does every minute.
    node.handle_peer_death(peer.id()).await;
    peer.handle_peer_death(node.id()).await;
    peer.join(&node.invite_token().await).await?;
    wait_for_peer(&node, peer.id()).await;

    // The connection broke as well: the peer dials again.
    node.handle_peer_death(peer.id()).await;
    let connection = node.state.lock().await.connections[&peer.id()].clone();
    connection.close(0u32.into(), b"test");
    wait_for_peer(&node, peer.id()).await;
    Ok(())
}
