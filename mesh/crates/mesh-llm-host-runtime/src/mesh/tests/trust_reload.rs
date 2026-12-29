//! A running node applies the edits made to its trust store file.

use super::*;
use crate::crypto::{OwnerKeypair, load_trust_store, save_trust_store};
use crate::mesh::TrustStoreSource;

type Tunnels = tokio::sync::mpsc::Receiver<(
    EndpointId,
    iroh::endpoint::SendStream,
    iroh::endpoint::RecvStream,
)>;

/// A node started with the allowlist in the file at `path`, plus `extra_owners`,
/// and the HTTP tunnels its peers open.
async fn node_trusting(
    path: &std::path::Path,
    extra_owners: Vec<String>,
) -> Result<(Node, Tunnels)> {
    let (tunnel_http_tx, tunnels) = tokio::sync::mpsc::channel(8);
    let trust_store = load_trust_store(path)?.merged_with_trusted_owners(&extra_owners);
    let node = make_configured_test_node(
        super::super::NodeRole::Worker,
        crate::MeshRequirements::unrestricted(),
        |node| {
            node.tunnel_http_tx = tunnel_http_tx;
            node.trust_policy = TrustPolicy::Allowlist;
            node.trust_store_source = Some(TrustStoreSource {
                path: path.into(),
                extra_owners,
            });
        },
    )
    .await?;
    *node.trust_store.lock().await = trust_store;
    node.start_accepting();
    Ok((node, tunnels))
}

/// A node started with `owner` in the allowlist file at `path`.
pub(super) async fn node_allowing(path: &std::path::Path, owner: &OwnerKeypair) -> Result<Node> {
    let mut trust = TrustStore::default();
    trust.add_trusted_owner(owner.owner_id(), None);
    save_trust_store(path, &trust)?;
    Ok(node_trusting(path, Vec::new()).await?.0)
}

/// Edits the trust file of `node` and lets the node read it.
async fn edit_trust(node: &Node, edit: impl FnOnce(&mut TrustStore)) -> Result<()> {
    let path = &node.trust_store_source.as_ref().expect("a trust file").path;
    let mut trust = load_trust_store(path)?;
    edit(&mut trust);
    save_trust_store(path, &trust)?;
    node.run_heartbeat_cycle(&mut HashMap::new()).await;
    Ok(())
}

pub(super) async fn revoke(node: &Node, owner: &OwnerKeypair) -> Result<()> {
    edit_trust(node, |trust| trust.revoke_owner(owner.owner_id(), None)).await
}

pub(super) async fn certified_peer(owner: &OwnerKeypair) -> Result<Node> {
    let peer = make_test_node(super::super::NodeRole::Worker).await?;
    certify(&peer, owner, DEFAULT_NODE_CERT_LIFETIME_SECS * 1000).await?;
    Ok(peer)
}

async fn certify(peer: &Node, owner: &OwnerKeypair, valid_for_ms: u64) -> Result<()> {
    let expiry = current_time_unix_ms() + valid_for_ms;
    let ownership = sign_node_ownership(owner, peer.id().as_bytes(), expiry, None, None)?;
    *peer.owner_attestation.lock().await = Some(ownership);
    Ok(())
}

pub(super) async fn announcement(peer: &Node) -> crate::mesh::PeerAnnouncement {
    peer.build_local_announcement(peer.snapshot_local_announcement_data().await)
}

/// Gives `peer` a new certificate and returns the ID of the one it had.
async fn renew(peer: &Node, owner: &OwnerKeypair) -> Result<String> {
    let old = peer.owner_attestation.lock().await.clone();
    certify(peer, owner, DEFAULT_NODE_CERT_LIFETIME_SECS * 1000).await?;
    Ok(old.expect("a certified peer").claim.cert_id)
}

/// Lists `peer` as admitted by `node`, which does not notice.
pub(super) async fn list_unnoticed(node: &Node, peer: &Node) {
    let announcement = announcement(peer).await;
    node.state.lock().await.insert_new_direct_peer(
        peer.id(),
        peer.endpoint.addr(),
        &announcement,
        OwnershipSummary::default(),
    );
}

pub(super) async fn joined_peer(node: &Node, owner: &OwnerKeypair) -> Result<Node> {
    let peer = certified_peer(owner).await?;
    peer.join(&node.invite_token().await).await?;
    wait_for_peer(node, peer.id()).await;
    Ok(peer)
}

/// A connection from `peer`, which has not gossiped over it yet.
async fn joining_connection(node: &Node, peer: &Node) -> Result<Connection> {
    let connection = connect_mesh(&peer.endpoint, node.endpoint_addr_for_advertisement()).await?;
    wait_until_tracked(node, peer.id(), true).await;
    Ok(connection)
}

pub(super) async fn wait_until_tracked(node: &Node, id: EndpointId, tracked: bool) {
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while node.state.lock().await.connections.contains_key(&id) != tracked {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the node keeps track of its connections");
}

pub(super) async fn assert_closes(connection: &Connection) {
    let closed = tokio::time::timeout(std::time::Duration::from_secs(30), connection.closed())
        .await
        .expect("a revoked peer's open connection is closed");
    // A peer that misses the owner-policy close frame may observe a reset
    // after the node discards the connection. Either outcome ends it.
    if !matches!(closed, iroh::endpoint::ConnectionError::Reset) {
        assert!(closed.to_string().contains("owner-policy"), "{closed}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revoked_peer_loses_its_open_connections_and_a_trusted_one_keeps_them() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("trusted-owners.json");
    let kept = test_owner_keypair(0x51, 0x52);
    let revoked = test_owner_keypair(0x61, 0x62);
    let added_by_flag = vec![kept.owner_id()];
    let mut trust = TrustStore::default();
    trust.add_trusted_owner(revoked.owner_id(), None);
    save_trust_store(&path, &trust)?;
    let (node, _tunnels) = node_trusting(&path, added_by_flag).await?;
    let mut connections = Vec::new();
    for owner in [&kept, &revoked] {
        let peer = joined_peer(&node, owner).await?;
        let mesh = peer.state.lock().await.connections[&node.id()].clone();
        let stage = peer
            .endpoint
            .connect(
                node.endpoint_addr_for_advertisement(),
                skippy_protocol::STAGE_ALPN_V2,
            )
            .await?;
        connections.push((peer, mesh, stage));
    }

    trust.revoke_owner(revoked.owner_id(), None);
    save_trust_store(&path, &trust)?;
    node.run_heartbeat_cycle(&mut HashMap::new()).await;

    let (kept_peer, kept_mesh, kept_stage) = &connections[0];
    let (_, revoked_mesh, revoked_stage) = &connections[1];
    let left: Vec<_> = node.peers().await.iter().map(|peer| peer.id).collect();
    assert_eq!(left, [kept_peer.id()]);
    assert_closes(revoked_mesh).await;
    assert_closes(revoked_stage).await;
    for connection in [kept_mesh, kept_stage] {
        assert!(connection.close_reason().is_none());
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revoked_peer_that_gossips_before_the_check_loses_its_connection() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x53, 0x54);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = joined_peer(&node, &owner).await?;
    let mesh = peer.state.lock().await.connections[&node.id()].clone();

    node.trust_store
        .lock()
        .await
        .revoke_owner(owner.owner_id(), None);
    peer.initiate_gossip_inner(mesh.clone(), node.id(), false)
        .await
        .expect_err("the gossip is refused");
    node.run_heartbeat_cycle(&mut HashMap::new()).await;

    assert_closes(&mesh).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revocation_reaches_a_peer_that_was_already_evicted() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x55, 0x56);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = joined_peer(&node, &owner).await?;
    let mesh = peer.state.lock().await.connections[&node.id()].clone();
    let stage = peer
        .endpoint
        .connect(
            node.endpoint_addr_for_advertisement(),
            skippy_protocol::STAGE_ALPN_V2,
        )
        .await?;
    node.handle_peer_death(peer.id()).await;
    node.run_heartbeat_cycle(&mut HashMap::new()).await;
    assert!(mesh.close_reason().is_none(), "eviction alone keeps it");

    revoke(&node, &owner).await?;

    assert_closes(&mesh).await;
    assert_closes(&stage).await;
    Ok(())
}

/// A peer that has an HTTP tunnel open through `node`.
struct TunnellingPeer {
    _dir: tempfile::TempDir,
    owner: OwnerKeypair,
    node: Node,
    peer: Node,
    mesh: Connection,
    tunnel: (iroh::endpoint::SendStream, iroh::endpoint::RecvStream),
    tunnels: Tunnels,
    _served: (
        EndpointId,
        iroh::endpoint::SendStream,
        iroh::endpoint::RecvStream,
    ),
}

impl TunnellingPeer {
    async fn join() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("trusted-owners.json");
        let owner = test_owner_keypair(0x59, 0x5a);
        let (node, mut tunnels) = node_trusting(&path, vec![owner.owner_id()]).await?;
        let peer = joined_peer(&node, &owner).await?;
        let mesh = peer.state.lock().await.connections[&node.id()].clone();
        let mut tunnel = mesh.open_bi().await?;
        tunnel.0.write_all(&[STREAM_TUNNEL_HTTP]).await?;
        let served = tokio::time::timeout(std::time::Duration::from_secs(30), tunnels.recv())
            .await?
            .expect("the node serves the tunnel");
        Ok(Self {
            _dir: dir,
            owner,
            node,
            peer,
            mesh,
            tunnel,
            tunnels,
            _served: served,
        })
    }

    async fn assert_revocation_ends_the_tunnel(self) -> Result<()> {
        revoke(&self.node, &self.owner).await?;
        self.assert_tunnel_ends().await;
        Ok(())
    }

    /// The node does not dial back either: it does that only for listed peers.
    async fn assert_tunnel_ends(mut self) {
        assert_closes(&self.mesh).await;
        assert!(self.tunnel.1.read(&mut [0]).await.is_err());
        assert!(self.node.peers().await.is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_that_announced_its_leave_loses_its_open_tunnel() -> Result<()> {
    let mut tunnelling = TunnellingPeer::join().await?;
    tunnelling.peer.broadcast_leaving().await;
    let closed = tokio::time::timeout(std::time::Duration::from_secs(30), tunnelling.mesh.closed())
        .await
        .expect("a leaving peer's open connection is closed");
    if !matches!(closed, iroh::endpoint::ConnectionError::Reset) {
        assert!(closed.to_string().contains("peer-leaving"), "{closed}");
    }
    assert!(tunnelling.tunnel.1.read(&mut [0]).await.is_err());
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revocation_ends_a_tunnel_that_outlives_the_stream_dispatcher() -> Result<()> {
    let mut tunnelling = TunnellingPeer::join().await?;
    // The dispatcher gives up at a tunnel that nothing in the node takes.
    tunnelling.tunnels.close();
    let (mut send, mut recv) = tunnelling.mesh.open_bi().await?;
    send.write_all(&[STREAM_TUNNEL_HTTP]).await?;
    let dropped =
        tokio::time::timeout(std::time::Duration::from_secs(30), recv.read(&mut [0])).await?;
    assert!(!matches!(dropped, Ok(Some(_))), "the node has no answer");
    // A connection that the node still tracks is closed along with its peer.
    let id = tunnelling.peer.id();
    let tracked = tunnelling.node.state.lock().await.connections.remove(&id);
    assert!(tracked.is_some());
    drop(tracked);
    tunnelling.assert_revocation_ends_the_tunnel().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tunnel_ends_when_the_certificate_of_the_peer_expires() -> Result<()> {
    let tunnelling = TunnellingPeer::join().await?;
    let (node, peer) = (&tunnelling.node, &tunnelling.peer);
    certify(peer, &tunnelling.owner, 1_000).await?;
    let renewed = peer.owner_attestation.lock().await.clone();
    node.state
        .lock()
        .await
        .peers
        .get_mut(&peer.id())
        .expect("listed")
        .owner_attestation = renewed;
    node.peer_change_tx.send_modify(|_| {});

    tunnelling.assert_tunnel_ends().await;
    Ok(())
}

#[tokio::test]
async fn a_peer_trusted_again_before_its_refusal_is_watched_further() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x7f, 0x80);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = certified_peer(&owner).await?;
    list_unnoticed(&node, &peer).await;

    // The lock goes to whoever asked first: the watcher finds a store without
    // the owner, and the owner is back before the refusal looks again.
    let mut store = node.trust_store.lock().await;
    let trusting = std::mem::take(&mut *store);
    let refused = node.refused_by_owner_policy(peer.id());
    tokio::pin!(refused);
    assert!(futures_util::poll!(&mut refused).is_pending());
    let edit = node.trust_store.lock();
    tokio::pin!(edit);
    assert!(futures_util::poll!(&mut edit).is_pending());
    drop(store);
    assert!(futures_util::poll!(&mut refused).is_pending());
    *edit.await = trusting;
    assert!(futures_util::poll!(&mut refused).is_pending());
    assert_eq!(node.peers().await.len(), 1);

    revoke(&node, &owner).await?;
    assert!(futures_util::poll!(&mut refused).is_ready());
    Ok(())
}

#[tokio::test]
async fn a_certificate_is_not_verified_again_for_changes_of_other_peers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x63, 0x64);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = certified_peer(&owner).await?;
    list_unnoticed(&node, &peer).await;
    let refused = node.refused_by_owner_policy(peer.id());
    tokio::pin!(refused);
    assert!(futures_util::poll!(&mut refused).is_pending());

    // Verified against this store, the peer would be refused.
    *node.trust_store.lock().await = TrustStore::default();
    for _ in 0..100 {
        node.peer_change_tx.send_modify(|_| {});
        assert!(futures_util::poll!(&mut refused).is_pending());
        tokio::task::yield_now().await;
    }

    revoke(&node, &owner).await?;
    tokio::time::timeout(std::time::Duration::from_secs(30), refused)
        .await
        .expect("a loaded trust store is applied");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_connection_to_a_peer_that_lost_its_admission_is_not_used() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer = make_test_node(super::super::NodeRole::Worker).await?;
    peer.start_accepting();
    let connection = connect_mesh(&node.endpoint, peer.endpoint_addr_for_advertisement()).await?;

    node.store_admitted_connection(peer.id(), &connection)
        .await
        .expect_err("not admitted");
    assert!(node.state.lock().await.connections.is_empty());

    list_unnoticed(&node, &peer).await;
    node.store_admitted_connection(peer.id(), &connection)
        .await?;
    assert!(node.state.lock().await.connections.contains_key(&peer.id()));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revocation_closes_both_connections_of_peers_that_dialled_each_other() -> Result<()> {
    let tunnelling = TunnellingPeer::join().await?;
    let (node, peer) = (&tunnelling.node, &tunnelling.peer);
    let (dialled, accepted) = tokio::join!(
        connect_mesh(&node.endpoint, peer.endpoint_addr_for_advertisement()),
        async { peer.endpoint.accept().await.expect("open").await }
    );
    let (dialled, accepted) = (dialled?, accepted?);
    // The second connection takes the place of the first.
    node.state
        .lock()
        .await
        .connections
        .insert(peer.id(), dialled.clone());
    let (dispatching, id) = (node.clone(), peer.id());
    tokio::spawn(async move { dispatching.dispatch_streams(dialled, id).await });

    revoke(node, &tunnelling.owner).await?;

    assert_closes(&tunnelling.mesh).await;
    assert_closes(&accepted).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unrelated_edit_leaves_unadmitted_peers_connected() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x5b, 0x5c);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = certified_peer(&owner).await?;
    let connection = joining_connection(&node, &peer).await?;

    edit_trust(&node, |trust| trust.add_trusted_owner("other".into(), None)).await?;
    peer.initiate_gossip_inner(connection.clone(), node.id(), false)
        .await
        .expect("a joining peer is still connected");
    wait_for_peer(&node, peer.id()).await;

    node.handle_peer_death(peer.id()).await;
    edit_trust(&node, |trust| {
        trust.add_trusted_owner("other".into(), Some("label".into()));
    })
    .await?;
    peer.initiate_gossip_inner(connection, node.id(), false)
        .await
        .expect("an evicted peer is still connected");
    wait_for_peer(&node, peer.id()).await;
    Ok(())
}

#[tokio::test]
async fn a_peer_revoked_during_its_admission_is_dropped() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x5d, 0x5e);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = certified_peer(&owner).await?;
    let connection = joining_connection(&node, &peer).await?;
    let announcement = announcement(&peer).await;
    let admission = node.add_peer_after_direct_requirements_validated(
        peer.id(),
        peer.endpoint.addr(),
        &announcement,
        Some(NODE_PROTOCOL_GENERATION),
    );
    tokio::pin!(admission);
    {
        // Holds the admission just before the insertion.
        let _state = node.state.lock().await;
        assert!(futures_util::poll!(&mut admission).is_pending());
        node.trust_store
            .lock()
            .await
            .revoke_owner(owner.owner_id(), None);
    }

    assert!(!admission.await, "checked against the store in force");
    assert_closes(&connection).await;
    assert!(node.peers().await.is_empty());
    Ok(())
}

#[tokio::test]
async fn a_peer_that_renews_during_the_check_of_its_revoked_certificate_stays() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x65, 0x66);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = certified_peer(&owner).await?;
    list_unnoticed(&node, &peer).await;
    let revoked = renew(&peer, &owner).await?;
    let renewed = announcement(&peer).await;
    let renewal = futures_util::future::maybe_done(async {
        node.state.lock().await.insert_new_direct_peer(
            peer.id(),
            peer.endpoint.addr(),
            &renewed,
            OwnershipSummary::default(),
        );
    });
    let check = node.cut_off_refused_peers();
    tokio::pin!(check, renewal);
    {
        // Holds the check between reading the certificate and its verdict.
        let mut trust = node.trust_store.lock().await;
        trust.revoke_node_cert(revoked, None);
        assert!(futures_util::poll!(&mut check).is_pending());
        let _ = futures_util::poll!(&mut renewal);
    }

    tokio::join!(check, renewal);

    let listed: Vec<_> = node.peers().await.iter().map(|peer| peer.id).collect();
    assert_eq!(listed, [peer.id()]);
    Ok(())
}

#[tokio::test]
async fn a_peer_that_renewed_in_time_is_not_refused_for_its_old_certificate() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x69, 0x6a);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = certified_peer(&owner).await?;
    list_unnoticed(&node, &peer).await;
    let revoked = renew(&peer, &owner).await?;
    let renewed = announcement(&peer).await;
    let renewal = futures_util::future::maybe_done(async {
        let mut state = node.state.lock().await;
        let still_listed = state.peers.contains_key(&peer.id());
        state.insert_new_direct_peer(
            peer.id(),
            peer.endpoint.addr(),
            &renewed,
            OwnershipSummary::default(),
        );
        still_listed
    });
    let refused = node.refused_by_owner_policy(peer.id());
    tokio::pin!(refused, renewal);
    {
        // Holds the check between reading the certificate and its verdict.
        let mut trust = node.trust_store.lock().await;
        trust.revoke_node_cert(revoked, None);
        assert!(futures_util::poll!(&mut refused).is_pending());
        let _ = futures_util::poll!(&mut renewal);
    }

    tokio::join!(refused, renewal.as_mut());

    let renewed_in_time = renewal.as_mut().take_output().expect("done");
    assert!(!renewed_in_time, "refused, although it had renewed");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_announcement_with_a_replaced_certificate_does_not_drop_its_peer() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x6b, 0x6c);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = joined_peer(&node, &owner).await?;
    let mesh = peer.state.lock().await.connections[&node.id()].clone();
    let late = announcement(&peer).await;
    let revoked = renew(&peer, &owner).await?;
    let (id, generation) = (peer.id(), Some(NODE_PROTOCOL_GENERATION));
    let renewed = announcement(&peer).await;
    node.add_peer_after_direct_requirements_validated(
        id,
        renewed.addr.clone(),
        &renewed,
        generation,
    )
    .await;
    edit_trust(&node, |trust| trust.revoke_node_cert(revoked, None)).await?;

    node.apply_announced_peers(
        id,
        &[(late.addr.clone(), late.clone())],
        None,
        generation,
        true,
    )
    .await
    .expect_err("the announcement is refused");
    // Revoked only after the first check, it is refused by the second.
    let admitted = node
        .add_peer_after_direct_requirements_validated(id, late.addr.clone(), &late, generation)
        .await;

    assert!(!admitted);
    let listed: Vec<_> = node.peers().await.iter().map(|peer| peer.id).collect();
    assert_eq!(listed, [id]);
    assert!(mesh.close_reason().is_none());
    Ok(())
}

/// Lets a peer renew its certificate and leave before its connection notices,
/// and says whether revoking one of the two certificates then ends that.
async fn revocation_ends_it_after_an_unnoticed_renewal(revoke_replaced: bool) -> Result<bool> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x67, 0x68);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = certified_peer(&owner).await?;
    list_unnoticed(&node, &peer).await;
    let refused = node.refused_by_owner_policy(peer.id());
    tokio::pin!(refused);
    assert!(futures_util::poll!(&mut refused).is_pending());

    let replaced = renew(&peer, &owner).await?;
    let renewed = announcement(&peer).await;
    let admission = node.add_peer_after_direct_requirements_validated(
        peer.id(),
        peer.endpoint.addr(),
        &renewed,
        Some(NODE_PROTOCOL_GENERATION),
    );
    assert!(admission.await);
    node.state.lock().await.remove_peer(peer.id());
    let current = renewed.owner_attestation.expect("certified").claim.cert_id;
    let revoked = if revoke_replaced { replaced } else { current };
    edit_trust(&node, |trust| trust.revoke_node_cert(revoked, None)).await?;

    Ok(futures_util::poll!(&mut refused).is_ready())
}

#[tokio::test]
async fn a_connection_outlives_the_revocation_of_a_certificate_its_peer_replaced() -> Result<()> {
    assert!(!revocation_ends_it_after_an_unnoticed_renewal(true).await?);
    Ok(())
}

#[tokio::test]
async fn a_connection_ends_with_the_last_certificate_of_a_peer_that_left() -> Result<()> {
    assert!(revocation_ends_it_after_an_unnoticed_renewal(false).await?);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revocation_ends_the_tunnel_of_a_peer_whose_admission_was_missed() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x5f, 0x60);
    let path = dir.path().join("trusted-owners.json");
    let (node, mut tunnels) = node_trusting(&path, vec![owner.owner_id()]).await?;
    let peer = certified_peer(&owner).await?;
    let connection = joining_connection(&node, &peer).await?;

    // As if the peer came and went before the node looked.
    list_unnoticed(&node, &peer).await;
    let mut tunnel = connection.open_bi().await?;
    tunnel.0.write_all(&[STREAM_TUNNEL_HTTP]).await?;
    let _served = tokio::time::timeout(std::time::Duration::from_secs(30), tunnels.recv())
        .await?
        .expect("the node serves the tunnel");
    node.state.lock().await.remove_peer(peer.id());

    revoke(&node, &owner).await?;

    assert_closes(&connection).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revocation_ends_the_lane_this_node_opened() -> Result<()> {
    use tokio::io::AsyncWriteExt as _;

    let dir = tempfile::tempdir()?;
    let owner = test_owner_keypair(0x57, 0x58);
    let node = node_allowing(&dir.path().join("trusted-owners.json"), &owner).await?;
    let peer = joined_peer(&node, &owner).await?;
    let bridge = node
        .ensure_stage_transport_bridge(peer.id(), "topology", "run", "stage-1")
        .await?;
    let mut local = tokio::net::TcpStream::connect(bridge).await?;
    let lane = tokio::time::timeout(std::time::Duration::from_secs(30), peer.endpoint.accept())
        .await?
        .expect("the endpoint is open")
        .await?;
    let (_send, mut received) = lane.accept_bi().await?;
    received.read_exact(&mut [0]).await?;
    read_len_prefixed(&mut received).await?;
    local.write_all(b"activation").await?;
    let mut activation = [0; 10];
    received.read_exact(&mut activation).await?;
    assert_eq!(&activation, b"activation");

    revoke(&node, &owner).await?;

    assert_closes(&lane).await;
    Ok(())
}

#[tokio::test]
async fn a_file_that_does_not_load_keeps_the_trust_in_force() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("trusted-owners.json");
    let mut trust = TrustStore::default();
    trust.add_trusted_owner("trusted".into(), None);
    trust.revoke_owner("revoked".into(), None);
    save_trust_store(&path, &trust)?;
    let (node, _tunnels) = node_trusting(&path, Vec::new()).await?;
    assert_eq!(*node.trust_store.lock().await, trust);

    let complete = std::fs::read(&path)?;
    std::fs::write(&path, &complete[..complete.len() / 2])?;
    node.run_heartbeat_cycle(&mut HashMap::new()).await;
    assert_eq!(*node.trust_store.lock().await, trust, "half-written file");

    std::fs::remove_file(&path)?;
    node.run_heartbeat_cycle(&mut HashMap::new()).await;
    assert_eq!(*node.trust_store.lock().await, trust, "missing file");

    // The stored policy applies at the next start.
    let edited = TrustStore {
        policy: TrustPolicy::PreferOwned,
        ..TrustStore::default()
    };
    save_trust_store(&path, &edited)?;
    node.run_heartbeat_cycle(&mut HashMap::new()).await;
    assert_eq!(*node.trust_store.lock().await, TrustStore::default());
    Ok(())
}

fn owner_control_envelope(request: crate::proto::node::OwnerControlRequest) -> Vec<u8> {
    crate::proto::node::OwnerControlEnvelope {
        r#gen: NODE_PROTOCOL_GENERATION,
        handshake: None,
        request: Some(request),
        response: None,
        error: None,
    }
    .encode_to_vec()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revoked_operator_gets_no_answer_on_an_open_stream() -> Result<()> {
    let owner = test_owner_keypair(0x89, 0x8a);
    let dir = tempfile::tempdir()?;
    let (server, _secret_key, _config_path) =
        start_owner_control_test_server(&owner, dir.path()).await?;
    let (_endpoint, mut send, mut recv, client) =
        open_owner_control_stream(&server, &owner).await?;
    let request = owner_control_envelope(crate::proto::node::OwnerControlRequest {
        get_config: Some(crate::proto::node::OwnerControlGetConfigRequest {
            requester_node_id: client.as_bytes().to_vec(),
            target_node_id: server.id().as_bytes().to_vec(),
        }),
        ..owner_control_request(1)
    });

    write_len_prefixed(&mut send, &request).await?;
    let answer = read_owner_control_envelope(&mut recv).await?;
    assert!(answer.response.is_some());

    server
        .trust_store
        .lock()
        .await
        .revoke_node_id(hex::encode(client.as_bytes()), None);
    // The server may refuse before this arrives, and then it stops reading.
    let _ = write_len_prefixed(&mut send, &request).await;
    let refusal = read_owner_control_envelope(&mut recv).await?.error;
    assert_eq!(
        refusal.map(|error| error.code),
        Some(crate::proto::node::OwnerControlErrorCode::InvalidHandshake as i32)
    );
    server.shutdown_control_listener().await;
    Ok(())
}

/// What an open config watch sends once its operator is revoked.
async fn after_revoking_a_watching_operator(
    config_changes: bool,
) -> Result<crate::proto::node::OwnerControlEnvelope> {
    let owner = test_owner_keypair(0x8b, 0x8c);
    let dir = tempfile::tempdir()?;
    let (server, _secret_key, _config_path) =
        start_owner_control_test_server(&owner, dir.path()).await?;
    let (_endpoint, mut send, mut recv, client) =
        open_owner_control_stream(&server, &owner).await?;
    let watch = owner_control_envelope(crate::proto::node::OwnerControlRequest {
        watch_config: Some(crate::proto::node::OwnerControlWatchConfigRequest {
            requester_node_id: client.as_bytes().to_vec(),
            target_node_id: server.id().as_bytes().to_vec(),
            include_snapshot: false,
        }),
        ..owner_control_request(1)
    });
    write_len_prefixed(&mut send, &watch).await?;
    let started = read_owner_control_envelope(&mut recv).await?;
    assert!(started.response.is_some());

    server
        .trust_store
        .lock()
        .await
        .revoke_node_id(hex::encode(client.as_bytes()), None);
    if config_changes {
        server
            .config_revision_tx
            .send_modify(|revision| *revision += 1);
    }
    let next = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        read_owner_control_envelope(&mut recv),
    )
    .await
    .expect("the watch ends")?;
    server.shutdown_control_listener().await;
    Ok(next)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_config_watch_sends_no_update_to_a_revoked_operator() -> Result<()> {
    let next = after_revoking_a_watching_operator(true).await?;
    assert_eq!(
        next.error.map(|error| error.code),
        Some(crate::proto::node::OwnerControlErrorCode::InvalidHandshake as i32)
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_idle_config_watch_ends_for_a_revoked_operator() -> Result<()> {
    let next = after_revoking_a_watching_operator(false).await?;
    assert_eq!(
        next.error.map(|error| error.code),
        Some(crate::proto::node::OwnerControlErrorCode::InvalidHandshake as i32)
    );
    Ok(())
}

/// A request of an operator that the server is still working on.
struct PendingRequest {
    _dir: tempfile::TempDir,
    server: Node,
    operator: EndpointId,
    send: iroh::endpoint::SendStream,
    recv: iroh::endpoint::RecvStream,
    _endpoint: Endpoint,
}

impl PendingRequest {
    async fn open() -> Result<Self> {
        let owner = test_owner_keypair(0x8d, 0x8e);
        let dir = tempfile::tempdir()?;
        let (server, _secret_key, _config_path) =
            start_owner_control_test_server(&owner, dir.path()).await?;
        let (_endpoint, send, recv, operator) = open_owner_control_stream(&server, &owner).await?;
        Ok(Self {
            _dir: dir,
            server,
            operator,
            send,
            recv,
            _endpoint,
        })
    }

    /// Sends `request`, and revokes the operator once the server works on it.
    async fn revoke_during(
        &mut self,
        request: crate::proto::node::OwnerControlRequest,
        in_work: impl Fn() -> bool,
    ) -> Result<()> {
        write_len_prefixed(&mut self.send, &owner_control_envelope(request)).await?;
        tokio::time::timeout(std::time::Duration::from_secs(30), async {
            while !in_work() {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the server works on the request");
        self.server
            .trust_store
            .lock()
            .await
            .revoke_node_id(hex::encode(self.operator.as_bytes()), None);
        Ok(())
    }

    async fn assert_refused(mut self) -> Result<()> {
        let answer = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            read_owner_control_envelope(&mut self.recv),
        )
        .await
        .expect("the server ends the request")?;
        assert_eq!(
            answer.error.as_ref().map(|error| error.code),
            Some(crate::proto::node::OwnerControlErrorCode::InvalidHandshake as i32),
            "{answer:?}"
        );
        self.server.shutdown_control_listener().await;
        Ok(())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_operator_revoked_during_an_inventory_scan_gets_no_answer() -> Result<()> {
    let mut pending = PendingRequest::open().await?;
    let server = pending.server.clone();
    let scan_waiters = || {
        server
            .runtime_data_collector()
            .inventory_scan_waiter_count()
    };
    // The request joins this scan, which runs until the test ends it.
    let (end_scan, scan) = std::sync::mpsc::channel::<()>();
    let scanning = server.clone();
    let scanned = tokio::spawn(async move {
        let load = move || {
            let _ = scan.recv();
            Ok(crate::models::LocalModelInventorySnapshot::default())
        };
        scanning.refresh_local_inventory_snapshot_with(load).await
    });
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while scan_waiters() == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await?;
    let refresh = crate::proto::node::OwnerControlRequest {
        refresh_inventory: Some(crate::proto::node::OwnerControlRefreshInventoryRequest {
            requester_node_id: pending.operator.as_bytes().to_vec(),
            target_node_id: server.id().as_bytes().to_vec(),
        }),
        ..owner_control_request(1)
    };

    pending
        .revoke_during(refresh, || scan_waiters() == 2)
        .await?;
    drop(end_scan);
    scanned.await??;

    pending.assert_refused().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_operator_revoked_while_waiting_for_a_shared_answer_does_not_get_it() -> Result<()> {
    let mut pending = PendingRequest::open().await?;
    let answer = crate::proto::node::OwnerControlEnvelope {
        r#gen: NODE_PROTOCOL_GENERATION,
        handshake: None,
        request: None,
        response: None,
        error: Some(crate::proto::node::OwnerControlError {
            code: crate::proto::node::OwnerControlErrorCode::ControlUnavailable as i32,
            message: "the shared answer".into(),
            request_id: Some(1),
            current_revision: None,
        }),
    };
    // As if an earlier copy of the request were still in work.
    let crate::mesh::owner_lifecycle_cache::OwnerLifecycleResponseReservation::Leader(earlier) =
        pending
            .server
            .owner_lifecycle_response_cache
            .reserve_with_fallback(
                pending.operator,
                1,
                answer.clone(),
                std::time::Duration::from_secs(600),
            )
    else {
        panic!("the first request with this ID leads");
    };
    let unload = crate::proto::node::OwnerControlRequest {
        unload_model: Some(crate::proto::node::OwnerControlUnloadModelRequest {
            requester_node_id: pending.operator.as_bytes().to_vec(),
            target_node_id: pending.server.id().as_bytes().to_vec(),
            model: Some(crate::proto::node::OwnerControlModelRef {
                canonical_model_ref: "org/model:Q4_K_M".into(),
                ..Default::default()
            }),
        }),
        ..owner_control_request(1)
    };

    pending
        .revoke_during(unload, || earlier.follower_count() == 1)
        .await?;
    earlier.publish(answer);

    pending.assert_refused().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_operator_revoked_while_its_config_watch_starts_gets_no_snapshot() -> Result<()> {
    let mut pending = PendingRequest::open().await?;
    let server = pending.server.clone();
    let watch = crate::proto::node::OwnerControlRequest {
        watch_config: Some(crate::proto::node::OwnerControlWatchConfigRequest {
            requester_node_id: pending.operator.as_bytes().to_vec(),
            target_node_id: server.id().as_bytes().to_vec(),
            include_snapshot: true,
        }),
        ..owner_control_request(1)
    };
    // The snapshot waits for the config.
    let config = server.config_state.lock().await;
    let watchers = server.config_revision_tx.receiver_count();

    pending
        .revoke_during(watch, || {
            server.config_revision_tx.receiver_count() > watchers
        })
        .await?;
    drop(config);

    pending.assert_refused().await
}
