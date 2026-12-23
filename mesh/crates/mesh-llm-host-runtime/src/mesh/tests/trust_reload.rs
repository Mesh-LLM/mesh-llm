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

async fn revoke(node: &Node, owner: &OwnerKeypair) -> Result<()> {
    edit_trust(node, |trust| trust.revoke_owner(owner.owner_id(), None)).await
}

async fn certified_peer(owner: &OwnerKeypair) -> Result<Node> {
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

/// Lists `peer` as admitted by `node`, which does not notice.
async fn list_unnoticed(node: &Node, peer: &Node) {
    let announcement = peer.build_local_announcement(peer.snapshot_local_announcement_data().await);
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

async fn assert_closes(connection: &Connection) {
    let closed = tokio::time::timeout(std::time::Duration::from_secs(30), connection.closed())
        .await
        .expect("a revoked peer's open connection is closed");
    assert!(closed.to_string().contains("owner-policy"), "{closed}");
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
    _tunnels: Tunnels,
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
            _tunnels: tunnels,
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
async fn a_revocation_ends_the_tunnel_of_a_peer_that_announced_its_leave() -> Result<()> {
    let tunnelling = TunnellingPeer::join().await?;
    tunnelling.peer.broadcast_leaving().await;
    wait_until_tracked(&tunnelling.node, tunnelling.peer.id(), false).await;
    tunnelling.assert_revocation_ends_the_tunnel().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_revocation_ends_a_tunnel_that_outlives_the_stream_dispatcher() -> Result<()> {
    let tunnelling = TunnellingPeer::join().await?;
    // The dispatcher gives up at a stream without a type, and the node dials back.
    let (mut untyped, _recv) = tunnelling.mesh.open_bi().await?;
    untyped.finish()?;
    let redial = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        tunnelling.peer.endpoint.accept(),
    )
    .await?
    .expect("open");
    redial.refuse();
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
    let announcement = peer.build_local_announcement(peer.snapshot_local_announcement_data().await);
    let admission = node.add_peer_after_direct_requirements_validated(
        peer.id(),
        peer.endpoint.addr(),
        &announcement,
        Some(NODE_PROTOCOL_GENERATION),
    );
    tokio::pin!(admission);
    {
        // Holds the admission between its check of the certificate and the insertion.
        let _state = node.state.lock().await;
        assert!(futures_util::poll!(&mut admission).is_pending());
        node.trust_store
            .lock()
            .await
            .revoke_owner(owner.owner_id(), None);
    }

    assert!(admission.await, "the old verdict lets the peer in");
    assert_closes(&connection).await;
    assert!(node.peers().await.is_empty());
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
