use super::*;
use tokio::sync::watch;

/// RTT changes do not affect split eligibility, so they must not trigger
/// topology re-election.
#[tokio::test]
async fn test_rtt_improvement_does_not_trigger_reelection() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer_key = SecretKey::generate();
    let peer_id = EndpointId::from(peer_key.public());

    {
        let mut state = node.state.lock().await;
        state
            .peers
            .insert(peer_id, make_test_peer(peer_id, Some(2600), 16));
    }

    let rx = node.peer_change_rx.clone();
    node.update_peer_rtt(peer_id, 15).await;
    assert!(
        !rx.has_changed()
            .expect("peer_change_rx closed unexpectedly"),
        "RTT improvement must not trigger split re-election"
    );

    Ok(())
}

/// RTT re-election should NOT trigger for unknown peers.
#[tokio::test]
async fn test_rtt_update_unknown_peer_no_panic() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer_key = SecretKey::generate();
    let peer_id = EndpointId::from(peer_key.public());

    let rx = node.peer_change_rx.clone();

    // Update RTT for a peer that doesn't exist — should not panic or trigger
    node.update_peer_rtt(peer_id, 15).await;
    assert!(
        !rx.has_changed()
            .expect("peer_change_rx closed unexpectedly"),
        "RTT update for unknown peer should not trigger re-election"
    );

    Ok(())
}

/// RTT should never increase — relay gossip RTT must not overwrite
/// a known-good direct path measurement.
#[tokio::test]
async fn test_rtt_cannot_regress() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer_key = SecretKey::generate();
    let peer_id = EndpointId::from(peer_key.public());

    {
        let mut state = node.state.lock().await;
        state
            .peers
            .insert(peer_id, make_test_peer(peer_id, Some(20), 16));
    }

    // Try to raise RTT — should be rejected
    node.update_peer_rtt(peer_id, 2600).await;
    {
        let state = node.state.lock().await;
        let rtt = state.peers.get(&peer_id).unwrap().rtt_ms;
        assert_eq!(rtt, Some(20), "RTT must not increase from 20 to 2600");
    }

    // Lower RTT — should be accepted
    node.update_peer_rtt(peer_id, 10).await;
    {
        let state = node.state.lock().await;
        let rtt = state.peers.get(&peer_id).unwrap().rtt_ms;
        assert_eq!(rtt, Some(10), "RTT must decrease from 20 to 10");
    }

    Ok(())
}

/// Discovered peers must still be dialed directly before admission.
#[tokio::test]
async fn test_connect_to_peer_attempts_direct_verification_for_known_unadmitted_peer() -> Result<()>
{
    let node = make_test_node(super::super::NodeRole::Client).await?;
    let peer_key = SecretKey::generate();
    let peer_id = EndpointId::from(peer_key.public());

    // Simulate a transitive peer: tracked as a hint but not yet admitted.
    {
        let mut state = node.state.lock().await;
        let mut peer = make_test_peer(peer_id, Some(50), 8);
        peer.admitted = false;
        state.peers.insert(peer_id, peer);
        assert!(
            !state.connections.contains_key(&peer_id),
            "setup: peer must not have a connection"
        );
    }

    // connect_to_peer must attempt direct verification instead of treating the
    // hint as already admitted.
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        node.connect_to_peer(super::super::EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        }),
    )
    .await;

    assert!(
        result.is_ok(),
        "connect_to_peer should complete quickly for a discovered-only peer"
    );
    assert!(
        result.unwrap().is_err(),
        "connect_to_peer must try direct verification instead of silently accepting a hint"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_on_demand_transitive_peer_connection_completes_gossip() -> Result<()> {
    let host = make_test_node(super::super::NodeRole::Host { http_port: 9337 }).await?;
    let bridge = make_test_node(super::super::NodeRole::Worker).await?;
    let client = make_test_node(super::super::NodeRole::Client).await?;

    host.set_hosted_models(vec!["remote-coding-model".to_string()])
        .await;
    host.start_accepting();
    bridge.start_accepting();
    client.start_accepting();

    bridge.sync_from_peer_for_tests(&host).await;
    assert!(bridge.peers().await.iter().any(|peer| peer.id == host.id()));

    client.sync_from_peer_for_tests(&bridge).await;
    assert!(
        client
            .peers()
            .await
            .iter()
            .any(|peer| peer.id == bridge.id())
    );

    {
        let state = client.state.lock().await;
        assert!(
            !state.connections.contains_key(&host.id()),
            "setup: host should be known transitively but not directly connected"
        );
    }
    assert!(
        !client
            .hosts_for_model("remote-coding-model")
            .await
            .contains(&host.id()),
        "setup: client must not route to the transitive host before direct verification"
    );

    let _conn = client.connection_to_peer(host.id()).await?;

    wait_for_peer(&client, host.id()).await;
    {
        let state = client.state.lock().await;
        assert!(
            state.connections.contains_key(&host.id()),
            "on-demand connection should be retained after gossip succeeds"
        );
    }
    assert!(
        client
            .hosts_for_model("remote-coding-model")
            .await
            .contains(&host.id()),
        "the host should become routable after direct gossip succeeds"
    );

    Ok(())
}

/// A peer the operator blocked is skipped by the live host list, the
/// any-host fallback and consultations, and routable again once unblocked.
/// Split-serving stage selection is covered separately by
/// `split_participants_exclude_a_blocked_peer` in `runtime::local_split`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn blocked_peer_is_skipped_by_routing_until_unblocked() -> Result<()> {
    use crate::network::peer_blocks::{BlockLength, Requester, now_ms};
    let host = make_test_node(super::super::NodeRole::Host { http_port: 9337 }).await?;
    let client = make_test_node(super::super::NodeRole::Client).await?;
    host.set_hosted_models(vec!["remote-coding-model".to_string()])
        .await;
    host.start_accepting();
    client.start_accepting();
    client.sync_from_peer_for_tests(&host).await;
    wait_for_peer(&client, host.id()).await;
    // Routing admits only a peer showing signs of life (#2058);
    // this sync carries no connection, so mark the host live as
    // `insert_test_peer` does for a healthy peer.
    let host_info = client
        .peers()
        .await
        .into_iter()
        .find(|peer| peer.id == host.id())
        .expect("the host is a peer");
    let mut host_info = host_info;
    // `/v1/models` lists a provider as an LLM only with a chat workload class
    for descriptor in &mut host_info.served_model_descriptors {
        descriptor
            .metadata
            .get_or_insert_with(Default::default)
            .workload_class = Some(mesh_llm_types::mesh::ModelWorkloadClass::CausalGeneration);
    }
    client.insert_test_peer(host_info).await;
    assert!(
        client
            .hosts_for_model("remote-coding-model")
            .await
            .contains(&host.id()),
        "setup: the host is routable before any block"
    );
    assert_eq!(
        client.any_host().await.map(|peer| peer.id),
        Some(host.id()),
        "setup: the host is the any-host fallback before any block"
    );
    assert!(
        listed_models(&client).await.contains(&"remote-coding-model".to_string()),
        "setup: /v1/models lists the host's model before any block"
    );

    client
        .peer_blocks
        .block(
            &host.id(),
            BlockLength::UntilUndone,
            Requester::Operator,
            None,
            now_ms(),
        )?;
    assert!(
        client.hosts_for_model("remote-coding-model").await.is_empty(),
        "a blocked host is never offered for routing"
    );
    assert!(
        client.any_host().await.is_none(),
        "nor as the any-host fallback"
    );
    assert!(
        client.routable_peers().await.iter().all(|peer| peer.id != host.id()),
        "nor to a consultation (caption, audio, second opinion)"
    );
    assert!(
        listed_models(&client).await.is_empty(),
        "nor listed by /v1/models, which offers only what routing serves"
    );

    client
        .peer_blocks
        .unblock(&host.id(), Requester::Operator, None, now_ms())?;
    assert!(
        client
            .hosts_for_model("remote-coding-model")
            .await
            .contains(&host.id()),
        "unblocking makes it routable again"
    );
    assert!(listed_models(&client).await.contains(&"remote-coding-model".to_string()));
    assert_eq!(client.any_host().await.map(|peer| peer.id), Some(host.id()));
    assert!(client.routable_peers().await.iter().any(|peer| peer.id == host.id()));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cached_unadmitted_connection_completes_gossip_before_reuse() -> Result<()> {
    let requester = make_test_node(super::super::NodeRole::Worker).await?;
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    let trusted_signer = test_release_signer_key_id(9);
    let policy = requirement_policy(&trusted_signer);

    configure_requirement_node(&requester, &policy, Some(&trusted_signer)).await?;
    configure_requirement_node(&remote, &policy, None).await?;
    // Only the remote accepts: it redials once the unadmitted connection
    // closes, and an accepted redial would be cached before admission.
    remote.start_accepting();

    let cached_conn = connect_mesh(
        &requester.endpoint,
        remote.endpoint_addr_for_advertisement(),
    )
    .await?;
    {
        let mut state = requester.state.lock().await;
        let mut peer = make_test_peer(remote.id(), Some(20), 8);
        peer.addr = remote.endpoint_addr_for_advertisement();
        peer.admitted = false;
        state.peers.insert(remote.id(), peer);
        state.connections.insert(remote.id(), cached_conn);
    }

    let error = requester
        .connection_to_peer(remote.id())
        .await
        .expect_err("cached unadmitted connection must complete gossip before reuse");

    assert!(
        error.to_string().contains("Failed to complete gossip"),
        "unexpected error: {error:#}"
    );
    assert!(
        !requester
            .state
            .lock()
            .await
            .connections
            .contains_key(&remote.id()),
        "failed cached admission must remove the unusable connection"
    );
    assert!(
        !requester
            .state
            .lock()
            .await
            .pending_connections
            .contains_key(&remote.id()),
        "failed cached admission must clear the pending handshake"
    );

    Ok(())
}

#[tokio::test]
async fn pending_connection_handshake_single_flights_waiters() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer_id = make_test_endpoint_id(0xa1);

    let owner = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(owner) => owner,
        PendingConnectionReservation::Waiter(_) => {
            anyhow::bail!("first pending reservation should own the handshake")
        }
    };
    assert!(
        node.state.lock().await.pending_connection_is_active(peer_id),
        "the reservation must stay active while its owner is live"
    );

    let waiter = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(_) => {
            anyhow::bail!("second pending reservation must wait on the owner")
        }
        PendingConnectionReservation::Waiter(waiter) => waiter,
    };
    let waiter_node = node.clone();
    let waiter_task =
        tokio::spawn(async move { waiter_node.await_pending_connection(waiter).await });

    node.finish_pending_connection(owner, PendingConnectionOutcome::Admitted)
        .await;
    waiter_task.await??;
    assert!(
        !node
            .state
            .lock()
            .await
            .pending_connections
            .contains_key(&peer_id),
        "completed handshakes must leave no pending slot behind"
    );

    Ok(())
}

#[tokio::test]
async fn pending_connection_failure_cleanup_is_owner_scoped() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer_id = make_test_endpoint_id(0xa2);

    let stale_owner = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(owner) => owner,
        PendingConnectionReservation::Waiter(_) => {
            anyhow::bail!("first pending reservation should own the handshake")
        }
    };
    let current_attempt_id = PendingConnectionAttemptId(stale_owner.attempt_id.0 + 1);
    let (current_tx, current_rx) = watch::channel(None);
    {
        let mut state = node.state.lock().await;
        state.pending_connections.insert(
            peer_id,
            PendingConnectionHandshake {
                attempt_id: current_attempt_id,
                outcome_rx: current_rx,
            },
        );
    }

    node.finish_pending_connection(
        stale_owner,
        PendingConnectionOutcome::Failed("stale attempt failed".to_string()),
    )
    .await;
    assert_eq!(
        node.state
            .lock()
            .await
            .pending_connections
            .get(&peer_id)
            .map(|pending| pending.attempt_id),
        Some(current_attempt_id),
        "stale owners must not remove a newer pending handshake"
    );

    node.finish_pending_connection(
        PendingConnectionAttemptOwner {
            peer_id,
            attempt_id: current_attempt_id,
            outcome_tx: current_tx,
        },
        PendingConnectionOutcome::Failed("current attempt failed".to_string()),
    )
    .await;
    assert!(
        !node
            .state
            .lock()
            .await
            .pending_connections
            .contains_key(&peer_id),
        "the current owner must remove its own failed pending handshake"
    );

    Ok(())
}

#[tokio::test]
async fn recovered_connection_waiter_failure_removes_stale_peer() -> Result<()> {
    // Given: recovery lost the pending-connection race for a tracked peer.
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer_id = make_test_endpoint_id(0xa4);
    node.state
        .lock()
        .await
        .peers
        .insert(peer_id, make_test_peer(peer_id, Some(20), 8));
    let owner = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(owner) => owner,
        PendingConnectionReservation::Waiter(_) => {
            anyhow::bail!("first pending reservation should own the handshake")
        }
    };
    let waiter = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(_) => {
            anyhow::bail!("recovered connection should wait on the active handshake")
        }
        PendingConnectionReservation::Waiter(waiter) => waiter,
    };
    node.finish_pending_connection(
        owner,
        PendingConnectionOutcome::Failed("owner gossip failed".to_string()),
    )
    .await;

    // When: the recovered-connection waiter observes the failed owner.
    node.complete_recovered_connection_waiter(waiter).await;

    // Then: the peer whose dispatcher already exited is not left routable.
    assert!(!node.state.lock().await.peers.contains_key(&peer_id));
    Ok(())
}

#[tokio::test]
async fn dropped_pending_connection_owner_is_pruned() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let peer_id = make_test_endpoint_id(0xa3);

    let owner = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(owner) => owner,
        PendingConnectionReservation::Waiter(_) => {
            anyhow::bail!("first pending reservation should own the handshake")
        }
    };
    let waiter = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(_) => {
            anyhow::bail!("second pending reservation must wait on the owner")
        }
        PendingConnectionReservation::Waiter(waiter) => waiter,
    };
    drop(owner);

    let error = node
        .await_pending_connection(waiter)
        .await
        .expect_err("dropped owners must fail waiters instead of hanging");
    assert!(
        error
            .to_string()
            .contains("ended without a terminal result"),
        "unexpected error: {error:#}"
    );
    assert!(
        !node.state.lock().await.pending_connection_is_active(peer_id),
        "stale pending slots must not suppress rediscovery"
    );

    let owner = match node.reserve_pending_connection(peer_id).await {
        PendingConnectionReservation::Owner(owner) => owner,
        PendingConnectionReservation::Waiter(_) => {
            anyhow::bail!("stale pending slot should be pruned before the next reservation")
        }
    };
    node.finish_pending_connection(
        owner,
        PendingConnectionOutcome::Failed("test cleanup".to_string()),
    )
    .await;

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn connect_to_peer_direct_announcement_during_gossip_does_not_redial() -> Result<()> {
    let requester = make_test_node(super::super::NodeRole::Worker).await?;
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    let trusted_signer = test_release_signer_key_id(9);
    let policy = requirement_policy(&trusted_signer);

    configure_requirement_node(&requester, &policy, Some(&trusted_signer)).await?;
    configure_requirement_node(&remote, &policy, Some(&trusted_signer)).await?;
    requester.start_accepting();
    remote.start_accepting();

    tokio::time::timeout(
        std::time::Duration::from_secs(3),
        requester.connect_to_peer(remote.endpoint_addr_for_advertisement()),
    )
    .await
    .expect("connect_to_peer must not recurse while processing direct gossip announcement")?;

    let state = requester.state.lock().await;
    assert!(
        state.connections.contains_key(&remote.id()),
        "successful gossip must leave the direct connection cached"
    );
    assert!(
        state
            .peers
            .get(&remote.id())
            .is_some_and(super::super::PeerInfo::is_admitted),
        "successful direct gossip must admit the remote peer"
    );
    assert!(
        !state.pending_connections.contains_key(&remote.id()),
        "successful direct gossip must clear the pending handshake"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn recovered_connection_gossip_failure_does_not_publish_unadmitted_connection() -> Result<()>
{
    let requester = make_test_node(super::super::NodeRole::Worker).await?;
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    let trusted_signer = test_release_signer_key_id(9);
    let policy = requirement_policy(&trusted_signer);

    configure_requirement_node(&requester, &policy, Some(&trusted_signer)).await?;
    configure_requirement_node(&remote, &policy, None).await?;
    remote.start_accepting();
    {
        let mut peer = make_test_peer(remote.id(), Some(20), 8);
        peer.addr = remote.endpoint_addr_for_advertisement();
        requester.state.lock().await.peers.insert(remote.id(), peer);
    }

    let recovered = connect_mesh(
        &requester.endpoint,
        remote.endpoint_addr_for_advertisement(),
    )
    .await?;
    requester
        .complete_recovered_connection(remote.id(), recovered.clone())
        .await;

    let state = requester.state.lock().await;
    assert!(
        !state.connections.contains_key(&remote.id()),
        "failed recovered gossip must not publish a reusable connection"
    );
    assert!(
        !state.pending_connections.contains_key(&remote.id()),
        "failed recovered gossip must clear its pending handshake"
    );
    assert!(
        !state.peers.contains_key(&remote.id()),
        "failed recovered gossip must remove the zombie peer"
    );
    drop(state);

    let closed = tokio::time::timeout(std::time::Duration::from_secs(2), recovered.closed()).await;
    assert!(
        closed.is_ok(),
        "failed recovered gossip must close its own QUIC connection"
    );

    Ok(())
}

/// A peer removed because it could not be reached again is recorded in
/// `dead_peers`, as a heartbeat death or a confirmed PEER_DOWN is, so gossip
/// that still lists it does not queue a new dial before `DEAD_PEER_TTL`.
#[tokio::test]
async fn a_peer_removed_after_a_failed_redial_is_recorded_as_dead() -> Result<()> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    for reason in [
        super::super::MeshPeerRemovalReason::ReconnectFailed,
        super::super::MeshPeerRemovalReason::RecoveredGossipFailed,
        super::super::MeshPeerRemovalReason::PeerDownProbeFailed,
    ] {
        let peer_id = EndpointId::from(SecretKey::generate().public());
        node.state
            .lock()
            .await
            .peers
            .insert(peer_id, make_test_peer(peer_id, Some(20), 8));

        node.remove_peer(peer_id, reason).await;

        let state = node.state.lock().await;
        assert!(!state.peers.contains_key(&peer_id), "{reason:?} must remove the peer");
        assert!(
            state.dead_peers.contains_key(&peer_id),
            "{reason:?} must record the removed peer as dead"
        );
    }
    Ok(())
}

/// Record `peer` on `node` as one its redial could not reach again.
async fn lose_peer(node: &Node, peer: EndpointId) {
    node.state
        .lock()
        .await
        .peers
        .insert(peer, make_test_peer(peer, Some(20), 8));
    node.remove_peer(peer, super::super::MeshPeerRemovalReason::ReconnectFailed)
        .await;
}

fn join_token(node: &Node) -> String {
    encode_endpoint_addr_token(&node.endpoint_addr_for_advertisement())
}

async fn accepting_node() -> Result<Node> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    node.start_accepting();
    Ok(node)
}

/// `node` was offline, `bootstrap` and `other` stayed connected. Every redial
/// failed on both ends, so each side records the other as dead (#3260).
async fn mesh_after_an_outage() -> Result<[Node; 3]> {
    let [node, bootstrap, other] = [
        accepting_node().await?,
        accepting_node().await?,
        accepting_node().await?,
    ];
    other.join(&join_token(&bootstrap)).await?;
    wait_for_peer(&bootstrap, other.id()).await;
    for peer in [&bootstrap, &other] {
        lose_peer(&node, peer.id()).await;
        lose_peer(peer, node.id()).await;
    }
    Ok([node, bootstrap, other])
}

/// `peer` as `node` still knows it while its closed connection is redialed.
async fn still_redialing(node: &Node, peer: &Node) {
    let mut known = make_test_peer(peer.id(), Some(20), 8);
    known.addr = peer.endpoint_addr_for_advertisement();
    let mut state = node.state.lock().await;
    state.dead_peers.remove(&peer.id());
    state.peers.insert(peer.id(), known);
}

async fn wait_for_state(
    node: &Node,
    expected: &str,
    ready: impl Fn(&super::super::MembershipState) -> bool,
) {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while !ready(&*node.state.lock().await) {
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
    })
    .await
    .expect(expected);
}

async fn wait_until_connected(node: &Node, peer: &Node) {
    let id = peer.id();
    wait_for_state(node, "the rest of the mesh must connect again", |state| {
        state.connections.contains_key(&id)
            && state.peers.get(&id).is_some_and(PeerInfo::is_admitted)
    })
    .await;
}

/// The first peer back lists `other`, and the next heartbeat connects to it.
async fn assert_next_heartbeat_connects(node: &Node, other: &Node) {
    let id = other.id();
    wait_for_state(
        node,
        "the first peer back must bring back the others",
        |state| state.peers.contains_key(&id),
    )
    .await;
    node.run_heartbeat_cycle(&mut Default::default()).await;
    wait_until_connected(node, other).await;
    wait_until_connected(other, node).await;
}

/// The rejoin tick can come while the redials are still failing: `join` waits
/// for the bootstrap's redial, and the other peers are recorded as dead after
/// it started.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejoining_after_going_offline_finds_the_whole_mesh_again() -> Result<()> {
    let [node, bootstrap, other] = mesh_after_an_outage().await?;
    node.state.lock().await.dead_peers.clear();
    let redial = match node.reserve_pending_connection(bootstrap.id()).await {
        PendingConnectionReservation::Owner(owner) => owner,
        PendingConnectionReservation::Waiter(_) => panic!("no handshake was pending yet"),
    };
    let waiting = redial.outcome_tx.receiver_count();
    let rejoin = tokio::spawn({
        let (node, token) = (node.clone(), join_token(&bootstrap));
        async move { node.join(&token).await }
    });
    wait_for_state(&node, "the rejoin must wait for the redial", |_| {
        redial.outcome_tx.receiver_count() > waiting
    })
    .await;
    lose_peer(&node, other.id()).await;
    node.finish_pending_connection(redial, PendingConnectionOutcome::Failed("offline".into()))
        .await;
    lose_peer(&node, bootstrap.id()).await;

    rejoin.await??;

    wait_until_connected(&node, &other).await;
    wait_until_connected(&other, &node).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_that_dials_first_after_an_outage_brings_back_the_whole_mesh() -> Result<()> {
    let [node, bootstrap, other] = mesh_after_an_outage().await?;
    bootstrap.join(&join_token(&node)).await?;
    assert_next_heartbeat_connects(&node, &other).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn both_ends_dialing_at_once_after_an_outage_bring_back_the_whole_mesh() -> Result<()> {
    let [node, bootstrap, other] = mesh_after_an_outage().await?;
    let (to_bootstrap, to_node) = (join_token(&bootstrap), join_token(&node));
    tokio::try_join!(node.join(&to_bootstrap), bootstrap.join(&to_node))?;
    assert_next_heartbeat_connects(&node, &other).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_redial_that_succeeds_after_an_outage_brings_back_the_whole_mesh() -> Result<()> {
    let [node, bootstrap, other] = mesh_after_an_outage().await?;
    still_redialing(&node, &bootstrap).await;
    let addr = bootstrap.endpoint_addr_for_advertisement();
    let redialed = connect_mesh(&node.endpoint, addr).await?;
    node.complete_recovered_connection(bootstrap.id(), redialed)
        .await;
    wait_until_connected(&node, &other).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_heartbeat_that_reconnects_after_an_outage_brings_back_the_whole_mesh() -> Result<()> {
    let [node, bootstrap, other] = mesh_after_an_outage().await?;
    still_redialing(&node, &bootstrap).await;
    node.run_heartbeat_cycle(&mut Default::default()).await;
    assert_next_heartbeat_connects(&node, &other).await;
    Ok(())
}

/// While a connection is live, a peer that failed its redial is really gone.
/// Dialing a new peer, being dialed by one, or replacing the live connection
/// leaves it recorded as dead.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_connection_made_while_online_keeps_other_peers_dead() -> Result<()> {
    let node = accepting_node().await?;
    let [first, dialed, dialing] = [
        accepting_node().await?,
        accepting_node().await?,
        accepting_node().await?,
    ];
    node.join(&join_token(&first)).await?;
    let gone = EndpointId::from(SecretKey::generate().public());
    lose_peer(&node, gone).await;

    node.join(&join_token(&dialed)).await?;
    dialing.join(&join_token(&node)).await?;
    let replaced = node.state.lock().await.connections[&first.id()].stable_id();
    let _replacement =
        connect_mesh(&first.endpoint, node.endpoint_addr_for_advertisement()).await?;
    wait_for_state(
        &node,
        "the new connection must replace the first",
        |state| state.connections[&first.id()].stable_id() != replaced,
    )
    .await;

    let state = node.state.lock().await;
    assert!(state.connections.contains_key(&dialed.id()));
    assert!(state.connections.contains_key(&dialing.id()));
    assert!(state.dead_peers.contains_key(&gone));
    Ok(())
}

/// The first peer back can still list peers that are gone. One that announced
/// its departure stays out. One that only failed its redial is listed again,
/// never admitted, until two heartbeats confirm it is down.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_first_connection_back_does_not_revive_a_peer_that_is_gone() -> Result<()> {
    for bootstrap_dials in [false, true] {
        let [node, bootstrap, _other] = mesh_after_an_outage().await?;
        let [left, crashed] = [(); 2].map(|()| EndpointId::from(SecretKey::generate().public()));
        node.cleanup_peer_leaving(left).await;
        lose_peer(&node, crashed).await;
        for gone in [left, crashed] {
            let peer = make_test_peer(gone, Some(20), 8);
            bootstrap.state.lock().await.peers.insert(gone, peer);
        }

        if bootstrap_dials {
            bootstrap.join(&join_token(&node)).await?;
        } else {
            node.join(&join_token(&bootstrap)).await?;
        }
        wait_for_state(
            &node,
            "the first peer back must list the crashed peer",
            |state| {
                state
                    .peers
                    .get(&crashed)
                    .is_some_and(|peer| !peer.is_admitted())
            },
        )
        .await;

        let mut failures = Default::default();
        for _ in 0..3 {
            let state = node.state.lock().await;
            assert!(!state.peers.contains_key(&left));
            assert!(state.departed_peers.contains_key(&left));
            drop(state);
            node.run_heartbeat_cycle(&mut failures).await;
        }
        let state = node.state.lock().await;
        assert!(state.connections.contains_key(&bootstrap.id()));
        assert!(!state.peers.contains_key(&crashed));
        assert!(state.departed_peers.contains_key(&crashed));
    }
    Ok(())
}

/// #3095 follow-up: a redial can fail while the peer reconnects on its own.
/// The connection the peer opened keeps it in routing; any other removal
/// reason still removes it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_redial_keeps_a_peer_that_reconnected_meanwhile() -> Result<()> {
    let requester = make_test_node(super::super::NodeRole::Worker).await?;
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    remote.start_accepting();
    {
        let mut peer = make_test_peer(remote.id(), Some(20), 8);
        peer.addr = remote.endpoint_addr_for_advertisement();
        requester.state.lock().await.peers.insert(remote.id(), peer);
    }
    let live = connect_mesh(
        &requester.endpoint,
        remote.endpoint_addr_for_advertisement(),
    )
    .await?;
    requester
        .state
        .lock()
        .await
        .connections
        .insert(remote.id(), live.clone());

    for reason in [
        super::super::MeshPeerRemovalReason::ReconnectFailed,
        super::super::MeshPeerRemovalReason::RecoveredGossipFailed,
        super::super::MeshPeerRemovalReason::PeerDownProbeFailed,
    ] {
        requester.remove_peer(remote.id(), reason).await;
        assert!(
            requester.state.lock().await.peers.contains_key(&remote.id()),
            "{reason:?} must keep a peer with a live connection"
        );
        assert!(
            !requester.state.lock().await.dead_peers.contains_key(&remote.id()),
            "{reason:?} must not record a peer it keeps as dead"
        );
    }

    requester
        .remove_peer(
            remote.id(),
            super::super::MeshPeerRemovalReason::HeartbeatUnreachable,
        )
        .await;
    assert!(
        !requester.state.lock().await.peers.contains_key(&remote.id()),
        "other removal reasons are unchanged"
    );
    live.close(0u32.into(), b"test-done");
    Ok(())
}

/// #3095 follow-up: both peers recover at once. Each dials the other, and
/// each dial reaches the other side before its own recovered gossip
/// completes. Neither side may close a connection the other keeps, so the
/// pair still has a live connection on both sides.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn simultaneous_recoveries_keep_a_live_connection_on_both_sides() -> Result<()> {
    let a = make_test_node(super::super::NodeRole::Worker).await?;
    let b = make_test_node(super::super::NodeRole::Worker).await?;
    let trusted_signer = test_release_signer_key_id(9);
    let policy = requirement_policy(&trusted_signer);
    configure_requirement_node(&a, &policy, Some(&trusted_signer)).await?;
    configure_requirement_node(&b, &policy, Some(&trusted_signer)).await?;
    a.start_accepting();
    b.start_accepting();
    for (node, other) in [(&a, &b), (&b, &a)] {
        let mut peer = make_test_peer(other.id(), Some(20), 8);
        peer.addr = other.endpoint_addr_for_advertisement();
        node.state.lock().await.peers.insert(other.id(), peer);
    }

    // Each side's dial, accepted and cached by the other before either
    // recovered gossip runs.
    let x = connect_mesh(&a.endpoint, b.endpoint_addr_for_advertisement()).await?;
    let y = connect_mesh(&b.endpoint, a.endpoint_addr_for_advertisement()).await?;
    for (node, other) in [(&a, &b), (&b, &a)] {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !node.state.lock().await.connections.contains_key(&other.id()) {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await?;
    }

    tokio::join!(
        a.complete_recovered_connection(b.id(), x.clone()),
        b.complete_recovered_connection(a.id(), y.clone()),
    );

    let held_by_a = a.state.lock().await.connections.get(&b.id()).cloned();
    let held_by_b = b.state.lock().await.connections.get(&a.id()).cloned();
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    for (dial, conn) in [("a's dial", &x), ("b's dial", &y)] {
        assert!(
            conn.close_reason().is_none(),
            "{dial} was closed: {:?}",
            conn.close_reason()
        );
    }
    for (who, held) in [("a", held_by_a), ("b", held_by_b)] {
        let held = held.unwrap_or_else(|| panic!("{who} holds no connection"));
        assert!(
            held.close_reason().is_none(),
            "{who} holds a connection that was closed: {:?}",
            held.close_reason()
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn connection_failure_cleanup_removes_only_matching_connection() -> Result<()> {
    let requester = make_test_node(super::super::NodeRole::Worker).await?;
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    remote.start_accepting();

    let retained = connect_mesh(
        &requester.endpoint,
        remote.endpoint_addr_for_advertisement(),
    )
    .await?;
    let retained_id = retained.stable_id();
    let stale = connect_mesh(
        &requester.endpoint,
        remote.endpoint_addr_for_advertisement(),
    )
    .await?;

    {
        let mut state = requester.state.lock().await;
        state.connections.insert(remote.id(), retained);
    }

    let removed = requester
        .remove_connection_if_stable_id(remote.id(), &stale)
        .await;
    stale.close(0u32.into(), b"test-stale-cleanup");
    assert!(
        removed.is_none(),
        "cleanup must not remove a connection with a different stable id"
    );
    assert_eq!(
        requester
            .state
            .lock()
            .await
            .connections
            .get(&remote.id())
            .map(|conn| conn.stable_id()),
        Some(retained_id),
        "a raced replacement connection must remain cached"
    );

    let retained = requester
        .state
        .lock()
        .await
        .connections
        .get(&remote.id())
        .cloned()
        .expect("retained connection should still be cached");
    let removed = requester
        .remove_connection_if_stable_id(remote.id(), &retained)
        .await;
    assert!(
        removed.is_some(),
        "cleanup must remove the matching failed connection"
    );

    Ok(())
}

#[test]
fn legacy_config_stream_ids_are_reserved_and_require_admission() {
    assert!(
        !stream_allowed_before_admission(STREAM_CONFIG_SUBSCRIBE, TrustPolicy::Off),
        "reserved STREAM_CONFIG_SUBSCRIBE (0x0b) must not bypass admission"
    );
    assert!(
        !stream_allowed_before_admission(STREAM_CONFIG_PUSH, TrustPolicy::Off),
        "reserved STREAM_CONFIG_PUSH (0x0c) must not bypass admission"
    );
}

/// A requester that knows `remote` as a peer at its advertised address.
async fn requester_knowing(remote: &Node) -> Result<Node> {
    let requester = make_test_node(super::super::NodeRole::Worker).await?;
    let mut peer = make_test_peer(remote.id(), Some(20), 8);
    peer.addr = remote.endpoint_addr_for_advertisement();
    requester.state.lock().await.peers.insert(remote.id(), peer);
    Ok(requester)
}

fn redial_ticket(
    recovery: crate::mesh::connections::ClosedConnectionRecovery,
) -> mesh_llm_membership::redial_backoff::RedialTicket {
    match recovery {
        crate::mesh::connections::ClosedConnectionRecovery::Reconnect { ticket, .. } => ticket,
        _ => panic!("a closed connection to a known peer must be redialed"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replacement_closing_during_an_earlier_close_owns_the_next_dial() -> Result<()> {
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    remote.start_accepting();
    let requester = requester_knowing(&remote).await?;
    let addr = remote.endpoint_addr_for_advertisement();
    let first = connect_mesh(&requester.endpoint, addr.clone()).await?;
    let replacement = connect_mesh(&requester.endpoint, addr).await?;

    // The first connection closes. Its dispatcher removes it, then is still
    // cleaning up (releasing its direct-path endpoint) when...
    requester
        .state
        .lock()
        .await
        .connections
        .insert(remote.id(), first.clone());
    let earlier = redial_ticket(
        requester
            .remove_closed_connection(remote.id(), first.stable_id())
            .await,
    );
    // ...an inbound replacement is put in place and closes as well.
    requester
        .state
        .lock()
        .await
        .connections
        .insert(remote.id(), replacement.clone());
    let later = redial_ticket(
        requester
            .remove_closed_connection(remote.id(), replacement.stable_id())
            .await,
    );

    // The earlier dispatcher finishes cleaning up and reaches its redial
    // while the replacement's still waits out its backoff: it stands down,
    // and the replacement's dispatcher starts the next dial.
    let later_task = {
        let requester = requester.clone();
        let remote = remote.id();
        tokio::spawn(async move { requester.claim_redial_after_wait(remote, later).await })
    };
    assert!(
        requester
            .claim_redial_after_wait(remote.id(), earlier)
            .await
            .is_none(),
        "the earlier close's dispatcher must not dial"
    );
    let owner = later_task.await?;
    assert!(
        owner.is_some(),
        "the replacement's dispatcher must own the next dial"
    );
    assert!(
        requester
            .state
            .lock()
            .await
            .pending_connections
            .contains_key(&remote.id()),
        "the next dial holds the pending handshake"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_redial_stands_down_for_a_pending_handshake_or_a_departed_peer() -> Result<()> {
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    remote.start_accepting();
    let addr = remote.endpoint_addr_for_advertisement();

    // An on-demand handshake to the peer is already in progress.
    let requester = requester_knowing(&remote).await?;
    let closed = connect_mesh(&requester.endpoint, addr.clone()).await?;
    requester
        .state
        .lock()
        .await
        .connections
        .insert(remote.id(), closed.clone());
    let ticket = redial_ticket(
        requester
            .remove_closed_connection(remote.id(), closed.stable_id())
            .await,
    );
    let _on_demand = match requester.reserve_pending_connection(remote.id()).await {
        PendingConnectionReservation::Owner(owner) => owner,
        PendingConnectionReservation::Waiter(_) => panic!("no handshake was pending yet"),
    };
    assert!(
        requester
            .claim_redial_after_wait(remote.id(), ticket)
            .await
            .is_none(),
        "a redial must not start beside a pending handshake"
    );

    // The peer said it was leaving while its recovery waited.
    let requester = requester_knowing(&remote).await?;
    let closed = connect_mesh(&requester.endpoint, addr.clone()).await?;
    requester
        .state
        .lock()
        .await
        .connections
        .insert(remote.id(), closed.clone());
    let ticket = redial_ticket(
        requester
            .remove_closed_connection(remote.id(), closed.stable_id())
            .await,
    );
    requester.state.lock().await.peers.remove(&remote.id());
    assert!(
        requester
            .claim_redial_after_wait(remote.id(), ticket)
            .await
            .is_none(),
        "a departed peer must not be redialed"
    );

    // The departure is recorded before the peer record goes, under separate
    // locks: a recovery claiming in between still finds the record.
    let requester = requester_knowing(&remote).await?;
    let closed = connect_mesh(&requester.endpoint, addr).await?;
    requester
        .state
        .lock()
        .await
        .connections
        .insert(remote.id(), closed.clone());
    let ticket = redial_ticket(
        requester
            .remove_closed_connection(remote.id(), closed.stable_id())
            .await,
    );
    requester
        .state
        .lock()
        .await
        .departed_peers
        .insert(remote.id(), std::time::Instant::now());
    assert!(requester.state.lock().await.peers.contains_key(&remote.id()));
    assert!(
        requester
            .claim_redial_after_wait(remote.id(), ticket)
            .await
            .is_none(),
        "a peer whose departure is recorded must not be redialed"
    );
    Ok(())
}

/// The ids `/v1/models` lists on `node`.
async fn listed_models(node: &Node) -> Vec<String> {
    let models = crate::models::discovery::collect(node)
        .await
        .expect("discovery");
    let (status, body) = crate::network::openai::models_response(&models, "/v1/models", false);
    assert_eq!(status, 200);
    body["data"]
        .as_array()
        .map(|data| {
            data.iter()
                .filter_map(|model| model["id"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

/// Two connected nodes, and the connection each one holds to the other.
async fn connected_pair() -> Result<(Node, Node, Connection, Connection)> {
    let node = make_test_node(super::super::NodeRole::Worker).await?;
    let remote = make_test_node(super::super::NodeRole::Worker).await?;
    node.start_accepting();
    remote.start_accepting();
    node.join(&encode_endpoint_addr_token(
        &remote.endpoint_addr_for_advertisement(),
    ))
    .await?;
    wait_for_peer(&remote, node.id()).await;
    let to_remote = node.state.lock().await.connections[&remote.id()].clone();
    let to_node = remote.state.lock().await.connections[&node.id()].clone();
    Ok((node, remote, to_remote, to_node))
}

/// Dropping a stream before its type byte sends an empty stream. The receiver
/// skips it and keeps serving the connection, instead of dropping it with
/// every stream it carries.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_dropped_before_its_type_byte_keeps_the_connection() -> Result<()> {
    let (node, remote, to_remote, to_node) = connected_pair().await?;

    drop(to_remote.open_bi().await?);

    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        node.gossip_round_trip(&to_remote, remote.id()),
    )
    .await
    .expect("the remote must keep serving the connection")?;
    let current = remote.state.lock().await.connections[&node.id()].stable_id();
    assert_eq!(current, to_node.stable_id());
    assert!(to_remote.close_reason().is_none());
    Ok(())
}

/// A peer reported dead is asked for an answer, which counts as proof of life
/// and leaves its connection alone. Only a closed connection confirms.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_reported_dead_is_probed_by_an_exchange() -> Result<()> {
    let (node, remote, to_remote, to_node) = connected_pair().await?;
    let long_ago = std::time::Instant::now()
        - std::time::Duration::from_secs(super::super::PEER_STALE_SECS * 2);
    node.state
        .lock()
        .await
        .peers
        .get_mut(&remote.id())
        .expect("the remote is a peer")
        .last_seen = long_ago;

    let dead = node
        .peer_down_probe_should_remove(remote.id(), Some(to_remote.clone()), None)
        .await;

    assert!(!dead, "a peer that answers is alive");
    let seen = node.state.lock().await.peers[&remote.id()].last_seen;
    assert!(seen > long_ago, "the answer is proof of life");
    let current = remote.state.lock().await.connections[&node.id()].stable_id();
    assert_eq!(current, to_node.stable_id());

    remote.close_endpoint().await;
    to_remote.closed().await;
    assert!(
        node.peer_down_probe_should_remove(remote.id(), Some(to_remote), None)
            .await
    );
    Ok(())
}

/// The peer connects again while its old connection is probed. The probe fails
/// on the old one, and the new one stays. Without a new one, the peer goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_that_connected_again_survives_the_probe_of_its_old_connection() -> Result<()> {
    let (node, remote, old, _) = connected_pair().await?;
    let reporter = EndpointId::from(SecretKey::generate().public());
    let report = |conn: &Connection| super::super::PeerDownReport {
        conn_opt: Some(conn.clone()),
        peer_addr: None,
        recently_seen: false,
        reporter_cooled: false,
        known_target: true,
    };
    let new = crate::protocol::connect_mesh(
        &node.endpoint,
        remote.endpoint_addr_for_advertisement(),
    )
    .await?;
    node.state
        .lock()
        .await
        .connections
        .insert(remote.id(), new.clone());
    old.close(0u32.into(), b"connection-replaced");

    node.probe_and_apply_peer_down(reporter, remote.id(), report(&old))
        .await;

    {
        let state = node.state.lock().await;
        assert_eq!(
            state.connections[&remote.id()].stable_id(),
            new.stable_id(),
            "the new connection stays"
        );
        assert!(state.peers.contains_key(&remote.id()));
        assert!(!state.dead_peers.contains_key(&remote.id()));
    }

    // Marked dead only by the probe of the connection it still has.
    node.remove_confirmed_peer_down(reporter, remote.id(), Some(new.stable_id()))
        .await;
    let state = node.state.lock().await;
    assert!(!state.connections.contains_key(&remote.id()));
    assert!(state.dead_peers.contains_key(&remote.id()));
    Ok(())
}

/// Two reports about one peer are probed at once. The first fails and marks the
/// peer dead, the second reaches it before the removal. The peer stays, without
/// the records that would block its next redial.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_reached_by_a_second_probe_is_no_longer_marked_dead() -> Result<()> {
    let (node, remote, _, _) = connected_pair().await?;
    let reached = crate::protocol::connect_mesh(
        &node.endpoint,
        remote.endpoint_addr_for_advertisement(),
    )
    .await?;
    {
        let mut state = node.state.lock().await;
        let now = std::time::Instant::now();
        state.dead_peers.insert(remote.id(), now);
        state.departed_peers.insert(remote.id(), now);
        state.connections.remove(&remote.id());
    }

    node.keep_reachable_peer_down_connection(remote.id(), reached.clone())
        .await;
    node.remove_peer(
        remote.id(),
        super::super::MeshPeerRemovalReason::PeerDownProbeFailed,
    )
    .await;

    let state = node.state.lock().await;
    assert!(state.peers.contains_key(&remote.id()));
    assert_eq!(
        state.connections[&remote.id()].stable_id(),
        reached.stable_id()
    );
    assert!(!state.dead_peers.contains_key(&remote.id()));
    assert!(!state.departed_peers.contains_key(&remote.id()));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_that_announced_its_leave_stays_gone() -> Result<()> {
    let [leaving, other] = [accepting_node().await?, accepting_node().await?];
    leaving.join(&join_token(&other)).await?;
    wait_until_connected(&leaving, &other).await;
    wait_until_connected(&other, &leaving).await;
    leaving.broadcast_leaving().await;
    wait_for_state(&other, "departure acknowledged", |state| {
        !state.peers.contains_key(&leaving.id()) && state.departed_peers.contains_key(&leaving.id())
    }).await;
    wait_for_state(&leaving, "departing connection closed", |state| !state.connections.contains_key(&other.id())).await;
    assert!(other.state.lock().await.departed_peers.contains_key(&leaving.id()));
    Ok(())
}
