/// A peer that holds a connection on a runtime of its own and never answers a
/// request on it.
struct MuteStagePeer {
    id: EndpointId,
    runtime: Option<tokio::runtime::Runtime>,
    _held: (Endpoint, Connection),
}

impl MuteStagePeer {
    /// A killed process says nothing more, not even that it closes.
    fn kill(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

impl Drop for MuteStagePeer {
    fn drop(&mut self) {
        self.kill();
    }
}

async fn loopback_endpoint(keep_alive: std::time::Duration) -> Result<Endpoint> {
    Ok(Endpoint::builder(iroh::endpoint::presets::Minimal)
        .alpns(vec![ALPN_V1.to_vec()])
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .transport_config(
            iroh::endpoint::QuicTransportConfig::builder()
                .keep_alive_interval(keep_alive)
                .build(),
        )
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))?
        .bind()
        .await?)
}

async fn connect_mute_stage_peer(node: &Node, stage_index: u32) -> Result<MuteStagePeer> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let endpoint = runtime
        .spawn(loopback_endpoint(std::time::Duration::from_secs(5)))
        .await??;
    let accepting = endpoint.clone();
    let accepted = runtime.spawn(async move { accepting.accept().await.unwrap().await });
    let conn = node.endpoint.connect(endpoint.addr(), ALPN_V1).await?;
    let held = (endpoint, accepted.await??);

    let id = conn.remote_id();
    let mut state = node.state.lock().await;
    let mut peer = make_test_peer(id, None, 8);
    peer.stage_protocol_generation_supported = true;
    state.peers.insert(id, peer);
    state.connections.insert(id, conn);
    drop(state);
    node.stage_topologies
        .lock()
        .await
        .record_status(test_stage_status(
            id,
            &format!("stage-{stage_index}"),
            stage_index,
            "127.0.0.1:51234",
            crate::inference::skippy::StageRuntimeState::Ready,
        ));
    Ok(MuteStagePeer {
        id,
        runtime: Some(runtime),
        _held: held,
    })
}

/// A stage peer that loads a model, generates or runs short of memory can leave
/// every request unanswered. Only the peer whose process died is lost.
#[tokio::test]
async fn a_busy_stage_peer_stays_while_a_dead_one_leaves_the_mesh() -> Result<()> {
    use std::time::Duration;

    let endpoint = loopback_endpoint(Duration::from_millis(100)).await?;
    let secret = endpoint.secret_key().clone();
    let node = Node::new_test_node_from_endpoint(crate::mesh::NodeRole::Worker, endpoint, secret);
    let busy = connect_mute_stage_peer(&node, 1).await?;
    let mut dead = connect_mute_stage_peer(&node, 2).await?;

    // The busy peer's only worker thread is blocked for most of the time.
    busy.runtime.as_ref().unwrap().spawn(async {
        loop {
            std::thread::sleep(Duration::from_millis(500));
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    });
    dead.kill();

    // 20 silent checks, so 2 s, lose a peer on a direct path.
    let check = Duration::from_millis(100);
    let watch = tokio::spawn({
        let node = node.clone();
        async move { node.watch_stage_peers_every(check).await }
    });
    tokio::time::timeout(Duration::from_secs(10), node.peer_left(dead.id))
        .await
        .expect("a dead stage peer must leave the mesh");
    tokio::time::sleep(check * 30).await;
    let still_there = node.peers().await.iter().any(|peer| peer.id == busy.id);
    watch.abort();
    assert!(still_there, "a busy stage peer must stay in the mesh");
    Ok(())
}

/// A replan asks every peer for its inventory and allows each 30 s. A peer that
/// dies meanwhile must not hold the replan that replaces it.
#[tokio::test]
async fn an_inventory_request_ends_when_its_peer_leaves_the_mesh() -> Result<()> {
    use std::time::Duration;

    let endpoint = loopback_endpoint(Duration::from_secs(5)).await?;
    let secret = endpoint.secret_key().clone();
    let node = Node::new_test_node_from_endpoint(crate::mesh::NodeRole::Worker, endpoint, secret);
    let mute = connect_mute_stage_peer(&node, 1).await?;
    let mut query = identity_test_inventory_request();
    // Without a digest, a request for a local source is refused before it is sent.
    query.expected_source_model_sha256 = Some("a".repeat(64));
    let request = crate::inference::skippy::StageControlRequest::Inventory(query);

    let mut inventory = std::pin::pin!(node.send_stage_control_to_member(mute.id, request));
    let early = tokio::time::timeout(Duration::from_millis(500), &mut inventory).await;
    assert!(
        early.is_err(),
        "the request must wait for the mute peer: {early:?}"
    );

    node.handle_peer_death(mute.id).await;
    tokio::time::timeout(Duration::from_secs(5), inventory)
        .await
        .expect("the request must end with the peer's departure")
        .unwrap_err();
    Ok(())
}
