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
    loopback_endpoint_timing_out(keep_alive, std::time::Duration::from_secs(30)).await
}

async fn loopback_endpoint_timing_out(
    keep_alive: std::time::Duration,
    idle_timeout: std::time::Duration,
) -> Result<Endpoint> {
    Ok(Endpoint::builder(iroh::endpoint::presets::Minimal)
        .alpns(vec![ALPN_V1.to_vec()])
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .transport_config(
            iroh::endpoint::QuicTransportConfig::builder()
                .keep_alive_interval(keep_alive)
                .max_idle_timeout(Some(idle_timeout.try_into()?))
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

/// The same while a request that could go to another peer waits for its answer.
#[tokio::test]
async fn a_request_waits_for_a_busy_peer_and_not_for_a_dead_one() -> Result<()> {
    use crate::mesh::heartbeat::{AnsweringPeer, PeerAnswer};
    use std::time::Duration;
    use tokio::io::AsyncReadExt;

    let endpoint = loopback_endpoint(Duration::from_millis(100)).await?;
    let secret = endpoint.secret_key().clone();
    let node = Node::new_test_node_from_endpoint(crate::mesh::NodeRole::Worker, endpoint, secret);
    let busy = connect_mute_stage_peer(&node, 1).await?;
    let mut dead = connect_mute_stage_peer(&node, 2).await?;
    dead.kill();

    // 20 silent checks, so 2 s, end a request on a direct path.
    let ask = async |id: EndpointId| {
        let conn = node.state.lock().await.connections[&id].clone();
        let (mut send, mut recv) = conn.open_bi().await?;
        send.write_all(b"request").await?;
        let mut peer = AnsweringPeer::checked_every(conn, Duration::from_millis(100));
        let mut answer = PeerAnswer::new(&mut recv, Some(&mut peer));
        let read = tokio::time::timeout(Duration::from_secs(5), answer.read_u8()).await;
        peer.remove_if_lost(&node).await;
        Ok::<_, anyhow::Error>(read)
    };
    let (busy_answer, dead_answer) = tokio::join!(ask(busy.id), ask(dead.id));

    assert!(
        busy_answer?.is_err(),
        "a request must keep waiting for a busy peer"
    );
    let ended = dead_answer?.expect("a request to a dead peer must end");
    assert_eq!(
        ended.unwrap_err().kind(),
        std::io::ErrorKind::ConnectionAborted
    );
    let left: Vec<_> = node.peers().await.iter().map(|peer| peer.id).collect();
    assert_eq!(left, [busy.id], "only the dead peer must leave the mesh");
    Ok(())
}

/// A peer that was silent long before the request: its connection times out
/// first. The request moves on, and the redial decides whether the peer stays.
#[tokio::test]
async fn a_request_leaves_a_peer_whose_connection_times_out_first() -> Result<()> {
    use crate::mesh::heartbeat::{AnsweringPeer, PeerAnswer};
    use std::time::Duration;
    use tokio::io::AsyncReadExt;

    let endpoint =
        loopback_endpoint_timing_out(Duration::from_millis(100), Duration::from_secs(1)).await?;
    let secret = endpoint.secret_key().clone();
    let node = Node::new_test_node_from_endpoint(crate::mesh::NodeRole::Worker, endpoint, secret);
    let mut dead = connect_mute_stage_peer(&node, 1).await?;
    let conn = node.state.lock().await.connections[&dead.id].clone();
    let (mut send, mut recv) = conn.open_bi().await?;
    dead.kill();
    send.write_all(b"request").await?;

    let mut peer = AnsweringPeer::new(conn);
    assert!(!peer.went_silent(), "the connection still looks open");
    let mut answer = PeerAnswer::new(&mut recv, Some(&mut peer));
    tokio::time::timeout(Duration::from_secs(5), answer.read_u8())
        .await
        .expect("the connection must time out before the silence checks end")
        .unwrap_err();
    assert!(peer.went_silent());
    peer.remove_if_lost(&node).await;
    assert_eq!(node.peers().await.len(), 1, "the redial decides, not the request");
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
