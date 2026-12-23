//! A plugin's message on a local or undeclared channel never reaches the mesh.
//!
//! Each test publishes the message under test and then one on a mesh channel,
//! to a node with a real peer connection: the node must take only the second
//! for the mesh, and the peer must receive it.

use super::*;
use crate::mesh::NodeRole as LocalRole;
use crate::plugin::{
    BridgeFuture, PluginManager, PluginMeshEvent, PluginRpcBridge, RpcResult, proto,
};
use prost::Message as _;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

const PLUGIN: &str = "pay";
const LOCAL: &str = "payment.lifecycle.v1";
const MESH: &str = "pay.ln.v1";

struct NoRpc;
impl PluginRpcBridge for NoRpc {
    fn handle_request(
        &self,
        _: String,
        _: String,
        _: String,
    ) -> BridgeFuture<Result<RpcResult, proto::ErrorResponse>> {
        Box::pin(async { unreachable!("channel messages need no RPC") })
    }
    fn handle_notification(&self, _: String, _: String, _: String) -> BridgeFuture<()> {
        Box::pin(async {})
    }
}

/// A node with one plugin, declaring [`LOCAL`] local and [`MESH`] on the mesh,
/// and the far end of its connection to one peer.
async fn node_with_watched_peer() -> Result<(Node, iroh::endpoint::Connection, Endpoint)> {
    let node = make_test_node(LocalRole::Client).await?;
    let manager = PluginManager::for_test_bridge(&[PLUGIN], Arc::new(NoRpc));
    manager
        .set_test_manifests(BTreeMap::from([(
            PLUGIN.into(),
            mesh_llm_plugin::plugin_manifest![
                mesh_llm_plugin::local_channel(LOCAL),
                mesh_llm_plugin::mesh_channel(MESH),
            ],
        )]))
        .await;
    node.set_plugin_manager(manager).await;

    let peer = Endpoint::builder(iroh::endpoint::presets::Minimal)
        .secret_key(SecretKey::generate())
        .alpns(vec![ALPN_V1.to_vec()])
        .clear_ip_transports()
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))?
        .bind()
        .await?;
    let loopback = peer
        .bound_sockets()
        .into_iter()
        .find(std::net::SocketAddr::is_ipv4)
        .context("the peer must listen on IPv4 loopback")?;
    let peer_addr = EndpointAddr::new(peer.id()).with_ip_addr(loopback);
    let (outgoing, incoming) = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::try_join!(
            async { anyhow::Ok(node.endpoint.connect(peer_addr, ALPN_V1).await?) },
            async {
                let incoming = peer.accept().await.context("the peer stopped accepting")?;
                anyhow::Ok(incoming.await?)
            },
        )
    })
    .await
    .context("the node and its peer must connect")??;
    let mut info = make_test_peer_info(peer.id());
    info.plugin_origin_signature_supported = true;
    let mut state = node.state.lock().await;
    state.connections.insert(peer.id(), outgoing);
    state.peers.insert(peer.id(), info);
    drop(state);
    Ok((node, incoming, peer))
}

async fn publish(node: &Node, channel: &str) -> Result<()> {
    node.forward_plugin_event(PluginMeshEvent::Channel {
        plugin_id: PLUGIN.into(),
        message: proto::ChannelMessage {
            channel: channel.into(),
            content_type: "application/json".into(),
            body: b"{}".to_vec(),
            ..Default::default()
        },
    })
    .await
}

/// The channel of the next plugin channel frame the node sends to its peer.
async fn next_frame_channel(connection: &iroh::endpoint::Connection) -> Result<String> {
    let (_send, mut recv) = connection.accept_bi().await?;
    let mut kind = [0u8; 1];
    recv.read_exact(&mut kind).await?;
    anyhow::ensure!(kind[0] == STREAM_PLUGIN_CHANNEL, "stream type {}", kind[0]);
    let mut length = [0u8; 4];
    recv.read_exact(&mut length).await?;
    let mut body = vec![0u8; u32::from_le_bytes(length) as usize];
    recv.read_exact(&mut body).await?;
    let frame = proto::MeshChannelFrame::decode(body.as_slice())?;
    Ok(frame.message.context("frame without a message")?.channel)
}

/// Publishes `channel`, checks that the node did not take it for the mesh,
/// then publishes a mesh message and returns what the peer receives first.
///
/// The node records a message's id before it sends it, so an empty history
/// after `publish` returns means nothing was sent, however slow the machine.
/// The mesh message shows the history and the wire do see a sent one.
async fn first_channel_the_peer_receives(channel: &str) -> Result<String> {
    let (node, connection, _peer) = node_with_watched_peer().await?;
    publish(&node, channel).await?;
    assert!(
        node.plugin_message_history.lock().await.is_empty(),
        "a message on `{channel}` was sent to the mesh"
    );

    publish(&node, MESH).await?;
    assert!(!node.plugin_message_history.lock().await.is_empty());
    tokio::time::timeout(Duration::from_secs(30), next_frame_channel(&connection))
        .await
        .context("the mesh message must reach the peer")?
}

#[tokio::test]
async fn a_local_channel_message_never_reaches_the_mesh() -> Result<()> {
    assert_eq!(first_channel_the_peer_receives(LOCAL).await?, MESH);
    Ok(())
}

#[tokio::test]
async fn an_undeclared_channel_message_never_reaches_the_mesh() -> Result<()> {
    assert_eq!(
        first_channel_the_peer_receives("not.declared.v1").await?,
        MESH
    );
    Ok(())
}
