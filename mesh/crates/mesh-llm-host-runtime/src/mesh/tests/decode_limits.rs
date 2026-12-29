//! Tunnel maps, stage control, and owner control only come from admitted peers
//! or verified owners. One that would take too much memory is refused the way
//! its protocol refuses any message it can't read, and the next one still works.

use super::super::*;
use super::{
    make_test_endpoint_id, make_test_peer_info, open_owner_control_stream, owner_control_request,
    read_owner_control_envelope, start_owner_control_test_server, test_owner_keypair,
};
use crate::inference::skippy::{StageControlRequest, StageControlResponse, StageStatusFilter};
use crate::proto::node as wire;
use iroh::endpoint::{RecvStream, SendStream};
use mesh_llm_protocol::decode_limit::MAX_MESSAGE_MEMORY;
use prost::encoding::{WireType, encode_key, encode_varint};
use skippy_protocol::proto::stage;

const REFUSED: &str = "the message would take too much memory";

/// A message with just enough empty entries of type `T` in the list at `path`
/// to be past the limit.
fn past_the_limit<T>(path: &[u32]) -> Vec<u8> {
    let (list, around) = path.split_last().unwrap();
    let mut entry = Vec::new();
    encode_key(*list, WireType::LengthDelimited, &mut entry);
    entry.push(0);
    let mut message = entry.repeat(MAX_MESSAGE_MEMORY / (2 * size_of::<T>()) + 1);
    for tag in around.iter().rev() {
        let mut outer = Vec::new();
        encode_key(*tag, WireType::LengthDelimited, &mut outer);
        encode_varint(message.len() as u64, &mut outer);
        outer.append(&mut message);
        message = outer;
    }
    assert!(message.len() <= MAX_CONTROL_FRAME_BYTES);
    message
}

/// A node with an admitted peer that the test plays itself.
async fn node_and_peer() -> (Node, Endpoint, Connection, Connection) {
    let node = Node::new_for_tests(NodeRole::Worker).await.unwrap();
    let peer = Endpoint::builder(iroh::endpoint::presets::Minimal)
        .alpns(vec![ALPN_V1.to_vec()])
        .relay_mode(iroh::endpoint::RelayMode::Disabled)
        .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
        .unwrap()
        .bind()
        .await
        .unwrap();
    let addr = EndpointAddr::new(peer.id()).with_ip_addr(peer.bound_sockets()[0]);
    let (to_peer, to_node) = tokio::join!(node.endpoint.connect(addr, ALPN_V1), async {
        peer.accept().await.unwrap().await.unwrap()
    });
    let to_peer = to_peer.unwrap();
    let mut state = node.state.lock().await;
    let mut info = make_test_peer_info(peer.id());
    info.stage_protocol_generation_supported = true;
    state.peers.insert(peer.id(), info);
    state.connections.insert(peer.id(), to_peer.clone());
    drop(state);
    (node, peer, to_peer, to_node)
}

/// The stream on which the node gets `message` from its peer.
async fn sent(
    to_peer: &Connection,
    to_node: &Connection,
    message: Vec<u8>,
) -> (SendStream, RecvStream) {
    let to_node = to_node.clone();
    tokio::spawn(async move {
        let (mut send, _recv) = to_node.open_bi().await.unwrap();
        write_len_prefixed(&mut send, &message).await.unwrap();
        let _ = send.stopped().await;
    });
    to_peer.accept_bi().await.unwrap()
}

#[tokio::test]
async fn a_tunnel_map_that_takes_too_much_memory_is_refused() {
    let (node, peer, to_peer, to_node) = node_and_peer().await;
    let receive = async |message: Vec<u8>| {
        let (_send, recv) = sent(&to_peer, &to_node, message).await;
        node.handle_tunnel_map_stream(peer.id(), ControlProtocol::ProtoV1, recv)
            .await
    };

    let error = receive(past_the_limit::<wire::TunnelEntry>(&[2])).await;
    assert!(error.unwrap_err().to_string().contains(REFUSED));
    assert!(node.state.lock().await.remote_tunnel_maps.is_empty());

    let map = wire::TunnelMap {
        owner_peer_id: peer.id().as_bytes().to_vec(),
        entries: vec![wire::TunnelEntry {
            target_peer_id: make_test_endpoint_id(1).as_bytes().to_vec(),
            relay_peer_id: None,
            tunnel_port: 9337,
        }],
    };
    receive(map.encode_to_vec()).await.unwrap();
    assert_eq!(node.state.lock().await.remote_tunnel_maps.len(), 1);
}

#[tokio::test]
async fn a_stage_request_that_takes_too_much_memory_is_refused() {
    let (node, peer, to_peer, to_node) = node_and_peer().await;

    for load in [3, 8] {
        let bloated = past_the_limit::<stage::StageTopologyStage>(&[load, 48]);
        let (send, recv) = sent(&to_peer, &to_node, bloated).await;
        let error = node
            .handle_stage_control(peer.id(), send, recv, false)
            .await;
        assert!(error.unwrap_err().to_string().contains(REFUSED));
    }

    let request = stage::StageControlRequest {
        r#gen: skippy_protocol::STAGE_PROTOCOL_GENERATION,
        requester_id: peer.id().as_bytes().to_vec(),
        command: Some(stage::stage_control_request::Command::GetStageStatus(
            Default::default(),
        )),
        ..Default::default()
    };
    let (_send, mut recv) = sent(&to_peer, &to_node, request.encode_to_vec()).await;
    let received = node
        .decode_stage_control_request(peer.id(), &mut recv)
        .await;
    assert_eq!(received.unwrap(), request);
}

#[tokio::test]
async fn a_stage_reply_that_takes_too_much_memory_is_refused() {
    let (node, peer, _to_peer, to_node) = node_and_peer().await;
    let ask = async |reply: &[u8]| {
        let request = StageControlRequest::Status(StageStatusFilter::default());
        let (answer, ()) = tokio::join!(node.send_stage_control(peer.id(), request), async {
            let (mut send, mut recv) = to_node.accept_bi().await.unwrap();
            // The kind of stream and what it opens, then the kind and the request.
            for _ in 0..2 {
                recv.read_exact(&mut [0]).await.unwrap();
                read_len_prefixed(&mut recv).await.unwrap();
            }
            write_len_prefixed(&mut send, reply).await.unwrap();
        });
        answer
    };

    let error = ask(&past_the_limit::<stage::StageStatus>(&[4, 1])).await;
    assert!(error.unwrap_err().to_string().contains(REFUSED));

    let reply = stage::StageControlResponse {
        r#gen: skippy_protocol::STAGE_PROTOCOL_GENERATION,
        response: Some(stage::stage_control_response::Response::StageStatuses(
            Default::default(),
        )),
    };
    let answer = ask(&reply.encode_to_vec()).await.unwrap();
    assert!(matches!(answer, StageControlResponse::Status(list) if list.is_empty()));
}

#[tokio::test]
async fn an_owner_request_that_takes_too_much_memory_is_refused() -> Result<()> {
    let owner = test_owner_keypair(0xa1, 0xa2);
    let config = tempfile::tempdir()?;
    let (server, ..) = start_owner_control_test_server(&owner, config.path()).await?;

    let bloated = past_the_limit::<wire::OwnerControlPluginCommandApproval>(&[3, 4, 5]);
    let (_endpoint, mut send, mut recv, _) = open_owner_control_stream(&server, &owner).await?;
    write_len_prefixed(&mut send, &bloated).await?;
    let error = read_owner_control_envelope(&mut recv).await?.error.unwrap();
    assert_eq!(error.code, wire::OwnerControlErrorCode::BadRequest as i32);
    assert!(error.message.contains(REFUSED), "{}", error.message);

    let (_endpoint, mut send, mut recv, requester) =
        open_owner_control_stream(&server, &owner).await?;
    let request = wire::OwnerControlEnvelope {
        r#gen: NODE_PROTOCOL_GENERATION,
        request: Some(wire::OwnerControlRequest {
            get_config: Some(wire::OwnerControlGetConfigRequest {
                requester_node_id: requester.as_bytes().to_vec(),
                target_node_id: server.id().as_bytes().to_vec(),
            }),
            ..owner_control_request(1)
        }),
        ..Default::default()
    };
    write_len_prefixed(&mut send, &request.encode_to_vec()).await?;
    let response = read_owner_control_envelope(&mut recv).await?.response;
    assert!(response.unwrap().get_config.is_some());
    server.shutdown_control_listener().await;
    Ok(())
}
