pub mod v0;
use anyhow::Result;
use iroh::endpoint::{ConnectOptions, Connection};
use iroh::{Endpoint, EndpointAddr};
pub use v0::*;
pub const ALPN_V1: &[u8] = b"mesh-llm/1";
pub const NODE_PROTOCOL_GENERATION: u32 = 1;
pub const MAX_CONTROL_FRAME_BYTES: usize = 8 * 1024 * 1024;
pub const PLUGIN_MESH_SUBPROTOCOL: &str = "plugin-mesh";
pub const PLUGIN_ORIGIN_SIGNATURE_FEATURE: &str = "plugin-origin-signature";
/// Advertised by nodes that keep a request marked private inside its
/// private scope (`x-mesh-scope`); private requests go to no other peer.
pub const PRIVATE_ROUTING_SUBPROTOCOL: &str = "private-routing";
/// In a node's own signed record: it understands `GossipFrame.peer_index`, so
/// a gossip exchange with it may start with the index instead of full copies.
pub const COMPACT_GOSSIP_SUBPROTOCOL: &str = "compact-gossip";

pub const STREAM_GOSSIP: u8 = 0x01;
pub const STREAM_TUNNEL: u8 = 0x02;
pub const STREAM_TUNNEL_MAP: u8 = 0x03;
pub const STREAM_TUNNEL_HTTP: u8 = 0x04;
pub const STREAM_ROUTE_REQUEST: u8 = 0x05;
pub const STREAM_PEER_DOWN: u8 = 0x06;
pub const STREAM_PEER_LEAVING: u8 = 0x07;
pub const STREAM_PLUGIN_CHANNEL: u8 = 0x08;
pub const STREAM_PLUGIN_BULK_TRANSFER: u8 = 0x09;
pub const STREAM_PLUGIN_MESH_STREAM: u8 = 0x0a;
/// Reserved legacy mesh-plane config subscription stream ID.
///
/// Keep 0x0b reserved to avoid reusing an old wire value.
pub const STREAM_CONFIG_SUBSCRIBE: u8 = 0x0b;
/// Reserved legacy mesh-plane config push stream ID.
///
/// Keep 0x0c reserved to avoid reusing an old wire value.
pub const STREAM_CONFIG_PUSH: u8 = 0x0c;
pub const STREAM_SUBPROTOCOL: u8 = 0x0d;
pub const STREAM_DIRECT_PATH_REQUEST: u8 = 0x0e;
/// Native chat inference: bounded protobuf frames, without HTTP framing.
pub const STREAM_NATIVE_CHAT: u8 = 0x0f;
/// Native task inference (embeddings, rerank, speech, decisions, transcription,
/// OCR, image similarity, depth, classification): one typed request frame and
/// one typed response frame, without HTTP framing.
pub const STREAM_NATIVE_TASK: u8 = 0x10;
const _: () = {
    let _ = STREAM_CONFIG_SUBSCRIBE;
    let _ = STREAM_CONFIG_PUSH;
    let _ = STREAM_SUBPROTOCOL;
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlProtocol {
    ProtoV1,
    JsonV0,
}

#[derive(Debug, PartialEq)]
pub enum ControlFrameError {
    OversizeFrame { size: usize },
    BadGeneration { got: u32 },
    InvalidEndpointId { got: usize },
    InvalidSenderId { got: usize },
    MissingDirectPathAddress,
    MissingHttpPort,
    InvalidSubprotocol,
    InvalidPeerEvidence,
    DecodeError(String),
    WrongStreamType { expected: u8, got: u8 },
    ForgedSender,
}

impl std::fmt::Display for ControlFrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidPeerEvidence => write!(f, "invalid peer evidence bounds"),
            ControlFrameError::OversizeFrame { size } => write!(
                f,
                "control frame too large: {} bytes (max {})",
                size, MAX_CONTROL_FRAME_BYTES
            ),
            ControlFrameError::BadGeneration { got } => write!(
                f,
                "bad protocol generation: expected {}, got {}",
                NODE_PROTOCOL_GENERATION, got
            ),
            ControlFrameError::InvalidEndpointId { got } => {
                write!(f, "invalid endpoint_id length: expected 32, got {}", got)
            }
            ControlFrameError::InvalidSenderId { got } => {
                write!(f, "invalid sender_id length: expected 32, got {}", got)
            }
            ControlFrameError::MissingDirectPathAddress => {
                write!(f, "direct path request missing endpoint address")
            }
            ControlFrameError::MissingHttpPort => {
                write!(f, "HOST-role peer annotation missing http_port")
            }
            ControlFrameError::InvalidSubprotocol => {
                write!(f, "subprotocol entries require a non-empty name and major")
            }
            ControlFrameError::DecodeError(msg) => write!(f, "protobuf decode error: {}", msg),
            ControlFrameError::WrongStreamType { expected, got } => write!(
                f,
                "wrong stream type: expected {:#04x}, got {:#04x}",
                expected, got
            ),
            ControlFrameError::ForgedSender => {
                write!(f, "frame peer_id does not match QUIC connection identity")
            }
        }
    }
}

impl std::error::Error for ControlFrameError {}

pub trait ValidateControlFrame: prost::Message + Default + Sized {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        Ok(())
    }
}

impl ValidateControlFrame for crate::proto::node::GossipFrame {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.r#gen != NODE_PROTOCOL_GENERATION {
            return Err(ControlFrameError::BadGeneration { got: self.r#gen });
        }
        if self.sender_id.len() != 32 {
            return Err(ControlFrameError::InvalidSenderId {
                got: self.sender_id.len(),
            });
        }
        for pa in &self.peers {
            validate_peer_announcement(pa)?;
        }
        Ok(())
    }
}

impl ValidateControlFrame for crate::proto::node::TunnelMap {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.owner_peer_id.len() != 32 {
            return Err(ControlFrameError::InvalidEndpointId {
                got: self.owner_peer_id.len(),
            });
        }
        for entry in &self.entries {
            if entry.target_peer_id.len() != 32 {
                return Err(ControlFrameError::InvalidEndpointId {
                    got: entry.target_peer_id.len(),
                });
            }
        }
        Ok(())
    }
}
impl ValidateControlFrame for crate::proto::node::RouteTableRequest {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.r#gen != NODE_PROTOCOL_GENERATION {
            return Err(ControlFrameError::BadGeneration { got: self.r#gen });
        }
        if !self.requester_id.is_empty() && self.requester_id.len() != 32 {
            return Err(ControlFrameError::InvalidEndpointId {
                got: self.requester_id.len(),
            });
        }
        Ok(())
    }
}
impl ValidateControlFrame for crate::proto::node::RouteTable {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.r#gen != NODE_PROTOCOL_GENERATION {
            return Err(ControlFrameError::BadGeneration { got: self.r#gen });
        }
        for entry in &self.entries {
            if entry.endpoint_id.len() != 32 {
                return Err(ControlFrameError::InvalidEndpointId {
                    got: entry.endpoint_id.len(),
                });
            }
        }
        Ok(())
    }
}
impl ValidateControlFrame for crate::proto::node::PeerDown {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.r#gen != NODE_PROTOCOL_GENERATION {
            return Err(ControlFrameError::BadGeneration { got: self.r#gen });
        }
        if self.peer_id.len() != 32 {
            return Err(ControlFrameError::InvalidEndpointId {
                got: self.peer_id.len(),
            });
        }
        Ok(())
    }
}
impl ValidateControlFrame for crate::proto::node::PeerLeaving {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.r#gen != NODE_PROTOCOL_GENERATION {
            return Err(ControlFrameError::BadGeneration { got: self.r#gen });
        }
        if self.peer_id.len() != 32 {
            return Err(ControlFrameError::InvalidEndpointId {
                got: self.peer_id.len(),
            });
        }
        Ok(())
    }
}

impl ValidateControlFrame for crate::proto::node::DirectPathRequest {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.r#gen != NODE_PROTOCOL_GENERATION {
            return Err(ControlFrameError::BadGeneration { got: self.r#gen });
        }
        if self.requester_id.len() != 32 {
            return Err(ControlFrameError::InvalidEndpointId {
                got: self.requester_id.len(),
            });
        }
        if self.serialized_addr.is_empty() {
            return Err(ControlFrameError::MissingDirectPathAddress);
        }
        Ok(())
    }
}

impl ValidateControlFrame for crate::proto::node::MeshSubprotocolOpen {
    fn validate_frame(&self) -> Result<(), ControlFrameError> {
        if self.r#gen != NODE_PROTOCOL_GENERATION {
            return Err(ControlFrameError::BadGeneration { got: self.r#gen });
        }
        if self.name.trim().is_empty() || self.major == 0 {
            return Err(ControlFrameError::InvalidSubprotocol);
        }
        Ok(())
    }
}

pub fn validate_peer_announcement(
    pa: &crate::proto::node::PeerAnnouncement,
) -> Result<(), ControlFrameError> {
    if pa.endpoint_id.len() != 32 {
        return Err(ControlFrameError::InvalidEndpointId {
            got: pa.endpoint_id.len(),
        });
    }
    validate_role_and_subprotocols(pa.role, pa.http_port, &pa.subprotocols)
}

/// Maximum encoded size of one evidence value in a received node record.
pub const MAX_RECEIVED_EVIDENCE_BYTES: usize = 2048;

/// The same shape rules as [`validate_peer_announcement`], for the body of a
/// signed node record. The signer's id lives in the record header.
pub fn validate_node_record(
    record: &crate::proto::node::NodeRecord,
) -> Result<(), ControlFrameError> {
    if record.peer_evidence.len() > 8
        || record.peer_evidence.iter().any(|(namespace, bytes)| {
            namespace.is_empty()
                || namespace.len() > 64
                || bytes.len() > MAX_RECEIVED_EVIDENCE_BYTES
        })
    {
        return Err(ControlFrameError::InvalidPeerEvidence);
    }
    validate_role_and_subprotocols(record.role, record.http_port, &record.subprotocols)
}

fn validate_role_and_subprotocols(
    role: i32,
    http_port: Option<u32>,
    subprotocols: &[crate::proto::node::MeshSubprotocol],
) -> Result<(), ControlFrameError> {
    if role == crate::proto::node::NodeRole::Host as i32 && http_port.is_none() {
        return Err(ControlFrameError::MissingHttpPort);
    }
    for subprotocol in subprotocols {
        if subprotocol.name.trim().is_empty() || subprotocol.major == 0 {
            return Err(ControlFrameError::InvalidSubprotocol);
        }
    }
    Ok(())
}

pub fn protocol_from_alpn(alpn: &[u8]) -> ControlProtocol {
    if alpn == ALPN_V0 {
        ControlProtocol::JsonV0
    } else {
        ControlProtocol::ProtoV1
    }
}

pub fn connection_protocol(conn: &Connection) -> ControlProtocol {
    protocol_from_alpn(conn.alpn())
}

pub async fn connect_mesh(endpoint: &Endpoint, addr: EndpointAddr) -> Result<Connection> {
    let opts = ConnectOptions::new().with_additional_alpns(vec![ALPN_V0.to_vec()]);
    let connecting = endpoint.connect_with_opts(addr, ALPN_V1, opts).await?;
    Ok(connecting.await?)
}

pub async fn write_len_prefixed(send: &mut iroh::endpoint::SendStream, body: &[u8]) -> Result<()> {
    ensure_control_frame_size(body)?;
    send.write_all(&(body.len() as u32).to_le_bytes()).await?;
    send.write_all(body).await?;
    Ok(())
}

pub fn ensure_control_frame_size(body: &[u8]) -> Result<(), ControlFrameError> {
    if body.len() > MAX_CONTROL_FRAME_BYTES {
        return Err(ControlFrameError::OversizeFrame { size: body.len() });
    }
    Ok(())
}

/// Reads one length-prefixed control frame.
///
/// The buffer grows as the body arrives instead of being sized from the
/// length prefix, so a peer that claims a large frame and then stalls holds
/// only as much memory as it actually sent.
pub async fn read_len_prefixed(recv: &mut iroh::endpoint::RecvStream) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    recv.read_exact(&mut len_buf).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_CONTROL_FRAME_BYTES {
        anyhow::bail!("control frame too large: {} bytes", len);
    }
    let mut buf = Vec::new();
    while buf.len() < len {
        match recv.read_chunk(len - buf.len()).await? {
            Some(chunk) => buf.extend_from_slice(&chunk),
            None => anyhow::bail!("control frame ended after {} of {} bytes", buf.len(), len),
        }
    }
    Ok(buf)
}

pub fn encode_control_frame(stream_type: u8, msg: &impl prost::Message) -> Vec<u8> {
    let proto_bytes = msg.encode_to_vec();
    let len = proto_bytes.len() as u32;
    let mut buf = Vec::with_capacity(1 + 4 + proto_bytes.len());
    buf.push(stream_type);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(&proto_bytes);
    buf
}

pub fn decode_control_frame<T: ValidateControlFrame>(
    expected_stream_type: u8,
    data: &[u8],
) -> Result<T, ControlFrameError> {
    const HEADER_LEN: usize = 5;
    if data.len() < HEADER_LEN {
        return Err(ControlFrameError::DecodeError(format!(
            "frame too short: {} bytes (minimum {})",
            data.len(),
            HEADER_LEN
        )));
    }
    let actual_type = data[0];
    if actual_type != expected_stream_type {
        return Err(ControlFrameError::WrongStreamType {
            expected: expected_stream_type,
            got: actual_type,
        });
    }
    let len = u32::from_le_bytes(data[1..5].try_into().unwrap()) as usize;
    if len > MAX_CONTROL_FRAME_BYTES {
        return Err(ControlFrameError::OversizeFrame { size: len });
    }
    let proto_bytes = data.get(5..5 + len).ok_or_else(|| {
        ControlFrameError::DecodeError(format!(
            "frame truncated: header says {} bytes but only {} available",
            len,
            data.len().saturating_sub(5)
        ))
    })?;
    let msg = T::decode(proto_bytes).map_err(|e| ControlFrameError::DecodeError(e.to_string()))?;
    msg.validate_frame()?;
    Ok(msg)
}

#[cfg(test)]
mod peer_evidence_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::node::{GossipFrame, InferenceAdmissionState, NodeRole, PeerAnnouncement};
    use prost::Message;

    #[tokio::test]
    async fn read_len_prefixed_returns_full_max_size_body() {
        const ALPN: &[u8] = b"mesh-llm/test-frame";
        let bind = |alpn: Option<&[u8]>| {
            let mut b = Endpoint::builder(iroh::endpoint::presets::Minimal)
                .relay_mode(iroh::endpoint::RelayMode::Disabled)
                .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
                .unwrap();
            if let Some(alpn) = alpn {
                b = b.alpns(vec![alpn.to_vec()]);
            }
            b.bind()
        };
        let server = bind(Some(ALPN)).await.unwrap();
        let client = bind(None).await.unwrap();
        let body: Vec<u8> = (0..MAX_CONTROL_FRAME_BYTES).map(|i| i as u8).collect();
        let sent = body.clone();
        let addr = server.addr();
        let writer = tokio::spawn(async move {
            let conn = client.connect(addr, ALPN).await.unwrap();
            let (mut send, _recv) = conn.open_bi().await.unwrap();
            write_len_prefixed(&mut send, &sent).await.unwrap();
            send.finish().unwrap();
            let _ = conn.closed().await;
        });
        let conn = server.accept().await.unwrap().await.unwrap();
        let (_send, mut recv) = conn.accept_bi().await.unwrap();
        assert_eq!(read_len_prefixed(&mut recv).await.unwrap(), body);
        conn.close(0u32.into(), b"done");
        writer.await.unwrap();
    }

    #[test]
    fn control_plane_messages_constants_are_stable() {
        assert_eq!(ALPN_V1, b"mesh-llm/1");
        assert_eq!(ALPN_V0, b"mesh-llm/0");
        let ids = [
            STREAM_GOSSIP,
            STREAM_TUNNEL,
            STREAM_TUNNEL_MAP,
            STREAM_TUNNEL_HTTP,
            STREAM_ROUTE_REQUEST,
            STREAM_PEER_DOWN,
            STREAM_PEER_LEAVING,
            STREAM_PLUGIN_CHANNEL,
            STREAM_PLUGIN_BULK_TRANSFER,
            STREAM_PLUGIN_MESH_STREAM,
        ];
        assert_eq!(
            ids,
            [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a]
        );
        assert_eq!(STREAM_NATIVE_CHAT, 0x0f);
        assert_eq!(STREAM_NATIVE_TASK, 0x10);
        // Tags are permanent: a retired stream type is never reused for a
        // different meaning, because peers on older releases still read them.
        assert_eq!(STREAM_CONFIG_SUBSCRIBE, 0x0b);
        assert_eq!(STREAM_CONFIG_PUSH, 0x0c);
        assert_eq!(STREAM_SUBPROTOCOL, 0x0d);
        assert_eq!(STREAM_DIRECT_PATH_REQUEST, 0x0e);
    }

    #[test]
    fn outbound_control_frame_size_rejects_before_write() {
        let oversized = vec![0u8; MAX_CONTROL_FRAME_BYTES + 1];

        let err = ensure_control_frame_size(&oversized)
            .expect_err("oversize outbound frame must fail before length/body write");

        assert!(matches!(
            err,
            ControlFrameError::OversizeFrame { size } if size == MAX_CONTROL_FRAME_BYTES + 1
        ));
    }

    #[test]
    fn peer_announcement_admission_round_trip() {
        let mut peer = PeerAnnouncement {
            endpoint_id: vec![0x42; 32],
            role: NodeRole::Worker as i32,
            inference_admission_state: Some(InferenceAdmissionState::Accepting as i32),
            ..Default::default()
        };

        let frame_with_state = GossipFrame {
            peer_index: None,
            signed_records: Vec::new(),
            signed_cache_affinity: Vec::new(),
            r#gen: NODE_PROTOCOL_GENERATION,
            sender_id: vec![0x11; 32],
            peers: vec![peer.clone()],
        };

        let encoded = frame_with_state.encode_to_vec();
        let decoded = GossipFrame::decode(encoded.as_slice())
            .expect("peer-announcement frame should decode after encode");
        let decoded_peer = &decoded.peers[0];

        assert_eq!(
            decoded_peer.inference_admission_state,
            peer.inference_admission_state
        );
        assert!(decoded.validate_frame().is_ok());

        peer.inference_admission_state = None;
        let frame_without_state = GossipFrame {
            signed_records: Vec::new(),
            signed_cache_affinity: Vec::new(),
            peers: vec![peer],
            ..frame_with_state
        };
        let reencoded = frame_without_state.encode_to_vec();
        let redecoded = GossipFrame::decode(reencoded.as_slice())
            .expect("peer-announcement frame should decode without admission state");

        assert!(redecoded.peers[0].inference_admission_state.is_none());
    }
}
