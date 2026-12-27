use crate::protocol::node_record::node_record_from_wire_ann;
use crate::protocol::{
    ControlProtocol, MAX_CONTROL_FRAME_BYTES, MAX_GOSSIP_RECORDS,
    decode_gossip_frame_and_plugin_keys, local_ann_to_proto_ann, proto_ann_to_local,
};
use iroh::{EndpointAddr, EndpointId, SecretKey};
use mesh_llm_protocol::decode_limit::{MAX_MESSAGE_MEMORY, decode_gossip, node_record_memory};
use mesh_llm_protocol::proto::node as wire;
use prost::Message;

fn endpoint_id(seed: u16) -> EndpointId {
    let mut secret = [7; 32];
    secret[..2].copy_from_slice(&seed.to_le_bytes());
    SecretKey::from_bytes(&secret).public()
}

fn sender() -> [u8; 32] {
    *endpoint_id(0).as_bytes()
}

/// The entry a healthy node sends for a node that serves `models`, and the body
/// of that node's signed record.
fn announced(seed: u16, models: &[String]) -> (wire::PeerAnnouncement, Vec<u8>) {
    let id = endpoint_id(seed);
    let (addr, local) = proto_ann_to_local(&wire::PeerAnnouncement {
        endpoint_id: id.as_bytes().to_vec(),
        serialized_addr: serde_json::to_vec(&EndpointAddr::new(id)).unwrap(),
        role: wire::NodeRole::Worker as i32,
        serving_models: models.to_vec(),
        hosted_models: models.to_vec(),
        hosted_models_known: Some(true),
        served_model_descriptors: models
            .iter()
            .map(|model| wire::ServedModelDescriptor {
                identity: Some(wire::ServedModelIdentity {
                    model_name: model.clone(),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect(),
        served_model_runtime: models
            .iter()
            .map(|model| wire::ModelRuntimeDescriptor {
                model_name: model.clone(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    })
    .unwrap();
    let entry = local_ann_to_proto_ann(&local);
    assert_eq!(entry.served_model_descriptors.len(), models.len());
    let body = node_record_from_wire_ann(&entry, &addr).encode_to_vec();
    (entry, body)
}

fn frame_of(peers: Vec<wire::PeerAnnouncement>) -> wire::GossipFrame {
    wire::GossipFrame {
        r#gen: 1,
        sender_id: endpoint_id(0).as_bytes().to_vec(),
        peers,
        ..Default::default()
    }
}

#[test]
fn a_large_peer_index_decodes_with_bounded_entry_size() {
    use mesh_llm_membership::peer_index::PeerEntry;

    let mut index = vec![1];
    for id in 0..131_000u32 {
        let mut entry = [0; 64];
        entry[..4].copy_from_slice(&id.to_be_bytes());
        index.extend(entry);
    }
    let bytes = wire::GossipFrame {
        peer_index: Some(index),
        ..frame_of(Vec::new())
    }
    .encode_to_vec();
    assert!(bytes.len() < MAX_CONTROL_FRAME_BYTES);
    let inbound =
        crate::protocol::decode_gossip_frame(ControlProtocol::ProtoV1, endpoint_id(0), &bytes)
            .unwrap();
    assert!(inbound.peer_index.is_some_and(|index| !index.is_empty()));
    // The decoded entries and one copy of them, next to the bytes.
    assert!(3 * size_of::<PeerEntry>() < 4 * 64);
}

#[test]
fn a_relayed_entry_that_is_too_large_does_not_cost_the_relay_its_frame() {
    let (sender, _) = announced(0, &[]);
    let (honest, _) = announced(1, &["Qwen3-8B".to_string()]);
    let (mut bloated, _) = announced(2, &[]);
    bloated.served_model_descriptors = vec![Default::default(); 1000];
    let bytes = frame_of(vec![sender, bloated, honest]).encode_to_vec();
    let (inbound, _) =
        decode_gossip_frame_and_plugin_keys(ControlProtocol::ProtoV1, endpoint_id(0), &bytes)
            .unwrap();
    let ids: Vec<_> = inbound
        .announcements
        .iter()
        .map(|(addr, _)| addr.id)
        .collect();
    assert_eq!(ids, [endpoint_id(0), endpoint_id(1)]);
}

#[test]
fn the_largest_healthy_frame_decodes_unchanged() {
    let one_letter = |count: u8| (0..count).map(|index| char::from(b'0' + index).to_string());
    let nodes: [Vec<String>; 4] = [
        Vec::new(),
        one_letter(1).collect(),
        one_letter(40).collect(),
        (0..12)
            .map(|index| format!("unsloth/Qwen3-Coder-{index}B-A3B-Instruct-GGUF:Q4_K_M"))
            .collect(),
    ];
    let mut frame = frame_of(Vec::new());
    let mut size = frame.encoded_len();
    let mut records_memory = 0;
    for seed in 0..MAX_GOSSIP_RECORDS as u16 {
        let (entry, body) = announced(seed, &nodes[usize::from(seed) % nodes.len()]);
        records_memory += node_record_memory(&body).unwrap();
        let record = wire::SignedNodeRecord {
            signed: [vec![0; 48], body].concat(),
            signature: vec![0; 64],
            hop: None,
        };
        // Each entry also has a tag and a length, 5 bytes at most.
        size += entry.encoded_len() + record.encoded_len() + 10;
        if size > MAX_CONTROL_FRAME_BYTES {
            break;
        }
        frame.peers.push(entry);
        frame.signed_records.push(record);
    }
    let bytes = frame.encode_to_vec();
    assert!(bytes.len() > MAX_CONTROL_FRAME_BYTES / 2);
    assert!(decode_gossip(&sender(), &bytes).unwrap() == frame);
    assert!(records_memory <= MAX_MESSAGE_MEMORY);
}

#[test]
fn truncated_and_corrupt_frames_fail_like_the_plain_decoder() {
    let (entry, body) = announced(1, &["Qwen3-8B".to_string()]);
    let bytes = wire::GossipFrame {
        peer_index: Some(vec![1; 65]),
        ..frame_of(vec![entry])
    }
    .encode_to_vec();
    for end in 0..=bytes.len() {
        assert_eq!(
            decode_gossip(&sender(), &bytes[..end]).ok(),
            wire::GossipFrame::decode(&bytes[..end]).ok(),
            "first {end} bytes"
        );
    }
    for index in 0..bytes.len() {
        let mut corrupt = bytes.clone();
        corrupt[index] ^= 0xff;
        let _ = decode_gossip(&sender(), &corrupt);
    }
    assert!(node_record_memory(&body[..body.len() - 1]).is_none());
}
