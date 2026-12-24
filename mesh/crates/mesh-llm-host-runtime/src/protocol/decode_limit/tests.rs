use super::*;
use crate::protocol::node_record::node_record_from_wire_ann;
use crate::protocol::{
    ControlProtocol, MAX_CONTROL_FRAME_BYTES, MAX_GOSSIP_RECORDS,
    decode_gossip_frame_and_plugin_keys, local_ann_to_proto_ann, proto_ann_to_local,
};
use iroh::{EndpointAddr, EndpointId, SecretKey};
use std::collections::BTreeSet;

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

/// What the vectors that grow the most hold in memory.
fn held(frame: &wire::GossipFrame) -> usize {
    fn vec_size<T>(vec: &Vec<T>) -> usize {
        vec.capacity() * size_of::<T>()
    }
    vec_size(&frame.peers)
        + vec_size(&frame.signed_records)
        + frame
            .peers
            .iter()
            .map(|peer| {
                vec_size(&peer.served_model_descriptors)
                    + vec_size(&peer.available_model_metadata)
                    + peer.hardware.as_ref().map_or(0, |hw| vec_size(&hw.gpus))
            })
            .sum::<usize>()
}

#[test]
fn a_small_frame_never_takes_far_more_memory_than_it_sent() {
    let (entry, _) = announced(1, &[]);
    let bloated = [
        frame_of(vec![Default::default(); 4096]),
        wire::GossipFrame {
            signed_records: vec![Default::default(); 4096],
            ..frame_of(Vec::new())
        },
        frame_of(vec![wire::PeerAnnouncement {
            served_model_descriptors: vec![Default::default(); 4096],
            ..entry.clone()
        }]),
        frame_of(vec![wire::PeerAnnouncement {
            available_model_metadata: vec![Default::default(); 4096],
            ..entry.clone()
        }]),
        frame_of(vec![wire::PeerAnnouncement {
            hardware: Some(wire::HardwareInfo {
                gpus: vec![Default::default(); 4096],
                ..Default::default()
            }),
            ..entry
        }]),
    ];
    let over: Vec<String> = bloated
        .iter()
        .enumerate()
        .filter_map(|(case, frame)| {
            let bytes = frame.encode_to_vec();
            let held = held(&decode_gossip(&sender(), &bytes).unwrap());
            (held > bytes.len() * MAX_GROWTH)
                .then(|| format!("case {case}: {} bytes took {held}", bytes.len()))
        })
        .collect();
    assert!(over.is_empty(), "{over:#?}");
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

/// Each entry stays well within [`MAX_GROWTH`], only together they're too much.
#[test]
fn entries_past_the_total_are_left_out_but_not_the_senders_own() {
    const MEMORY: usize = 1024 * 1024;
    let models = ["Qwen3-8B".to_string()];
    let (own, body) = announced(0, &models);
    let relayed: Vec<_> = (1..=400).map(|seed| announced(seed, &models).0).collect();
    for own_position in [0, relayed.len()] {
        let mut peers = relayed.clone();
        peers.insert(own_position, own.clone());
        let mut frame = frame_of(peers);
        frame.signed_records.push(wire::SignedNodeRecord {
            signed: body.clone(),
            ..Default::default()
        });
        let bytes = frame.encode_to_vec();
        assert!(decode_gossip(&sender(), &bytes).unwrap() == frame);

        let kept = decode_gossip_within(MEMORY, &sender(), &bytes).unwrap();
        assert!(held(&kept) <= MEMORY, "holds {} bytes", held(&kept));
        assert!(kept.peers.len() > 10, "kept {}", kept.peers.len());
        assert!(kept.peers.contains(&own));
        assert_eq!(kept.signed_records, frame.signed_records);
    }
}

#[test]
fn node_records_past_the_total_do_not_fit() {
    let (_, body) = announced(1, &["Qwen3-8B".to_string()]);
    let mut memory_left = 10_000;
    let fit = (0..10).filter(|_| node_record_fits(&body, &mut memory_left));
    assert!((1..10).contains(&fit.count()));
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
    let mut memory_left = MAX_MESSAGE_MEMORY;
    for seed in 0..MAX_GOSSIP_RECORDS as u16 {
        let (entry, body) = announced(seed, &nodes[usize::from(seed) % nodes.len()]);
        assert!(node_record_fits(&body, &mut memory_left));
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
}

#[test]
fn truncated_and_corrupt_frames_fail_like_the_plain_decoder() {
    let (entry, body) = announced(1, &["Qwen3-8B".to_string()]);
    let bytes = frame_of(vec![entry]).encode_to_vec();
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
    let mut memory_left = MAX_MESSAGE_MEMORY;
    assert!(!node_record_fits(&body[..body.len() - 1], &mut memory_left));
}

/// A repeated message missing from the tables could still grow without a limit.
#[test]
fn the_tables_list_every_repeated_message_of_the_schema() {
    let schema = include_str!("../../../../mesh-llm-protocol/proto/node.proto");
    assert_eq!(listed(GOSSIP_FRAME), declared(schema, "GossipFrame"));
    assert_eq!(listed(NODE_RECORD), declared(schema, "NodeRecord"));
}

fn listed(fields: &[MessageField]) -> BTreeSet<Vec<u32>> {
    fields
        .iter()
        .flat_map(|field| with_parent(field.tag, listed(field.fields)))
        .collect()
}

/// Tag paths to the fields of `message` that are, or lead to, a repeated message.
fn declared(schema: &str, message: &str) -> BTreeSet<Vec<u32>> {
    let is_message = |kind: &str| schema.contains(&format!("\nmessage {kind} {{\n"));
    let (_, body) = schema
        .split_once(&format!("\nmessage {message} {{\n"))
        .unwrap();
    let (body, _) = body.split_once("\n}").unwrap();
    let mut paths = BTreeSet::new();
    for line in body.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let repeated = words.first() == Some(&"repeated");
        let labels = usize::from(repeated || words.first() == Some(&"optional"));
        let [kind, _, "=", tag, ..] = words[labels..] else {
            continue;
        };
        if !is_message(kind) {
            continue;
        }
        let nested = declared(schema, kind);
        if repeated || !nested.is_empty() {
            paths.extend(with_parent(
                tag.trim_end_matches(';').parse().unwrap(),
                nested,
            ));
        }
    }
    paths
}

fn with_parent(tag: u32, nested: BTreeSet<Vec<u32>>) -> Vec<Vec<u32>> {
    let nested = nested.into_iter().map(|path| [vec![tag], path].concat());
    std::iter::once(vec![tag]).chain(nested).collect()
}
