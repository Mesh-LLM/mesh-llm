use super::*;
use crate::protocol::node_record::node_record_from_wire_ann;
use crate::protocol::{
    ControlProtocol, MAX_CONTROL_FRAME_BYTES, MAX_GOSSIP_RECORDS,
    decode_gossip_frame_and_plugin_keys, local_ann_to_proto_ann, proto_ann_to_local,
};
use iroh::{EndpointAddr, EndpointId, SecretKey};
use std::collections::BTreeMap;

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
            let held = decode_gossip(&sender(), &bytes).map_or(0, |frame| held(&frame));
            (held > bytes.len() * MAX_GROWTH)
                .then(|| format!("case {case}: {} bytes took {held}", bytes.len()))
        })
        .collect();
    assert!(over.is_empty(), "{over:#?}");
}

#[test]
fn a_peer_index_takes_little_more_memory_than_it_sent_and_counts_toward_the_total() {
    use mesh_llm_membership::peer_index::{PeerEntry, PeerIndex};
    let mut index = vec![1];
    for id in 0..131_000u32 {
        let mut entry = [0; 64];
        entry[..4].copy_from_slice(&id.to_be_bytes());
        index.extend(entry);
    }
    let bytes = wire::GossipFrame {
        peer_index: Some(index.clone()),
        ..frame_of(Vec::new())
    }
    .encode_to_vec();
    assert!(bytes.len() < MAX_CONTROL_FRAME_BYTES);
    assert!(PeerIndex::decode(&index).is_some_and(|index| !index.is_empty()));
    // The decoded entries and one copy of them, next to the bytes.
    assert!(3 * size_of::<PeerEntry>() < 4 * 64);

    assert!(decode_gossip_within(bytes.len() + 100, &sender(), &bytes).is_ok());
    assert!(decode_gossip_within(index.len() - 1, &sender(), &bytes).is_err());

    // Of two indexes the last one counts, and both take from the total.
    let last = wire::GossipFrame {
        peer_index: Some(vec![0]),
        ..Default::default()
    };
    let twice = [bytes.clone(), last.encode_to_vec(), bytes.clone()].concat();
    assert!(decode_gossip_within(bytes.len() + 200, &sender(), &twice).is_err());
    let twice = [bytes, last.encode_to_vec()].concat();
    let frame = decode_gossip(&sender(), &twice).unwrap();
    assert_eq!(frame.peer_index, last.peer_index);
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

/// The peer entry `bytes` decode to, and what the total counts for it.
fn counted(bytes: &[u8]) -> (wire::PeerAnnouncement, usize) {
    let size = decoded_size(bytes, PEER_ANNOUNCEMENT).unwrap();
    (wire::PeerAnnouncement::decode(bytes).unwrap(), size.total)
}

#[test]
fn the_total_counts_lists_deep_inside_a_model() {
    let model = wire::ServedModelDescriptor {
        topology: Some(wire::ModelTopology {
            moe: Some(wire::ModelMoeInfo {
                ranking: vec![1; 50_000],
                ..Default::default()
            }),
        }),
        metadata: Some(wire::ServedModelMetadata {
            operations: vec![String::new(); 50_000],
            ..Default::default()
        }),
        ..Default::default()
    };
    let bytes = wire::PeerAnnouncement {
        served_model_descriptors: vec![model],
        ..Default::default()
    }
    .encode_to_vec();
    let (mut entry, counted) = counted(&bytes);
    let model = entry.served_model_descriptors.remove(0);
    let ranking = model.topology.unwrap().moe.unwrap().ranking;
    let operations = model.metadata.unwrap().operations;
    let held = ranking.capacity() * size_of::<u32>() + operations.capacity() * size_of::<String>();
    assert!(counted >= held, "counted {counted}, held {held}");
}

/// The decoder puts the parts of one list together again.
#[test]
fn the_total_counts_a_list_that_comes_in_parts() {
    let part = |gpus: usize| {
        wire::PeerAnnouncement {
            hardware: Some(wire::HardwareInfo {
                gpus: vec![Default::default(); gpus],
                ..Default::default()
            }),
            ..Default::default()
        }
        .encode_to_vec()
    };
    let (entry, counted) = counted(&[part(1025), part(3072)].concat());
    let gpus = entry.hardware.unwrap().gpus;
    assert_eq!(gpus.len(), 4097);
    let held = gpus.capacity() * size_of::<wire::GpuInfo>();
    assert!(counted >= held, "counted {counted}, held {held}");
}

#[test]
fn the_total_counts_text_and_maps() {
    let bytes = wire::PeerAnnouncement {
        serialized_addr: vec![1; 300_000],
        catalog_models: vec!["a".to_string(); 1000],
        available_model_sizes: (0..1000).map(|size| (size.to_string(), size)).collect(),
        ..Default::default()
    }
    .encode_to_vec();
    let (entry, counted) = counted(&bytes);
    let text: usize = entry
        .catalog_models
        .iter()
        .chain(entry.available_model_sizes.keys())
        .map(String::capacity)
        .sum();
    let held = text
        + entry.serialized_addr.capacity()
        + entry.catalog_models.capacity() * size_of::<String>()
        + entry.available_model_sizes.capacity() * size_of::<(String, u64)>();
    assert!(counted >= held, "counted {counted}, held {held}");
}

/// Admission refuses a frame with two of them, and has to see both for that.
#[test]
fn a_second_entry_of_the_sender_is_never_left_out() {
    let (own, _) = announced(0, &[]);
    let mut bloated = own.clone();
    bloated.served_model_descriptors = vec![Default::default(); 1000];
    let id_first = bloated.encode_to_vec();
    // The same entry with the id at its end.
    let id = wire::PeerAnnouncement {
        endpoint_id: own.endpoint_id.clone(),
        ..Default::default()
    }
    .encode_to_vec();
    let id_last = [&id_first[id.len()..], &id[..]].concat();
    for second in [id_first, id_last] {
        assert!(wire::PeerAnnouncement::decode(&second[..]).unwrap() == bloated);
        let mut bytes = frame_of(vec![own.clone()]).encode_to_vec();
        prost::encoding::bytes::encode(PEERS, &second, &mut bytes);
        assert_eq!(
            wire::GossipFrame::decode(&bytes[..]).unwrap().peers.len(),
            2
        );
        assert!(decode_gossip(&sender(), &bytes).is_err());
    }
}

/// The receiver goes by how many came, and by whether the sender signs at all.
#[test]
fn a_signed_record_is_never_left_out() {
    const MEMORY: usize = 100_000;
    let (own, body) = announced(0, &[]);
    let frame = |records: usize| wire::GossipFrame {
        signed_records: vec![
            wire::SignedNodeRecord {
                signed: body.clone(),
                ..Default::default()
            };
            records
        ],
        ..frame_of(vec![own.clone()])
    };
    let caches = |records: usize| wire::GossipFrame {
        signed_cache_affinity: vec![Default::default(); records],
        ..frame_of(vec![own.clone()])
    };
    for (few, many) in [(frame(3), frame(1000)), (caches(3), caches(1000))] {
        assert!(decode_gossip_within(MEMORY, &sender(), &few.encode_to_vec()).unwrap() == few);
        assert!(decode_gossip_within(MEMORY, &sender(), &many.encode_to_vec()).is_err());
    }
    let bloated = wire::GossipFrame {
        signed_records: vec![Default::default()],
        ..frame_of(vec![own.clone()])
    };
    assert!(decode_gossip(&sender(), &bloated.encode_to_vec()).is_err());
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

/// A list missing from the tables could still grow without a limit.
#[test]
fn the_tables_have_every_message_and_list_of_the_schema() {
    let schema = include_str!("../../../../mesh-llm-protocol/proto/node.proto");
    assert_eq!(listed(GOSSIP_FRAME), declared(schema, "GossipFrame"));
    assert_eq!(listed(NODE_RECORD), declared(schema, "NodeRecord"));
    assert_eq!(listed(TUNNEL_MAP), declared(schema, "TunnelMap"));
    assert_eq!(
        listed(OWNER_CONTROL),
        declared(schema, "OwnerControlEnvelope")
    );
}

/// Skippy's schema isn't in this repository, so this asks its decoder.
#[test]
fn the_stage_tables_have_every_message_and_list_of_skippys_schema() {
    assert_eq!(
        listed(STAGE_REQUEST),
        accepted::<stage::StageControlRequest>(&[])
    );
    assert_eq!(
        listed(STAGE_RESPONSE),
        accepted::<stage::StageControlResponse>(&[])
    );
}

/// The total has to be at least what the lists hold that grow the most. Lists in
/// one message are checked together, so that none stands in for a missing one.
#[test]
fn the_total_counts_the_lists_in_other_messages() {
    fn held<T>(list: &[T]) -> usize {
        list.len().next_power_of_two() * size_of::<T>()
    }
    fn check(name: &str, message: &impl Message, table: &[Field], held: usize) {
        let counted = decoded_size(&message.encode_to_vec(), table).unwrap().total;
        assert!(counted >= held, "{name}: counted {counted}, held {held}");
    }
    let part = stage::ActivationPartDescriptor {
        dimensions: vec![0; 40_000],
        byte_strides: vec![0; 40_000],
        ..Default::default()
    };
    let lists = held(&part.dimensions) + held(&part.byte_strides);
    check("part", &part, ACTIVATION_PART, lists);
    let boundary = stage::ActivationBoundaryDescriptor {
        parts: vec![Default::default(); 1025],
        ..Default::default()
    };
    check(
        "parts",
        &boundary,
        ACTIVATION_BOUNDARY,
        held(&boundary.parts),
    );
    let admission = stage::StageAdmissionDescriptor {
        resident_tensor_ids: vec![String::new(); 1025],
        sidecars: vec![Default::default(); 1025],
        profiles: vec![Default::default(); 1025],
        ..Default::default()
    };
    let lists = held(&admission.resident_tensor_ids)
        + held(&admission.sidecars)
        + held(&admission.profiles);
    check("admission", &admission, ADMISSION, lists);
    let load = stage::LoadStage {
        topology_stages: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("topology", &load, LOAD_STAGE, held(&load.topology_stages));
    let inventory = stage::LayerInventory {
        missing_ranges: vec![Default::default(); 1025],
        ..Default::default()
    };
    check(
        "ranges",
        &inventory,
        LAYER_INVENTORY,
        held(&inventory.missing_ranges),
    );
    let map = wire::TunnelMap {
        entries: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("tunnels", &map, TUNNEL_MAP, held(&map.entries));
    let config = wire::NodeConfigSnapshot {
        models: vec![Default::default(); 1025],
        plugins: vec![Default::default(); 1025],
        ..Default::default()
    };
    let lists = held(&config.models) + held(&config.plugins);
    check("config", &config, CONFIG, lists);
    let apply = wire::OwnerControlApplyConfigRequest {
        plugin_command_approvals: vec![Default::default(); 1025],
        ..Default::default()
    };
    check(
        "approvals",
        &apply,
        APPLY_CONFIG,
        held(&apply.plugin_command_approvals),
    );
    let applied = wire::OwnerControlApplyConfigResponse {
        diagnostics: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("diagnostics", &applied, APPLIED, held(&applied.diagnostics));
    let inventory = wire::OwnerControlRefreshInventory {
        entries: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("inventory", &inventory, INVENTORY, held(&inventory.entries));
}

/// Far more than any node sends: decoded the same as without the limit, which is
/// at least four times what they take.
#[test]
fn large_healthy_messages_from_known_peers_decode_unchanged() {
    fn check<T: Message + Default + PartialEq>(
        message: T,
        table: &[Field],
        decode: fn(&[u8]) -> Result<T>,
    ) {
        let bytes = message.encode_to_vec();
        assert!(bytes.len() <= MAX_CONTROL_FRAME_BYTES);
        let counted = decoded_size(&bytes, table).unwrap().total;
        assert!(counted <= MAX_MESSAGE_MEMORY / 4, "counted {counted}");
        assert!(decode(&bytes).unwrap() == message);
    }
    let names = |count: usize| -> Vec<String> {
        (0..count)
            .map(|i| format!("blk.{i}.ffn_gate_exps.weight"))
            .collect()
    };
    let map = wire::TunnelMap {
        owner_peer_id: sender().to_vec(),
        entries: vec![
            wire::TunnelEntry {
                target_peer_id: sender().to_vec(),
                relay_peer_id: Some(sender().to_vec()),
                tunnel_port: 9337,
            };
            100_000
        ],
    };
    check(map, TUNNEL_MAP, decode_tunnel_map);

    let owner = wire::OwnerControlEnvelope {
        r#gen: 1,
        request: Some(wire::OwnerControlRequest {
            apply_config: Some(wire::OwnerControlApplyConfigRequest {
                config: Some(wire::NodeConfigSnapshot {
                    models: names(5_000)
                        .into_iter()
                        .map(|model| wire::NodeModelEntry {
                            model,
                            ..Default::default()
                        })
                        .collect(),
                    plugins: vec![
                        wire::NodePluginEntry {
                            name: "plugin".into(),
                            args: names(50),
                            ..Default::default()
                        };
                        200
                    ],
                    config_toml: Some("x".repeat(4 * 1024 * 1024)),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    check(owner, OWNER_CONTROL, decode_owner_control);

    let admission = stage::StageAdmissionDescriptor {
        resident_tensor_ids: names(2_000),
        profiles: vec![
            stage::StageAdmissionProfile {
                activation_imports: names(20),
                activation_exports: names(20),
                ..Default::default()
            };
            20
        ],
        ..Default::default()
    };
    let request = stage::StageControlRequest {
        command: Some(stage::stage_control_request::Command::LoadStage(
            stage::LoadStage {
                admission: Some(admission.clone()),
                topology_stages: vec![
                    stage::StageTopologyStage {
                        stage_id: "stage-1".into(),
                        node_id: sender().to_vec(),
                        ..Default::default()
                    };
                    500
                ],
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    check(request, STAGE_REQUEST, decode_stage_request);

    let status = stage::StageStatus {
        stage_id: "stage-1".into(),
        admission_state: Some(stage::stage_status::AdmissionState::Admitted(
            stage::StageAdmissionAdmitted {
                descriptor: Some(admission),
            },
        )),
        ..Default::default()
    };
    let response = stage::StageControlResponse {
        r#gen: 1,
        response: Some(stage::stage_control_response::Response::StageStatuses(
            stage::StageStatusList {
                statuses: vec![status; 50],
            },
        )),
    };
    check(response, STAGE_RESPONSE, decode_stage_response);
}

/// The tag paths to all fields that are a message or a list, with their kind.
type Paths = BTreeMap<Vec<u32>, &'static str>;

fn listed(fields: &[Field]) -> Paths {
    let mut paths = Paths::new();
    for field in fields {
        let (kind, nested) = match field.kind {
            Kind::Message(fields) => ("message", listed(fields)),
            Kind::Messages(_, fields) => ("messages", listed(fields)),
            Kind::Values(size) if size == size_of::<String>() => ("texts", Paths::new()),
            Kind::Values(_) => ("map", Paths::new()),
            Kind::Numbers(_) => ("numbers", Paths::new()),
        };
        add_below(&mut paths, field.tag, kind, nested);
    }
    paths
}

fn declared(schema: &str, message: &str) -> Paths {
    let is_message = |name: &str| schema.contains(&format!("\nmessage {name} {{\n"));
    let (_, body) = schema
        .split_once(&format!("\nmessage {message} {{\n"))
        .unwrap();
    let (body, _) = body.split_once("\n}").unwrap();
    let mut paths = Paths::new();
    for line in body.lines() {
        let line = line.split("//").next().unwrap().replace(", ", ",");
        let words: Vec<&str> = line.split_whitespace().collect();
        let (label, field) = match words[..] {
            [] | ["reserved" | "oneof" | "}", ..] => continue,
            [label @ ("repeated" | "optional"), ref field @ ..] => (label, field),
            ref field => ("", field),
        };
        let [name, _, "=", tag, ..] = *field else {
            panic!("can't read the field {line:?} of {message}");
        };
        let kind = match (label, name) {
            ("repeated", name) if is_message(name) => "messages",
            (_, name) if is_message(name) => "message",
            ("repeated", "string" | "bytes") => "texts",
            ("repeated", "uint32") => "numbers",
            ("repeated", _) => panic!("the tables have no kind for {line:?} of {message}"),
            (_, name) if name.starts_with("map<string,") => "map",
            (_, name) if name.starts_with("map<") => panic!("the tables have no kind for {line:?}"),
            _ => continue,
        };
        let nested = if is_message(name) {
            declared(schema, name)
        } else {
            Paths::new()
        };
        let tag = tag.trim_end_matches(';').parse().unwrap();
        add_below(&mut paths, tag, kind, nested);
    }
    paths
}

/// The same as [`declared`] for the message at the path `above` in `T`, from what
/// is left of two values with the same tag: a list keeps both.
/// shortcut: a map looks like a message, tell them apart once Skippy has one.
fn accepted<T: Message + Default>(above: &[u32]) -> Paths {
    fn field(tag: u32, value: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        prost::encoding::bytes::encode(tag, &value.to_vec(), &mut bytes);
        bytes
    }
    let mut paths = Paths::new();
    for tag in 1..1000 {
        let sent = |value: &[u8], times: usize| {
            let values = field(tag, value).repeat(times);
            let tags = above.iter().rev();
            tags.fold(values, |inner, tag| field(*tag, &inner))
        };
        let kept = |value: &[u8]| {
            let message = T::decode(sent(value, 2).as_slice())?;
            Ok::<_, DecodeError>(message.encode_to_vec())
        };
        // A single number has another wire type.
        let Ok(empty) = kept(&[]) else { continue };
        let list = empty == sent(&[], 2);
        let kind = match kept(&[0; 8]) {
            // Zeros are fine as text or numbers, but no message has a tag 0.
            Err(_) if list => "messages",
            Err(_) => "message",
            Ok(_) if list => "texts",
            Ok(zeros) if zeros.len() > sent(&[0; 8], 1).len() => "numbers",
            Ok(_) => continue,
        };
        let path = [above, &[tag]].concat();
        if kind.starts_with("message") {
            paths.extend(accepted::<T>(&path));
        }
        paths.insert(path, kind);
    }
    paths
}

fn add_below(paths: &mut Paths, tag: u32, kind: &'static str, nested: Paths) {
    paths.insert(vec![tag], kind);
    paths.extend(
        nested
            .into_iter()
            .map(|(path, kind)| ([vec![tag], path].concat(), kind)),
    );
}
