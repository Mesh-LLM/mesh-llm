use super::*;
use iroh::{EndpointAddr, EndpointId, SecretKey};
use std::collections::BTreeMap;

fn endpoint_id(seed: u16) -> EndpointId {
    let mut secret = [7; 32];
    secret[..2].copy_from_slice(&seed.to_le_bytes());
    SecretKey::from_bytes(&secret).public()
}

pub(super) fn sender() -> [u8; 32] {
    *endpoint_id(0).as_bytes()
}

fn announced(seed: u16, models: &[String]) -> (wire::PeerAnnouncement, Vec<u8>) {
    let id = endpoint_id(seed);
    let entry = wire::PeerAnnouncement {
        endpoint_id: id.as_bytes().to_vec(),
        serialized_addr: serde_json::to_vec(&EndpointAddr::new(id)).unwrap(),
        role: wire::NodeRole::Worker as i32,
        serving_models: models.to_vec(),
        ..Default::default()
    };
    let record = wire::NodeRecord {
        role: entry.role,
        version: env!("CARGO_PKG_VERSION").into(),
        serving_models: models.to_vec(),
        ..Default::default()
    };
    (entry, record.encode_to_vec())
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
fn every_peer_index_counts_toward_the_memory_limit() {
    let index_len = 1 + 131_000 * 64;
    let bytes = wire::GossipFrame {
        peer_index: Some(vec![1; index_len]),
        ..frame_of(Vec::new())
    }
    .encode_to_vec();
    assert!(decode_gossip_within(bytes.len() + 100, &sender(), &bytes).is_ok());
    assert!(decode_gossip_within(index_len - 1, &sender(), &bytes).is_err());

    // The last index wins, but each occurrence consumes the frame's budget.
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

/// A list missing from the tables could still grow without a limit.
#[test]
fn the_tables_have_every_message_and_list_of_the_schema() {
    let schema = include_str!("../../proto/node.proto");
    assert_eq!(listed(GOSSIP_FRAME), declared(schema, "GossipFrame"));
    assert_eq!(listed(NODE_RECORD), declared(schema, "NodeRecord"));
}

/// The tag paths to all fields that are a message or a list, with their kind.
pub(super) type Paths = BTreeMap<Vec<u32>, &'static str>;

pub(super) fn listed(fields: &[Field]) -> Paths {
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

pub(super) fn declared(schema: &str, message: &str) -> Paths {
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

fn add_below(paths: &mut Paths, tag: u32, kind: &'static str, nested: Paths) {
    paths.insert(vec![tag], kind);
    paths.extend(
        nested
            .into_iter()
            .map(|(path, kind)| ([vec![tag], path].concat(), kind)),
    );
}
