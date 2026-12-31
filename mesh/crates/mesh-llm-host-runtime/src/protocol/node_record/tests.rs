use super::*;
use crate::protocol::local_ann_to_proto_ann;
use iroh::SecretKey;

fn endpoint_id(seed: u8) -> EndpointId {
    EndpointId::from(SecretKey::from_bytes(&[seed; 32]).public())
}

fn advertised_addr(seed: u8) -> EndpointAddr {
    EndpointAddr {
        id: endpoint_id(seed),
        addrs: [
            TransportAddr::Relay("https://relay.example.org./".parse().unwrap()),
            TransportAddr::Ip("203.0.113.5:4433".parse().unwrap()),
            TransportAddr::Ip("[2001:db8::1]:4433".parse().unwrap()),
        ]
        .into_iter()
        .collect(),
    }
}

/// A host announcement as a peer would decode it, carrying self-asserted
/// fields alongside hop measurements and short-lived data.
fn decoded_host_announcement(seed: u8) -> PeerAnnouncement {
    let addr = advertised_addr(seed);
    let wire_ann = wire::PeerAnnouncement {
        endpoint_id: addr.id.as_bytes().to_vec(),
        serialized_addr: serde_json::to_vec(&addr).unwrap(),
        role: wire::NodeRole::Host as i32,
        http_port: Some(9337),
        version: Some("0.78.0".to_string()),
        vram_bytes: 24_000_000_000,
        mesh_id: Some("mesh-1".to_string()),
        mesh_policy_hash: Some("policy-1".to_string()),
        serving_models: vec!["Qwen3-8B".to_string()],
        hosted_models: vec!["Qwen3-8B".to_string()],
        hosted_models_known: Some(true),
        served_model_identities: vec![wire::ServedModelIdentity {
            model_name: "Qwen3-8B".to_string(),
            is_primary: true,
            ..Default::default()
        }],
        requested_models: vec!["Llama-3-70B".to_string()],
        catalog_models: vec!["Qwen3-8B".to_string()],
        model_source: Some("hf://Qwen/Qwen3-8B".to_string()),
        first_joined_mesh_ts: Some(1_700_000_000),
        hardware: Some(wire::HardwareInfo {
            hostname: Some("studio".to_string()),
            is_soc: Some(true),
            ..Default::default()
        }),
        inference_admission_state: Some(wire::InferenceAdmissionState::Accepting as i32),
        demand: vec![wire::ModelDemandEntry {
            model_name: "Qwen3-8B".to_string(),
            last_active: 1,
            request_count: 3,
        }],
        latency_ms: Some(999),
        latency_source: Some(wire::LatencySource::Direct as i32),
        ..Default::default()
    };
    proto_ann_to_local(&wire_ann).expect("valid announcement").1
}

/// Independent old tag-22 bytes, including fields the reader carries opaquely.
#[derive(Clone, PartialEq, prost::Message)]
struct LegacyRecordGates {
    #[prost(message, repeated, tag = "22")]
    offers: Vec<LegacyOffer>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct LegacyOffer {
    #[prost(string, tag = "1")]
    model: String,
    #[prost(uint64, tag = "2")]
    input_msat_per_million: u64,
    #[prost(uint64, tag = "3")]
    output_msat_per_million: u64,
    #[prost(uint32, tag = "6")]
    payment_protocol: u32,
}

#[test]
fn signed_legacy_record_preserves_model_gates_without_reencoding_signed_bytes() {
    use mesh_llm_membership::signed_record::{NODE_RECORD, VerifiedRecord};
    use prost::Message;

    let original = decoded_host_announcement(0x41);
    let mut record = node_record_from_wire_ann(&local_ann_to_proto_ann(&original), &original.addr);
    record.serving_models.push("free".into());
    record.hosted_models.push("free".into());
    record.served_models.push(wire::ServedModelDescriptor {
        identity: Some(wire::ServedModelIdentity {
            model_name: "free".into(),
            ..Default::default()
        }),
        ..Default::default()
    });
    let mut body = record.encode_to_vec();
    body.extend(
        LegacyRecordGates {
            offers: vec![LegacyOffer {
                model: "Qwen3-8B".into(),
                input_msat_per_million: 50_000_000,
                output_msat_per_million: 50_000_000,
                payment_protocol: 3,
            }],
        }
        .encode_to_vec(),
    );
    let key = ed25519_dalek::SigningKey::from_bytes(&[0x41; 32]);
    let signed = VerifiedRecord::sign(NODE_RECORD, &key, 1, 1_700_000_000_000, &body);
    let verified =
        VerifiedRecord::verify(NODE_RECORD, signed.signed_bytes(), signed.signature()).unwrap();
    let decoded = wire::NodeRecord::decode(verified.body()).unwrap();
    assert_eq!(
        LegacyOffer::decode(decoded.legacy_lightning_offers[0].as_slice())
            .unwrap()
            .model,
        "Qwen3-8B"
    );
    let (_, local) = node_record_to_local(verified.endpoint_id(), &decoded, None).unwrap();
    let requirements = &local.served_model_descriptors[0].requires;
    assert_eq!(requirements.len(), 1);
    assert_eq!(requirements[0].channel, "mesh-llm.legacy-lightning");
    assert_eq!(requirements[0].terms, decoded.legacy_lightning_offers[0]);
    assert!(local.served_model_descriptors[1].requires.is_empty());
    assert_eq!(verified.body(), body);
    assert_eq!(verified.signed_bytes(), signed.signed_bytes());

    let modern = node_record_from_wire_ann(&local_ann_to_proto_ann(&local), &local.addr);
    assert_eq!(
        modern.legacy_lightning_offers,
        decoded.legacy_lightning_offers
    );
    assert_eq!(
        LegacyRecordGates::decode(modern.encode_to_vec().as_slice()).unwrap(),
        LegacyRecordGates::decode(body.as_slice()).unwrap()
    );
    let (_, relayed) = node_record_to_local(local.addr.id, &modern, None).unwrap();
    assert_eq!(
        relayed.served_model_descriptors,
        local.served_model_descriptors
    );
}

#[test]
fn record_round_trip_keeps_what_the_node_asserts_about_itself() {
    let original = decoded_host_announcement(0x41);
    let record = node_record_from_wire_ann(&local_ann_to_proto_ann(&original), &original.addr);

    let (addr, restored) =
        node_record_to_local(original.addr.id, &record, None).expect("record converts");

    assert_eq!(addr, original.addr);
    assert_eq!(restored.addr, original.addr);
    assert!(matches!(
        restored.role,
        crate::mesh::NodeRole::Host { http_port: 9337 }
    ));
    assert_eq!(restored.version, original.version);
    assert_eq!(restored.vram_bytes, original.vram_bytes);
    assert_eq!(restored.hostname.as_deref(), Some("studio"));
    assert_eq!(restored.is_soc, Some(true));
    assert_eq!(restored.mesh_id, original.mesh_id);
    assert_eq!(restored.mesh_policy_hash, original.mesh_policy_hash);
    assert_eq!(restored.serving_models, original.serving_models);
    assert_eq!(restored.hosted_models, original.hosted_models);
    assert_eq!(
        restored.served_model_descriptors.len(),
        original.served_model_descriptors.len()
    );
    assert_eq!(restored.requested_models, original.requested_models);
    assert_eq!(restored.models, original.models);
    assert_eq!(restored.model_source, original.model_source);
    assert_eq!(restored.first_joined_mesh_ts, original.first_joined_mesh_ts);
    assert_eq!(
        restored.inference_admission_state,
        original.inference_admission_state
    );
    assert_eq!(
        restored.stage_status_list_supported,
        original.stage_status_list_supported
    );
}

#[test]
fn signed_benchmark_time_survives_an_older_record_reader() {
    use mesh_llm_membership::peer_state::AdvertisedGpuBandwidth;
    use mesh_llm_membership::signed_record::{NODE_RECORD, VerifiedRecord};
    use prost::Message;

    #[derive(Clone, PartialEq, Message)]
    struct LegacyHardware {
        #[prost(message, repeated, tag = "3")]
        gpus: Vec<wire::GpuInfo>,
    }

    #[derive(Clone, PartialEq, Message)]
    struct LegacyRecord {
        #[prost(message, optional, tag = "5")]
        hardware: Option<LegacyHardware>,
    }

    let mut original = decoded_host_announcement(0x41);
    original.memory = Some(crate::mesh::AdvertisedMemory {
        worker_device_pinned: true,
        ..Default::default()
    });
    original.gpu_mem_bandwidth_gbps = Some(AdvertisedGpuBandwidth {
        csv: "42.00".into(),
        measured_at_unix_secs: Some(1_700_000_000),
    });
    let record = node_record_from_wire_ann(&local_ann_to_proto_ann(&original), &original.addr);
    let key = ed25519_dalek::SigningKey::from_bytes(&[0x41; 32]);
    let signed = VerifiedRecord::sign(
        NODE_RECORD,
        &key,
        1,
        1_700_000_001_000,
        &record.encode_to_vec(),
    );
    let verified =
        VerifiedRecord::verify(NODE_RECORD, signed.signed_bytes(), signed.signature()).unwrap();

    // A relay verifies and forwards the original signed bytes even when its
    // local projection lacks the new optional field.
    let legacy = LegacyRecord::decode(verified.body()).unwrap();
    assert_eq!(
        legacy.hardware.unwrap().gpus[0]
            .mem_bandwidth_gbps
            .as_deref(),
        Some("42.00")
    );
    let forwarded =
        VerifiedRecord::verify(NODE_RECORD, verified.signed_bytes(), verified.signature()).unwrap();
    let decoded = wire::NodeRecord::decode(forwarded.body()).unwrap();
    let (_, restored) = node_record_to_local(forwarded.endpoint_id(), &decoded, None).unwrap();
    assert_eq!(
        restored.gpu_mem_bandwidth_gbps,
        original.gpu_mem_bandwidth_gbps
    );
    assert_eq!(restored.memory, original.memory);
}

#[test]
fn record_leaves_out_hop_measurements_and_short_lived_data() {
    let original = decoded_host_announcement(0x42);
    assert!(!original.model_demand.is_empty());
    assert_eq!(original.latency_ms, Some(999));
    let record = node_record_from_wire_ann(&local_ann_to_proto_ann(&original), &original.addr);

    let (_, restored) =
        node_record_to_local(original.addr.id, &record, None).expect("record converts");

    assert!(restored.model_demand.is_empty());
    assert_eq!(restored.latency_ms, None);
    assert!(restored.cache_affinity.is_none());
    assert!(restored.direct_admission_proof.is_none());
}

#[test]
fn hop_observation_supplies_the_relays_latency_view() {
    let original = decoded_host_announcement(0x43);
    let record = node_record_from_wire_ann(&local_ann_to_proto_ann(&original), &original.addr);
    let observer = endpoint_id(0x77);
    let mut relay_view = original.clone();
    relay_view.latency_ms = Some(42);
    relay_view.latency_source = Some(wire::LatencySource::Estimated);
    relay_view.latency_age_ms = Some(1_500);
    relay_view.latency_observer_id = Some(observer);
    let hop = hop_observation_from_ann(&relay_view);

    let (_, restored) =
        node_record_to_local(original.addr.id, &record, Some(&hop)).expect("record converts");

    assert_eq!(restored.latency_ms, Some(42));
    assert_eq!(
        restored.latency_source,
        Some(wire::LatencySource::Estimated)
    );
    assert_eq!(restored.latency_age_ms, Some(1_500));
    assert_eq!(restored.latency_observer_id, Some(observer));
}

#[test]
fn record_carries_peer_model_download_refusal() {
    let mut original = decoded_host_announcement(0x44);
    original.refuses_peer_model_downloads = true;
    let record = node_record_from_wire_ann(&local_ann_to_proto_ann(&original), &original.addr);
    assert_eq!(record.refuses_peer_model_downloads, Some(true));

    let (_, restored) =
        node_record_to_local(original.addr.id, &record, None).expect("record converts");
    assert!(restored.refuses_peer_model_downloads);

    let legacy_record = wire::NodeRecord {
        refuses_peer_model_downloads: None,
        ..record
    };
    let (_, restored) =
        node_record_to_local(original.addr.id, &legacy_record, None).expect("record converts");
    assert!(!restored.refuses_peer_model_downloads);
}
