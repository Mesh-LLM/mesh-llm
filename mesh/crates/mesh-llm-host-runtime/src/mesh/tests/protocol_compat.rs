#[test]
fn stage_load_proto_roundtrip_preserves_source_model_bytes() {
    let load = stage_load_request();
    let proto = stage_load_to_proto(load.clone());
    assert_encoded_stage_load(&proto);

    let decoded = stage_load_from_proto(proto).unwrap();
    assert_decoded_stage_load(&decoded);
}

fn assert_encoded_stage_load(proto: &skippy_stage_proto::LoadStage) {
    assert_eq!(proto.source_model_bytes, Some(123_456_789));
    assert!(!proto.continuous_batching);
    assert_eq!(proto.mmap, Some(false));
    assert_eq!(proto.mlock, Some(true));
    assert_eq!(proto.projector_use_gpu, Some(false));
    assert_eq!(proto.media_marker.as_deref(), Some("<media>"));
    assert_eq!(proto.image_min_tokens, Some(32));
    assert_eq!(proto.image_max_tokens, Some(2048));
    assert_eq!(proto.batch_max_tokens, Some(512));
    assert_eq!(proto.glm_dsa_policy, 1);
    assert_eq!(proto.generation_signal_window, Some(24));
}

fn assert_decoded_stage_load(decoded: &crate::inference::skippy::StageLoadRequest) {
    assert_eq!(decoded.source_model_bytes, Some(123_456_789));
    assert!(!decoded.continuous_batching);
    assert!(decoded.model_path.is_none());
    assert_eq!(decoded.bind_addr, "127.0.0.1:0");
    assert_eq!(decoded.mmap, Some(false));
    assert!(decoded.mlock);
    assert_eq!(decoded.projector_use_gpu, Some(false));
    assert_eq!(decoded.media_marker.as_deref(), Some("<media>"));
    assert_eq!(decoded.image_min_tokens, Some(32));
    assert_eq!(decoded.image_max_tokens, Some(2048));
    assert_eq!(decoded.batch_max_tokens, Some(512));
    assert_eq!(decoded.glm_dsa_policy, skippy_protocol::GlmDsaPolicy::V1);
    assert_eq!(decoded.generation_signal_window, Some(24));
}

#[test]
fn stage_control_request_timeout_uses_stage_load_floor() {
    let mut load = stage_load_request();
    load.source_model_bytes = None;
    assert_eq!(
        Node::stage_control_request_timeout(&crate::inference::skippy::StageControlRequest::Load(
            load.clone()
        )),
        std::time::Duration::from_secs(900)
    );

    load.source_model_bytes = Some(170 * 1024 * 1024 * 1024);
    assert_eq!(
        Node::stage_control_request_timeout(&crate::inference::skippy::StageControlRequest::Load(
            load
        )),
        std::time::Duration::from_secs(1360)
    );
}

#[test]
fn test_merge_demand_takes_max() {
    let mut ours = HashMap::new();
    ours.insert(
        "GLM".into(),
        ModelDemand {
            last_active: 100,
            request_count: 50,
        },
    );
    ours.insert(
        "Hermes".into(),
        ModelDemand {
            last_active: 200,
            request_count: 10,
        },
    );

    let mut theirs = HashMap::new();
    theirs.insert(
        "GLM".into(),
        ModelDemand {
            last_active: 150,
            request_count: 30,
        },
    );
    theirs.insert(
        "Qwen".into(),
        ModelDemand {
            last_active: 300,
            request_count: 5,
        },
    );

    merge_demand(&mut ours, &theirs);

    // GLM: max(100,150)=150 for last_active, max(50,30)=50 for count
    assert_eq!(ours["GLM"].last_active, 150);
    assert_eq!(ours["GLM"].request_count, 50);
    // Hermes: unchanged (not in theirs)
    assert_eq!(ours["Hermes"].last_active, 200);
    assert_eq!(ours["Hermes"].request_count, 10);
    // Qwen: new entry from theirs
    assert_eq!(ours["Qwen"].last_active, 300);
    assert_eq!(ours["Qwen"].request_count, 5);
}

#[test]
fn test_merge_demand_empty_maps() {
    let mut ours = HashMap::new();
    let theirs = HashMap::new();
    merge_demand(&mut ours, &theirs);
    assert!(ours.is_empty());

    let mut theirs2 = HashMap::new();
    theirs2.insert(
        "GLM".into(),
        ModelDemand {
            last_active: 100,
            request_count: 1,
        },
    );
    merge_demand(&mut ours, &theirs2);
    assert_eq!(ours.len(), 1);
    assert_eq!(ours["GLM"].request_count, 1);
}

#[test]
fn test_merge_demand_idempotent() {
    let mut ours = HashMap::new();
    ours.insert(
        "GLM".into(),
        ModelDemand {
            last_active: 100,
            request_count: 50,
        },
    );

    let theirs = ours.clone();
    merge_demand(&mut ours, &theirs);

    assert_eq!(ours["GLM"].last_active, 100);
    assert_eq!(ours["GLM"].request_count, 50);
}

#[test]
fn test_demand_ttl_filtering() {
    let now = now_secs();
    let mut demand = HashMap::new();

    // Recent — should survive
    demand.insert(
        "Recent".into(),
        ModelDemand {
            last_active: now - 60, // 1 min ago
            request_count: 10,
        },
    );
    // Stale — should be filtered
    demand.insert(
        "Stale".into(),
        ModelDemand {
            last_active: now - DEMAND_TTL_SECS - 100, // past TTL
            request_count: 100,
        },
    );

    let filtered: HashMap<String, ModelDemand> = demand
        .into_iter()
        .filter(|(_, d)| (now - d.last_active) < DEMAND_TTL_SECS)
        .collect();

    assert_eq!(filtered.len(), 1);
    assert!(filtered.contains_key("Recent"));
    assert!(!filtered.contains_key("Stale"));
}

#[test]
fn test_demand_serialization_roundtrip() {
    let mut demand: HashMap<String, ModelDemand> = HashMap::new();
    demand.insert(
        "GLM".into(),
        ModelDemand {
            last_active: 1772309000,
            request_count: 42,
        },
    );

    let json = serde_json::to_string(&demand).unwrap();
    let decoded: HashMap<String, ModelDemand> = serde_json::from_str(&json).unwrap();

    assert_eq!(decoded["GLM"].last_active, 1772309000);
    assert_eq!(decoded["GLM"].request_count, 42);
}

#[test]
fn test_demand_deserialization_missing_field() {
    // Simulate old gossip message without model_demand field
    // Just verify ModelDemand defaults work
    let d = ModelDemand::default();
    assert_eq!(d.last_active, 0);
    assert_eq!(d.request_count, 0);

    // Verify HashMap<String, ModelDemand> defaults to empty
    let empty: HashMap<String, ModelDemand> = Default::default();
    assert!(empty.is_empty());

    // The real test: serde default on a struct with model_demand
    #[derive(Deserialize, Default)]
    struct TestStruct {
        #[serde(default)]
        model_demand: HashMap<String, ModelDemand>,
        #[serde(default)]
        requested_models: Vec<String>,
    }
    let parsed: TestStruct = serde_json::from_str("{}").unwrap();
    assert!(parsed.model_demand.is_empty());
    assert!(parsed.requested_models.is_empty());
}

#[test]
fn proto_announcement_defaults_missing_legacy_hardware_fields() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xBC; 32]).public());
    let proto = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: NodeRole::Worker as i32,
        ..Default::default()
    };

    let (_, decoded) = proto_ann_to_local(&proto).expect("production proto adapter must decode");

    assert_eq!(decoded.gpu_name, None);
    assert_eq!(decoded.hostname, None);
    assert_eq!(decoded.is_soc, None);
    assert_eq!(decoded.gpu_vram, None);
    assert_eq!(decoded.gpu_mem_bandwidth_gbps, None);
}

#[test]
fn peer_info_announcement_adapter_preserves_legacy_hardware_fields() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xBD; 32]).public());
    let mut peer = make_test_peer_info(peer_id);
    peer.gpu_name = Some("NVIDIA A100".to_string());
    peer.hostname = Some("worker-01".to_string());
    peer.is_soc = Some(false);
    peer.gpu_vram = Some("51539607552".to_string());
    peer.gpu_mem_bandwidth_gbps = Some(mesh_llm_membership::peer_state::AdvertisedGpuBandwidth {
        csv: "1948.70".to_string(),
        measured_at_unix_secs: None,
    });

    let ann = mesh_llm_membership::announcements::announcement_from_peer(&peer);
    let proto = local_ann_to_proto_ann(&ann);
    let hardware = proto.hardware.as_ref().expect("hardware must be encoded");
    let (_, decoded) = proto_ann_to_local(&proto).expect("production proto adapter must decode");

    assert_eq!(hardware.hostname.as_deref(), Some("worker-01"));
    assert_eq!(hardware.gpus[0].name.as_deref(), Some("NVIDIA A100"));
    assert_eq!(decoded.gpu_name.as_deref(), Some("NVIDIA A100"));
    assert_eq!(decoded.hostname.as_deref(), Some("worker-01"));
    assert_eq!(decoded.is_soc, Some(false));
    assert_eq!(decoded.gpu_vram.as_deref(), Some("51539607552"));
    assert_eq!(decoded.gpu_mem_bandwidth_gbps, peer.gpu_mem_bandwidth_gbps);
    assert!(crate::mesh::current_gpu_bandwidth(&peer).is_none());
}

#[tokio::test]
async fn local_announcement_uses_enumerate_host_for_host_fields_only() {
    let mut node = make_test_node(super::NodeRole::Worker)
        .await
        .expect("test node must start");
    node.gpu_name = Some("NVIDIA RTX 5090".to_string());
    node.hostname = Some("carrack".to_string());
    node.is_soc = Some(true);
    node.gpu_vram = Some("34359738368".to_string());
    let measured = crate::mesh::current_time_unix_ms() / 1_000;
    *node.gpu_benchmark.lock().await = Some(crate::system::benchmark::BenchmarkResult {
        timestamp_secs: measured,
        mem_bandwidth_gbps: vec![1792.0],
        compute_tflops_fp32: None,
        compute_tflops_fp16: None,
    });
    let expected = Some(mesh_llm_membership::peer_state::AdvertisedGpuBandwidth {
        csv: "1792.00".to_string(),
        measured_at_unix_secs: Some(measured),
    });

    node.enumerate_host = false;
    let private_ann = node.build_local_announcement(node.snapshot_local_announcement_data().await);
    assert_eq!(private_ann.gpu_name, None);
    assert_eq!(private_ann.hostname, None);
    assert_eq!(private_ann.gpu_vram, None);
    assert_eq!(private_ann.is_soc, Some(true));
    assert_eq!(private_ann.gpu_mem_bandwidth_gbps, expected);

    node.enumerate_host = true;
    let public_ann = node.build_local_announcement(node.snapshot_local_announcement_data().await);
    assert_eq!(public_ann.gpu_name.as_deref(), Some("NVIDIA RTX 5090"));
    assert_eq!(public_ann.hostname.as_deref(), Some("carrack"));
    assert_eq!(public_ann.gpu_vram.as_deref(), Some("34359738368"));
    assert_eq!(public_ann.is_soc, Some(true));
    assert_eq!(public_ann.gpu_mem_bandwidth_gbps, expected);

    node.gpu_benchmark
        .lock()
        .await
        .as_mut()
        .unwrap()
        .timestamp_secs = measured - 30 * 24 * 60 * 60;
    let expired_ann = node.build_local_announcement(node.snapshot_local_announcement_data().await);
    assert!(expired_ann.gpu_mem_bandwidth_gbps.is_none());
    assert!(
        local_ann_to_proto_ann(&expired_ann)
            .hardware
            .unwrap()
            .gpu_benchmark_unix_secs
            .is_none()
    );
}

#[test]
fn direct_contact_cannot_renew_an_expired_bandwidth_sample() {
    use mesh_llm_membership::announcements::{
        announcement_from_peer, apply_transitive_ann, update_existing_direct_peer,
    };
    use mesh_llm_membership::peer_state::AdvertisedGpuBandwidth;

    let mut peer = make_test_peer_info(make_test_endpoint_id(0xBE));
    let now = crate::mesh::current_time_unix_ms();
    let sample = |measured_at_unix_secs| {
        Some(AdvertisedGpuBandwidth {
            csv: "52.50".to_string(),
            measured_at_unix_secs,
        })
    };
    let mut direct = announcement_from_peer(&peer);
    direct.gpu_mem_bandwidth_gbps = sample(Some(now / 1_000));
    let relayed = direct.clone();
    let refresh = |peer: &mut PeerInfo, ann: &super::PeerAnnouncement| {
        update_existing_direct_peer(
            peer,
            ann.addr.clone(),
            ann,
            OwnershipSummary::default(),
            std::time::Instant::now(),
        );
    };
    refresh(&mut peer, &direct);
    assert_eq!(current_gpu_bandwidth(&peer), Some("52.50"));

    for timestamp in [
        None,
        Some(0),
        Some(now / 1_000 - 30 * 24 * 60 * 60),
        Some(u64::MAX),
    ] {
        direct.gpu_mem_bandwidth_gbps = sample(timestamp);
        refresh(&mut peer, &direct);
        assert_eq!(current_gpu_bandwidth(&peer), None);
    }
    direct.gpu_mem_bandwidth_gbps = None;
    refresh(&mut peer, &direct);
    apply_transitive_ann(
        &mut peer,
        &relayed.addr,
        &relayed,
        make_test_endpoint_id(0xBF),
        now,
    );
    assert!(peer.gpu_mem_bandwidth_gbps.is_none());
}

fn make_valid_gossip_frame() -> GossipFrame {
    GossipFrame {
        peer_index: None,
        signed_records: Vec::new(),
        signed_cache_affinity: Vec::new(),
        r#gen: NODE_PROTOCOL_GENERATION,
        sender_id: vec![0u8; 32],
        peers: vec![PeerAnnouncement {
            endpoint_id: vec![0u8; 32],
            role: NodeRole::Worker as i32,
            ..Default::default()
        }],
    }
}

#[test]
fn protocol_from_alpn_defaults_to_v1() {
    assert_eq!(protocol_from_alpn(ALPN_V1), ControlProtocol::ProtoV1);
    assert_eq!(
        protocol_from_alpn(b"mesh-llm/999"),
        ControlProtocol::ProtoV1
    );
}

#[test]
fn identity_from_model_source_treats_absolute_gguf_as_local() {
    let identity =
        identity_from_model_source("/home/jdumay/models/smollm2-a.gguf").expect("identity");

    assert_eq!(identity.source_kind, ModelSourceKind::LocalGguf);
    assert_eq!(identity.local_file_name.as_deref(), Some("smollm2-a.gguf"));
    assert_eq!(identity.repository, None);
}

#[test]
fn parse_hf_ref_parts_rejects_absolute_paths() {
    assert!(parse_hf_ref_parts("/home/jdumay/models/smollm2-a.gguf").is_none());
}

#[test]
fn identity_from_model_source_keeps_huggingface_refs() {
    let identity =
        identity_from_model_source("tiiuae/Falcon-H1-1.5B-Instruct-GGUF:Q4_K_M").expect("identity");

    assert_eq!(identity.source_kind, ModelSourceKind::HuggingFace);
    assert_eq!(
        identity.canonical_ref.as_deref(),
        Some("tiiuae/Falcon-H1-1.5B-Instruct-GGUF:Q4_K_M")
    );
}

#[test]
fn control_frame_roundtrip() {
    let frame = make_valid_gossip_frame();
    let encoded = encode_control_frame(STREAM_GOSSIP, &frame);
    let decoded: GossipFrame = decode_control_frame(STREAM_GOSSIP, &encoded)
        .expect("valid gossip frame must decode successfully");
    assert_eq!(decoded.r#gen, NODE_PROTOCOL_GENERATION);
    assert_eq!(decoded.peers.len(), 1);
    assert_eq!(decoded.peers[0].endpoint_id, vec![0u8; 32]);
    assert_eq!(decoded.peers[0].role, NodeRole::Worker as i32);
}

#[test]
fn stage_load_proto_carries_a_split_dflash_plan() {
    let mut load = stage_load_request();
    let plan = skippy_serving::split_dflash::SplitDFlashStage {
        target_layers: vec![6, 15, 25, 34, 43],
        draft_model_path: Some("/models/draft-dflash.gguf".into()),
        max_draft_tokens: Some(7),
        draft_n_gpu_layers: Some(-1),
        draft_device: Some("CUDA1".into()),
        draft_source: Some(skippy_serving::split_dflash::SplitDFlashDraftSource {
            repo: "AtomicChat/Qwen3.6-27B-DFlash-GGUF".into(),
            revision: "a3d4fb1eff6f268cbbdf808042f6902cc17f5458".into(),
            file: "Qwen3.6-27B-DFlash.Q8_0.gguf".into(),
            sha256: "b9be52167d0b4f5cbaffba6658bcb20dd814ad4e5846532353c165ccf97e47a1".into(),
            bytes: 1_849_481_472,
        }),
        feature_encoding: Some(skippy_runtime::DFlashFeatureEncoding::Q4),
    };
    load.dflash = Some(plan.clone());

    let decoded = stage_load_from_proto(stage_load_to_proto(load)).unwrap();

    let mut expected = plan;
    expected.draft_model_path = None;
    assert_eq!(decoded.dflash, Some(expected));
}

#[test]
fn stage_status_proto_carries_the_final_stage_draft_layers() {
    let mut status = crate::mesh::stage_status_from_load(
        &stage_load_request(),
        crate::inference::skippy::StageRuntimeState::Ready,
    );
    status.dflash_target_layers = Some(vec![6, 20, 34]);
    status.dflash_context_window = Some(2048);
    status.dflash_feature_encodings = vec!["q8".into(), "q4".into()];
    let decoded = stage_status_from_proto(stage_status_to_proto(status.clone())).unwrap();
    assert_eq!(decoded.dflash_target_layers, Some(vec![6, 20, 34]));
    assert_eq!(decoded.dflash_context_window, Some(2048));
    assert_eq!(decoded.dflash_feature_encodings, vec!["q8", "q4"]);

    // A draft that attends its whole context reports no window.
    status.dflash_context_window = None;
    let decoded = stage_status_from_proto(stage_status_to_proto(status.clone())).unwrap();
    assert_eq!(decoded.dflash_context_window, None);

    // A stage that drafts nothing, or predates the report, reports none.
    status.dflash_target_layers = None;
    let decoded = stage_status_from_proto(stage_status_to_proto(status)).unwrap();
    assert_eq!(decoded.dflash_target_layers, None);
}

#[test]
fn stage_status_proto_carries_the_compute_meter() {
    let mut status = crate::mesh::stage_status_from_load(
        &stage_load_request(),
        crate::inference::skippy::StageRuntimeState::Ready,
    );
    status.compute_busy_nanos = 7_000_000;
    status.compute_operations = 41;
    status.compute_decode_tokens = 32;
    status.compute_verify_tokens = 12;
    let mut proto = stage_status_to_proto(status);
    let decoded = stage_status_from_proto(proto.clone()).unwrap();
    assert_eq!(
        (
            decoded.compute_busy_nanos,
            decoded.compute_operations,
            decoded.compute_decode_tokens,
            decoded.compute_verify_tokens
        ),
        (7_000_000, 41, 32, 12)
    );

    // A stage that predates the decode and verify counts reports none, and its busy time
    // still arrives.
    proto.compute_decode_tokens = 0;
    proto.compute_verify_tokens = 0;
    let decoded = stage_status_from_proto(proto).unwrap();
    assert_eq!(
        (
            decoded.compute_busy_nanos,
            decoded.compute_decode_tokens,
            decoded.compute_verify_tokens
        ),
        (7_000_000, 0, 0)
    );
}

#[test]
fn a_stage_load_from_a_peer_without_split_dflash_has_no_plan() {
    let mut proto = stage_load_to_proto(stage_load_request());
    proto.dflash = None;
    let decoded = stage_load_from_proto(proto).unwrap();
    assert_eq!(decoded.dflash, None);
}

#[test]
fn a_split_dflash_plan_without_a_pinned_source_drops_the_planner_path() {
    let mut load = stage_load_request();
    load.dflash = Some(skippy_serving::split_dflash::SplitDFlashStage {
        target_layers: vec![2, 62],
        draft_model_path: Some("/models/draft-dflash.gguf".into()),
        ..Default::default()
    });
    let plan = stage_load_from_proto(stage_load_to_proto(load))
        .unwrap()
        .dflash
        .unwrap();

    assert_eq!(plan.draft_source, None);
    assert!(plan.draft_model_path.is_none());
}

#[tokio::test]
async fn a_configured_hf_draft_loads_from_the_final_stages_own_cache() {
    use crate::inference::skippy::{
        plan_split_dflash_draft, resolve_split_dflash_from_test_cache, write_split_test_draft,
    };
    use prost::Message;

    let cache = tempfile::tempdir().unwrap();
    let revision = "a".repeat(40);
    let snapshot = format!("models--meshllm--draft/snapshots/{revision}/draft.gguf");
    let planner_path = cache.path().join("planner").join(&snapshot);
    let final_stage_cache = cache.path().join("final-stage");
    let final_stage_path = final_stage_cache.join(&snapshot);
    std::fs::create_dir_all(planner_path.parent().unwrap()).unwrap();
    std::fs::create_dir_all(final_stage_path.parent().unwrap()).unwrap();
    write_split_test_draft(&planner_path);
    std::fs::copy(&planner_path, &final_stage_path).unwrap();

    let mut load = stage_load_request();
    let mut configured = skippy_serving::DFlashProposalConfig {
        draft_model_path: planner_path.clone(),
        target_layers: Vec::new(),
        max_draft_tokens: Some(7),
        context_window: None,
        feature_encoding: None,
    };
    let local_path = cache.path().join("unpublished.gguf");
    std::fs::copy(&planner_path, &local_path).unwrap();
    configured.draft_model_path = local_path.clone();
    let local_plan = plan_split_dflash_draft(&configured, None, None, false)
        .await
        .unwrap();
    assert_eq!(local_plan.draft_model_path, Some(local_path));
    assert!(
        plan_split_dflash_draft(&configured, None, None, true)
            .await
            .is_err()
    );

    configured.draft_model_path = planner_path.clone();
    load.dflash = Some(
        plan_split_dflash_draft(&configured, None, None, true)
            .await
            .unwrap(),
    );
    let wire = stage_load_to_proto(load).encode_to_vec();
    let mut plan =
        stage_load_from_proto(skippy_stage_proto::LoadStage::decode(wire.as_slice()).unwrap())
            .unwrap()
            .dflash
            .unwrap();
    std::fs::remove_file(planner_path).unwrap();
    assert!(plan.draft_model_path.is_none());
    resolve_split_dflash_from_test_cache(&mut plan, &final_stage_cache);
    assert_eq!(plan.draft_model_path.as_ref(), Some(&final_stage_path));

    plan.draft_source.as_mut().unwrap().sha256 = "0".repeat(64);
    resolve_split_dflash_from_test_cache(&mut plan, &final_stage_cache);
    assert!(plan.draft_model_path.is_none());
    assert!(final_stage_path.is_file());
}

#[test]
fn stage_load_proto_roundtrip_preserves_every_split_activation_codec() {
    use skippy_protocol::{StageActivationCodec as Codec, StageActivationCodecPolicy as Policy};
    for (codec, policy) in [
        (Codec::RawF32V1, Policy::AutoLosslessV1),
        (Codec::RawF32V1, Policy::Fixed),
        (Codec::F16RneV1, Policy::Fixed),
        (Codec::Bf16RneV1, Policy::Fixed),
        (Codec::S8RowF32RneV1, Policy::Fixed),
        (Codec::Fp8E4m3RowF32RneV1, Policy::Fixed),
        (Codec::Fp8E4m3Block32E8m0RneV1, Policy::Fixed),
        (Codec::Fp8E5m2RowF32RneV1, Policy::Fixed),
        (Codec::Turbo4Group128V1, Policy::Fixed),
    ] {
        let mut load = stage_load_request();
        load.activation_codec = codec;
        load.activation_codec_policy = policy;

        let decoded = stage_load_from_proto(stage_load_to_proto(load)).unwrap();

        assert_eq!(
            (decoded.activation_codec, decoded.activation_codec_policy),
            (codec, policy)
        );
    }
}

#[test]
fn a_stage_load_carries_the_receipts_request() {
    let mut load = stage_load_request();
    assert!(!stage_load_from_proto(stage_load_to_proto(load.clone())).unwrap().issue_receipts);
    load.issue_receipts = true;
    assert!(stage_load_from_proto(stage_load_to_proto(load)).unwrap().issue_receipts);
}
