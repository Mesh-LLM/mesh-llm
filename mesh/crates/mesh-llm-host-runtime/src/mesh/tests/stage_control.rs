fn test_stage_status(
    node_id: EndpointId,
    stage_id: &str,
    stage_index: u32,
    bind_addr: &str,
    state: crate::inference::skippy::StageRuntimeState,
) -> StageRuntimeStatus {
    StageRuntimeStatus {
        topology_id: "topology-a".to_string(),
        run_id: "run-a".to_string(),
        model_id: "model-a".to_string(),
        backend: "skippy".to_string(),
        package_ref: Some("gguf:///model.gguf".to_string()),
        manifest_sha256: Some("direct-gguf:1:model.gguf".to_string()),
        source_model_path: Some("/model.gguf".to_string()),
        source_model_sha256: None,
        source_model_bytes: Some(1),
        materialized_path: None,
        materialized_pinned: false,
        projector_path: None,
        stage_id: stage_id.to_string(),
        stage_index,
        node_id: Some(node_id),
        layer_start: stage_index * 12,
        layer_end: (stage_index + 1) * 12,
        admission: Some(crate::inference::skippy::test_stage_admission(
            stage_index * 12,
            (stage_index + 1) * 12,
        )),
        activation_codec: skippy_protocol::StageActivationCodec::default(),
        activation_codec_policy: Default::default(),
        state,
        bind_addr: bind_addr.to_string(),
        input_activation_boundary: None,
        output_activation_boundary: None,
        selected_device: None,
        ctx_size: 512,
        lane_count: 4,
        n_batch: None,
        n_ubatch: None,
        flash_attn_type: skippy_protocol::FlashAttentionType::Auto,
        error: None,
        shutdown_generation: 1,
        compute_busy_nanos: 0,
        compute_operations: 0,
        compute_decode_tokens: 0,
        compute_verify_tokens: 0,
    }
}

fn test_stage_load_request() -> crate::inference::skippy::StageLoadRequest {
    crate::inference::skippy::StageLoadRequest {
        topology_id: "topology-a".to_string(),
        run_id: "run-a".to_string(),
        model_id: "model-a".to_string(),
        runtime_profile: Some(String::new()),
        backend: "skippy".to_string(),
        package_ref: "gguf:///model.gguf".to_string(),
        manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
        stage_id: "stage-1".to_string(),
        stage_index: 1,
        layer_start: 12,
        layer_end: 24,
        admission: crate::inference::skippy::test_stage_admission(12, 24),
        participant_set_hash: "participants".to_string(),
        topology_hash: "topology".to_string(),
        activation_codec: skippy_protocol::StageActivationCodec::default(),
        activation_codec_policy: Default::default(),
        topology_stages: vec![
            crate::inference::skippy::StageTopologyStageDescriptor {
                stage_id: "stage-0".to_string(),
                stage_index: 0,
                node_id: make_test_endpoint_id(0x60),
                layer_start: 0,
                layer_end: 12,
                bind_addr: "127.0.0.1:9000".to_string(),
            },
            crate::inference::skippy::StageTopologyStageDescriptor {
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                node_id: make_test_endpoint_id(0x80),
                layer_start: 12,
                layer_end: 24,
                bind_addr: "127.0.0.1:0".to_string(),
            },
        ],
        model_path: Some("/model.gguf".to_string()),
        source_model_bytes: Some(123_456_789),
        source_model_sha256: None,
        local_source_required: false,
        projector_path: None,
        projector_use_gpu: None,
        media_marker: None,
        image_min_tokens: None,
        image_max_tokens: None,
        batch_max_tokens: None,
        glm_dsa_policy: skippy_protocol::GlmDsaPolicy::Auto,
        generation_signal_window: None,
        selected_device: None,
        bind_addr: "127.0.0.1:0".to_string(),
        ctx_size: 512,
        lane_count: 4,
        continuous_batching: true,
        last_stage_decode_batch: None,
        n_batch: Some(128),
        n_ubatch: Some(64),
        n_gpu_layers: -1,
        mmap: None,
        mlock: false,
        cache_type_k: "f16".to_string(),
        cache_type_v: "f16".to_string(),
        flash_attn_type: skippy_protocol::FlashAttentionType::Auto,
        runtime_settings: crate::inference::skippy::StageLoadRuntimeSettings {
            repack: true,
            op_offload: Some(false),
            no_host_buffer: true,
            check_tensors: true,
            direct_io: true,
            main_gpu: Some(2),
            split_mode: skippy_protocol::SplitMode::Row,
            host_experts: skippy_protocol::HostExpertPolicy::default(),
            kv_offload: Some(false),
            kv_unified: Some(true),
            swa_full: Some(false),
            cache_idle_slots: Some(5),
            activation_codec_policy: Default::default(),
        },
        native_mtp_enabled: true,
        dflash: None,
        issue_receipts: false,
        shutdown_generation: 7,
        coordinator_term: 11,
        coordinator_id: Some(make_test_endpoint_id(0x70)),
        lease_until_unix_ms: 999_999,
        load_mode: skippy_protocol::LoadMode::RuntimeSlice,
        upstream: None,
        downstream: Some(crate::inference::skippy::StagePeerDescriptor {
            persistent_lane_marker: false,
            stage_id: "stage-2".to_string(),
            stage_index: 2,
            endpoint: "127.0.0.1:9002".to_string(),
            node_id: Some(make_test_endpoint_id(0x80)),
        }),
    }
}

#[tokio::test]
async fn persistent_lane_marker_requires_known_capable_peer() -> Result<()> {
    let node = Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    let peer_id = make_test_endpoint_id(0xD3);
    assert!(!node.stage_peer_supports_persistent_lane_marker(None).await);
    assert!(!node.stage_peer_supports_persistent_lane_marker(Some(peer_id)).await);
    let mut peer = make_test_peer(peer_id, Some(10), 8);
    peer.persistent_lane_marker_supported = false;
    node.state.lock().await.peers.insert(peer_id, peer.clone());
    assert!(!node.stage_peer_supports_persistent_lane_marker(Some(peer_id)).await);

    peer.persistent_lane_marker_supported = true;
    node.state.lock().await.peers.insert(peer_id, peer);

    assert!(node.stage_peer_supports_persistent_lane_marker(Some(peer_id)).await);
    assert!(node.stage_peer_supports_persistent_lane_marker(Some(node.id())).await);
    Ok(())
}

#[tokio::test]
async fn stage_control_bundle_gate_rejects_legacy_peer() -> Result<()> {
    let node = Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    let peer_id = make_test_endpoint_id(0xD2);
    let mut peer = make_test_peer(peer_id, Some(10), 8);
    peer.stage_protocol_generation_supported = false;
    node.state.lock().await.peers.insert(peer_id, peer);

    let error = node
        .ensure_current_stage_control_peer(peer_id)
        .await
        .expect_err("legacy peer must not reach stage-control execution");
    assert!(
        error
            .to_string()
            .contains(&format!(
                "does not advertise the required generation-{} control bundle",
                skippy_protocol::STAGE_PROTOCOL_GENERATION
            )),
        "unexpected error: {error:#}"
    );

    node.state
        .lock()
        .await
        .peers
        .get_mut(&peer_id)
        .expect("test peer must remain present")
        .stage_protocol_generation_supported = true;
    node.ensure_current_stage_control_peer(peer_id).await?;
    Ok(())
}

#[test]
fn stage_control_inventory_request_round_trips_proto() {
    let requester = make_test_endpoint_id(0x81);
    let digest = "a".repeat(64);
    let request = crate::inference::skippy::StageControlRequest::Inventory(
        crate::inference::skippy::StageInventoryRequest {
            model_id: "model-a".to_string(),
            runtime_profile: Some("strict-profile".to_string()),
            package_ref: format!("local-gguf://sha256/{digest}"),
            manifest_sha256: "b".repeat(64),
            expected_source_model_sha256: Some(digest.clone()),
            local_source_required: true,
        },
    );

    let frame = stage_control_request_to_proto(requester, request).unwrap();
    let decoded = stage_control_request_from_proto(frame).unwrap();

    let crate::inference::skippy::StageControlRequest::Inventory(inventory) = decoded else {
        panic!("expected inventory request");
    };
    assert_eq!(inventory.model_id, "model-a");
    assert_eq!(inventory.runtime_profile.as_deref(), Some("strict-profile"));
    assert_eq!(
        inventory.package_ref,
        format!("local-gguf://sha256/{digest}")
    );
    assert_eq!(inventory.manifest_sha256, "b".repeat(64));
    assert_eq!(
        inventory.expected_source_model_sha256.as_deref(),
        Some(digest.as_str())
    );
    assert!(inventory.local_source_required);
}

#[test]
fn strict_stage_status_never_exposes_worker_source_path() {
    let mut load = test_stage_load_request();
    load.local_source_required = true;
    load.package_ref = "gguf:///internal-only.gguf".to_string();
    load.model_path = Some("/worker/private/model.gguf".to_string());
    load.projector_path = Some("/coordinator/private/mmproj.gguf".to_string());

    let status = stage_status_from_load(&load, crate::inference::skippy::StageRuntimeState::Ready);

    assert_eq!(status.source_model_path, None);
    assert_eq!(status.projector_path, None);
}

#[test]
fn content_addressed_status_redacts_projector_at_wire_boundary() {
    let digest = "9".repeat(64);
    let mut load = test_stage_load_request();
    load.package_ref = format!("local-gguf://sha256/{digest}");
    load.source_model_sha256 = Some(digest);
    load.local_source_required = true;
    let mut status =
        stage_status_from_load(&load, crate::inference::skippy::StageRuntimeState::Ready);
    // Simulate a stale internal/older-peer status that still contains a local
    // projector path. Current wire conversion must fail closed.
    status.projector_path = Some("/worker/private/mmproj.gguf".to_string());

    let proto = stage_status_to_proto(status);
    let decoded = stage_status_from_proto(proto).expect("strict status should decode");
    assert!(decoded.projector_path.is_none());
}

#[test]
fn status_conversions_preserve_activation_codec_policy() {
    let node_id = make_test_endpoint_id(0x91);
    let mut load = test_stage_load_request();
    load.activation_codec_policy = skippy_protocol::StageActivationCodecPolicy::AutoLosslessV1;

    let status = stage_status_from_load(&load, crate::inference::skippy::StageRuntimeState::Ready);
    assert_eq!(status.activation_codec_policy, load.activation_codec_policy);
    let runtime = stage_runtime_status_from_snapshot(Some(node_id), status);
    assert_eq!(runtime.activation_codec_policy, load.activation_codec_policy);
    let snapshot = stage_snapshot_from_runtime_status(
        &runtime,
        crate::inference::skippy::StageRuntimeState::Ready,
        None,
    );
    assert_eq!(snapshot.activation_codec_policy, load.activation_codec_policy);
}

#[test]
fn status_conversions_preserve_the_compute_meter() {
    let node_id = make_test_endpoint_id(0x92);
    let load = test_stage_load_request();
    let mut status =
        stage_status_from_load(&load, crate::inference::skippy::StageRuntimeState::Ready);
    status.compute_busy_nanos = 9_000;
    status.compute_operations = 3;
    status.compute_decode_tokens = 40;
    status.compute_verify_tokens = 12;
    let runtime = stage_runtime_status_from_snapshot(Some(node_id), status);
    // a stage's last status, kept once it has stopped, keeps the count it reached
    let snapshot = stage_snapshot_from_runtime_status(
        &runtime,
        crate::inference::skippy::StageRuntimeState::Stopped,
        None,
    );
    assert_eq!(
        (
            snapshot.compute_busy_nanos,
            snapshot.compute_operations,
            snapshot.compute_decode_tokens,
            snapshot.compute_verify_tokens,
        ),
        (9_000, 3, 40, 12)
    );
}

#[test]
fn strict_local_load_uses_distinct_fail_closed_proto_command() {
    let requester = make_test_endpoint_id(0x85);
    let digest = "a".repeat(64);
    let mut load = test_stage_load_request();
    // The load must be issued by the coordinator identity it names (#2217).
    load.coordinator_id = Some(requester);
    load.package_ref = format!("local-gguf://sha256/{digest}");
    load.source_model_sha256 = Some(digest);
    load.local_source_required = true;
    load.model_path = None;
    load.projector_path = Some("/coordinator/private/mmproj.gguf".to_string());

    let frame = stage_control_request_to_proto(
        requester,
        crate::inference::skippy::StageControlRequest::LoadLocal(load),
    )
    .unwrap();
    assert!(matches!(
        frame.command,
        Some(skippy_protocol::proto::stage::stage_control_request::Command::LoadLocalStage(_))
    ));
    let decoded = stage_control_request_from_proto(frame).unwrap();
    let crate::inference::skippy::StageControlRequest::LoadLocal(decoded) = decoded else {
        panic!("expected strict local load request");
    };
    assert!(decoded.local_source_required);
    assert!(decoded.model_path.is_none());
    assert!(decoded.projector_path.is_none());
    assert_eq!(
        decoded.admission,
        crate::inference::skippy::test_stage_admission(12, 24)
    );
}

#[test]
fn local_load_command_strengthens_a_stale_fallback_domain_flag() {
    let requester = make_test_endpoint_id(0x8c);
    let digest = "f".repeat(64);
    let mut load = test_stage_load_request();
    // The load must be issued by the coordinator identity it names (#2217).
    load.coordinator_id = Some(requester);
    load.package_ref = format!("local-gguf://sha256/{digest}");
    load.source_model_sha256 = Some(digest);
    load.local_source_required = false;
    load.model_path = None;

    let frame = stage_control_request_to_proto(
        requester,
        crate::inference::skippy::StageControlRequest::LoadLocal(load),
    )
    .unwrap();
    let decoded = stage_control_request_from_proto(frame).unwrap();
    let crate::inference::skippy::StageControlRequest::LoadLocal(decoded) = decoded else {
        panic!("expected strict local load request");
    };

    assert!(decoded.local_source_required);
}

#[test]
fn strict_local_load_requires_the_load_local_domain_command() {
    let requester = make_test_endpoint_id(0x86);
    let digest = "b".repeat(64);
    let mut load = test_stage_load_request();
    load.package_ref = format!("local-gguf://sha256/{digest}");
    load.source_model_sha256 = Some(digest);
    load.local_source_required = true;

    let error = stage_control_request_to_proto(
        requester,
        crate::inference::skippy::StageControlRequest::Load(load),
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("fail-closed LoadLocal"));
}

#[test]
fn content_addressed_load_cannot_use_fallback_domain_command() {
    let requester = make_test_endpoint_id(0x89);
    let digest = "c".repeat(64);
    let mut load = test_stage_load_request();
    load.package_ref = format!("local-gguf://sha256/{digest}");
    load.source_model_sha256 = Some(digest);
    load.local_source_required = false;

    let error = stage_control_request_to_proto(
        requester,
        crate::inference::skippy::StageControlRequest::Load(load),
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("fail-closed LoadLocal"));
}

#[test]
fn unavailable_strict_local_load_never_exposes_worker_path() {
    let digest = "e".repeat(64);
    let mut load = test_stage_load_request();
    load.package_ref = format!("local-gguf://sha256/{digest}");
    load.source_model_sha256 = Some(digest.clone());
    load.local_source_required = true;
    load.model_path = Some("/worker/private/model.gguf".to_string());

    let response = stage_control_unavailable_response(
        crate::inference::skippy::StageControlRequest::LoadLocal(load),
    );
    let crate::inference::skippy::StageControlResponse::Ready(ready) = response else {
        panic!("expected unavailable ready response");
    };

    assert!(!ready.accepted);
    assert!(ready.status.source_model_path.is_none());
    assert_eq!(
        ready.status.source_model_sha256.as_deref(),
        Some(digest.as_str())
    );
}

#[test]
fn stage_control_inventory_response_round_trips_plain_gguf_source() {
    let response = crate::inference::skippy::StageControlResponse::Inventory(
        crate::inference::skippy::StageLayerInventory {
            model_id: "model-a".to_string(),
            package_ref: "gguf:///model.gguf".to_string(),
            manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
            layer_count: 32,
            ready_ranges: vec![crate::inference::skippy::LayerRange {
                layer_start: 0,
                layer_end: 16,
            }],
            available_ranges: vec![crate::inference::skippy::LayerRange {
                layer_start: 0,
                layer_end: 32,
            }],
            missing_ranges: Vec::new(),
            source_model_path: Some("/model.gguf".to_string()),
            source_model_bytes: Some(4_096),
            source_model_sha256: None,
            content_addressed_local_source: None,
            source_model_kind: crate::inference::skippy::SourceModelKind::PlainGguf,
        },
    );

    let decoded =
        stage_control_response_from_proto(stage_control_response_to_proto(response)).unwrap();

    let crate::inference::skippy::StageControlResponse::Inventory(inventory) = decoded else {
        panic!("expected inventory response");
    };
    assert_eq!(inventory.layer_count, 32);
    assert_eq!(
        inventory.source_model_kind,
        crate::inference::skippy::SourceModelKind::PlainGguf
    );
    assert!(inventory.source_model_path.is_none());
    assert_eq!(inventory.source_model_bytes, Some(4_096));
    assert_eq!(inventory.available_ranges[0].layer_start, 0);
    assert_eq!(inventory.available_ranges[0].layer_end, 32);
}

#[test]
fn stage_control_status_list_response_round_trips_all_statuses() {
    let first = stage_status_from_load(
        &test_stage_load_request(),
        crate::inference::skippy::StageRuntimeState::Ready,
    );
    let mut second = first.clone();
    second.stage_id = "stage-2".to_string();
    second.stage_index = 2;
    second.layer_start = 24;
    second.layer_end = 36;
    second.bind_addr = "127.0.0.1:51235".to_string();
    let response =
        crate::inference::skippy::StageControlResponse::Status(vec![first.clone(), second.clone()]);

    let decoded =
        stage_control_response_from_proto(stage_control_response_to_proto(response)).unwrap();

    let crate::inference::skippy::StageControlResponse::Status(statuses) = decoded else {
        panic!("expected status response");
    };
    assert_eq!(statuses.len(), 2);
    assert_eq!(statuses[0].stage_id, first.stage_id);
    assert_eq!(statuses[1].stage_id, second.stage_id);
    assert_eq!(statuses[1].bind_addr, "127.0.0.1:51235");
}

#[test]
fn empty_stage_control_status_list_response_round_trips_as_empty() {
    let response = crate::inference::skippy::StageControlResponse::Status(Vec::new());

    let decoded =
        stage_control_response_from_proto(stage_control_response_to_proto(response)).unwrap();

    let crate::inference::skippy::StageControlResponse::Status(statuses) = decoded else {
        panic!("expected status response");
    };
    assert!(statuses.is_empty());
}

#[tokio::test]
async fn locally_executing_status_excludes_peer_snapshots() -> Result<()> {
    let node = Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    let local_status = test_stage_status(
        node.id(),
        "stage-0",
        0,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    );
    let peer_id = make_test_endpoint_id(0x44);
    let peer_status = test_stage_status(
        peer_id,
        "stage-1",
        1,
        "127.0.0.1:51235",
        crate::inference::skippy::StageRuntimeState::Ready,
    );
    for status in [local_status, peer_status] {
        let node_id = status.node_id;
        node.record_stage_status(
            node_id,
            crate::mesh::stage_proto::stage_snapshot_from_runtime_status(
                &status,
                status.state,
                status.error.clone(),
            ),
        )
        .await;
    }

    let statuses = node
        .locally_executing_stage_statuses(&crate::inference::skippy::StageStatusFilter {
            topology_id: Some("topology-a".to_string()),
            run_id: Some("run-a".to_string()),
            stage_id: None,
        })
        .await;

    assert_eq!(statuses.len(), 1);
    assert_eq!(statuses[0].stage_id, "stage-0");
    assert_eq!(
        statuses[0].state,
        crate::inference::skippy::StageRuntimeState::Ready
    );
    Ok(())
}

#[test]
fn stage_status_updates_materialized_topology_endpoint() {
    let node_id = EndpointId::from(SecretKey::from_bytes(&[0x31; 32]).public());
    let mut state = StageTopologyState::default();
    state.record_topology(StageTopologyInstance {
        topology_id: "topology-a".to_string(),
        run_id: "run-a".to_string(),
        model_id: "model-a".to_string(),
        package_ref: "gguf:///model.gguf".to_string(),
        manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
        admissions: Default::default(),
        stages: vec![StageAssignment {
            stage_id: "stage-1".to_string(),
            stage_index: 1,
            node_id,
            layer_start: 12,
            layer_end: 24,
            endpoint: StageEndpoint {
                bind_addr: "127.0.0.1:0".to_string(),
            },
        }],
    });

    state.record_status(test_stage_status(
        node_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));

    let topology = state.topologies.values().next().unwrap();
    assert_eq!(topology.stages[0].endpoint.bind_addr, "127.0.0.1:51234");
}

#[test]
fn public_stage_topologies_hide_worker_only_load_fragments() {
    let node_id = EndpointId::from(SecretKey::from_bytes(&[0x32; 32]).public());
    let mut state = StageTopologyState::default();
    state.record_topology(StageTopologyInstance {
        topology_id: "topology-a".to_string(),
        run_id: "run-a".to_string(),
        model_id: "model-a".to_string(),
        package_ref: "gguf:///model.gguf".to_string(),
        manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
        admissions: Default::default(),
        stages: vec![StageAssignment {
            stage_id: "stage-1".to_string(),
            stage_index: 1,
            node_id,
            layer_start: 12,
            layer_end: 24,
            endpoint: StageEndpoint {
                bind_addr: "127.0.0.1:0".to_string(),
            },
        }],
    });
    state.record_status(test_stage_status(
        node_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));

    assert!(state.visible_topologies().is_empty());
    assert_eq!(state.runtime_statuses().len(), 1);
}

#[test]
fn full_stage_topology_remains_visible_after_status_updates() {
    let host_id = EndpointId::from(SecretKey::from_bytes(&[0x33; 32]).public());
    let worker_id = EndpointId::from(SecretKey::from_bytes(&[0x34; 32]).public());
    let mut state = StageTopologyState::default();
    state.record_topology(StageTopologyInstance {
        topology_id: "topology-a".to_string(),
        run_id: "run-a".to_string(),
        model_id: "model-a".to_string(),
        package_ref: "gguf:///model.gguf".to_string(),
        manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
        admissions: Default::default(),
        stages: vec![
            StageAssignment {
                stage_id: "stage-0".to_string(),
                stage_index: 0,
                node_id: host_id,
                layer_start: 0,
                layer_end: 12,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:50000".to_string(),
                },
            },
            StageAssignment {
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                node_id: worker_id,
                layer_start: 12,
                layer_end: 24,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:0".to_string(),
                },
            },
        ],
    });
    state.record_status(test_stage_status(
        worker_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));

    let visible = state.visible_topologies();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].stages[1].endpoint.bind_addr, "127.0.0.1:51234");
}

#[test]
fn active_stage_topology_replaces_previous_generation_for_model() {
    let host_id = EndpointId::from(SecretKey::from_bytes(&[0x36; 32]).public());
    let first_worker_id = EndpointId::from(SecretKey::from_bytes(&[0x37; 32]).public());
    let second_worker_id = EndpointId::from(SecretKey::from_bytes(&[0x38; 32]).public());
    let mut state = StageTopologyState::default();
    state.activate_topology(StageTopologyInstance {
        topology_id: "topology-a".to_string(),
        run_id: "run-a".to_string(),
        model_id: "model-a".to_string(),
        package_ref: "gguf:///model.gguf".to_string(),
        manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
        admissions: Default::default(),
        stages: vec![
            StageAssignment {
                stage_id: "stage-0".to_string(),
                stage_index: 0,
                node_id: host_id,
                layer_start: 0,
                layer_end: 12,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:50000".to_string(),
                },
            },
            StageAssignment {
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                node_id: first_worker_id,
                layer_start: 12,
                layer_end: 24,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:0".to_string(),
                },
            },
        ],
    });
    state.record_status(test_stage_status(
        first_worker_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));

    state.activate_topology(StageTopologyInstance {
        topology_id: "topology-b".to_string(),
        run_id: "run-b".to_string(),
        model_id: "model-a".to_string(),
        package_ref: "gguf:///model.gguf".to_string(),
        manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
        admissions: Default::default(),
        stages: vec![
            StageAssignment {
                stage_id: "stage-0".to_string(),
                stage_index: 0,
                node_id: host_id,
                layer_start: 0,
                layer_end: 8,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:50001".to_string(),
                },
            },
            StageAssignment {
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                node_id: second_worker_id,
                layer_start: 8,
                layer_end: 24,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:0".to_string(),
                },
            },
        ],
    });

    let visible = state.visible_topologies();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].topology_id, "topology-b");
    assert!(state.runtime_statuses().is_empty());
}

#[test]
fn stage_topology_withdraw_removes_active_topology_and_statuses() {
    let host_id = EndpointId::from(SecretKey::from_bytes(&[0x41; 32]).public());
    let worker_id = EndpointId::from(SecretKey::from_bytes(&[0x42; 32]).public());
    let mut state = StageTopologyState::default();
    state.activate_topology(StageTopologyInstance {
        topology_id: "topology-a".to_string(),
        run_id: "run-a".to_string(),
        model_id: "model-a".to_string(),
        package_ref: "gguf:///model.gguf".to_string(),
        manifest_sha256: "direct-gguf:1:model.gguf".to_string(),
        admissions: Default::default(),
        stages: vec![
            StageAssignment {
                stage_id: "stage-0".to_string(),
                stage_index: 0,
                node_id: host_id,
                layer_start: 0,
                layer_end: 12,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:50000".to_string(),
                },
            },
            StageAssignment {
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                node_id: worker_id,
                layer_start: 12,
                layer_end: 24,
                endpoint: StageEndpoint {
                    bind_addr: "127.0.0.1:0".to_string(),
                },
            },
        ],
    });
    state.record_status(test_stage_status(
        worker_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));

    assert_eq!(state.visible_topologies().len(), 1);
    assert_eq!(state.runtime_statuses().len(), 1);
    assert!(state.withdraw_topology("topology-a", "run-a"));
    assert!(state.visible_topologies().is_empty());
    assert!(state.runtime_statuses().is_empty());
    assert!(!state.withdraw_topology("topology-a", "run-a"));
}

/// A takeover: the new coordinator's claim fenced this node's old stage of
/// the model and never sent a load. The old `Ready` must not stay cached as
/// if the stage still ran; other models and other nodes keep theirs.
#[test]
fn an_accepted_claim_retires_the_fenced_local_statuses_of_its_model() {
    let local = EndpointId::from(SecretKey::from_bytes(&[0x41; 32]).public());
    let peer = EndpointId::from(SecretKey::from_bytes(&[0x42; 32]).public());
    let ready = crate::inference::skippy::StageRuntimeState::Ready;
    let mut state = StageTopologyState::default();
    let fenced = test_stage_status(local, "stage-1", 1, "127.0.0.1:51234", ready);
    let mut kept = test_stage_status(local, "stage-2", 2, "127.0.0.1:51235", ready);
    kept.run_id = "run-b".to_string();
    let mut other_model = test_stage_status(local, "stage-1", 1, "127.0.0.1:51236", ready);
    other_model.model_id = "model-b".to_string();
    other_model.topology_id = "topology-b".to_string();
    let remote = test_stage_status(peer, "stage-0", 0, "127.0.0.1:51237", ready);
    // The claim's own load may start before the fenced statuses are retired.
    let mut claimed = test_stage_status(local, "stage-1", 1, "127.0.0.1:51238", ready);
    claimed.run_id = "run-c".to_string();
    for status in [&fenced, &kept, &other_model, &remote, &claimed] {
        state.record_status(status.clone());
    }
    let running = std::collections::HashSet::from([stage_runtime_status_key(
        &kept.topology_id,
        &kept.run_id,
        &kept.stage_id,
    )]);

    let mut claim = identity_test_claim(peer, 2);
    claim.run_id = claimed.run_id.clone();
    state.retire_local_statuses(local, &claim, &running);

    let mut left: Vec<_> = state
        .runtime_statuses()
        .into_iter()
        .map(|status| (status.model_id, status.run_id, status.stage_id))
        .collect();
    left.sort();
    assert_eq!(
        left,
        [
            ("model-a".into(), "run-a".into(), "stage-0".into()),
            ("model-a".into(), "run-b".into(), "stage-2".into()),
            ("model-a".into(), "run-c".into(), "stage-1".into()),
            ("model-b".into(), "run-a".into(), "stage-1".into()),
        ]
    );
}

#[tokio::test]
async fn an_accepted_claim_retires_a_cached_ready_stage_the_loop_no_longer_runs() -> Result<()> {
    let node = Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(command) = rx.recv().await {
            match command {
                crate::inference::skippy::StageControlCommand::Execute { request, resp, .. } => {
                    assert!(matches!(
                        request,
                        crate::inference::skippy::StageControlRequest::Status(_)
                    ));
                    let _ = resp.send(Ok(crate::inference::skippy::StageControlResponse::Status(
                        Vec::new(),
                    )));
                }
                crate::inference::skippy::StageControlCommand::ValidateLoad { resp, .. } => {
                    let _ = resp.send(None);
                }
            }
        }
    });
    *node.stage_control_tx.lock().await = Some(tx);
    let ready = crate::inference::skippy::StageRuntimeState::Ready;
    let fenced = test_stage_status(node.id(), "stage-1", 1, "127.0.0.1:51234", ready);
    let mut other_model = test_stage_status(node.id(), "stage-1", 1, "127.0.0.1:51236", ready);
    other_model.model_id = "model-b".to_string();
    other_model.topology_id = "topology-b".to_string();
    for status in [&fenced, &other_model] {
        node.stage_topologies
            .lock()
            .await
            .record_status(status.clone());
    }

    let claim = crate::inference::skippy::StageCoordinatorClaim {
        model_id: "model-a".to_string(),
        package_ref: fenced.package_ref.clone().unwrap_or_default(),
        manifest_sha256: fenced.manifest_sha256.clone().unwrap_or_default(),
        topology_id: "topology-c".to_string(),
        run_id: "run-c".to_string(),
        coordinator_id: node.id().to_string(),
        coordinator_term: 2,
        participant_set_hash: "participants".to_string(),
        topology_hash: "topology".to_string(),
        lease_until_unix_ms: u64::MAX,
    };
    node.record_stage_control_response(
        &crate::inference::skippy::StageControlResponse::ClaimAccepted(
            crate::inference::skippy::StageCoordinatorClaimAck {
                accepted: true,
                claim,
                error: None,
            },
        ),
    )
    .await;

    let left: Vec<_> = node
        .stage_topologies
        .lock()
        .await
        .runtime_statuses()
        .into_iter()
        .map(|status| status.model_id)
        .collect();
    assert_eq!(left, ["model-b"]);
    Ok(())
}

#[test]
fn empty_stage_status_snapshots_are_ignored() {
    let node_id = EndpointId::from(SecretKey::from_bytes(&[0x39; 32]).public());
    let mut state = StageTopologyState::default();
    let mut status = test_stage_status(
        node_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    );
    status.topology_id.clear();
    status.run_id.clear();
    status.stage_id.clear();

    state.record_status(status);

    assert!(state.runtime_statuses().is_empty());
}

#[test]
fn active_stage_refresh_marks_missing_stage_failed() {
    let node_id = EndpointId::from(SecretKey::from_bytes(&[0x35; 32]).public());
    let mut state = StageTopologyState::default();
    state.record_status(test_stage_status(
        node_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));
    let cached = state.active_statuses().into_iter().next().unwrap();
    state.record_status(stage_runtime_status_from_snapshot(
        cached.node_id,
        stage_snapshot_from_runtime_status(
            &cached,
            crate::inference::skippy::StageRuntimeState::Failed,
            Some("stage status missing from runtime".to_string()),
        ),
    ));

    let status = state.runtime_statuses().into_iter().next().unwrap();
    assert_eq!(
        status.state,
        crate::inference::skippy::StageRuntimeState::Failed
    );
    assert_eq!(
        status.error.as_deref(),
        Some("stage status missing from runtime")
    );
}

#[test]
fn active_stage_missing_from_runtime_marks_cached_stage_failed() {
    let node_id = EndpointId::from(SecretKey::from_bytes(&[0x43; 32]).public());
    let mut state = StageTopologyState::default();
    state.record_status(test_stage_status(
        node_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));
    let cached = state.active_statuses().into_iter().next().unwrap();

    state.record_status_refresh_failure(
        &cached,
        crate::mesh::stage_transport::StageStatusRefreshFailure::MissingFromRuntime,
    );

    let status = state.runtime_statuses().into_iter().next().unwrap();
    assert_eq!(
        status.state,
        crate::inference::skippy::StageRuntimeState::Failed
    );
    assert_eq!(
        status.error.as_deref(),
        Some("stage status missing from runtime")
    );
}

#[test]
fn starting_stage_missing_from_runtime_is_retried() {
    let node_id = EndpointId::from(SecretKey::from_bytes(&[0x43; 32]).public());
    let mut state = StageTopologyState::default();
    state.record_status(test_stage_status(
        node_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Starting,
    ));
    let cached = state.active_statuses().into_iter().next().unwrap();

    state.record_status_refresh_failure(
        &cached,
        crate::mesh::stage_transport::StageStatusRefreshFailure::MissingFromRuntime,
    );

    let status = state.runtime_statuses().into_iter().next().unwrap();
    assert_eq!(
        status.state,
        crate::inference::skippy::StageRuntimeState::Starting
    );
    assert_eq!(status.error, None);
}

#[test]
fn active_stage_refresh_timeout_retains_cached_stage_status() {
    // A transient refresh failure (timeout / unreachable peer) must retain the
    // last-known Ready status rather than tearing down a healthy split on a
    // momentary blip.
    let node_id = EndpointId::from(SecretKey::from_bytes(&[0x43; 32]).public());
    let mut state = StageTopologyState::default();
    state.record_status(test_stage_status(
        node_id,
        "stage-1",
        1,
        "127.0.0.1:51234",
        crate::inference::skippy::StageRuntimeState::Ready,
    ));
    let cached = state.active_statuses().into_iter().next().unwrap();

    state.record_status_refresh_failure(
        &cached,
        crate::mesh::stage_transport::StageStatusRefreshFailure::Transient,
    );

    let status = state.runtime_statuses().into_iter().next().unwrap();
    assert_eq!(
        status.state,
        crate::inference::skippy::StageRuntimeState::Ready
    );
    assert_eq!(status.error, None);
}

#[tokio::test]
async fn refreshing_stage_statuses_reports_failed_remote_stages_and_keeps_cached_status()
-> Result<()> {
    // A restarted peer refuses a status query for a topology it no longer
    // knows. The refresh retains the cached Ready status, and reports the
    // failed stage so the coordinator can count that node unavailable.
    let node = Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0x44; 32]).public());
    node.stage_topologies
        .lock()
        .await
        .record_status(test_stage_status(
            peer_id,
            "stage-1",
            1,
            "127.0.0.1:51234",
            crate::inference::skippy::StageRuntimeState::Ready,
        ));
    node.stage_topologies
        .lock()
        .await
        .record_status(test_stage_status(
            node.id(),
            "stage-0",
            0,
            "127.0.0.1:51233",
            crate::inference::skippy::StageRuntimeState::Ready,
        ));

    let failed = node
        .refresh_stage_runtime_statuses(std::time::Duration::from_millis(500))
        .await;
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].node_id, Some(peer_id));
    assert_eq!(failed[0].stage_id, "stage-1");

    let remote_status = node
        .stage_runtime_statuses()
        .await
        .into_iter()
        .find(|status| status.node_id == Some(peer_id))
        .unwrap();
    assert_eq!(
        remote_status.state,
        crate::inference::skippy::StageRuntimeState::Ready
    );
    Ok(())
}

#[test]
fn passive_streams_are_gated_when_trust_policy_enforces_ownership() {
    // With an enforcing trust policy, only gossip bypasses the quarantine
    // gate. A leaked invite token must not be a bearer credential for
    // inference: a caller rejected by the trust gate (UntrustedOwner) must
    // not be able to route requests via the passive paths.
    for policy in [TrustPolicy::RequireOwned, TrustPolicy::Allowlist] {
        assert!(
            stream_allowed_before_admission(STREAM_GOSSIP, policy),
            "gossip must always be allowed ({policy:?}) — it is the admission path"
        );
        assert!(
            !stream_allowed_before_admission(STREAM_TUNNEL_HTTP, policy),
            "HTTP tunnel must be gated under {policy:?} — otherwise a leaked token serves inference"
        );
        assert!(
            !stream_allowed_before_admission(STREAM_ROUTE_REQUEST, policy),
            "route request must be gated under {policy:?}"
        );
        assert!(
            !stream_allowed_before_admission(STREAM_TUNNEL, policy),
            "raw tunnel must stay gated under {policy:?}"
        );
    }

    // Non-enforcing policies keep passive paths open. PreferOwned is advisory:
    // it warns about unattributed peers but does not reject them.
    for policy in [TrustPolicy::Off, TrustPolicy::PreferOwned] {
        assert!(stream_allowed_before_admission(STREAM_TUNNEL_HTTP, policy));
        assert!(stream_allowed_before_admission(
            STREAM_ROUTE_REQUEST,
            policy
        ));
    }
}

#[tokio::test]
async fn peer_load_without_downloads_is_refused_before_execution() -> Result<()> {
    let node = Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let executed_by_loop = Arc::clone(&executed);
    tokio::spawn(async move {
        while let Some(command) = rx.recv().await {
            match command {
                crate::inference::skippy::StageControlCommand::ValidateLoad { resp, .. } => {
                    let _ = resp.send(None);
                }
                crate::inference::skippy::StageControlCommand::Execute { .. } => {
                    executed_by_loop.store(true, std::sync::atomic::Ordering::SeqCst);
                }
            }
        }
    });
    let mut load = test_stage_load_request();
    load.model_path = Some("/nonexistent/peer-requested.gguf".to_string());
    let mut request = crate::inference::skippy::StageControlRequest::Load(load);

    let error = node
        .resolve_stage_control_request(
            Some(&tx),
            &mut request,
            crate::inference::skippy::StageSourceFetch::LocalOnly,
        )
        .await
        .expect_err("a peer load with no local source must be refused");

    let message = format!("{error:#}");
    assert!(
        message.contains("model model-a is not on local disk"),
        "{message}"
    );
    assert!(message.contains("refuses peer model downloads"), "{message}");
    assert!(!executed.load(std::sync::atomic::Ordering::SeqCst));
    Ok(())
}
