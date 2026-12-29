use super::*;

/// Proves owner-attestation fields survive a local-to-proto-to-local
/// announcement round trip unchanged.
#[test]
fn owner_fields_roundtrip_through_proto_announcement() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xAB; 32]).public());
    let ann = super::super::PeerAnnouncement {
        peer_rtt_ms: Default::default(),
        addr: iroh::EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        role: super::super::NodeRole::Worker,
        first_joined_mesh_ts: None,
        models: vec![],
        vram_bytes: 0,
        model_source: None,
        serving_models: vec![],
        hosted_models: None,
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec![],
        version: None,
        model_demand: HashMap::new(),
        mesh_id: None,
        mesh_policy_hash: None,
        gpu_name: None,
        hostname: None,
        is_soc: None,
        gpu_vram: None,
        gpu_reserved_bytes: None,
        memory: None,
        gpu_mem_bandwidth_gbps: None,
        gpu_compute_tflops_fp32: None,
        gpu_compute_tflops_fp16: None,
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![],
        owner_attestation: Some(crate::crypto::SignedNodeOwnership {
            claim: crate::crypto::NodeOwnershipClaim {
                version: 1,
                cert_id: "cert-123".to_string(),
                owner_id: "owner-abc".to_string(),
                owner_sign_public_key: "11".repeat(32),
                node_endpoint_id: "22".repeat(32),
                issued_at_unix_ms: 10,
                expires_at_unix_ms: 20,
                node_label: Some("studio".to_string()),
                hostname_hint: Some("worker-01".to_string()),
            },
            signature: "33".repeat(64),
        }),
        genesis_policy: None,
        release_attestation: None,
        direct_admission_proof: None,
        artifact_transfer_supported: true,
        stage_protocol_generation_supported: true,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: true,
        local_gguf_content_id_supported: true,
        decode_batch_policy_supported: true,
        plugin_origin_signature_supported: true,
        private_routing_supported: true,
        persistent_lane_marker_supported: true,
        refuses_peer_model_downloads: false,
        advertised_model_throughput: vec![],
        cache_affinity: None,
        latency_ms: None,
        latency_source: None,
        latency_age_ms: None,
        latency_observer_id: None,
        inference_admission_state: None,
        claimed_log_head: None,
    };
    let proto_pa = local_ann_to_proto_ann(&ann);
    assert!(proto_pa.subprotocols.iter().any(|subprotocol| {
        subprotocol.name == "plugin-mesh"
            && subprotocol.major == 1
            && subprotocol
                .features
                .iter()
                .any(|feature| feature == "plugin-origin-signature")
    }));
    let skippy = proto_pa
        .subprotocols
        .iter()
        .find(|subprotocol| subprotocol.name == skippy_protocol::STAGE_SUBPROTOCOL_NAME)
        .expect("skippy-stage subprotocol should be advertised");
    assert_eq!(skippy.major, skippy_protocol::STAGE_SUBPROTOCOL_MAJOR);
    assert!(
        skippy
            .features
            .iter()
            .any(|feature| feature == "persistent-lane-marker")
    );
    assert!(
        skippy
            .features
            .iter()
            .any(|feature| feature == skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_ARTIFACT_TRANSFER)
    );
    assert!(
        skippy
            .features
            .iter()
            .any(|feature| feature == skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST)
    );
    assert!(
        skippy
            .features
            .iter()
            .any(|feature| feature == skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_GENERATION)
    );
    assert_eq!(
        proto_pa
            .owner_attestation
            .as_ref()
            .map(|att| att.owner_id.as_str()),
        Some("owner-abc")
    );

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert!(roundtripped.artifact_transfer_supported);
    assert!(roundtripped.stage_status_list_supported);
    assert!(roundtripped.stage_protocol_generation_supported);
    assert!(roundtripped.plugin_origin_signature_supported);
    assert!(roundtripped.private_routing_supported);
    assert!(roundtripped.persistent_lane_marker_supported);
    let mut legacy = proto_pa.clone();
    for subprotocol in &mut legacy.subprotocols {
        subprotocol.features.retain(|feature| {
            feature != "plugin-origin-signature" && feature != "persistent-lane-marker"
        });
    }
    assert!(
        !proto_ann_to_local(&legacy)
            .unwrap()
            .1
            .plugin_origin_signature_supported
    );
    assert!(
        !proto_ann_to_local(&legacy)
            .unwrap()
            .1
            .persistent_lane_marker_supported
    );
    let roundtripped = roundtripped
        .owner_attestation
        .expect("owner attestation must round-trip");
    assert_eq!(roundtripped.claim.owner_id, "owner-abc");
    assert_eq!(roundtripped.claim.cert_id, "cert-123");
    assert_eq!(roundtripped.claim.node_label.as_deref(), Some("studio"));
}

#[test]
fn mixed_version_peer_ignores_missing_release_attestation() {
    let proto = crate::proto::node::PeerAnnouncement {
        endpoint_id: vec![1; 32],
        role: crate::proto::node::NodeRole::Worker as i32,
        version: Some("0.66.0".into()),
        ..Default::default()
    };

    let (_addr, ann) = proto_ann_to_local(&proto).expect("announcement should decode");
    assert!(ann.release_attestation.is_none());

    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xBC; 32]).public());
    let peer = crate::mesh::PeerInfo::from_announcement(
        peer_id,
        iroh::EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        &ann,
        crate::crypto::OwnershipSummary::default(),
    );
    assert_eq!(
        peer.release_attestation_summary.status,
        crate::ReleaseAttestationStatus::Missing
    );
    assert!(!peer.release_attestation_summary.verified);
}

/// Proves advertised model-throughput hints survive a local-to-proto-to-local
/// announcement round trip unchanged, measurement time and window included:
/// a relay re-encodes the hint this way and must not make it younger.
#[test]
fn advertised_model_throughput_roundtrips_through_proto_announcement() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xAC; 32]).public());
    let expected_hints = vec![crate::network::metrics::ModelThroughputHint {
        model_name: "qwen".to_string(),
        avg_tokens_per_second_milli: 42_000,
        throughput_samples: 7,
        measurement: Some(crate::network::metrics::ThroughputMeasurement {
            observed_at_unix_ms: 1_800_000_000_000,
            window_ms: 900_000,
            kind: crate::network::metrics::ThroughputMeasurementKind::EndToEndAttempt,
        }),
        prefill: None,
    }];
    let salt = [0xC3; mesh_llm_routing::cache_inventory::CACHE_AFFINITY_SALT_BYTES];
    let prefix_hash = 0xfeed_beef;
    let ann = super::super::PeerAnnouncement {
        peer_rtt_ms: Default::default(),
        addr: iroh::EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        role: super::super::NodeRole::Host { http_port: 9337 },
        first_joined_mesh_ts: None,
        models: vec![],
        vram_bytes: 0,
        model_source: None,
        serving_models: vec!["qwen".to_string()],
        hosted_models: Some(vec!["qwen".to_string()]),
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec![],
        version: None,
        model_demand: HashMap::new(),
        mesh_id: None,
        mesh_policy_hash: None,
        gpu_name: None,
        hostname: None,
        is_soc: None,
        gpu_vram: None,
        gpu_reserved_bytes: None,
        memory: None,
        gpu_mem_bandwidth_gbps: None,
        gpu_compute_tflops_fp32: None,
        gpu_compute_tflops_fp16: None,
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![],
        owner_attestation: None,
        genesis_policy: None,
        release_attestation: None,
        direct_admission_proof: None,
        artifact_transfer_supported: false,
        stage_protocol_generation_supported: false,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: false,
        local_gguf_content_id_supported: false,
        decode_batch_policy_supported: false,
        plugin_origin_signature_supported: false,
        private_routing_supported: false,
        persistent_lane_marker_supported: false,
        refuses_peer_model_downloads: false,
        advertised_model_throughput: vec![
            expected_hints[0].clone(),
            crate::network::metrics::ModelThroughputHint {
                model_name: "ghost".to_string(),
                avg_tokens_per_second_milli: 250_000,
                throughput_samples: 99,
                measurement: None,
                prefill: None,
            },
        ],
        cache_affinity: Some(
            mesh_llm_routing::cache_inventory::CacheAffinityAdvertisement {
                salt,
                epoch: 7,
                generated_at_unix_ms: crate::mesh::current_time_unix_ms(),
                ttl_ms: 10_000,
                entries: vec![
                    mesh_llm_routing::cache_inventory::CacheAffinityEntry {
                        model: "qwen".to_string(),
                        prefix_digest: mesh_llm_routing::cache_inventory::prefix_digest(
                            &salt,
                            "qwen",
                            prefix_hash,
                        ),
                        matched_tokens: 512,
                        suffix_prefill_tokens: 24,
                        tier: mesh_llm_routing::cache_inventory::CacheTier::L1,
                        restore_micros: 25,
                        queue_delay_micros: 50,
                        prefill_micros_per_token: 750,
                    },
                    mesh_llm_routing::cache_inventory::CacheAffinityEntry {
                        model: "ghost".to_string(),
                        prefix_digest: [0xEE; 16],
                        matched_tokens: 999,
                        suffix_prefill_tokens: 0,
                        tier: mesh_llm_routing::cache_inventory::CacheTier::L1,
                        restore_micros: 0,
                        queue_delay_micros: 0,
                        prefill_micros_per_token: 0,
                    },
                ],
            },
        ),
        latency_ms: None,
        latency_source: None,
        latency_age_ms: None,
        latency_observer_id: None,
        inference_admission_state: None,
        claimed_log_head: None,
    };

    let mut proto_pa = local_ann_to_proto_ann(&ann);
    assert_eq!(proto_pa.advertised_model_throughput.len(), 1);
    assert_eq!(
        proto_pa
            .cache_affinity
            .as_ref()
            .expect("cache evidence")
            .entries
            .len(),
        1,
        "evidence for non-routable models must be removed"
    );
    assert_eq!(proto_pa.advertised_model_throughput[0].model_name, "qwen");
    assert_eq!(
        proto_pa.advertised_model_throughput[0].avg_tokens_per_second_milli,
        42_000
    );
    assert_eq!(
        proto_pa.advertised_model_throughput[0].throughput_samples,
        7
    );
    assert_eq!(
        (
            proto_pa.advertised_model_throughput[0].observed_at_unix_ms,
            proto_pa.advertised_model_throughput[0].window_ms,
            proto_pa.advertised_model_throughput[0].kind,
        ),
        (
            Some(1_800_000_000_000),
            Some(900_000),
            Some(crate::proto::node::ThroughputMeasurementKind::EndToEndAttempt as i32),
        )
    );
    proto_pa
        .advertised_model_throughput
        .push(crate::proto::node::AdvertisedModelThroughput {
            model_name: "ghost".to_string(),
            avg_tokens_per_second_milli: 250_000,
            throughput_samples: 99,
            ..Default::default()
        });

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.advertised_model_throughput, expected_hints);
    assert_eq!(
        roundtripped
            .cache_affinity
            .as_ref()
            .and_then(|advertisement| advertisement.probe(
                "qwen",
                prefix_hash,
                crate::mesh::current_time_unix_ms(),
            ))
            .map(|entry| (
                entry.matched_tokens,
                entry.restore_micros,
                entry.queue_delay_micros,
                entry.prefill_micros_per_token,
            )),
        Some((512, 25, 50, 750))
    );
}

#[test]
fn malformed_cache_affinity_is_dropped_at_the_gossip_boundary() {
    let proto = crate::proto::node::PeerAnnouncement {
        endpoint_id: SecretKey::from_bytes(&[0xAE; 32])
            .public()
            .as_bytes()
            .to_vec(),
        role: crate::proto::node::NodeRole::Host as i32,
        serving_models: vec!["qwen".to_string()],
        hosted_models: vec!["qwen".to_string()],
        hosted_models_known: Some(true),
        cache_affinity: Some(crate::proto::node::CacheAffinityAdvertisement {
            salt: vec![1; 31],
            epoch: 1,
            generated_at_unix_ms: crate::mesh::current_time_unix_ms(),
            ttl_ms: 10_000,
            entries: Vec::new(),
        }),
        ..Default::default()
    };

    let (_, announcement) = proto_ann_to_local(&proto).expect("peer announcement");
    assert!(announcement.cache_affinity.is_none());
}

#[test]
fn stale_and_far_future_cache_affinity_are_dropped_at_ingest() {
    use mesh_llm_routing::cache_inventory::CACHE_AFFINITY_MAX_FUTURE_SKEW_MS;

    let now = crate::mesh::current_time_unix_ms();
    let mut proto = crate::proto::node::PeerAnnouncement {
        endpoint_id: SecretKey::from_bytes(&[0xAF; 32])
            .public()
            .as_bytes()
            .to_vec(),
        role: crate::proto::node::NodeRole::Host as i32,
        serving_models: vec!["qwen".to_string()],
        hosted_models: vec!["qwen".to_string()],
        hosted_models_known: Some(true),
        cache_affinity: Some(crate::proto::node::CacheAffinityAdvertisement {
            salt: vec![1; 32],
            epoch: 1,
            generated_at_unix_ms: now.saturating_sub(10_001),
            ttl_ms: 10_000,
            entries: Vec::new(),
        }),
        ..Default::default()
    };

    let (_, stale) = proto_ann_to_local(&proto).expect("stale peer announcement");
    assert!(stale.cache_affinity.is_none());

    proto
        .cache_affinity
        .as_mut()
        .expect("cache advertisement")
        .generated_at_unix_ms = now
        .saturating_add(CACHE_AFFINITY_MAX_FUTURE_SKEW_MS)
        // Keep the fixture well beyond the boundary even if this test is
        // descheduled between capturing `now` and decoding the announcement.
        .saturating_add(60_000);
    let (_, future) = proto_ann_to_local(&proto).expect("future peer announcement");
    assert!(future.cache_affinity.is_none());
}

/// Proves the inference-admission-state field survives a
/// local-to-proto-to-local announcement round trip unchanged.
#[test]
fn inference_admission_state_roundtrips_through_proto_announcement() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xAD; 32]).public());
    let expected_state = crate::proto::node::InferenceAdmissionState::RemotePaused;
    let ann = super::super::PeerAnnouncement {
        peer_rtt_ms: Default::default(),
        addr: iroh::EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        role: super::super::NodeRole::Host { http_port: 9337 },
        first_joined_mesh_ts: None,
        models: vec![],
        vram_bytes: 0,
        model_source: None,
        serving_models: vec!["qwen".to_string()],
        hosted_models: Some(vec!["qwen".to_string()]),
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec![],
        version: None,
        model_demand: HashMap::new(),
        mesh_id: None,
        mesh_policy_hash: None,
        gpu_name: None,
        hostname: None,
        is_soc: None,
        gpu_vram: None,
        gpu_reserved_bytes: None,
        memory: None,
        gpu_mem_bandwidth_gbps: None,
        gpu_compute_tflops_fp32: None,
        gpu_compute_tflops_fp16: None,
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![],
        owner_attestation: None,
        genesis_policy: None,
        release_attestation: None,
        direct_admission_proof: None,
        artifact_transfer_supported: false,
        stage_protocol_generation_supported: false,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: false,
        local_gguf_content_id_supported: false,
        decode_batch_policy_supported: false,
        plugin_origin_signature_supported: false,
        private_routing_supported: false,
        persistent_lane_marker_supported: false,
        refuses_peer_model_downloads: false,
        advertised_model_throughput: vec![],
        cache_affinity: None,
        latency_ms: None,
        latency_source: None,
        latency_age_ms: None,
        latency_observer_id: None,
        inference_admission_state: Some(expected_state),
        claimed_log_head: None,
    };

    let proto_pa = local_ann_to_proto_ann(&ann);
    assert_eq!(
        proto_pa.inference_admission_state,
        Some(expected_state as i32)
    );

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.inference_admission_state, Some(expected_state));
}

#[test]
fn proto_announcement_without_current_stage_generation_is_not_stage_compatible() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xCD; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: crate::proto::node::NodeRole::Worker as i32,
        subprotocols: vec![crate::proto::node::MeshSubprotocol {
            name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
            major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
            features: vec![
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL.to_string(),
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST.to_string(),
            ],
        }],
        ..Default::default()
    };

    let (_, ann) = proto_ann_to_local(&proto_pa).expect("proto announcement should decode");

    assert!(!ann.stage_protocol_generation_supported);
    assert!(ann.stage_status_list_supported);
}

/// Missing current-generation capabilities prevent stage compatibility.
#[test]
fn proto_announcement_without_required_generation_bundle_is_not_stage_compatible() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD0; 32]).public());
    for missing in [
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_GENERATION,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST,
        skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1,
    ] {
        let features = [
            skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL,
            skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_GENERATION,
            skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST,
            skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1,
        ]
        .into_iter()
        .filter(|feature| *feature != missing)
        .map(str::to_string)
        .collect();
        let proto_pa = crate::proto::node::PeerAnnouncement {
            endpoint_id: peer_id.as_bytes().to_vec(),
            role: crate::proto::node::NodeRole::Worker as i32,
            subprotocols: vec![crate::proto::node::MeshSubprotocol {
                name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
                major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
                features,
            }],
            ..Default::default()
        };

        let (_, ann) = proto_ann_to_local(&proto_pa).expect("proto announcement should decode");
        assert!(
            !ann.stage_protocol_generation_supported,
            "missing {missing} must reject the current generation bundle"
        );
    }
}

/// A peer that advertises the previous generation's full bundle is not
/// admitted to split planning.
#[test]
fn proto_announcement_with_the_previous_generation_bundle_is_not_stage_compatible() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD2; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: crate::proto::node::NodeRole::Worker as i32,
        subprotocols: vec![crate::proto::node::MeshSubprotocol {
            name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
            major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
            features: [
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL,
                "stage-generation-17",
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST,
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1,
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
        }],
        ..Default::default()
    };

    let (_, ann) = proto_ann_to_local(&proto_pa).expect("proto announcement should decode");

    assert!(!ann.stage_protocol_generation_supported);
    assert!(ann.stage_protocol_v17_supported);

    // An unsigned relay keeps the previous generation's complete bundle even
    // when the peer is only known transitively. Local scheduling still needs V18.
    let mut peer = crate::mesh::PeerInfo::from_announcement(
        peer_id,
        ann.addr.clone(),
        &ann,
        Default::default(),
    );
    peer.local_gguf_content_id_supported = false;
    let rebroadcast = mesh_llm_membership::announcements::announcement_from_peer(&peer);
    let relay_id = SecretKey::from_bytes(&[0xD3; 32]).public();
    let frame = build_gossip_frame(&[rebroadcast], relay_id);
    let (_, relayed) = proto_ann_to_local(&frame.peers[0]).unwrap();
    assert!(relayed.stage_protocol_v17_supported);
    assert!(!relayed.stage_protocol_generation_supported);
}

/// Partial duplicate descriptors cannot combine into a valid capability bundle.
#[test]
fn partial_duplicate_stage_records_do_not_form_a_generation_bundle() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD1; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: crate::proto::node::NodeRole::Worker as i32,
        subprotocols: vec![
            crate::proto::node::MeshSubprotocol {
                name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
                major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
                features: vec![
                    skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL.to_string(),
                    skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_GENERATION.to_string(),
                ],
            },
            crate::proto::node::MeshSubprotocol {
                name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
                major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
                features: vec![
                    skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST.to_string(),
                    skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1.to_string(),
                ],
            },
        ],
        ..Default::default()
    };

    let (_, ann) = proto_ann_to_local(&proto_pa).expect("proto announcement should decode");

    assert!(!ann.stage_protocol_generation_supported);
}

#[test]
fn legacy_stage_announcement_does_not_gain_local_gguf_content_id_support() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xCF; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: crate::proto::node::NodeRole::Worker as i32,
        subprotocols: vec![crate::proto::node::MeshSubprotocol {
            name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
            major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
            features: vec![
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL.to_string(),
                // Frozen legacy wire token: the current protocol intentionally
                // exports only its V7 capability.
                "stage-generation-5".to_string(),
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STATUS_LIST.to_string(),
            ],
        }],
        ..Default::default()
    };

    let (_, ann) = proto_ann_to_local(&proto_pa).expect("legacy announcement should decode");
    assert!(!ann.local_gguf_content_id_supported);

    let reencoded = local_ann_to_proto_ann(&ann);
    let stage = reencoded
        .subprotocols
        .iter()
        .find(|subprotocol| subprotocol.name == skippy_protocol::STAGE_SUBPROTOCOL_NAME)
        .expect("stage subprotocol should survive bridge re-encoding");
    assert!(!stage.features.iter().any(|feature| {
        feature == skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1
    }));
}

#[test]
fn local_gguf_content_id_support_roundtrips_through_announcement_bridge() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD0; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: crate::proto::node::NodeRole::Worker as i32,
        subprotocols: vec![crate::proto::node::MeshSubprotocol {
            name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
            major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
            features: vec![
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL.to_string(),
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1.to_string(),
            ],
        }],
        ..Default::default()
    };

    let (_, ann) = proto_ann_to_local(&proto_pa).expect("capability announcement should decode");
    assert!(ann.local_gguf_content_id_supported);

    let reencoded = local_ann_to_proto_ann(&ann);
    let stage = reencoded
        .subprotocols
        .iter()
        .find(|subprotocol| subprotocol.name == skippy_protocol::STAGE_SUBPROTOCOL_NAME)
        .expect("stage subprotocol should survive bridge re-encoding");
    assert_eq!(
        stage
            .features
            .iter()
            .filter(|feature| {
                feature.as_str()
                    == skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_LOCAL_GGUF_CONTENT_ID_V1
            })
            .count(),
        1
    );

    let (_, roundtripped) =
        proto_ann_to_local(&reencoded).expect("re-encoded capability should decode");
    assert!(roundtripped.local_gguf_content_id_supported);
}

#[test]
fn unknown_stage_feature_does_not_enable_local_gguf_content_id_support() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD1; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: crate::proto::node::NodeRole::Worker as i32,
        subprotocols: vec![crate::proto::node::MeshSubprotocol {
            name: skippy_protocol::STAGE_SUBPROTOCOL_NAME.to_string(),
            major: skippy_protocol::STAGE_SUBPROTOCOL_MAJOR,
            features: vec![
                skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_STAGE_CONTROL.to_string(),
                "local-gguf-content-id-v999".to_string(),
            ],
        }],
        ..Default::default()
    };

    let (_, ann) = proto_ann_to_local(&proto_pa).expect("unknown feature should be ignored");
    assert!(!ann.local_gguf_content_id_supported);
}

/// Proves GPU bandwidth and TFLOPS fields survive a local-to-proto-to-local
/// announcement round trip unchanged.
#[test]
fn test_proto_round_trip_with_bandwidth_and_tflops() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xBC; 32]).public());
    let ann = super::super::PeerAnnouncement {
        peer_rtt_ms: Default::default(),
        addr: EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        role: super::super::NodeRole::Host { http_port: 3131 },
        first_joined_mesh_ts: None,
        models: vec!["Qwen".to_string()],
        vram_bytes: 48_000_000_000,
        model_source: Some("Qwen.gguf".to_string()),
        serving_models: vec!["Qwen".to_string()],
        hosted_models: Some(vec!["Qwen".to_string()]),
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec!["Qwen/Qwen3-Coder-Next-GGUF@main:Q4_K_M".to_string()],
        version: Some("0.52.0".to_string()),
        model_demand: HashMap::new(),
        mesh_id: Some("mesh-proto-roundtrip".to_string()),
        mesh_policy_hash: None,
        gpu_name: Some("NVIDIA A100".to_string()),
        hostname: Some("worker-01".to_string()),
        is_soc: Some(false),
        gpu_vram: Some("51539607552".to_string()),
        gpu_reserved_bytes: Some("1073741824".to_string()),
        memory: None,
        gpu_mem_bandwidth_gbps: Some(mesh_llm_membership::peer_state::AdvertisedGpuBandwidth {
            csv: "1948.70".to_string(),
            measured_at_unix_secs: Some(1_700_000_000),
        }),
        gpu_compute_tflops_fp32: Some("19.50".to_string()),
        gpu_compute_tflops_fp16: Some("312.00".to_string()),
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![],
        owner_attestation: None,
        genesis_policy: None,
        release_attestation: None,
        direct_admission_proof: None,
        artifact_transfer_supported: true,
        stage_protocol_generation_supported: true,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: true,
        local_gguf_content_id_supported: true,
        decode_batch_policy_supported: true,
        plugin_origin_signature_supported: false,
        private_routing_supported: false,
        persistent_lane_marker_supported: false,
        refuses_peer_model_downloads: false,
        advertised_model_throughput: vec![],
        cache_affinity: None,
        latency_ms: None,
        latency_source: None,
        latency_age_ms: None,
        latency_observer_id: None,
        inference_admission_state: None,
        claimed_log_head: None,
    };

    let proto_pa = local_ann_to_proto_ann(&ann);
    let hardware = proto_pa
        .hardware
        .as_ref()
        .expect("hardware info must be present");
    assert_eq!(hardware.hostname.as_deref(), Some("worker-01"));
    assert_eq!(hardware.is_soc, Some(false));
    assert_eq!(hardware.gpus.len(), 1);
    assert_eq!(hardware.gpus[0].name.as_deref(), Some("NVIDIA A100"));
    assert_eq!(hardware.gpus[0].vram_bytes.as_deref(), Some("51539607552"));
    assert_eq!(
        hardware.gpus[0].reserved_bytes.as_deref(),
        Some("1073741824")
    );
    assert_eq!(
        hardware.gpus[0].mem_bandwidth_gbps.as_deref(),
        Some("1948.70")
    );
    assert_eq!(
        hardware.gpus[0].compute_tflops_fp32.as_deref(),
        Some("19.50")
    );
    assert_eq!(
        hardware.gpus[0].compute_tflops_fp16.as_deref(),
        Some("312.00")
    );

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(
        roundtripped.gpu_reserved_bytes.as_deref(),
        Some("1073741824")
    );
    assert_eq!(
        roundtripped.gpu_mem_bandwidth_gbps,
        Some(mesh_llm_membership::peer_state::AdvertisedGpuBandwidth {
            csv: "1948.70".to_string(),
            measured_at_unix_secs: Some(1_700_000_000),
        })
    );
    assert_eq!(
        roundtripped.gpu_compute_tflops_fp32.as_deref(),
        Some("19.50")
    );
    assert_eq!(
        roundtripped.gpu_compute_tflops_fp16.as_deref(),
        Some("312.00")
    );
    assert_eq!(
        roundtripped.explicit_model_interests,
        vec!["Qwen/Qwen3-Coder-Next-GGUF@main:Q4_K_M".to_string()]
    );
}

#[test]
fn test_proto_backward_compat_missing_tflops() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xCD; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: NodeRole::Worker as i32,
        gpu_name: Some("NVIDIA A100".to_string()),
        gpu_vram: Some("51539607552".to_string()),
        hardware: Some(crate::proto::node::HardwareInfo {
            gpu_benchmark_unix_secs: None,
            memory: None,
            is_soc: Some(false),
            hostname: None,
            gpus: vec![crate::proto::node::GpuInfo {
                name: Some("NVIDIA A100".to_string()),
                vram_bytes: Some("51539607552".to_string()),
                reserved_bytes: None,
                mem_bandwidth_gbps: Some("1948.70".to_string()),
                compute_tflops_fp32: None,
                compute_tflops_fp16: None,
            }],
        }),
        ..Default::default()
    };

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.gpu_reserved_bytes, None);
    assert_eq!(
        roundtripped.gpu_mem_bandwidth_gbps,
        Some(mesh_llm_membership::peer_state::AdvertisedGpuBandwidth {
            csv: "1948.70".to_string(),
            measured_at_unix_secs: None,
        })
    );
    assert_eq!(roundtripped.gpu_compute_tflops_fp32, None);
    assert_eq!(roundtripped.gpu_compute_tflops_fp16, None);
}

#[test]
fn test_proto_gpu_info_preserves_legacy_fields_for_old_consumers() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xCE; 32]).public());
    let proto_pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: NodeRole::Worker as i32,
        hardware: Some(crate::proto::node::HardwareInfo {
            gpu_benchmark_unix_secs: None,
            memory: None,
            is_soc: Some(false),
            hostname: Some("worker-01".to_string()),
            gpus: vec![
                crate::proto::node::GpuInfo {
                    name: Some("NVIDIA A100".to_string()),
                    vram_bytes: Some("51539607552".to_string()),
                    reserved_bytes: Some("1073741824".to_string()),
                    mem_bandwidth_gbps: Some("1948.70".to_string()),
                    compute_tflops_fp32: Some("19.50".to_string()),
                    compute_tflops_fp16: Some("312.00".to_string()),
                },
                crate::proto::node::GpuInfo {
                    name: Some("NVIDIA A100".to_string()),
                    vram_bytes: Some("51539607552".to_string()),
                    reserved_bytes: None,
                    mem_bandwidth_gbps: Some("1948.70".to_string()),
                    compute_tflops_fp32: Some("19.50".to_string()),
                    compute_tflops_fp16: Some("312.00".to_string()),
                },
            ],
        }),
        ..Default::default()
    };

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.hostname.as_deref(), Some("worker-01"));
    assert_eq!(roundtripped.gpu_name.as_deref(), Some("2× NVIDIA A100"));
    assert_eq!(
        roundtripped.gpu_vram.as_deref(),
        Some("51539607552,51539607552")
    );
    assert_eq!(
        roundtripped.gpu_reserved_bytes.as_deref(),
        Some("1073741824,")
    );
    assert_eq!(
        roundtripped.gpu_mem_bandwidth_gbps.unwrap().csv,
        "1948.70,1948.70"
    );
    assert_eq!(
        roundtripped.gpu_compute_tflops_fp32.as_deref(),
        Some("19.50,19.50")
    );
    assert_eq!(
        roundtripped.gpu_compute_tflops_fp16.as_deref(),
        Some("312.00,312.00")
    );
    assert_eq!(roundtripped.is_soc, Some(false));
}

#[test]
fn legacy_bandwidth_cannot_borrow_a_structured_measurement_time() {
    let pa = crate::proto::node::PeerAnnouncement {
        endpoint_id: SecretKey::from_bytes(&[0xCD; 32])
            .public()
            .as_bytes()
            .to_vec(),
        role: NodeRole::Worker as i32,
        gpu_mem_bandwidth_gbps: Some("52.50".into()),
        hardware: Some(crate::proto::node::HardwareInfo {
            gpu_benchmark_unix_secs: Some(1_700_000_000),
            ..Default::default()
        }),
        ..Default::default()
    };
    let (_, local) = proto_ann_to_local(&pa).expect("valid announcement");
    let sample = local.gpu_mem_bandwidth_gbps.unwrap();
    assert_eq!(sample.csv, "52.50");
    assert_eq!(sample.measured_at_unix_secs, None);
}

#[test]
fn each_gpu_of_a_peer_has_a_short_name() {
    let long = "R".repeat(300);
    let label = "R".repeat(240);
    let decoded = |names: &[&str], summary: Option<String>| {
        let gpus = names
            .iter()
            .map(|name| crate::proto::node::GpuInfo {
                name: Some(name.to_string()),
                vram_bytes: Some("1".to_string()),
                ..Default::default()
            })
            .collect();
        let peer = crate::proto::node::PeerAnnouncement {
            endpoint_id: vec![1; 32],
            role: NodeRole::Worker as i32,
            gpu_name: summary,
            hardware: Some(crate::proto::node::HardwareInfo {
                gpus,
                ..Default::default()
            }),
            ..Default::default()
        };
        let (_, peer) = proto_ann_to_local(&peer).expect("announcement should decode");
        peer.gpu_name.expect("a GPU name")
    };

    let two = decoded(&[&long, "RTX 4070"], None);
    assert_eq!(two, format!("{label}, RTX 4070"));
    assert_eq!(decoded(&[&long, &long], None), format!("2× {label}"));
    // An older node sends one text for all its GPUs.
    assert_eq!(decoded(&[], Some(format!("{long},RTX 4070"))), two);

    let same = decoded(&[], Some(format!("2× {long}")));

    // The status repeats the whole text when it does not name every GPU.
    for (text, vram, gpus) in [(&two, "1,1", 2), (&same, "1,1", 2), (&two, "1,1,1", 3)] {
        let shown = crate::api::status::build_gpus(Some(text), Some(vram), None, None, None, None);
        assert_eq!(shown.len(), gpus);
        assert!(shown.iter().all(|gpu| gpu.name.chars().count() <= 240));
    }
}

#[test]
fn advertised_memory_roundtrips_through_proto_announcement() {
    let memory = crate::mesh::AdvertisedMemory {
        total_bytes: 12_000_000_000,
        reserved_bytes: 500_000_000,
        platform_reserve_bytes: 0,
        worker_device_pinned: true,
        configured_reserve_bytes: 2_000_000_000,
        usable_bytes: 9_500_000_000,
        system_ram_bytes: Some(32_000_000_000),
        ram_offload_bytes: 18_000_000_000,
    };
    // Start from a bare announcement with no GPU inventory, hostname or SoC
    // flag: the memory block alone must carry the hardware envelope onto the
    // wire.
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD0; 32]).public());
    let bare = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: NodeRole::Worker as i32,
        vram_bytes: 9_500_000_000,
        ..Default::default()
    };
    let (_, mut ann) = proto_ann_to_local(&bare).expect("proto_ann_to_local must succeed");
    assert_eq!(ann.memory, None);
    ann.memory = Some(memory);

    let proto_pa = local_ann_to_proto_ann(&ann);
    let wire = proto_pa
        .hardware
        .as_ref()
        .and_then(|hardware| hardware.memory.as_ref())
        .expect("memory block must be on the wire");
    assert_eq!(wire.total_bytes, Some(12_000_000_000));
    assert_eq!(wire.reserved_bytes, Some(500_000_000));
    assert_eq!(wire.configured_reserve_bytes, Some(2_000_000_000));
    assert_eq!(wire.usable_bytes, Some(9_500_000_000));
    assert_eq!(wire.system_ram_bytes, Some(32_000_000_000));
    assert_eq!(wire.ram_offload_bytes, Some(18_000_000_000));
    assert_eq!(wire.platform_reserve_bytes, Some(0));
    assert_eq!(wire.worker_device_pinned, Some(true));

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.memory, Some(memory));
}

#[test]
fn platform_reserve_roundtrips_and_counts_in_the_partition() {
    // A Tegra-shaped block: 64 GB total, 6.4 GB kept back by the platform,
    // the rest usable, nothing configured by the owner.
    let memory = crate::mesh::AdvertisedMemory {
        total_bytes: 64_000_000_000,
        reserved_bytes: 0,
        platform_reserve_bytes: 6_400_000_000,
        worker_device_pinned: false,
        configured_reserve_bytes: 0,
        usable_bytes: 57_600_000_000,
        system_ram_bytes: Some(64_000_000_000),
        ram_offload_bytes: 0,
    };
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD1; 32]).public());
    let bare = crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: NodeRole::Worker as i32,
        vram_bytes: 57_600_000_000,
        ..Default::default()
    };
    let (_, mut ann) = proto_ann_to_local(&bare).expect("proto_ann_to_local must succeed");
    ann.memory = Some(memory);

    let proto_pa = local_ann_to_proto_ann(&ann);
    let wire = proto_pa
        .hardware
        .as_ref()
        .and_then(|hardware| hardware.memory.as_ref())
        .expect("memory block must be on the wire");
    assert_eq!(wire.platform_reserve_bytes, Some(6_400_000_000));

    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.memory, Some(memory));

    // The same block without the platform share no longer adds up and is
    // dropped, so a peer cannot quietly move that share into usable.
    let mut stripped = proto_pa.clone();
    if let Some(block) = stripped
        .hardware
        .as_mut()
        .and_then(|hardware| hardware.memory.as_mut())
    {
        block.platform_reserve_bytes = None;
    }
    let (_, dropped) = proto_ann_to_local(&stripped).expect("proto_ann_to_local must succeed");
    assert_eq!(dropped.memory, None);
}

#[test]
fn malformed_memory_blocks_are_dropped_at_ingest() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xCF; 32]).public());
    let announce = |memory: crate::proto::node::MemoryInfo| crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: NodeRole::Worker as i32,
        vram_bytes: 12_000_000_000,
        hardware: Some(crate::proto::node::HardwareInfo {
            gpu_benchmark_unix_secs: None,
            is_soc: Some(false),
            hostname: None,
            gpus: vec![],
            memory: Some(memory),
        }),
        ..Default::default()
    };

    let missing_total = announce(crate::proto::node::MemoryInfo {
        usable_bytes: Some(9_500_000_000),
        ..Default::default()
    });
    let (_, ann) = proto_ann_to_local(&missing_total).expect("proto_ann_to_local must succeed");
    assert_eq!(ann.memory, None, "a block without its total is dropped");

    let inverted = announce(crate::proto::node::MemoryInfo {
        total_bytes: Some(12_000_000_000),
        usable_bytes: Some(13_000_000_000),
        ..Default::default()
    });
    let (_, ann) = proto_ann_to_local(&inverted).expect("proto_ann_to_local must succeed");
    assert_eq!(ann.memory, None, "more usable than total is dropped");

    let unbalanced = announce(crate::proto::node::MemoryInfo {
        total_bytes: Some(12_000_000_000),
        reserved_bytes: Some(10_000_000_000),
        configured_reserve_bytes: Some(10_000_000_000),
        usable_bytes: Some(1_000_000_000),
        ..Default::default()
    });
    let (_, ann) = proto_ann_to_local(&unbalanced).expect("proto_ann_to_local must succeed");
    assert_eq!(
        ann.memory, None,
        "reserves and usable share that do not add up to the total are dropped"
    );

    let overflowing = announce(crate::proto::node::MemoryInfo {
        total_bytes: Some(u64::MAX),
        reserved_bytes: Some(u64::MAX),
        configured_reserve_bytes: Some(u64::MAX),
        usable_bytes: Some(u64::MAX),
        ..Default::default()
    });
    let (_, ann) = proto_ann_to_local(&overflowing).expect("proto_ann_to_local must succeed");
    assert_eq!(ann.memory, None, "a partition that overflows is dropped");

    let minimal = announce(crate::proto::node::MemoryInfo {
        total_bytes: Some(12_000_000_000),
        usable_bytes: Some(12_000_000_000),
        ..Default::default()
    });
    let (_, ann) = proto_ann_to_local(&minimal).expect("proto_ann_to_local must succeed");
    assert_eq!(
        ann.memory,
        Some(crate::mesh::AdvertisedMemory {
            total_bytes: 12_000_000_000,
            reserved_bytes: 0,
            platform_reserve_bytes: 0,
            worker_device_pinned: false,
            configured_reserve_bytes: 0,
            usable_bytes: 12_000_000_000,
            system_ram_bytes: None,
            ram_offload_bytes: 0,
        }),
        "absent reserves count as zero when the partition still adds up"
    );
}

#[test]
fn memory_block_exceeding_the_placement_budget_is_dropped_at_ingest() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD2; 32]).public());
    let announce = |vram_bytes: u64| crate::proto::node::PeerAnnouncement {
        endpoint_id: peer_id.as_bytes().to_vec(),
        role: NodeRole::Worker as i32,
        vram_bytes,
        hardware: Some(crate::proto::node::HardwareInfo {
            gpu_benchmark_unix_secs: None,
            is_soc: Some(false),
            hostname: None,
            gpus: vec![],
            memory: Some(crate::proto::node::MemoryInfo {
                total_bytes: Some(12_000_000_000),
                usable_bytes: Some(12_000_000_000),
                ..Default::default()
            }),
        }),
        ..Default::default()
    };

    // The block explains the budget it travels with: more usable than the
    // announced budget is a contradiction, so the block is dropped and the
    // budget itself is kept.
    let (_, ann) =
        proto_ann_to_local(&announce(9_500_000_000)).expect("proto_ann_to_local must succeed");
    assert_eq!(ann.memory, None);
    assert_eq!(ann.vram_bytes, 9_500_000_000);

    let (_, ann) =
        proto_ann_to_local(&announce(12_000_000_000)).expect("proto_ann_to_local must succeed");
    assert!(
        ann.memory.is_some(),
        "usable equal to the budget is consistent"
    );
}

/// Builds a `PeerAnnouncement` fixture for `ClaimedLogHead` conversion
/// tests: every field is empty/default except `claimed_log_head`.
/// Deliberately not built from `mesh::gossip::tests::test_announcement`:
/// that helper lives inside `gossip`'s private `#[cfg(test)] mod tests`, so
/// `mesh::gossip::tests` is unreachable from here (a sibling module tree)
/// regardless of the helper's own `pub(crate)` — verified with `cargo
/// check`, not just asserted.
fn claimed_log_head_test_announcement(
    peer_id: EndpointId,
    claimed_log_head: Option<crate::mesh::ClaimedLogHead>,
) -> super::super::PeerAnnouncement {
    super::super::PeerAnnouncement {
        peer_rtt_ms: Default::default(),
        addr: iroh::EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        role: super::super::NodeRole::Worker,
        first_joined_mesh_ts: None,
        models: vec![],
        vram_bytes: 0,
        model_source: None,
        serving_models: vec![],
        hosted_models: None,
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec![],
        version: None,
        model_demand: HashMap::new(),
        mesh_id: None,
        mesh_policy_hash: None,
        gpu_name: None,
        hostname: None,
        is_soc: None,
        gpu_vram: None,
        gpu_reserved_bytes: None,
        memory: None,
        gpu_mem_bandwidth_gbps: None,
        gpu_compute_tflops_fp32: None,
        gpu_compute_tflops_fp16: None,
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![],
        owner_attestation: None,
        genesis_policy: None,
        release_attestation: None,
        direct_admission_proof: None,
        artifact_transfer_supported: false,
        stage_protocol_generation_supported: false,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: false,
        local_gguf_content_id_supported: false,
        decode_batch_policy_supported: false,
        plugin_origin_signature_supported: false,
        private_routing_supported: false,
        persistent_lane_marker_supported: false,
        refuses_peer_model_downloads: false,
        advertised_model_throughput: vec![],
        cache_affinity: None,
        latency_ms: None,
        latency_source: None,
        latency_age_ms: None,
        latency_observer_id: None,
        inference_admission_state: None,
        claimed_log_head,
    }
}

/// Builds a wire `PeerAnnouncement` carrying the given proto `ClaimedLogHead`,
/// for tests that need to construct an out-of-bounds field directly on the
/// wire type (the local type has no length limits of its own — the bound is
/// enforced only when decoding untrusted remote bytes).
fn proto_announcement_with_claimed_log_head(
    peer_id: EndpointId,
    head: crate::proto::node::ClaimedLogHead,
) -> crate::proto::node::PeerAnnouncement {
    let base = local_ann_to_proto_ann(&claimed_log_head_test_announcement(peer_id, None));
    crate::proto::node::PeerAnnouncement {
        claimed_log_head: Some(head),
        ..base
    }
}

/// Proves a `ClaimedLogHead` survives a full wire round trip: local → proto
/// → encoded bytes → decoded proto → local. Exercises tag 51 serialization
/// end-to-end, not just the in-memory conversion functions.
#[test]
fn claimed_log_head_roundtrips_through_proto_announcement() {
    use prost::Message;
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xCF; 32]).public());
    let expected = super::super::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 42,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1_725_000_000_000,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: "ed25519".to_string(),
    };
    let ann = claimed_log_head_test_announcement(peer_id, Some(expected.clone()));

    let proto_pa = local_ann_to_proto_ann(&ann);
    let encoded = proto_pa.encode_to_vec();
    let decoded_proto = crate::proto::node::PeerAnnouncement::decode(encoded.as_slice())
        .expect("claimed log head announcement must decode");
    let proto_head = decoded_proto
        .claimed_log_head
        .as_ref()
        .expect("claimed_log_head must be present on the wire announcement");
    assert_eq!(proto_head.log_id, expected.log_id);
    assert_eq!(proto_head.size, expected.size);
    assert_eq!(proto_head.root, expected.root);
    assert_eq!(proto_head.timestamp_unix_ms, expected.timestamp_unix_ms);
    assert_eq!(proto_head.claimed_signature, expected.claimed_signature);
    assert_eq!(proto_head.signature_algorithm, expected.signature_algorithm);

    let (_, roundtripped) =
        proto_ann_to_local(&decoded_proto).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.claimed_log_head, Some(expected));
}

/// Proves backward compatibility at the wire level: encoding an announcement
/// that has no `claimed_log_head` field and decoding it produces `None` for
/// the field. This is the proto3 optional-field contract.
#[test]
fn proto_announcement_without_claimed_log_head_decodes_as_absent() {
    use prost::Message;
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD0; 32]).public());
    // Build a local announcement with no claimed_log_head.
    let ann = super::super::PeerAnnouncement {
        peer_rtt_ms: Default::default(),
        addr: iroh::EndpointAddr {
            id: peer_id,
            addrs: Default::default(),
        },
        role: super::super::NodeRole::Worker,
        first_joined_mesh_ts: None,
        models: vec![],
        vram_bytes: 0,
        model_source: None,
        serving_models: vec![],
        hosted_models: None,
        available_models: vec![],
        requested_models: vec![],
        explicit_model_interests: vec![],
        version: None,
        model_demand: HashMap::new(),
        mesh_id: None,
        mesh_policy_hash: None,
        gpu_name: Some("NVIDIA A100".to_string()),
        hostname: None,
        is_soc: None,
        gpu_vram: None,
        gpu_reserved_bytes: None,
        memory: None,
        gpu_mem_bandwidth_gbps: None,
        gpu_compute_tflops_fp32: None,
        gpu_compute_tflops_fp16: None,
        available_model_metadata: vec![],
        experts_summary: None,
        available_model_sizes: HashMap::new(),
        served_model_descriptors: vec![],
        served_model_runtime: vec![],
        owner_attestation: None,
        genesis_policy: None,
        release_attestation: None,
        direct_admission_proof: None,
        artifact_transfer_supported: false,
        stage_protocol_generation_supported: false,
        stage_protocol_v17_supported: false,
        stage_status_list_supported: false,
        local_gguf_content_id_supported: false,
        decode_batch_policy_supported: false,
        plugin_origin_signature_supported: false,
        private_routing_supported: false,
        persistent_lane_marker_supported: false,
        refuses_peer_model_downloads: false,
        advertised_model_throughput: vec![],
        cache_affinity: None,
        latency_ms: None,
        latency_source: None,
        latency_age_ms: None,
        latency_observer_id: None,
        inference_admission_state: None,
        claimed_log_head: None,
    };
    // Encode to wire bytes, then decode back — this is what an old peer's
    // message looks like on the wire when it has never set tag 51.
    let proto_pa = local_ann_to_proto_ann(&ann);
    let mut buf = Vec::new();
    proto_pa.encode(&mut buf).expect("encode must succeed");
    let decoded_proto =
        crate::proto::node::PeerAnnouncement::decode(buf.as_slice()).expect("decode must succeed");
    let (_, roundtripped) =
        proto_ann_to_local(&decoded_proto).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.claimed_log_head, None);
    assert_eq!(roundtripped.gpu_name.as_deref(), Some("NVIDIA A100"));
}

/// `ClaimedLogHead.log_id` is bounded by `MAX_CLAIMED_LOG_ID_BYTES` (512):
/// exactly at the bound must still decode as present.
#[test]
fn claimed_log_head_log_id_at_limit_decodes_as_present() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD2; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "x".repeat(512),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: "ed25519".to_string(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert!(roundtripped.claimed_log_head.is_some());
}

/// One byte over `MAX_CLAIMED_LOG_ID_BYTES` must decode as absent — never
/// a panic, never a partial struct.
#[test]
fn claimed_log_head_log_id_over_limit_decodes_as_absent() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD3; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "x".repeat(513),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: "ed25519".to_string(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.claimed_log_head, None);
}

/// `ClaimedLogHead.root` is bounded at 64 bytes: exactly at the bound must
/// still decode as present.
#[test]
fn claimed_log_head_root_at_limit_decodes_as_present() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD4; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 64],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: "ed25519".to_string(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert!(roundtripped.claimed_log_head.is_some());
}

/// One byte over the 64-byte `root` bound must decode as absent — never a
/// panic, never a partial struct.
#[test]
fn claimed_log_head_root_over_limit_decodes_as_absent() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD5; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 65],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: "ed25519".to_string(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.claimed_log_head, None);
}

/// `ClaimedLogHead.claimed_signature` is bounded at 128 bytes: exactly at
/// the bound must still decode as present.
#[test]
fn claimed_log_head_claimed_signature_at_limit_decodes_as_present() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD6; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 128],
        signature_algorithm: "ed25519".to_string(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert!(roundtripped.claimed_log_head.is_some());
}

/// One byte over the 128-byte `claimed_signature` bound must decode as
/// absent — never a panic, never a partial struct.
#[test]
fn claimed_log_head_claimed_signature_over_limit_decodes_as_absent() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD7; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 129],
        signature_algorithm: "ed25519".to_string(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.claimed_log_head, None);
}

/// `MAX_CLAIMED_LOG_SIGNATURE_BYTES` (128) does **not** admit a real
/// post-quantum signature: an ML-DSA-65 signature (3,309 bytes, NIST FIPS
/// 204) must decode as absent, the same as any other oversized claim. This
/// pins down the corrected rationale on the constant's doc comment — the
/// bound is sized for Ed25519/classical schemes only, not "wide enough for
/// post-quantum signatures" as an earlier (incorrect) comment claimed.
#[test]
fn claimed_log_head_claimed_signature_rejects_ml_dsa_65_size() {
    const ML_DSA_65_SIGNATURE_BYTES: usize = 3_309;
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xDB; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; ML_DSA_65_SIGNATURE_BYTES],
        signature_algorithm: "ml-dsa-65".to_string(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(
        roundtripped.claimed_log_head, None,
        "an ML-DSA-65-sized signature must decode as absent: the 128-byte \
         bound does not admit post-quantum schemes"
    );
}

/// `ClaimedLogHead.signature_algorithm` is bounded at 32 bytes: exactly at
/// the bound must still decode as present.
#[test]
fn claimed_log_head_signature_algorithm_at_limit_decodes_as_present() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD8; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: "x".repeat(32),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert!(roundtripped.claimed_log_head.is_some());
}

/// One byte over the 32-byte `signature_algorithm` bound must decode as
/// absent — never a panic, never a partial struct.
#[test]
fn claimed_log_head_signature_algorithm_over_limit_decodes_as_absent() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xD9; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: "x".repeat(33),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    assert_eq!(roundtripped.claimed_log_head, None);
}

/// proto3 defaults `signature_algorithm` to `""`; an empty value must
/// round-trip as empty and never be silently defaulted (e.g. to
/// `"ed25519"`) anywhere in the conversion path. An empty `signature_algorithm`
/// means the peer named no scheme — this is `ClaimedLogHead`'s field-level
/// analogue of the house rule already enforced on
/// `SignedMeshGenesisPolicy`/`SignedBootstrapToken`/`DirectNodeAdmissionProof`
/// (`validate_unsigned_shape` / `validate_shape` in
/// `mesh-llm-host-runtime/src/mesh/requirements.rs`), which reject an empty
/// `signature_algorithm` rather than default it.
#[test]
fn claimed_log_head_empty_signature_algorithm_roundtrips_as_empty() {
    let peer_id = EndpointId::from(SecretKey::from_bytes(&[0xDA; 32]).public());
    let head = crate::proto::node::ClaimedLogHead {
        log_id: "log-abc".to_string(),
        size: 1,
        root: vec![0xAA; 32],
        timestamp_unix_ms: 1,
        claimed_signature: vec![0xBB; 64],
        signature_algorithm: String::new(),
    };
    let proto_pa = proto_announcement_with_claimed_log_head(peer_id, head);
    let (_, roundtripped) = proto_ann_to_local(&proto_pa).expect("proto_ann_to_local must succeed");
    let roundtripped_head = roundtripped
        .claimed_log_head
        .expect("empty signature_algorithm must not cause the whole head to be dropped");
    assert_eq!(roundtripped_head.signature_algorithm, "");
}

/// Gossip keys peers by the id inside `serialized_addr`, so an entry whose
/// address names a different node than its `endpoint_id` must be dropped.
#[test]
fn announcement_whose_address_names_another_node_is_rejected() {
    let endpoint_id = |seed: u8| EndpointId::from(SecretKey::from_bytes(&[seed; 32]).public());
    let addr = |seed: u8| iroh::EndpointAddr {
        id: endpoint_id(seed),
        addrs: Default::default(),
    };
    let mut wire_ann = crate::proto::node::PeerAnnouncement {
        endpoint_id: endpoint_id(0x01).as_bytes().to_vec(),
        role: crate::proto::node::NodeRole::Worker as i32,
        serialized_addr: serde_json::to_vec(&addr(0x02)).unwrap(),
        ..Default::default()
    };

    assert!(proto_ann_to_local(&wire_ann).is_none());

    wire_ann.serialized_addr = serde_json::to_vec(&addr(0x01)).unwrap();
    assert!(proto_ann_to_local(&wire_ann).is_some());
}
