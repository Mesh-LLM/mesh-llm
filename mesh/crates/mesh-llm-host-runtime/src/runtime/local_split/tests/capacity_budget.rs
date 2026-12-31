use super::*;

#[tokio::test]
async fn dropping_the_runtime_cancels_the_pending_load_and_withdraws_its_status() {
    let node = mesh::Node::new_for_tests(NodeRole::Host { http_port: 9337 })
        .await
        .unwrap();
    let stage = local_stage(node.id(), 0, 0, 8);
    for run in ["old", "pending"] {
        node.register_stage_transport_alias("topology", run, &stage.stage_id, run)
            .await;
        node.record_stage_topology(split_stage_topology_instance(
            "topology",
            run,
            "model",
            &package(24),
            &[stage.clone(), local_stage(make_id(2), 1, 8, 24)],
            &Default::default(),
            None,
            &Default::default(),
        ))
        .await;
        let mut load = stage_load_request(LoadMode::RuntimeSlice);
        load.topology_id = "topology".into();
        load.run_id = run.into();
        load.stage_id = stage.stage_id.clone();
        load.stage_index = 0;
        load.layer_start = 0;
        load.layer_end = 8;
        node.record_stage_status(
            Some(node.id()),
            test_stage_status_from_load(&load, skippy::StageRuntimeState::Ready),
        )
        .await;
    }
    let candidate =
        SplitTopologyGeneration::new("topology".into(), "pending".into(), 2, vec![], vec![stage]);
    let guard = SplitGenerationCleanup::new(&node, &candidate);
    let (events, receiver) = tokio::sync::mpsc::channel(1);
    let (started, loading) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(run_until_runtime_stops(events, async move {
        let _guard = guard;
        started.send(()).unwrap();
        std::future::pending::<()>().await;
    }));
    loading.await.unwrap();
    drop(receiver);
    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while node
            .stage_runtime_statuses()
            .await
            .iter()
            .any(|s| s.run_id == "pending")
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        node.stage_transport_alias("topology", "pending", &candidate.stages[0].stage_id)
            .await
            .is_none()
    );
    assert!(
        node.stage_topologies()
            .await
            .iter()
            .all(|s| s.run_id != "pending")
    );
    assert!(
        node.stage_runtime_statuses()
            .await
            .iter()
            .any(|s| s.run_id == "old")
    );
    assert_eq!(
        node.stage_transport_alias("topology", "old", &candidate.stages[0].stage_id)
            .await
            .as_deref(),
        Some("old")
    );
}

#[tokio::test]
async fn split_pricing_matches_the_devices_requested_at_load() {
    let mut node = mesh::Node::new_for_tests(NodeRole::Host { http_port: 9337 })
        .await
        .unwrap();
    node.vram_bytes = 32_000_000_000;
    node.gpu_vram = Some("8000000000,24000000000".into());
    node.gpu_reserved_bytes = Some("1000000000,0".into());
    node.cpu_onnx_capacity_bytes = 6_000_000_000;
    let mut peer = split_test_peer(2, "model", true);
    peer.gpu_vram = Some("12000000000,16000000000".into());
    peer.gpu_reserved_bytes = Some("0,2000000000".into());
    peer.memory = Some(mesh::AdvertisedMemory {
        total_bytes: 28_000_000_000,
        system_ram_bytes: Some(16_000_000_000),
        ram_offload_bytes: 9_000_000_000,
        ..Default::default()
    });

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("model.gguf");
    write_fake_gguf_model(&path);
    let meta = models::gguf::scan_gguf_compact_meta(&path).unwrap();
    let identity = package(24);
    let stages = vec![
        local_stage(node.id(), 0, 0, 8),
        local_stage(peer.id, 1, 8, 24),
    ];
    let admissions = stages
        .iter()
        .map(|stage| skippy::test_stage_admission(stage.layer_start, stage.layer_end))
        .collect();
    let generation = SplitTopologyGeneration::new(
        "topology".into(),
        "run".into(),
        1,
        vec![
            SplitParticipant::new(node.id(), node.vram_bytes, None),
            SplitParticipant::new(peer.id, peer.vram_bytes, None),
        ],
        stages,
    )
    .with_admissions(admissions)
    .unwrap();

    for (layers, main_gpu, local_gb, worker_gb, local_speed, worker_speed) in [
        (-1, 0, 7, 12, Some(70), Some(90)),
        (-1, 1, 24, 14, Some(170), Some(190)),
        (3, 0, 7, 12, None, None),
        (0, 0, 6, 9, None, None),
        (0, 1, 6, 9, None, None),
    ] {
        let kv_offload = main_gpu != 0;
        let config = toml::from_str(&format!(
            "[defaults.hardware]\ngpu_layers = {layers}\nsplit_mode = \"none\"\nmain_gpu = {main_gpu}\n[defaults.model_fit]\nkv_offload = {kv_offload}\ncache_type_k = \"f16\"\ncache_type_v = \"f16\""
        )).unwrap();
        let mut load = split_load_spec(
            &node,
            &config,
            "model",
            &path,
            &identity,
            &generation,
            &meta,
        );
        let (devices, tail) =
            split_stage_resources(&start_spec(&load), load.model_ref, &identity, &meta).unwrap();
        let gb = |size: u64| size * 1_000_000_000;
        assert_eq!(devices.capacity(node.vram_bytes), gb(local_gb));
        assert_eq!(devices.worker_capacity(&peer), Some(gb(worker_gb)));
        let mut mixed = peer.clone();
        mixed.memory.as_mut().unwrap().total_bytes = gb(16);
        assert_eq!(
            devices.worker_capacity(&mixed),
            (layers == 0 && main_gpu == 0).then_some(gb(9))
        );
        let mut single = peer.clone();
        single.gpu_vram = Some(gb(12).to_string());
        single.gpu_reserved_bytes = None;
        single.memory = None;
        if main_gpu == 1 {
            assert_eq!(devices.worker_capacity(&single), None);
            single.vram_bytes = gb(10);
            single.memory = Some(mesh::AdvertisedMemory {
                worker_device_pinned: true,
                total_bytes: gb(12),
                usable_bytes: gb(10),
                configured_reserve_bytes: gb(2),
                ..Default::default()
            });
            let pinned = devices.for_worker(&single);
            assert_eq!(
                pinned.worker_capacity(&single),
                (layers != 0).then_some(gb(10))
            );
            assert_eq!(
                pinned.worker_rate(
                    Some("90"),
                    single.gpu_vram.as_deref(),
                    Some(gb(12)),
                    Duration::ZERO
                ),
                (layers == -1).then_some(gb(90))
            );
        } else if layers != 0 {
            assert_eq!(devices.worker_capacity(&single), Some(gb(12)));
        } else {
            single.vram_bytes = gb(24);
            assert_eq!(devices.worker_capacity(&single), None);
            for (ram, offload, expected) in [
                (None, 0, None),
                (Some(0), 8, None),
                (None, 6, Some(6)),
                (Some(8), 0, Some(8)),
                (Some(8), 6, Some(6)),
            ] {
                single.memory = Some(mesh::AdvertisedMemory {
                    system_ram_bytes: ram.map(gb),
                    ram_offload_bytes: gb(offload),
                    ..Default::default()
                });
                assert_eq!(devices.worker_capacity(&single), expected.map(gb));
            }
        }
        assert_eq!(
            devices.local_rate(Some(&[70.0, 170.0])),
            local_speed.map(gb)
        );
        assert_eq!(
            devices.worker_rate(
                Some("90,190"),
                peer.gpu_vram.as_deref(),
                peer.memory.map(|m| m.total_bytes),
                Duration::ZERO,
            ),
            worker_speed.map(gb)
        );

        load.capacity_budget_bytes = devices.vram_override;
        let settings = split_generation_load_settings(&load).await.unwrap();
        let request = split_runtime_stage_load_request(
            &load,
            &settings,
            &generation.stages[1],
            None,
            "127.0.0.1:1234",
            &Default::default(),
        )
        .unwrap();
        assert_eq!(settings.runtime_options.config.n_gpu_layers, layers);
        assert_eq!(request.n_gpu_layers, layers);
        assert_eq!(request.runtime_settings.kv_offload, Some(kv_offload));
        if layers == -1 {
            // The remote stage fits the advertised GPU. With KV explicitly
            // assigned to CPU it exceeds the worker's separate RAM budget.
            let mut remote = peer.clone();
            remote.memory.as_mut().unwrap().system_ram_bytes = Some(4 << 30);
            let mut participants = [SplitParticipant::new(peer.id, peer.vram_bytes, None)];
            participants[0].devices = devices.worker_devices(&remote);
            assert_eq!(tail.state.kv, vec![4096; 24]);
            tail.apply(&identity, &mut participants).await;
            let cache =
                skippy_coordinator::topology::context_scaled_kv_bytes(4096, 131_072, 1).unwrap();
            let costs = [cache + (1 << 24); 16];
            let result = participants[0]
                .devices
                .validate_at(peer.id, 8, &costs, 131_072, 1);
            if kv_offload {
                result.unwrap();
            } else {
                assert!(result.unwrap_err().to_string().contains("host RAM"));
            }
        }
        assert_eq!(request.runtime_settings.main_gpu, Some(main_gpu));
        assert_eq!(
            request.runtime_settings.split_mode,
            skippy_protocol::SplitMode::None
        );
    }
}

fn start_spec<'a>(load: &SplitGenerationLoadSpec<'a>) -> LocalRuntimeModelStartSpec<'a> {
    LocalRuntimeModelStartSpec {
        node: load.node,
        mesh_config: load.mesh_config,
        config_model_id: load.config_model_id,
        runtime_profile: load.runtime_profile,
        model_path: load.model_path,
        preindexed_split_package: Some(load.package),
        model_bytes: load.package.source_model_bytes,
        local_only: false,
        source_version: None,
        recovery: None,
        mmproj_override: None,
        ctx_size_override: None,
        pinned_gpu: load.pinned_gpu,
        device_override: None,
        capacity_budget_bytes: load.capacity_budget_bytes,
        cache_type_k_override: None,
        cache_type_v_override: None,
        n_batch_override: None,
        n_ubatch_override: None,
        flash_attention_override: FlashAttentionType::Auto,
        parallel_override: None,
        local_source_required: false,
        split_topology_lock: None,
        return_retry: Default::default(),
        placement: Default::default(),
        planning_profile: crate::runtime::RuntimeResourcePlanningProfile::DedicatedLocal,
        openai_guardrail_policy: load.openai_guardrail_policy.clone(),
        skippy_telemetry: load.skippy_telemetry.clone(),
        survey_telemetry: load.survey_telemetry.clone(),
    }
}

#[test]
fn a_device_pin_cannot_restore_memory_excluded_by_max_vram() {
    let gpu = crate::runtime::StartupPinnedGpuTarget {
        unified_memory: false,
        index: 0,
        stable_id: "gpu-0".into(),
        backend_device: "CUDA0".into(),
        vram_bytes: 24_000_000_000,
        reserved_bytes: None,
    };
    assert_eq!(
        local_split_budget(None, Some(&gpu), 4_000_000_000),
        Some(4_000_000_000)
    );
    assert_eq!(
        local_split_budget(Some(6_000_000_000), Some(&gpu), 0),
        Some(0)
    );
    assert_eq!(
        local_split_budget(Some(6_000_000_000), None, 4_000_000_000),
        Some(4_000_000_000)
    );
}

#[test]
fn split_capacity_respects_both_host_budget_and_pinned_device() {
    assert_eq!(
        split_replan_local_capacity_override(Some(6_000_000_000), None),
        Some(6_000_000_000)
    );
    assert_eq!(
        split_replan_local_capacity_override(Some(6_000_000_000), Some(24_000_000_000)),
        Some(6_000_000_000)
    );
    assert_eq!(
        split_replan_local_capacity_override(None, Some(24_000_000_000)),
        Some(24_000_000_000)
    );
    assert_eq!(
        split_replan_local_capacity_override(Some(0), Some(24_000_000_000)),
        Some(24_000_000_000),
        "a zero optional budget must not mask the pinned-device fallback"
    );
    assert_eq!(split_replan_local_capacity_override(Some(0), None), None);
    assert_eq!(
        split_replan_local_capacity_override(Some(24_000_000_000), Some(6_000_000_000)),
        Some(6_000_000_000),
        "a host budget cannot enlarge the pinned GPU"
    );
    assert_eq!(
        split_replan_local_capacity_override(Some(42), Some(0)),
        Some(0)
    );
}
