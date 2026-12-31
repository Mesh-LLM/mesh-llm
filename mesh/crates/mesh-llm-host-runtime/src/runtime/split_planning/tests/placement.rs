use super::*;

const GB: u64 = 1_000_000_000;

#[test]
fn live_cutover_requires_room_for_both_coordinator_prefixes() {
    let owner = participant(1, 12 * GB);
    let usable = owner.vram_bytes - default_runtime_headroom_bytes(owner.vram_bytes);
    let mut input = resources(SplitPlacementPolicy::default());
    input.kv_bytes_per_token = 0;
    let model = SplitCapacityModel::new(&input, 2048, 1);
    let mut pkg = package(3, 10 * GB);
    pkg.layer_weight_bytes = vec![8 * GB, GB, GB];
    assert!(model.validate_stage0_overlap(&pkg, &owner, 1, 2).is_err());
    pkg.source_model_bytes = usable - GB;
    pkg.layer_weight_bytes = vec![2 * GB, usable - 4 * GB, GB];
    model.validate_stage0_overlap(&pkg, &owner, 1, 2).unwrap();
    input.recurrent_bytes_per_sequence_by_layer = vec![0, 1, 0];
    let with_state = SplitCapacityModel::new(&input, 2048, 1);
    assert!(
        with_state
            .validate_stage0_overlap(&pkg, &owner, 1, 2)
            .is_err()
    );
}

#[test]
fn split_rollback_reserves_all_stage_cells_for_a_four_token_draft() {
    let meta = crate::models::gguf::GgufCompactMeta {
        layer_count: 2,
        recurrent_layers: vec![true, false],
        ssm_inner_size: 128,
        ssm_state_size: 16,
        ..Default::default()
    };
    let draft = skippy_serving::split_dflash::SplitDFlashStage {
        max_draft_tokens: Some(4),
        ..Default::default()
    };
    let depth = draft.recurrent_rollback_tokens();
    assert_eq!(depth, 5);
    let mut input = resources(SplitPlacementPolicy::default());
    input.kv_bytes_per_token = 0;
    let owner = participant(1, 12 * GB);
    let usable = owner.vram_bytes - default_runtime_headroom_bytes(owner.vram_bytes);
    let baseline = meta.split_recurrent_bytes_per_lane_by_layer(0);
    let mut pkg = package(2, usable);
    pkg.layer_weight_bytes = vec![usable / 2 - baseline[0], 0];
    pkg.layer_weight_bytes[1] = usable - pkg.layer_weight_bytes[0];
    for (rollback, fits) in [(0, true), (depth, false)] {
        input.recurrent_bytes_per_sequence_by_layer =
            meta.split_recurrent_bytes_per_lane_by_layer(rollback);
        assert_eq!(
            SplitCapacityModel::new(&input, 2048, 1)
                .validate_stage0_overlap(&pkg, &owner, 1, 1)
                .is_ok(),
            fits
        );
    }
}

#[test]
fn device_admission_preserves_a_legal_cut_larger_than_one_card() {
    use crate::runtime::local_package::device_budget::StageDevices;
    const GIB: u64 = 1 << 30;
    let mut pkg = package(4, 21 * GIB / 4);
    pkg.layer_weight_bytes = vec![5 * GIB / 4, 5 * GIB / 4, GIB / 4, 5 * GIB / 2];
    for rate in [None, Some(500 * GB)] {
        let mut peers = [
            participant(1, 6 * GIB).with_decode_speed(rate),
            participant(2, 4 * GIB).with_decode_speed(Some(100 * GB)),
        ];
        peers[0].devices = StageDevices::new(vec![3 * GIB; 2], true, 0, None);
        let result = plan_runtime_slice_topology_with_resources(
            "top",
            "model",
            &pkg,
            &peers,
            &[],
            resources(SplitPlacementPolicy::default()),
            peers[0].node_id,
        )
        .unwrap();
        assert_eq!(result.stages[0].layer_end, 2);
        assert_eq!(result.stages[1].layer_start, 2);
        assert_eq!((result.context_length, result.slots), (2048, 2));
    }
}

#[test]
fn a_layer_that_overfills_one_card_moves_even_when_the_stage_fits_in_aggregate() {
    use crate::runtime::local_package::device_budget::StageDevices;
    let mut peers = [
        participant(1, 16 * GB).with_decode_speed(Some(500 * GB)),
        participant(2, 12 * GB).with_decode_speed(Some(100 * GB)),
    ];
    let card = 8 * GB;
    let mut pkg = package(4, 17_200_000_000);
    pkg.layer_weight_bytes = vec![4_300_000_000; 4];
    let input = resources(SplitPlacementPolicy::default());
    let plan = |pool: &[SplitParticipant]| {
        plan_runtime_slice_topology_with_resources(
            "top",
            "model",
            &pkg,
            pool,
            &[],
            input.clone(),
            pool[0].node_id,
        )
        .unwrap()
    };
    let aggregate = plan(&peers);
    assert_eq!(aggregate.stages[0].layer_end, 3);
    peers[0].devices = StageDevices::new(vec![card; 2], true, 0, None);
    let corrected = plan(&peers);
    assert_eq!(corrected.stages[0].layer_end, 2);
    let locked = aggregate
        .stages
        .iter()
        .map(|stage| LockedSplitStageAssignment {
            node_id: stage.node_id,
            layer_start: stage.layer_start,
            layer_end: stage.layer_end,
        })
        .collect::<Vec<_>>();
    let err = plan_locked_runtime_slice_topology_with_resources(
        "top",
        "model",
        &pkg,
        &peers,
        &[],
        input,
        &locked,
    )
    .unwrap_err();
    assert!(err.to_string().contains("GPU memory"));
}

#[test]
fn a_locked_cut_can_fit_one_lane_but_overfill_one_card_with_two() {
    use crate::runtime::local_package::device_budget::StageDevices;
    const MIB: u64 = 1 << 20;
    let mut peers = [participant(1, 6144 * MIB), participant(2, 4096 * MIB)];
    peers[0].devices = StageDevices::new(vec![3072 * MIB; 2], true, 0, None);
    let mut model = package(3, 4048 * MIB);
    model.layer_weight_bytes = vec![2000 * MIB, 1024 * MIB, 1024 * MIB];
    let locked = [
        LockedSplitStageAssignment {
            node_id: peers[0].node_id,
            layer_start: 0,
            layer_end: 2,
        },
        LockedSplitStageAssignment {
            node_id: peers[1].node_id,
            layer_start: 2,
            layer_end: 3,
        },
    ];
    let plan = |lanes| {
        let mut input = resources(SplitPlacementPolicy::default());
        input.kv_bytes_per_token = 3 * 4096;
        input.ctx_size_override = Some(8192);
        input.parallel_override = lanes;
        plan_locked_runtime_slice_topology_with_resources(
            "top",
            "model",
            &model,
            &peers,
            &[],
            input,
            &locked,
        )
    };
    // The first card has 2048 MiB usable. Each lane adds just over 37 MiB.
    let auto = plan(None).unwrap();
    assert_eq!((auto.context_length, auto.slots), (8192, 1));
    assert_eq!(auto.stages[0].layer_end, 2);
    assert_eq!(auto.stages[1].layer_start, 2);
    assert!(
        plan(Some(2))
            .unwrap_err()
            .to_string()
            .contains("GPU memory")
    );
}

#[test]
fn nextn_state_is_charged_once_on_the_final_trunk_layer_for_both_planners() {
    use crate::runtime::local_package::split_recurrent_bytes_by_layer;
    let peers = [participant(1, 4 * GB), participant(2, 3 * GB)];
    let pkg = package(2, GB);
    let mut input = resources(SplitPlacementPolicy::default());
    let mut meta = crate::models::gguf::GgufCompactMeta {
        layer_count: 3,
        nextn_predict_layers: 1,
        recurrent_layers: vec![true, false, true],
        ssm_inner_size: 128,
        ssm_state_size: 16,
        ..Default::default()
    };
    let raw = meta.recurrent_bytes_per_configured_lane_by_layer();
    assert!(raw[0] > 0 && raw[2] > 0);
    let costs = split_recurrent_bytes_by_layer(&meta, pkg.layer_count).unwrap();
    assert_eq!(costs, [raw[0], raw[1] + raw[2]]);
    input.recurrent_bytes_per_sequence_by_layer = costs;
    let auto = plan_runtime_slice_topology_with_resources(
        "top",
        "model",
        &pkg,
        &peers,
        &[],
        input.clone(),
        peers[0].node_id,
    )
    .unwrap();
    let locked = auto
        .stages
        .iter()
        .map(|stage| LockedSplitStageAssignment {
            node_id: stage.node_id,
            layer_start: stage.layer_start,
            layer_end: stage.layer_end,
        })
        .collect::<Vec<_>>();
    let fixed = plan_locked_runtime_slice_topology_with_resources(
        "top",
        "model",
        &pkg,
        &peers,
        &[],
        input,
        &locked,
    )
    .unwrap();
    assert_eq!(fixed.stages, auto.stages);
    assert!(planner_recurrent_bytes_by_layer(&raw, 2).is_err());
    assert!(split_recurrent_bytes_by_layer(&meta, 3).is_err());
    meta.ssm_inner_size = u32::MAX;
    meta.ssm_state_size = u32::MAX;
    meta.recurrent_layers[1] = true;
    assert!(split_recurrent_bytes_by_layer(&meta, 2).is_err());
}

#[test]
fn dense_kv_blocks_cannot_borrow_the_next_workers_memory() {
    use crate::runtime::local_package::split_kv_costs;
    let gib = 1 << 30;
    let mut pkg = package(32, 32 * 386 * (1 << 20));
    pkg.layer_weight_bytes = vec![386 * (1 << 20); 32];
    let meta = crate::models::gguf::GgufCompactMeta {
        layer_count: 32,
        kv_head_counts: [vec![8; 16], vec![2; 16]].concat(),
        key_length: 128,
        value_length: 128,
        ..Default::default()
    };
    let (total, costs) = split_kv_costs(&pkg, &meta, Some("f16"), Some("f16")).unwrap();
    assert_eq!(costs, [vec![4096; 16], vec![1024; 16]].concat());
    let mut input = resources(SplitPlacementPolicy::default());
    input.kv_bytes_per_token = total;
    input.kv_bytes_per_token_by_layer = costs;
    input.ctx_size_override = Some(65_536);
    input.parallel_override = Some(1);
    let peers = [participant(1, 10 * gib), participant(2, 11 * gib)];
    let mut auto = plan_runtime_slice_topology_with_resources(
        "top",
        "model",
        &pkg,
        &peers,
        &[],
        input.clone(),
        peers[0].node_id,
    )
    .unwrap();
    // A uniform average would accept 16/16, even though the first stage
    // alone needs 10,272 MiB before compute reserve and runtime headroom.
    assert_eq!(auto.stages[0].layer_end, 13);
    let locked = [
        LockedSplitStageAssignment {
            node_id: peers[0].node_id,
            layer_start: 0,
            layer_end: 16,
        },
        LockedSplitStageAssignment {
            node_id: peers[1].node_id,
            layer_start: 16,
            layer_end: 32,
        },
    ];
    assert!(
        plan_locked_runtime_slice_topology_with_resources(
            "top",
            "model",
            &pkg,
            &peers,
            &[],
            input.clone(),
            &locked,
        )
        .is_err()
    );
    let budget = SplitCapacityModel::new(&input, auto.context_length, auto.slots);
    apply_boundaries(&mut auto.stages, &[16], 32);
    let error =
        validate_split_capacity("model", &pkg, &peers, &auto.stages, &[], &budget).unwrap_err();
    assert!(error.to_string().contains("exceeds node capacity"));
}

#[test]
fn nextn_kv_is_charged_to_the_final_stage() {
    let meta = crate::models::gguf::GgufCompactMeta {
        layer_count: 3,
        nextn_predict_layers: 1,
        kv_head_counts: vec![2, 4, 8],
        key_length: 128,
        value_length: 128,
        ..Default::default()
    };
    let (total, by_layer) = crate::runtime::local_package::split_kv_costs(
        &package(2, GB),
        &meta,
        Some("f16"),
        Some("f16"),
    )
    .unwrap();
    assert_eq!(total, 14 * 512);
    assert_eq!(by_layer, [2 * 512, 12 * 512]);
}

fn resources(placement: SplitPlacementPolicy) -> SplitTopologyResourceInputs {
    SplitTopologyResourceInputs {
        pairwise_rtt: None,
        native_context_length: 65_536,
        kv_bytes_per_token: 16 * 1024,
        kv_bytes_per_token_by_layer: Vec::new(),
        recurrent_bytes_per_sequence_by_layer: Vec::new(),
        ctx_size_override: Some(2048),
        parallel_override: Some(2),
        placement,
        final_stage_reserve_bytes: 0,
        final_stage_kv_bytes_per_token: 0,
    }
}

fn launch(
    peers: &[SplitParticipant],
    placement: SplitPlacementPolicy,
) -> PlannedRuntimeSliceTopology {
    plan_runtime_slice_topology_with_resources(
        "test-topology",
        "test-model",
        &package(36, 3_600_000_000),
        peers,
        &[],
        resources(placement),
        peers[0].node_id,
    )
    .unwrap()
}

#[test]
fn default_split_moves_weights_off_the_slow_coordinator_without_a_live_controller() {
    let peers = [
        participant(1, 4 * GB).with_decode_speed(Some(71 * GB)),
        participant(2, 3_800_000_000).with_decode_speed(Some(451 * GB)),
    ];
    let policy = SplitPlacementPolicy::default();
    assert_eq!(policy.objective, PlacementObjective::Latency);
    assert!(!policy.closed_loop);
    let plan = launch(&peers, policy);
    assert_eq!((plan.context_length, plan.slots), (2048, 2));
    assert_eq!(plan.stages[0].node_id, peers[0].node_id);
    assert_eq!(plan.stages[1].node_id, peers[1].node_id);
    assert!(plan.stages[0].layer_end < 18);
    assert_eq!(plan.stages[1].layer_end, 36);
    assert_eq!(plan, launch(&peers, SplitPlacementPolicy::LATENCY_RECUT));
}

#[test]
fn an_unrated_bystander_preserves_the_measured_cut_at_each_concurrency() {
    let mut pkg = package(36, 36 * (128 << 20));
    pkg.layer_weight_bytes = vec![128 << 20; 36];
    let slow = participant(1, 9 * GB).with_decode_speed(Some(100 * GB));
    let fast = participant(2, 9 * GB).with_decode_speed(Some(400 * GB));
    for (lanes, cut) in [(1, 1), (8, 7)] {
        let mut input = resources(SplitPlacementPolicy::AUTO_BALANCE);
        input.parallel_override = Some(lanes);
        let plan = |peers: &[SplitParticipant]| {
            plan_runtime_slice_topology_with_resources(
                "top",
                "model",
                &pkg,
                peers,
                &[],
                input.clone(),
                slow.node_id,
            )
            .unwrap()
        };
        let expected = plan(&[slow.clone(), fast.clone()]);
        assert!(expected.speed_aware);
        assert_eq!(expected.stages[0].layer_end, cut);
        for memory in [0, 12 * GB] {
            for rate in [None, Some(0)] {
                let bystander = participant(3, memory).with_decode_speed(rate);
                assert_eq!(plan(&[slow.clone(), fast.clone(), bystander]), expected);
            }
        }
    }
}

#[test]
fn a_required_unrated_stage_uses_capacity_without_inventing_a_speed() {
    let policy = SplitPlacementPolicy::default();
    let peers = [participant(1, 4 * GB), participant(2, 3_800_000_000)];
    let expected = launch(&peers, policy);
    assert!(!expected.speed_aware);
    for index in 0..2 {
        let mut partial = peers.clone();
        partial[index].decode_bytes_per_second = Some(100 * GB);
        assert_eq!(launch(&partial, policy), expected);
    }
}

#[test]
fn fallback_log_names_only_selected_nodes_without_a_speed() -> Result<()> {
    // Isolate the subscriber from other tests changing tracing callsite interest.
    if !mesh_llm_config::env_override_in_child_for_test(
        concat!(
            module_path!(),
            "::fallback_log_names_only_selected_nodes_without_a_speed"
        ),
        "RUST_LOG",
        "info",
    ) {
        return Ok(());
    }
    let log = tempfile::NamedTempFile::new()?;
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .without_time()
        .with_ansi(false)
        .with_writer(std::sync::Mutex::new(log.reopen()?))
        .finish();
    let rated = Some(100 * GB);
    tracing::subscriber::with_default(subscriber, || {
        for (first, second) in [(rated, None), (Some(0), None), (rated, rated)] {
            let peers = [
                participant(1, 4 * GB).with_decode_speed(first),
                participant(2, 3_800_000_000).with_decode_speed(second),
                participant(3, 0),
            ];
            launch(&peers, SplitPlacementPolicy::default());
        }
    });
    let output = std::fs::read_to_string(log.path())?;
    let plans: Vec<_> = output
        .lines()
        .filter(|line| line.contains("planned resource-aware split runtime topology"))
        .collect();
    assert_eq!(plans.len(), 3, "{output}");
    let first = make_id(1).fmt_short().to_string();
    let second = make_id(2).fmt_short().to_string();
    for (line, ids) in [(plans[0], vec![&second]), (plans[1], vec![&first, &second])] {
        assert!(line.contains("missing_or_stale_candidate_speed"), "{line}");
        assert!(
            line.contains(&format!("missing_speed_nodes={ids:?}")),
            "{line}"
        );
    }
    assert!(!plans[2].contains("placement_fallback"));
    assert!(!plans[2].contains("missing_speed_nodes"));
    Ok(())
}

#[test]
fn two_measured_workers_cannot_replace_an_unrated_coordinator() {
    let peers = [
        participant(1, 9 * GB),
        participant(2, 9 * GB).with_decode_speed(Some(100 * GB)),
        participant(3, 9 * GB).with_decode_speed(Some(400 * GB)),
    ];
    let plan = launch(&peers, SplitPlacementPolicy::default());
    assert_eq!(plan.stages[0].node_id, peers[0].node_id);
    assert!(!plan.speed_aware);
}

#[test]
fn an_unrated_worker_can_be_needed_for_the_full_workload() {
    let peers = [
        participant(1, 2_600_000_000).with_decode_speed(Some(100 * GB)),
        participant(2, 2_600_000_000).with_decode_speed(Some(400 * GB)),
        participant(3, 2_600_000_000),
    ];
    let plan = launch(&peers, SplitPlacementPolicy::AUTO_BALANCE);
    assert_eq!(plan.stages.len(), 3);
    assert_eq!((plan.context_length, plan.slots), (2048, 2));
    assert!(!plan.speed_aware);
}

#[test]
fn default_split_selects_the_faster_smaller_worker_before_cutting() {
    let peers = [
        participant(1, 8 * GB).with_decode_speed(Some(100 * GB)),
        participant(2, 7 * GB).with_decode_speed(Some(60 * GB)),
        participant(3, 6 * GB).with_decode_speed(Some(451 * GB)),
    ];
    let result = launch(&peers, SplitPlacementPolicy::default());
    assert_eq!(result.stages.len(), 2);
    assert_eq!(result.stages[0].node_id, peers[0].node_id);
    assert_eq!(result.stages[0].layer_end, 1);
    assert_eq!(result.stages[1].node_id, peers[2].node_id);
    assert_eq!(result.stages[1].layer_end, 36);
    assert_eq!((result.context_length, result.slots), (2048, 2));
}

#[test]
fn measured_rebalance_compares_the_cycle_at_the_running_lane_count() {
    let peers = [participant(1, 8 * GB), participant(2, 8 * GB)];
    let stages = [stage(0, 1, 0, 12), stage(1, 2, 12, 36)];
    let rates = HashMap::from([(peers[0].node_id, 100 * GB), (peers[1].node_id, 200 * GB)]);
    let mut inputs = resources(SplitPlacementPolicy::AUTO_BALANCE);
    inputs.parallel_override = Some(1);
    let proposal = measured_rebalance(
        &package(36, 3_600_000_000),
        &peers,
        inputs,
        &stages,
        0,
        &rates,
    )
    .unwrap();
    // A single lane benefits from less total work, even though the
    // second stage now takes longer than either stage in the old cut.
    assert_eq!(proposal.boundaries[0].2, 7);
    assert_eq!(proposal.cycle_before_nanos, 24_000_000);
    assert_eq!(proposal.cycle_after_nanos, 21_500_000);
}

#[test]
fn measured_rebalance_respects_cards_at_the_target_and_the_damped_step() {
    use crate::runtime::local_package::device_budget::StageDevices;
    const MIB: u64 = 1 << 20;
    let mut peers = [participant(1, 6144 * MIB), participant(2, 8192 * MIB)];
    peers[0].devices = StageDevices::new(vec![3072 * MIB; 2], true, 0, None);
    let rates = HashMap::from([(peers[0].node_id, 800 * GB), (peers[1].node_id, 100 * GB)]);
    let propose = |weights: &[u64], cut| {
        let count = weights.len() as u32;
        let mut model = package(count, weights.iter().sum::<u64>() * MIB);
        model.layer_weight_bytes = weights.iter().map(|&mib| mib * MIB).collect();
        measured_rebalance(
            &model,
            &peers,
            resources(SplitPlacementPolicy::AUTO_BALANCE),
            &[stage(0, 1, 0, cut), stage(1, 2, cut, count)],
            0,
            &rates,
        )
        .unwrap()
    };
    // Host capacity would allow five layers. Every cut beyond two puts
    // both 1152 MiB blocks on the same 2048 MiB device.
    let limited = propose(&[1152, 1152, 768, 768, 768, 768], 1);
    assert_eq!(limited.boundaries[0].2, 2);
    assert_eq!(limited.boundaries[1].1, 2);
    // Six layers are feasible, but the halfway step to four puts both
    // 1050 MiB blocks on card two. Three layers still improve the cycle.
    let damped = propose(&[300, 300, 1050, 1050, 200, 200, 768], 2);
    assert_eq!(damped.boundaries[0].2, 3);
    assert_eq!(damped.boundaries[1].1, 3);
    assert!(damped.cycle_after_nanos < damped.cycle_before_nanos);
}

#[test]
fn measured_rebalance_rejects_a_slower_halfway_step() {
    let peers = [
        participant(1, 8 * GB),
        participant(2, 8 * GB),
        participant(3, 8 * GB),
    ];
    let stages = [stage(0, 1, 0, 1), stage(1, 2, 1, 2), stage(2, 3, 2, 5)];
    let unit = 1_000_000;
    let mut model = package(5, 12 * unit);
    model.layer_weight_bytes = vec![unit, unit, 8 * unit, unit, unit];
    let rates = HashMap::from([
        (peers[0].node_id, 10 * unit),
        (peers[1].node_id, unit),
        (peers[2].node_id, 2 * unit),
    ]);
    // The 3/1/1 optimum wins, but the 2/1/2 step gives the 8-unit layer
    // to the slowest stage. Its cycle grows from five seconds to eight.
    assert!(
        measured_rebalance(
            &model,
            &peers,
            resources(SplitPlacementPolicy::AUTO_BALANCE),
            &stages,
            0,
            &rates,
        )
        .is_none()
    );
}

#[test]
fn measured_rebalance_excludes_lookup_bytes_from_each_cycle_estimate() {
    let peers = [participant(1, 8 * GB), participant(2, 8 * GB)];
    let unit = 1_000_000;
    let mut model = package(7, 13 * unit);
    model.layer_weight_bytes = vec![7 * unit, unit, unit, unit, unit, unit, unit];
    let rates = HashMap::from([(peers[0].node_id, unit / 4), (peers[1].node_id, unit)]);
    let proposal = |cut| {
        measured_rebalance(
            &model,
            &peers,
            resources(SplitPlacementPolicy::AUTO_BALANCE),
            &[stage(0, 1, 0, cut), stage(1, 2, cut, 7)],
            6 * unit,
            &rates,
        )
    };
    // A 1/6 split spends four and six seconds computing. Moving even one
    // more block to stage 0 would push the cycle to eight seconds.
    assert!(proposal(1).is_none());
    let step = proposal(2).unwrap();
    assert_eq!(step.boundaries[0].2, 1);
    assert_eq!(step.cycle_before_nanos, 8_000_000_000);
    assert_eq!(step.cycle_after_nanos, 6_000_000_000);
}

#[test]
fn throughput_and_latency_reach_the_coordinator_as_distinct_objectives() {
    let peers = [
        participant(1, 8 * GB).with_decode_speed(Some(100 * GB)),
        participant(2, 7 * GB).with_decode_speed(Some(200 * GB)),
    ];
    let latency = launch(&peers, SplitPlacementPolicy::default());
    let throughput = launch(&peers, SplitPlacementPolicy::AUTO_BALANCE);
    assert_eq!(latency.stages[0].layer_end, 1);
    assert_eq!(throughput.stages[0].layer_end, 12);
}
