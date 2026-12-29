//! Replanning a running split: stage 0 stays on the coordinator, and a healthy
//! split does not follow the RTTs from one worker to another.

use super::*;
use skippy_coordinator::topology::PairwiseRtt;

#[test]
fn late_speed_samples_only_replan_on_stage_loss() {
    let mut participants = [
        SplitParticipant::new(make_id(1), 8_000_000_000, None).with_decode_speed(Some(100)),
        SplitParticipant::new(make_id(2), 8_000_000_000, None),
    ];
    assert!(split_replan_needed(false, false, &participants));
    participants[1].decode_bytes_per_second = Some(200);
    for active_speed_aware in [false, true] {
        assert!(!split_replan_needed(
            active_speed_aware,
            false,
            &participants
        ));
        assert!(split_replan_needed(active_speed_aware, true, &participants));
    }
}

/// Splits a 40-layer model over `nodes` (id and memory in GB, the coordinator
/// first), with the RTT of each pair of them.
fn replan(
    model_gb: u64,
    nodes: &[(iroh::EndpointId, u64)],
    rtts: &[(usize, usize, u32)],
) -> SplitTopologyGeneration {
    replan_with_rates(model_gb, nodes, rtts, &[])
}

fn replan_with_rates(
    model_gb: u64,
    nodes: &[(iroh::EndpointId, u64)],
    rtts: &[(usize, usize, u32)],
    rates_gbps: &[u64],
) -> SplitTopologyGeneration {
    let participants = nodes
        .iter()
        .enumerate()
        .map(|(index, (id, gb))| {
            SplitParticipant::new(*id, gb * 1_000_000_000, None)
                .with_decode_speed(rates_gbps.get(index).map(|rate| rate * 1_000_000_000))
        })
        .collect::<Vec<_>>();
    let mut pairwise_rtt = PairwiseRtt::new();
    for (a, b, ms) in rtts {
        pairwise_rtt.insert(&nodes[*a].0.to_string(), &nodes[*b].0.to_string(), *ms);
    }
    let package = skippy::SkippyPackageIdentity {
        source_model_bytes: model_gb * 1_000_000_000,
        ..package(40)
    };
    let planned = plan_runtime_slice_topology_with_resources(
        "topology-test",
        "test-model",
        &package,
        &participants,
        &[],
        SplitTopologyResourceInputs {
            pairwise_rtt: Some(pairwise_rtt),
            native_context_length: 8_192,
            kv_bytes_per_token: 1024,
            kv_bytes_per_token_by_layer: Vec::new(),
            recurrent_bytes_per_sequence_by_layer: Vec::new(),
            ctx_size_override: Some(8_192),
            parallel_override: Some(1),
            placement: Default::default(),
            final_stage_reserve_bytes: 0,
            final_stage_kv_bytes_per_token: 0,
        },
        nodes[0].0,
    )
    .expect("replan topology");
    let participants = split_participants_for_stages(&participants, &planned.stages);
    SplitTopologyGeneration::new(
        "topology-test".into(),
        "run-test".into(),
        1,
        participants,
        planned.stages,
    )
    .with_speed_placement(planned.speed_aware)
}

#[test]
fn a_missing_rate_cannot_replace_a_healthy_fast_worker_for_layer_symmetry() {
    // A local GPU pin can make the coordinator's budget smaller than a worker's.
    let [local, fast, large] = [1, 2, 3].map(make_id);
    let nodes = [(local, 6), (fast, 11), (large, 12)];
    let active = replan_with_rates(9, &nodes, &[], &[100, 451, 60]);
    let partial = replan_with_rates(9, &nodes, &[], &[100, 451]);
    assert_eq!(partial.stages, active.stages);
    assert_eq!(
        split_replan_decision(&active, &partial),
        SplitReplanDecision::Keep
    );
    let fallback = replan_with_rates(9, &nodes, &[], &[100]);
    assert_eq!(active.stages[1].node_id, fast);
    assert_eq!(fallback.stages[1].node_id, large);
    assert!(
        split_stage_balance_score(&fallback.stages) < split_stage_balance_score(&active.stages)
    );
    assert_eq!(
        split_replan_decision(&active, &fallback),
        SplitReplanDecision::Keep
    );
    assert_eq!(
        split_replan_decision_with_reason(&fallback, &active),
        (
            SplitReplanDecision::Keep,
            "preserve_healthy_speed_placement"
        )
    );
    assert_eq!(
        split_loss_recovery_decision(&active, &[local, large], &[fast], Some(&fallback), false),
        SplitLossRecoveryDecision::ReplacementSplit
    );
}

#[test]
fn split_replan_keeps_stage_zero_on_the_coordinator_with_measured_rtts() {
    // The coordinator does not have the smallest id, where a measured ring
    // starts when nothing is asked of stage 0.
    let mut ids = [make_id(1), make_id(2)];
    ids.sort_by_key(ToString::to_string);
    let [peer, coordinator] = ids;
    let planned = replan(26, &[(coordinator, 18), (peer, 20)], &[(0, 1, 5)]);
    assert_eq!(
        split_stage_node_signature(&planned.stages),
        [coordinator, peer]
    );
}

#[test]
fn split_replan_keeps_a_healthy_split_when_only_the_rtts_change() {
    let [coordinator, first, second] = [1, 2, 3].map(make_id);
    let nodes = [(coordinator, 24), (first, 20), (second, 20)];
    let active = replan(26, &nodes, &[(0, 1, 20), (0, 2, 22), (1, 2, 10)]);
    let drifted = replan(26, &nodes, &[(0, 1, 24), (0, 2, 22), (1, 2, 10)]);
    assert_eq!(
        split_stage_node_signature(&active.stages),
        [coordinator, first]
    );
    assert_eq!(
        split_stage_node_signature(&drifted.stages),
        [coordinator, second]
    );
    assert_eq!(
        split_replan_decision(&active, &drifted),
        SplitReplanDecision::Keep
    );
}

#[test]
fn split_replan_does_not_go_back_to_fewer_stages_when_a_path_recovers() {
    // A slow path to the first worker makes the ring through both cheaper.
    let [coordinator, first, second] = [1, 2, 3].map(make_id);
    let nodes = [(coordinator, 24), (first, 23), (second, 12)];
    let relayed = replan(40, &nodes, &[(0, 1, 40), (0, 2, 10), (1, 2, 20)]);
    let direct = replan(40, &nodes, &[(0, 1, 25), (0, 2, 10), (1, 2, 20)]);
    assert_eq!((relayed.stages.len(), direct.stages.len()), (3, 2));
    assert_eq!(
        split_replan_decision(&relayed, &direct),
        SplitReplanDecision::Keep
    );
}

#[test]
fn split_replan_yields_to_a_larger_node_unless_a_stage_was_lost() {
    // Placement counts the 18 GB of the pinned GPU, the election the 24 GB
    // this node advertises.
    let local =
        SplitParticipant::new(make_id(1), 24_000_000_000, None).with_stage_capacity(18_000_000_000);
    let yields_to = |peer_vram_bytes, stage_loss| {
        let peer = SplitParticipant::new(make_id(2), peer_vram_bytes, None)
            .with_stage_capacity(8_000_000_000);
        split_replan_yields_to(&[local.clone(), peer], local.node_id, stage_loss)
    };
    assert_eq!(yields_to(20_000_000_000, false), None);
    assert_eq!(yields_to(48_000_000_000, false), Some(make_id(2)));
    assert_eq!(yields_to(48_000_000_000, true), None);
}
