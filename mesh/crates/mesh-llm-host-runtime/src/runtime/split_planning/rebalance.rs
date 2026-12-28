//! Evaluate only the layer boundaries the live controller would load.
use super::{
    HashMap, LockedTopologyStage, RuntimeSliceStagePlan, SplitParticipant,
    SplitTopologyResourceInputs, TopologyPlan, TopologyPlanningInput, TopologyStagePlan,
    estimate_plan_throughput, participant_index_by_id, plan_locked_topology_with_stage_admission,
    runtime_slice_plan_input, skippy, topology_planning_input, validate_device_range,
};
use skippy_coordinator::topology::rebalance_topology_with_stage_admission;
use std::num::NonZeroUsize;

/// A throughput re-cut of a running split, from measured per-node rates.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::runtime) struct MeasuredRebalance {
    pub(in crate::runtime) boundaries: Vec<(iroh::EndpointId, u32, u32)>,
    pub(in crate::runtime) cycle_before_nanos: u128,
    pub(in crate::runtime) cycle_after_nanos: u128,
}

/// Re-cut `stages` (same nodes, same order) so stage decode times balance
/// under `measured_rates` (weight bytes per busy second, per stage node).
/// `None` when a node has no measurement, no feasible cut exists, or the
/// next damped cut would not improve the current cycle.
pub(in crate::runtime) fn measured_rebalance(
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    resources: SplitTopologyResourceInputs,
    stages: &[RuntimeSliceStagePlan],
    input_lookup_bytes: u64,
    measured_rates: &HashMap<iroh::EndpointId, u64>,
) -> Option<MeasuredRebalance> {
    let context_length = resources.ctx_size_override?;
    let parallel_lanes = resources.parallel_override?;
    let lanes = NonZeroUsize::new(parallel_lanes)?;
    let measured = participants
        .iter()
        .map(|participant| {
            participant
                .clone()
                .with_decode_speed(measured_rates.get(&participant.node_id).copied())
        })
        .collect::<Vec<_>>();
    let mut input =
        topology_planning_input(runtime_slice_plan_input(package, &measured, resources));
    input.input_lookup_bytes = input_lookup_bytes;
    let current = TopologyPlan {
        context_length,
        parallel_lanes,
        stages: stages
            .iter()
            .map(|stage| TopologyStagePlan {
                stage_id: stage.stage_id.clone(),
                stage_index: stage.stage_index,
                node_id: stage.node_id.to_string(),
                layer_start: stage.layer_start,
                layer_end: stage.layer_end,
                parameter_bytes: stage.parameter_bytes,
            })
            .collect(),
        estimated_decode_network_ms_per_token: None,
        decode_tpot_target_met: None,
        throughput: None,
    };
    let before = estimate_plan_throughput(&input, &current)?.cycle_nanos(lanes);
    let step = admitted_step(&input, &current, &measured)?;
    // A heavy layer can make the halfway step slower than either endpoint.
    let after = step.throughput.as_ref()?.cycle_nanos(lanes);
    (after < before).then(|| MeasuredRebalance {
        boundaries: stages
            .iter()
            .zip(step.stages)
            .map(|(s, next)| (s.node_id, next.layer_start, next.layer_end))
            .collect(),
        cycle_before_nanos: before,
        cycle_after_nanos: after,
    })
}

fn admitted_step(
    input: &TopologyPlanningInput,
    current: &TopologyPlan,
    participants: &[SplitParticipant],
) -> Option<TopologyPlan> {
    let peers = participant_index_by_id(participants);
    let admits = |id: &str, start, costs: &[u64], context, lanes| {
        validate_device_range(&peers, id, start, costs, context, lanes).is_ok()
    };
    let target = rebalance_topology_with_stage_admission(input, current, admits)?;
    let ranges = |plan: &TopologyPlan| {
        plan.stages
            .iter()
            .map(|s| (s.layer_start, s.layer_end))
            .collect::<Vec<_>>()
    };
    let next = damped_boundaries(&ranges(current), &ranges(&target));
    let locked: Vec<_> = current
        .stages
        .iter()
        .zip(&next)
        .map(|(stage, &(layer_start, layer_end))| LockedTopologyStage {
            node_id: stage.node_id.clone(),
            layer_start,
            layer_end,
        })
        .collect();
    if let Ok(plan) = plan_locked_topology_with_stage_admission(input, &locked, admits) {
        return Some(plan);
    }

    // A different number of local layers can put a heavy block on a
    // smaller card. Search inside the damped step without crossing it.
    let limits: HashMap<_, _> = current
        .stages
        .iter()
        .zip(next)
        .map(|(stage, (_, end))| {
            let now = stage.layer_end as usize;
            let end = end as usize;
            (stage.node_id.as_str(), now.min(end)..=now.max(end))
        })
        .collect();
    rebalance_topology_with_stage_admission(input, current, |id, start, costs, context, lanes| {
        limits
            .get(id)
            .is_some_and(|limit| limit.contains(&(start + costs.len())))
            && admits(id, start, costs, context, lanes)
    })
}

/// Move each internal stage boundary at most halfway toward `target`, and
/// always at least one layer when it moves, keeping every stage non-empty.
///
/// The measured-rate model treats a stage's time as proportional to its
/// weight bytes, but part of each step is fixed (output head, sampling,
/// activation I/O). Measured from a far-off cut that error sends a single
/// full jump past the optimum; halving the step converges without
/// oscillating, and each step is re-measured before the next.
fn damped_boundaries(current: &[(u32, u32)], target: &[(u32, u32)]) -> Vec<(u32, u32)> {
    if current.len() != target.len() || current.is_empty() {
        return current.to_vec();
    }
    let layer_end = current.last().map(|(_, end)| *end).unwrap_or(0);
    let mut ends = Vec::with_capacity(current.len());
    for (index, ((_, now), (_, goal))) in current.iter().zip(target).enumerate() {
        if index + 1 == current.len() {
            ends.push(layer_end);
            break;
        }
        let delta = i64::from(*goal) - i64::from(*now);
        let step = delta.signum() * (delta.abs() / 2).max(1);
        let lowest = ends.last().map(|end| end + 1).unwrap_or(1);
        let highest = layer_end - (current.len() - 1 - index) as u32;
        ends.push(((i64::from(*now) + step).clamp(i64::from(lowest), i64::from(highest))) as u32);
    }
    let mut start = 0;
    ends.into_iter()
        .map(|end| {
            let range = (start, end);
            start = end;
            range
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::damped_boundaries;

    #[test]
    fn damping_moves_halfway_and_at_least_one_layer() {
        // 35/1 toward 12/24 moves to 24/12, then 18/18, then 15/21 ...
        assert_eq!(
            damped_boundaries(&[(0, 35), (35, 36)], &[(0, 12), (12, 36)]),
            vec![(0, 24), (24, 36)]
        );
        // One layer away still moves one layer.
        assert_eq!(
            damped_boundaries(&[(0, 13), (13, 36)], &[(0, 12), (12, 36)]),
            vec![(0, 12), (12, 36)]
        );
        // Already there: no change.
        assert_eq!(
            damped_boundaries(&[(0, 12), (12, 36)], &[(0, 12), (12, 36)]),
            vec![(0, 12), (12, 36)]
        );
    }

    #[test]
    fn damping_keeps_every_stage_non_empty() {
        let damped = damped_boundaries(&[(0, 2), (2, 3), (3, 10)], &[(0, 9), (9, 9), (9, 10)]);
        assert!(damped.iter().all(|(start, end)| end > start), "{damped:?}");
        assert_eq!(damped.last().unwrap().1, 10);
    }
}
