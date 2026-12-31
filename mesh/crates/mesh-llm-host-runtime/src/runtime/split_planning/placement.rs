use std::collections::HashMap;

use super::{
    PlacementObjective, RuntimeSliceStagePlan, SplitParticipant, SplitTopologyPlan,
    split_stage_plan_labels, stage_decode_ms_labels, stage_idle_pct_labels,
};

/// Startup cost and live rebalancing are independent. A single stream does
/// not provide a reliable busy-time signal for repeated drain and cutover.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SplitPlacementPolicy {
    pub(crate) objective: PlacementObjective,
    pub(crate) closed_loop: bool,
}

impl Default for SplitPlacementPolicy {
    fn default() -> Self {
        Self::LATENCY_RECUT
    }
}

impl SplitPlacementPolicy {
    pub(crate) const AUTO_BALANCE: Self = Self {
        objective: PlacementObjective::Throughput,
        closed_loop: true,
    };

    pub(crate) const LATENCY_RECUT: Self = Self {
        objective: PlacementObjective::Latency,
        closed_loop: false,
    };

    /// Report the selected stages, independently of unused candidates.
    pub(super) fn log_plan(
        self,
        topology_id: &str,
        model_ref: &str,
        plan: &SplitTopologyPlan,
        stages: &[RuntimeSliceStagePlan],
        participants: &HashMap<String, &SplitParticipant>,
    ) {
        let overridden = stages
            .iter()
            .zip(&plan.stages)
            .any(|(stage, planned)| stage.layer_end != planned.layer_end);
        let estimates = plan.throughput.as_ref().filter(|_| !overridden);
        let missing: Vec<_> = plan
            .stages
            .iter()
            .filter_map(|stage| participants.get(&stage.node_id))
            .filter(|peer| !has_rate(peer))
            .map(|peer| peer.node_id.fmt_short().to_string())
            .collect();
        tracing::info!(
            topology_id,
            model_ref,
            context_length = plan.context_length,
            slots = plan.parallel_lanes,
            estimated_decode_network_ms_per_token = plan.estimated_decode_network_ms_per_token,
            decode_tpot_target_met = plan.decode_tpot_target_met,
            stages = ?split_stage_plan_labels(stages),
            speed_aware_placement_requested = true,
            placement_objective = ?self.objective,
            closed_loop = self.closed_loop,
            placement_fallback = (!missing.is_empty()).then_some("missing_or_stale_candidate_speed"),
            missing_speed_nodes = (!missing.is_empty()).then(|| tracing::field::debug(&missing)),
            initial_cut_overridden = overridden,
            auto_balance_applied = estimates.is_some(),
            stage_decode_ms = ?estimates.map(stage_decode_ms_labels),
            stage_idle_pct = ?estimates.map(|rates| stage_idle_pct_labels(rates, plan.parallel_lanes)),
            "planned resource-aware split runtime topology"
        );
    }
}

/// A healthy capacity plan need not be reconsidered when all new candidates
/// have timings: only the live controller can initiate a measured cutover.
pub(in crate::runtime) fn has_complete_rates(participants: &[SplitParticipant]) -> bool {
    !participants.is_empty() && participants.iter().all(has_rate)
}

pub(super) fn has_rate(peer: &SplitParticipant) -> bool {
    matches!(peer.decode_bytes_per_second, Some(1..))
}
