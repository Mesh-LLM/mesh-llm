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

    /// Estimates for the selected stages alone do not prove that the
    /// planner had comparable measurements for every candidate.
    pub(super) fn log_plan(
        self,
        topology_id: &str,
        model_ref: &str,
        plan: &SplitTopologyPlan,
        stages: &[RuntimeSliceStagePlan],
        speed_aware: bool,
    ) {
        let overridden = stages
            .iter()
            .zip(&plan.stages)
            .any(|(stage, planned)| stage.layer_end != planned.layer_end);
        let estimates = plan.throughput.as_ref().filter(|_| !overridden);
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
            placement_fallback = (!speed_aware).then_some("missing_or_stale_candidate_speed"),
            initial_cut_overridden = overridden,
            auto_balance_applied = speed_aware && !overridden,
            stage_decode_ms = ?estimates.map(stage_decode_ms_labels),
            stage_idle_pct = ?estimates.map(|rates| stage_idle_pct_labels(rates, plan.parallel_lanes)),
            "planned resource-aware split runtime topology"
        );
    }
}

/// Use one comparison basis for the entire eligible set. A missing rate
/// cannot be interpreted as a zero-duration stage, even on a bystander.
pub(in crate::runtime) fn has_complete_rates(participants: &[SplitParticipant]) -> bool {
    !participants.is_empty()
        && participants
            .iter()
            .all(|peer| matches!(peer.decode_bytes_per_second, Some(1..)))
}
