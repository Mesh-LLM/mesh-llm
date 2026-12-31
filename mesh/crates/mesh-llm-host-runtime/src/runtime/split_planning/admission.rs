//! Recompute memory for the ranges that will actually be loaded, including
//! explicit overrides and the layer cut within a multi-device participant.

use super::{
    RuntimeSliceStagePlan, SplitCapacityModel, SplitParticipant, SplitParticipantExclusion,
    charged_layer_weight_bytes, format_aggregate_split_capacity_error, format_gb,
    planner_recurrent_bytes_by_layer,
};
use crate::inference::skippy;
use anyhow::{Context, Result};
use skippy_coordinator::topology::{default_runtime_headroom_bytes, required_layer_bytes};
use std::collections::HashMap;

pub(in crate::runtime) fn validate_split_capacity(
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    stages: &[RuntimeSliceStagePlan],
    excluded: &[SplitParticipantExclusion],
    capacity: &SplitCapacityModel,
) -> Result<Vec<u64>> {
    let total_vram_bytes = participants
        .iter()
        .map(|participant| participant.vram_bytes)
        .fold(0u64, u64::saturating_add);
    // Use raw model weight for aggregate split check — the topology planner
    // already performed detailed per-node budgeting with KV and headroom.
    let required_total_bytes = package.source_model_bytes;
    anyhow::ensure!(
        total_vram_bytes >= required_total_bytes,
        "{}",
        format_aggregate_split_capacity_error(
            model_ref,
            required_total_bytes,
            total_vram_bytes,
            participants,
            excluded
        )
    );

    let by_node = participants
        .iter()
        .map(|participant| (participant.node_id, participant))
        .collect::<HashMap<_, _>>();
    let mut limits = Vec::with_capacity(stages.len());
    let layer_weights = charged_layer_weight_bytes(package, capacity.final_stage_reserve_bytes);
    let costs = capacity.layer_costs(package, &layer_weights)?;
    for stage in stages {
        let participant = by_node
            .get(&stage.node_id)
            .context("unknown split stage owner")?;
        let node_vram = participant.vram_bytes;
        let headroom = if capacity.budgets_runtime_headroom {
            default_runtime_headroom_bytes(node_vram)
        } else {
            0
        };
        let usable_vram_bytes = node_vram.saturating_sub(headroom);
        let range = stage.layer_start as usize..stage.layer_end as usize;
        let required_bytes = costs
            .get(range.clone())
            .context("invalid split stage range")?
            .iter()
            .try_fold(0u64, |sum, &cost| sum.checked_add(cost))
            .context("split stage memory size overflow")?;
        anyhow::ensure!(
            usable_vram_bytes >= required_bytes,
            "{} assigned to {} for {model_ref} exceeds node capacity: requires {} against usable {} (node budget {} minus {} runtime headroom) for {} layer(s) of repriced weights plus context-scaled KV at the compute reserve and recurrent state (context {}, {} lane(s))",
            stage.stage_id,
            stage.node_id.fmt_short(),
            format_gb(required_bytes),
            format_gb(usable_vram_bytes),
            format_gb(node_vram),
            format_gb(headroom),
            stage.layer_end.saturating_sub(stage.layer_start),
            capacity.context_length,
            capacity.parallel_lanes,
        );
        participant.devices.validate_at(
            stage.node_id,
            range.start,
            &costs[range.clone()],
            capacity.context_length,
            capacity.parallel_lanes,
        )?;
        // Replace only model weights with exact tensor bytes at admission.
        // KV, recurrent state and DFlash must stay charged after any re-cut.
        let mut model_bytes = layer_weights
            .get(range)
            .context("invalid stage range for model budget")?
            .iter()
            .try_fold(0_u64, |sum, n| sum.checked_add(*n))
            .context("stage weight overflow")?;
        if stage.layer_end == package.layer_count {
            model_bytes = model_bytes
                .checked_sub(capacity.final_stage_reserve_bytes)
                .context("invalid final stage reserve")?;
        }
        limits.push(usable_vram_bytes - required_bytes + model_bytes);
    }
    Ok(limits)
}

impl SplitCapacityModel {
    fn layer_costs(
        &self,
        package: &skippy::SkippyPackageIdentity,
        layer_weights: &[u64],
    ) -> Result<Vec<u64>> {
        let recurrent_by_layer = planner_recurrent_bytes_by_layer(
            &self.recurrent_bytes_per_sequence_by_layer,
            package.layer_count,
        )?;
        // Recheck any override with the same layer costs as the automatic and locked solvers.
        required_layer_bytes(
            layer_weights,
            &recurrent_by_layer,
            self.kv_bytes_per_token,
            &self.kv_bytes_per_token_by_layer,
            self.final_stage_kv_bytes_per_token,
            self.context_length,
            self.parallel_lanes,
        )
        .context("invalid split layer memory costs")
    }

    /// A voluntary swap leaves both local models resident until the runtime
    /// accepts the new handle. Reuse the same workload for both prefixes.
    pub(in crate::runtime) fn validate_stage0_overlap(
        &self,
        package: &skippy::SkippyPackageIdentity,
        participant: &SplitParticipant,
        active_end: u32,
        next_end: u32,
    ) -> Result<()> {
        let weights = charged_layer_weight_bytes(package, self.final_stage_reserve_bytes);
        let costs = self.layer_costs(package, &weights)?;
        let active = costs
            .get(..active_end as usize)
            .context("invalid active prefix")?;
        let next = costs
            .get(..next_end as usize)
            .context("invalid replacement prefix")?;
        let required = active
            .iter()
            .chain(next)
            .try_fold(0u64, |sum, &cost| sum.checked_add(cost))
            .context("stage zero overlap overflow")?;
        let limit = participant.vram_bytes;
        let usable = limit.saturating_sub(default_runtime_headroom_bytes(limit));
        anyhow::ensure!(
            required <= usable,
            "overlapping stage zero loads need {required} bytes against {usable} usable"
        );
        participant.devices.validate_overlap(
            participant.node_id,
            active,
            next,
            self.context_length,
            self.parallel_lanes,
        )
    }
}
