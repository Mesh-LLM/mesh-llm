use crate::inference::skippy;
use anyhow::{Context, Result};
pub(crate) use skippy_coordinator::topology::PlacementObjective;
use skippy_coordinator::topology::{
    LockedTopologyStage, PairwiseRtt, ThroughputEstimate, TopologyNode, TopologyPlan,
    TopologyPlanningInput, TopologyStagePlan, context_scaled_kv_bytes,
    default_runtime_headroom_bytes, diagnostic_candidate_bytes_per_layer, estimate_plan_throughput,
    minimum_valid_context, plan_locked_topology, plan_topology, plan_topology_with_stage0,
    rebalance_topology, repriced_stage_weight_bytes, required_stage_bytes,
};
use std::collections::HashMap;

use super::local::{SplitParticipant, SplitParticipantExclusion};
use super::split_topology_lock::LockedSplitStageAssignment;

// Skippy owns the split runtime's fixed headroom and KV compute reserve.
// Mesh supplies measured node budgets and reports the selected placement.
const DEFAULT_TARGET_DECODE_TPOT_MS: u32 = 33;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitTopologyPlanInput {
    pub(super) native_context_length: u32,
    pub(super) layer_count: u32,
    pub(super) model_weight_bytes: u64,
    pub(super) layer_weight_bytes: Vec<u64>,
    pub(super) kv_bytes_per_token: u64,
    /// KV per token the final stage holds beyond its layers'.
    pub(super) final_layer_kv_bytes_per_token: u64,
    pub(super) recurrent_bytes_per_sequence_by_layer: Vec<u64>,
    pub(super) reserved_sequence_ids: usize,
    pub(super) context_length_override: Option<u32>,
    pub(super) parallel_lanes_override: Option<usize>,
    pub(super) target_decode_tpot_ms: Option<u32>,
    pub(super) minimum_nodes: usize,
    pub(super) nodes: Vec<SplitTopologyPlanNode>,
    pub(super) auto_balance: bool,
    /// What the re-cut optimises for. Only read when `auto_balance` is set.
    pub(super) placement_objective: PlacementObjective,
    pub(super) pairwise_rtt: Option<PairwiseRtt>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitTopologyPlanNode {
    pub(super) node_id: String,
    pub(super) detected_vram_bytes: u64,
    pub(super) max_vram_bytes: Option<u64>,
    pub(super) runtime_headroom_bytes: u64,
    pub(super) stage_transfer_latency_ms: Option<u32>,
    pub(super) decode_bytes_per_second: Option<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitTopologyPlan {
    pub(super) context_length: u32,
    pub(super) parallel_lanes: usize,
    pub(super) estimated_decode_network_ms_per_token: Option<u32>,
    pub(super) decode_tpot_target_met: Option<bool>,
    pub(super) stages: Vec<TopologyStagePlan>,
    pub(super) throughput: Option<ThroughputEstimate>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct RuntimeSliceStagePlan {
    pub(super) stage_id: String,
    pub(super) stage_index: u32,
    pub(super) node_id: iroh::EndpointId,
    pub(super) layer_start: u32,
    pub(super) layer_end: u32,
    pub(super) parameter_bytes: u64,
}

/// Warn when last-stage decode batching is planned for a peer that cannot act
/// on it.
///
/// A peer predating `decode-batch-policy-v1` ignores
/// `StageLoad.last_stage_decode_batch` and serves correctly, just unbatched. So
/// the operator asks for batching, gets none, and sees nothing but lower
/// throughput — the silently-ignored-setting failure #2112 exists to remove.
///
/// Keyed on the stage that owns the output layers, because that is the only
/// process that reads the policy (`stage_execution.rs`), and checked per
/// generation rather than once at startup, because closed-loop placement can
/// move which peer that is across a cutover.
pub(super) fn warn_if_decode_batch_policy_unsupported(
    model_ref: &str,
    planned: Option<bool>,
    stages: &[RuntimeSliceStagePlan],
    participants: &[SplitParticipant],
) {
    if planned != Some(true) {
        return;
    }
    let Some(final_stage) = stages.iter().max_by_key(|stage| stage.stage_index) else {
        return;
    };
    let Some(peer) = participants
        .iter()
        .find(|participant| participant.node_id == final_stage.node_id)
    else {
        return;
    };
    if peer.decode_batch_policy_supported {
        return;
    }
    tracing::warn!(
        model = model_ref,
        stage_id = final_stage.stage_id,
        node_id = %final_stage.node_id.fmt_short(),
        feature = skippy_protocol::STAGE_SUBPROTOCOL_FEATURE_DECODE_BATCH_POLICY_V1,
        "last-stage decode batching was planned but the peer holding the output \
         layers does not advertise it, so decode will run unbatched; upgrade that \
         peer or expect the throughput of an unbatched final stage"
    );
}

/// How a split chooses its layer boundaries, and whether they keep moving.
///
/// These were one `auto_balance: bool`, which conflated two decisions that do
/// not always travel together. `--auto-balance` wants both: cut by measured
/// node speed, then keep re-cutting from observed stage busy time. A
/// latency-shaped deployment wants the speed-aware cut and *not* the closed
/// loop — one in-flight request produces too noisy a busy-time signal to
/// rebalance on, and the controller's propose/measure/rollback cycle costs a
/// drain and a cutover each time it tries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct SplitPlacementPolicy {
    /// Re-cut by measured node speed instead of packing the largest node
    /// first, optimising for this objective. `None` keeps capacity-only
    /// placement, which is what a split does without `--auto-balance`.
    pub(crate) speed_aware: Option<PlacementObjective>,
    /// Keep re-cutting from observed stage busy time while serving.
    pub(crate) closed_loop: bool,
}

impl SplitPlacementPolicy {
    /// Capacity-only placement: the historical default.
    pub(crate) const CAPACITY_ONLY: Self = Self {
        speed_aware: None,
        closed_loop: false,
    };

    /// What `--auto-balance` has always meant.
    pub(crate) const AUTO_BALANCE: Self = Self {
        speed_aware: Some(PlacementObjective::Throughput),
        closed_loop: true,
    };

    /// Cut for one request's total serial decode time, and leave it there.
    pub(crate) const LATENCY_RECUT: Self = Self {
        speed_aware: Some(PlacementObjective::Latency),
        closed_loop: false,
    };

    /// Whether the planner should re-cut at all.
    pub(crate) const fn recuts(self) -> bool {
        self.speed_aware.is_some()
    }

    /// The objective to re-cut for. Meaningless unless [`Self::recuts`].
    pub(crate) fn objective(self) -> PlacementObjective {
        self.speed_aware.unwrap_or_default()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitTopologyResourceInputs {
    pub(super) native_context_length: u32,
    pub(super) kv_bytes_per_token: u64,
    pub(super) recurrent_bytes_per_sequence_by_layer: Vec<u64>,
    pub(super) ctx_size_override: Option<u32>,
    pub(super) parallel_override: Option<usize>,
    /// How boundaries are chosen, and whether they keep moving.
    pub(super) placement: SplitPlacementPolicy,
    /// Weight the final stage loads beyond its layers: a split DFlash draft
    /// and the target tensors it borrows (see
    /// `loading::split_dflash_final_stage_charge`).
    pub(super) final_stage_reserve_bytes: u64,
    /// KV per token the final stage holds beyond its layers': a split DFlash
    /// draft's context, which grows with the planned context like the
    /// target's.
    pub(super) final_stage_kv_bytes_per_token: u64,
    /// Node-pair round trips; stages follow the cheapest ring when it covers
    /// every planned node.
    pub(super) pairwise_rtt: Option<PairwiseRtt>,
}

/// Per-stage capacity-model inputs resolved for a finished plan: the context
/// and lane shape the topology planner planned for, plus the KV and
/// recurrent-state costs it charged per layer. [`validate_split_capacity`]
/// re-checks every stage against this model, so boundaries moved after
/// planning — the initial-cut override — are judged by the same budget the
/// runtime's stage admissions will charge, not by weight bytes alone.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct SplitCapacityModel {
    kv_bytes_per_token: u64,
    recurrent_bytes_per_sequence_by_layer: Vec<u64>,
    context_length: u32,
    parallel_lanes: usize,
    /// Weight charged to the final stage beyond its layers.
    final_stage_reserve_bytes: u64,
    /// KV per token charged to the final stage beyond its layers'.
    final_stage_kv_bytes_per_token: u64,
    /// Whether the planner behind the validated plan already budgeted its
    /// stages against VRAM minus [`default_runtime_headroom_bytes`]. The
    /// resource-aware planners do — re-charging the same headroom here is
    /// idempotent for their output and is what judges an override-moved cut.
    /// The test-only package-identity planner budgets against raw VRAM, so
    /// its backstop charges none rather than double-counting.
    budgets_runtime_headroom: bool,
}

impl SplitCapacityModel {
    pub(super) fn new(
        resources: &SplitTopologyResourceInputs,
        context_length: u32,
        parallel_lanes: usize,
    ) -> Self {
        Self {
            kv_bytes_per_token: resources.kv_bytes_per_token,
            recurrent_bytes_per_sequence_by_layer: resources
                .recurrent_bytes_per_sequence_by_layer
                .clone(),
            context_length,
            parallel_lanes,
            final_stage_reserve_bytes: resources.final_stage_reserve_bytes,
            final_stage_kv_bytes_per_token: resources.final_stage_kv_bytes_per_token,
            budgets_runtime_headroom: true,
        }
    }

    /// Weight-only backstop for planning paths with no context model (the
    /// test-only package-identity planner). Stages are priced from the
    /// ranges they hold against the raw node budget, exactly what that
    /// planner fit them against, with no KV, recurrent, or headroom terms.
    #[cfg(test)]
    pub(super) fn weights_only() -> Self {
        Self {
            kv_bytes_per_token: 0,
            recurrent_bytes_per_sequence_by_layer: Vec::new(),
            context_length: 0,
            parallel_lanes: 1,
            final_stage_reserve_bytes: 0,
            final_stage_kv_bytes_per_token: 0,
            budgets_runtime_headroom: false,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PlannedRuntimeSliceTopology {
    pub(super) stages: Vec<RuntimeSliceStagePlan>,
    pub(super) context_length: u32,
    pub(super) slots: usize,
}

pub(super) fn plan_split_topology(input: SplitTopologyPlanInput) -> Result<SplitTopologyPlan> {
    let plan =
        plan_topology(&topology_planning_input(input)).context("plan skippy split topology")?;
    Ok(split_topology_plan(plan))
}

fn plan_split_topology_with_stage0(
    input: SplitTopologyPlanInput,
    required_stage0: iroh::EndpointId,
) -> Result<SplitTopologyPlan> {
    let input = topology_planning_input(input);
    let required_stage0 = required_stage0.to_string();
    let plan = plan_topology_with_stage0(&input, &required_stage0)
        .context("plan skippy split topology with canonical stage 0")?;
    Ok(split_topology_plan(plan))
}

fn split_topology_plan(plan: skippy_coordinator::topology::TopologyPlan) -> SplitTopologyPlan {
    SplitTopologyPlan {
        context_length: plan.context_length,
        parallel_lanes: plan.parallel_lanes,
        estimated_decode_network_ms_per_token: plan.estimated_decode_network_ms_per_token,
        decode_tpot_target_met: plan.decode_tpot_target_met,
        stages: plan.stages,
        throughput: plan.throughput,
    }
}

fn topology_planning_input(input: SplitTopologyPlanInput) -> TopologyPlanningInput {
    TopologyPlanningInput {
        native_context_length: input.native_context_length,
        layer_count: input.layer_count,
        model_weight_bytes: input.model_weight_bytes,
        layer_weight_bytes: input.layer_weight_bytes,
        kv_bytes_per_token: input.kv_bytes_per_token,
        recurrent_bytes_per_sequence_by_layer: input.recurrent_bytes_per_sequence_by_layer,
        reserved_sequence_ids: input.reserved_sequence_ids,
        minimum_nodes: input.minimum_nodes,
        nodes: input
            .nodes
            .into_iter()
            .map(|node| TopologyNode {
                node_id: node.node_id,
                detected_vram_bytes: node.detected_vram_bytes,
                max_vram_bytes: node.max_vram_bytes,
                runtime_headroom_bytes: node.runtime_headroom_bytes,
                stage_transfer_latency_ms: node.stage_transfer_latency_ms,
                decode_bytes_per_second: node.decode_bytes_per_second,
            })
            .collect(),
        context_length_override: input.context_length_override,
        parallel_lanes_override: input.parallel_lanes_override,
        target_decode_tpot_ms: input.target_decode_tpot_ms,
        auto_balance: input.auto_balance,
        placement_objective: input.placement_objective,
        pairwise_rtt: input.pairwise_rtt,
        final_layer_kv_bytes_per_token: input.final_layer_kv_bytes_per_token,
    }
}

pub(super) fn split_participants_for_stages(
    participants: &[SplitParticipant],
    stages: &[RuntimeSliceStagePlan],
) -> Vec<SplitParticipant> {
    let participant_by_node = participants
        .iter()
        .copied()
        .map(|participant| (participant.node_id, participant))
        .collect::<HashMap<_, _>>();
    stages
        .iter()
        .filter_map(|stage| participant_by_node.get(&stage.node_id).copied())
        .collect()
}

#[cfg(test)]
pub(super) fn plan_runtime_slice_topology_with_resources(
    topology_id: &str,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    excluded: &[SplitParticipantExclusion],
    resources: SplitTopologyResourceInputs,
) -> Result<PlannedRuntimeSliceTopology> {
    plan_runtime_slice_topology_with_resources_and_stage0(
        topology_id,
        model_ref,
        package,
        participants,
        excluded,
        resources,
        None,
    )
}

pub(super) fn plan_runtime_slice_topology_with_resources_and_stage0(
    topology_id: &str,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    excluded: &[SplitParticipantExclusion],
    resources: SplitTopologyResourceInputs,
    required_stage0: Option<iroh::EndpointId>,
) -> Result<PlannedRuntimeSliceTopology> {
    tracing::info!(
        topology_id,
        model_ref,
        participants = ?split_participant_labels(participants),
        layer_count = package.layer_count,
        native_context_length = resources.native_context_length,
        "planning resource-aware split runtime topology"
    );

    let participant_by_id = participant_index_by_id(participants);
    let plan_auto_balance = resources.placement.recuts();
    // The initial-cut override is an acceptance-test knob for the *controller*,
    // so it is gated on the closed loop and not on "did we re-cut". A
    // latency-shaped plan re-cuts and runs no controller, so letting the
    // variable move its boundaries would replace a deliberate min-sum cut with
    // an arbitrary one that nothing then corrects — the exact case
    // `apply_initial_cut_override` documents as "nothing watching it".
    let closed_loop_placement = resources.placement.closed_loop;
    let capacity_resources = resources.clone();
    let plan_input = runtime_slice_plan_input(package, participants, resources.clone());
    let plan = plan_runtime_slice_topology_result(
        SplitPlanAttempt {
            topology_id,
            model_ref,
            package,
            participants,
            excluded,
            resources,
        },
        plan_input,
        required_stage0,
    )?;

    let plan_labels = PlannedSliceTopologyLabels {
        context_length: plan.context_length,
        slots: plan.parallel_lanes,
        estimated_decode_network_ms_per_token: plan.estimated_decode_network_ms_per_token,
        decode_tpot_target_met: plan.decode_tpot_target_met,
        auto_balance_applied: plan.throughput.is_some(),
        stage_decode_ms: plan.throughput.as_ref().map(stage_decode_ms_labels),
        stage_idle_pct: plan.throughput.as_ref().map(stage_idle_pct_labels),
    };
    let mut stages = map_runtime_slice_stages(plan.stages, &participant_by_id)?;
    stages.sort_by_key(|stage| stage.stage_index);
    apply_initial_cut_override(&mut stages, package, closed_loop_placement);
    let capacity = SplitCapacityModel::new(
        &capacity_resources,
        plan.context_length,
        plan.parallel_lanes,
    );
    validate_split_capacity(
        model_ref,
        package,
        participants,
        &stages,
        excluded,
        &capacity,
    )?;
    log_planned_slice_topology(
        topology_id,
        model_ref,
        plan_auto_balance,
        plan_labels,
        &stages,
    );
    Ok(PlannedRuntimeSliceTopology {
        stages,
        context_length: plan.context_length,
        slots: plan.parallel_lanes,
    })
}

/// Summary of a finished plan, captured before its stages are mapped so the
/// placement summary can be logged after capacity validation.
struct PlannedSliceTopologyLabels {
    context_length: u32,
    slots: usize,
    estimated_decode_network_ms_per_token: Option<u32>,
    decode_tpot_target_met: Option<bool>,
    auto_balance_applied: bool,
    stage_decode_ms: Option<Vec<String>>,
    stage_idle_pct: Option<Vec<String>>,
}

/// Log the planned placement, calling out a speed-aware request that fell back
/// to the memory-only cut because a placed peer has no measured speed.
///
/// `speed_aware_placement_requested` rather than `auto_balance_requested`: a
/// latency-shaped plan re-cuts by speed without running the controller, so
/// naming the field after `--auto-balance` would report a controller that is
/// not there.
fn log_planned_slice_topology(
    topology_id: &str,
    model_ref: &str,
    plan_auto_balance: bool,
    labels: PlannedSliceTopologyLabels,
    stages: &[RuntimeSliceStagePlan],
) {
    let PlannedSliceTopologyLabels {
        context_length,
        slots,
        estimated_decode_network_ms_per_token,
        decode_tpot_target_met,
        auto_balance_applied,
        stage_decode_ms,
        stage_idle_pct,
    } = labels;
    if plan_auto_balance && !auto_balance_applied {
        tracing::warn!(
            model_ref,
            "speed-aware placement requested but at least one placed peer has no measured decode speed; keeping the memory-only placement"
        );
    }
    tracing::info!(
        topology_id,
        model_ref,
        context_length,
        slots,
        estimated_decode_network_ms_per_token,
        decode_tpot_target_met,
        stages = ?split_stage_plan_labels(stages),
        speed_aware_placement_requested = plan_auto_balance,
        auto_balance_applied,
        stage_decode_ms = ?stage_decode_ms,
        stage_idle_pct = ?stage_idle_pct,
        "planned resource-aware split runtime topology"
    );
}

pub(super) fn plan_locked_runtime_slice_topology_with_resources(
    topology_id: &str,
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    excluded: &[SplitParticipantExclusion],
    resources: SplitTopologyResourceInputs,
    locked_stages: &[LockedSplitStageAssignment],
) -> Result<PlannedRuntimeSliceTopology> {
    tracing::info!(
        topology_id,
        model_ref,
        participants = ?split_participant_labels(participants),
        layer_count = package.layer_count,
        native_context_length = resources.native_context_length,
        "planning locked resource-aware split runtime topology"
    );

    let participant_by_id = participant_index_by_id(participants);
    let locked_stages = locked_stages
        .iter()
        .map(|stage| LockedTopologyStage {
            node_id: stage.node_id.to_string(),
            layer_start: stage.layer_start,
            layer_end: stage.layer_end,
        })
        .collect::<Vec<_>>();
    let capacity_resources = resources.clone();
    let input = runtime_slice_plan_input(package, participants, resources);
    let plan = plan_locked_topology(&topology_planning_input(input), &locked_stages)
        .context("validate locked skippy split topology")?;
    let mut stages = map_runtime_slice_stages(plan.stages, &participant_by_id)?;
    stages.sort_by_key(|stage| stage.stage_index);
    let capacity = SplitCapacityModel::new(
        &capacity_resources,
        plan.context_length,
        plan.parallel_lanes,
    );
    validate_split_capacity(
        model_ref,
        package,
        participants,
        &stages,
        excluded,
        &capacity,
    )?;
    tracing::info!(
        topology_id,
        model_ref,
        context_length = plan.context_length,
        slots = plan.parallel_lanes,
        estimated_decode_network_ms_per_token = plan.estimated_decode_network_ms_per_token,
        decode_tpot_target_met = plan.decode_tpot_target_met,
        stages = ?split_stage_plan_labels(&stages),
        "validated locked split runtime topology"
    );
    Ok(PlannedRuntimeSliceTopology {
        stages,
        context_length: plan.context_length,
        slots: plan.parallel_lanes,
    })
}

struct SplitPlanAttempt<'a> {
    topology_id: &'a str,
    model_ref: &'a str,
    package: &'a skippy::SkippyPackageIdentity,
    participants: &'a [SplitParticipant],
    excluded: &'a [SplitParticipantExclusion],
    resources: SplitTopologyResourceInputs,
}

fn plan_runtime_slice_topology_result(
    attempt: SplitPlanAttempt<'_>,
    plan_input: SplitTopologyPlanInput,
    required_stage0: Option<iroh::EndpointId>,
) -> Result<SplitTopologyPlan> {
    let result = match required_stage0 {
        Some(node_id) => plan_split_topology_with_stage0(plan_input, node_id),
        None => plan_split_topology(plan_input),
    };
    match result {
        Ok(plan) => Ok(plan),
        Err(err) => {
            let reason = split_topology_failure_reason(
                attempt.model_ref,
                attempt.package,
                attempt.participants,
                attempt.excluded,
                attempt.resources,
            );
            tracing::warn!(
                topology_id = attempt.topology_id,
                model_ref = attempt.model_ref,
                error = %err,
                reason = %reason,
                participants = ?split_participant_labels(attempt.participants),
                excluded = ?split_participant_exclusion_labels(attempt.excluded),
                "failed to plan resource-aware split runtime topology"
            );
            Err(err.context(reason))
        }
    }
}

/// A throughput re-cut of a running split, from measured per-node rates.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct MeasuredRebalance {
    pub(super) boundaries: Vec<(iroh::EndpointId, u32, u32)>,
    pub(super) bottleneck_before_nanos: u64,
    pub(super) bottleneck_after_nanos: u64,
}

/// Re-cut `stages` (same nodes, same order) so stage decode times balance
/// under `measured_rates` (weight bytes per busy second, per stage node).
/// `None` when a node has no measurement, no feasible cut exists, or the
/// current cut is already the balanced one.
pub(super) fn measured_rebalance(
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    resources: SplitTopologyResourceInputs,
    stages: &[RuntimeSliceStagePlan],
    context_length: u32,
    parallel_lanes: usize,
    measured_rates: &HashMap<iroh::EndpointId, u64>,
) -> Option<MeasuredRebalance> {
    let measured = participants
        .iter()
        .map(|participant| {
            participant.with_decode_speed(measured_rates.get(&participant.node_id).copied())
        })
        .collect::<Vec<_>>();
    let input = topology_planning_input(runtime_slice_plan_input(package, &measured, resources));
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
    let before = estimate_plan_throughput(&input, &current)?;
    let rebalanced = rebalance_topology(&input, &current)?;
    let after = rebalanced.throughput.as_ref()?;
    let node_by_id = stages
        .iter()
        .map(|stage| (stage.node_id.to_string(), stage.node_id))
        .collect::<HashMap<_, _>>();
    let boundaries = rebalanced
        .stages
        .iter()
        .map(|stage| {
            node_by_id
                .get(&stage.node_id)
                .map(|node| (*node, stage.layer_start, stage.layer_end))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(MeasuredRebalance {
        boundaries,
        bottleneck_before_nanos: before.bottleneck_decode_nanos,
        bottleneck_after_nanos: after.bottleneck_decode_nanos,
    })
}

/// `stage-N@node:ms` per stage, for plan logs.
pub(super) fn stage_decode_ms_labels(throughput: &ThroughputEstimate) -> Vec<String> {
    throughput
        .stages
        .iter()
        .map(|stage| {
            format!(
                "stage-{}:{}..{}:{:.1}ms",
                stage.stage_index,
                stage.layer_start,
                stage.layer_end,
                stage.decode_nanos as f64 / 1_000_000.0
            )
        })
        .collect()
}

/// Share of each pipeline cycle a stage waits on the bottleneck, as percent.
pub(super) fn stage_idle_pct_labels(throughput: &ThroughputEstimate) -> Vec<String> {
    throughput
        .idle_basis_points()
        .into_iter()
        .enumerate()
        .map(|(index, idle)| format!("stage-{index}:{:.0}%", f64::from(idle) / 100.0))
        .collect()
}

fn participant_index_by_id(participants: &[SplitParticipant]) -> HashMap<String, SplitParticipant> {
    participants
        .iter()
        .copied()
        .map(|participant| (participant.node_id.to_string(), participant))
        .collect()
}

fn runtime_slice_plan_input(
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    resources: SplitTopologyResourceInputs,
) -> SplitTopologyPlanInput {
    SplitTopologyPlanInput {
        native_context_length: resources.native_context_length,
        layer_count: package.layer_count,
        model_weight_bytes: package
            .source_model_bytes
            .saturating_add(resources.final_stage_reserve_bytes),
        layer_weight_bytes: if resources.final_stage_reserve_bytes == 0 {
            package_layer_weight_bytes(package)
        } else {
            charged_layer_weight_bytes(package, resources.final_stage_reserve_bytes)
        },
        kv_bytes_per_token: resources.kv_bytes_per_token,
        final_layer_kv_bytes_per_token: resources.final_stage_kv_bytes_per_token,
        recurrent_bytes_per_sequence_by_layer: resources.recurrent_bytes_per_sequence_by_layer,
        reserved_sequence_ids: 0,
        context_length_override: resources.ctx_size_override,
        parallel_lanes_override: resources.parallel_override,
        target_decode_tpot_ms: Some(DEFAULT_TARGET_DECODE_TPOT_MS),
        minimum_nodes: super::local::SPLIT_DEFAULT_MIN_PARTICIPANTS,
        nodes: participants
            .iter()
            .map(|participant| SplitTopologyPlanNode {
                node_id: participant.node_id.to_string(),
                detected_vram_bytes: participant.vram_bytes,
                max_vram_bytes: Some(participant.vram_bytes),
                runtime_headroom_bytes: default_runtime_headroom_bytes(participant.vram_bytes),
                stage_transfer_latency_ms: participant.rtt_ms,
                decode_bytes_per_second: participant.decode_bytes_per_second,
            })
            .collect(),
        auto_balance: resources.placement.recuts(),
        placement_objective: resources.placement.objective(),
        pairwise_rtt: resources.pairwise_rtt,
    }
}

/// Starting boundaries for an auto-balance acceptance test, read from
/// `MESH_LLM_AUTO_BALANCE_INITIAL_CUT` as the layer index ending each stage but
/// the last (`12` for a two-stage 12/24 cut, `12,24` for three stages).
///
/// The controller can only be exercised from a placement worth correcting, and
/// the planner's own paths do not produce one: speed-balanced placement starts
/// at the answer, and the memory-first cut it replaced starts somewhere fatal —
/// it filled the first node to its budget, chose 35 of 36 layers, and the node
/// died before the first window closed. An explicit cut lets a test start from
/// a placement that is deliberately wrong but survivable.
///
/// Nothing here trusts the value: the plan it produces goes through
/// `validate_split_capacity` like any other, so a cut that does not fit is
/// rejected rather than loaded.
fn initial_cut_override() -> Option<Vec<u32>> {
    parse_initial_cut(&std::env::var("MESH_LLM_AUTO_BALANCE_INITIAL_CUT").ok()?)
}

/// Layer indices ending each stage but the last. Every stage must hold at least
/// one layer, so the boundaries strictly increase and none may be zero.
fn parse_initial_cut(raw: &str) -> Option<Vec<u32>> {
    let boundaries = raw
        .split(',')
        .map(|part| part.trim().parse::<u32>().ok())
        .collect::<Option<Vec<_>>>()?;
    (!boundaries.is_empty()
        && boundaries[0] > 0
        && boundaries.windows(2).all(|pair| pair[0] < pair[1]))
    .then_some(boundaries)
}

/// Repoint an already-planned topology at [`initial_cut_override`]'s
/// boundaries.
///
/// Only for `--auto-balance` plans. The override is an acceptance-test knob for
/// the controller, and the controller only exists on an auto-balancing split;
/// letting the variable move boundaries on an ordinary fixed split would change
/// placement with nothing watching it.
fn apply_initial_cut_override(
    stages: &mut [RuntimeSliceStagePlan],
    package: &skippy::SkippyPackageIdentity,
    auto_balance: bool,
) {
    if !auto_balance {
        return;
    }
    if let Some(boundaries) = initial_cut_override() {
        apply_boundaries(stages, &boundaries, package.layer_count);
        reprice_stages(stages, package);
    }
}

/// Recompute each stage's weight bytes for the range it now holds.
///
/// [`validate_split_capacity`] re-prices a stage from its range before
/// applying the planner's capacity model, so leaving the planner's original
/// totals behind after moving the boundaries would have it approve an
/// override against the weights of a cut that no longer exists — and
/// admissions are built from the new ranges, not the old ones.
fn reprice_stages(stages: &mut [RuntimeSliceStagePlan], package: &skippy::SkippyPackageIdentity) {
    for stage in stages {
        stage.parameter_bytes = repriced_stage_weight_bytes(
            &package.layer_weight_bytes,
            package.source_model_bytes,
            package.layer_count,
            stage.layer_start,
            stage.layer_end,
        );
    }
}

/// Per-layer weights covering every layer, exactly what the topology planner
/// prices ranges from: the package's per-layer detail when complete,
/// otherwise an even share of the model.
fn planner_layer_weight_bytes(package: &skippy::SkippyPackageIdentity) -> Vec<u64> {
    let layer_weights = package_layer_weight_bytes(package);
    if layer_weights.len() == package.layer_count as usize {
        return layer_weights;
    }
    let per_layer = package
        .source_model_bytes
        .div_ceil(u64::from(package.layer_count.max(1)));
    vec![per_layer; package.layer_count as usize]
}

/// [`planner_layer_weight_bytes`] with `final_stage_reserve` added to the
/// last layer, which every plan keeps on the final stage.
fn charged_layer_weight_bytes(
    package: &skippy::SkippyPackageIdentity,
    final_stage_reserve: u64,
) -> Vec<u64> {
    let mut weights = planner_layer_weight_bytes(package);
    if let Some(last) = weights.last_mut() {
        *last = last.saturating_add(final_stage_reserve);
    }
    weights
}

/// Per-layer recurrent-state bytes, mirroring the topology planner: the
/// declared per-layer costs when complete for every layer, otherwise zero.
fn planner_recurrent_bytes_by_layer(recurrent: &[u64], layer_count: u32) -> Vec<u64> {
    if recurrent.len() == layer_count as usize {
        return recurrent.to_vec();
    }
    vec![0; layer_count as usize]
}

/// Ask Skippy to recheck a stage against the same lane-scaled KV, recurrent,
/// and compute-reserve costs used by its topology planner.
fn stage_required_bytes(
    stage: &RuntimeSliceStagePlan,
    layer_weights: &[u64],
    recurrent_by_layer: &[u64],
    kv_per_layer: u64,
    context_length: u32,
    parallel_lanes: usize,
) -> u64 {
    required_stage_bytes(
        layer_weights,
        recurrent_by_layer,
        kv_per_layer,
        context_length,
        parallel_lanes,
        stage.layer_start,
        stage.layer_end,
    )
    .unwrap_or(u64::MAX)
}

/// Move the cut to `boundaries`, keeping each stage's node and order. Ignored
/// when the boundaries do not describe this topology, so a stale value in the
/// environment cannot silently produce a different split than it names.
fn apply_boundaries(stages: &mut [RuntimeSliceStagePlan], boundaries: &[u32], layer_count: u32) {
    if boundaries.len() + 1 != stages.len() || boundaries[boundaries.len() - 1] >= layer_count {
        tracing::warn!(
            ?boundaries,
            stages = stages.len(),
            layer_count,
            "ignoring MESH_LLM_AUTO_BALANCE_INITIAL_CUT: it does not describe this topology"
        );
        return;
    }
    let mut start = 0u32;
    for (index, stage) in stages.iter_mut().enumerate() {
        let end = boundaries.get(index).copied().unwrap_or(layer_count);
        stage.layer_start = start;
        stage.layer_end = end;
        start = end;
    }
    tracing::warn!(
        ?boundaries,
        "starting from MESH_LLM_AUTO_BALANCE_INITIAL_CUT instead of planned placement"
    );
}

fn package_layer_weight_bytes(package: &skippy::SkippyPackageIdentity) -> Vec<u64> {
    if package.layer_weight_bytes.len() == package.layer_count as usize {
        return package.layer_weight_bytes.clone();
    }
    Vec::new()
}

fn map_runtime_slice_stages(
    stages: Vec<TopologyStagePlan>,
    participant_by_id: &HashMap<String, SplitParticipant>,
) -> Result<Vec<RuntimeSliceStagePlan>> {
    stages
        .into_iter()
        .map(|stage| {
            let participant = participant_by_id.get(&stage.node_id).ok_or_else(|| {
                anyhow::anyhow!("topology planner returned unknown node {}", stage.node_id)
            })?;
            Ok(RuntimeSliceStagePlan {
                stage_id: stage.stage_id,
                stage_index: stage.stage_index,
                node_id: participant.node_id,
                layer_start: stage.layer_start,
                layer_end: stage.layer_end,
                parameter_bytes: stage.parameter_bytes,
            })
        })
        .collect()
}

fn split_topology_failure_reason(
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    excluded: &[SplitParticipantExclusion],
    resources: SplitTopologyResourceInputs,
) -> String {
    let minimum_context = minimum_valid_context(resources.native_context_length);
    let evaluated_context = resources.ctx_size_override.unwrap_or(minimum_context);
    let evaluated_lanes = resources.parallel_override.unwrap_or(1).max(1);
    let weight_per_layer = package
        .source_model_bytes
        .div_ceil(u64::from(package.layer_count.max(1)));
    let kv_per_layer = resources
        .kv_bytes_per_token
        .div_ceil(u64::from(package.layer_count.max(1)));
    let bytes_per_layer = split_candidate_bytes_per_layer(
        weight_per_layer,
        kv_per_layer,
        evaluated_context,
        evaluated_lanes,
    );
    let total_usable_vram = participants
        .iter()
        .map(|participant| {
            participant
                .vram_bytes
                .saturating_sub(default_runtime_headroom_bytes(participant.vram_bytes))
        })
        .sum::<u64>();
    let max_placeable_layers = participants
        .iter()
        .map(|participant| {
            max_layers_for_participant(
                participant.vram_bytes,
                default_runtime_headroom_bytes(participant.vram_bytes),
                bytes_per_layer,
            )
        })
        .sum::<u64>();
    let estimated_total_bytes = bytes_per_layer.saturating_mul(u64::from(package.layer_count));

    format!(
        "split_capacity_shortfall: unable to plan split topology for {model_ref}: native_context={}, minimum_context={}, evaluated_context={}, evaluated_lanes={}, layer_count={}, estimated_bytes_per_layer={}, estimated_total_bytes={}, total_usable_vram={}, max_placeable_layers_at_evaluated_shape={}/{}; participants [{}]; excluded [{}]",
        resources.native_context_length,
        minimum_context,
        evaluated_context,
        evaluated_lanes,
        package.layer_count,
        format_gb(bytes_per_layer),
        format_gb(estimated_total_bytes),
        format_gb(total_usable_vram),
        max_placeable_layers,
        package.layer_count,
        split_topology_fit_labels(participants, bytes_per_layer).join(", "),
        split_participant_exclusion_labels(excluded).join(", ")
    )
}

fn split_candidate_bytes_per_layer(
    weight_per_layer: u64,
    kv_per_layer: u64,
    context_length: u32,
    parallel_lanes: usize,
) -> u64 {
    diagnostic_candidate_bytes_per_layer(
        weight_per_layer,
        kv_per_layer,
        context_length,
        parallel_lanes,
    )
}

fn max_layers_for_participant(
    vram_bytes: u64,
    runtime_headroom_bytes: u64,
    bytes_per_layer: u64,
) -> u64 {
    if bytes_per_layer == 0 {
        return 0;
    }
    vram_bytes.saturating_sub(runtime_headroom_bytes) / bytes_per_layer
}

fn split_topology_fit_labels(
    participants: &[SplitParticipant],
    bytes_per_layer: u64,
) -> Vec<String> {
    participants
        .iter()
        .map(|participant| {
            let headroom = default_runtime_headroom_bytes(participant.vram_bytes);
            let usable = participant.vram_bytes.saturating_sub(headroom);
            let max_layers =
                max_layers_for_participant(participant.vram_bytes, headroom, bytes_per_layer);
            format!(
                "{}:budget={} headroom={} usable={} max_layers={}",
                participant.node_id.fmt_short(),
                format_gb(participant.vram_bytes),
                format_gb(headroom),
                format_gb(usable),
                max_layers
            )
        })
        .collect()
}

pub(super) fn split_participant_labels(participants: &[SplitParticipant]) -> Vec<String> {
    participants
        .iter()
        .map(|participant| {
            format!(
                "{}:{} cached={} missing={} rtt={}ms transfer={}",
                participant.node_id.fmt_short(),
                format_gb(participant.vram_bytes),
                format_gb(participant.cached_slice_bytes),
                format_gb(participant.missing_artifact_bytes),
                participant.rtt_ms.unwrap_or_default(),
                participant.artifact_transfer_supported
            )
        })
        .collect()
}

pub(super) fn split_participant_exclusion_labels(
    excluded: &[SplitParticipantExclusion],
) -> Vec<String> {
    excluded
        .iter()
        .map(|exclusion| {
            format!(
                "{}:{}",
                exclusion.node_id.fmt_short(),
                exclusion.reason.as_str()
            )
        })
        .collect()
}

/// Validate a finished split placement against aggregate mesh capacity and
/// the topology planner's per-node capacity model.
///
/// The per-stage check re-runs the planner's own budgeting — usable VRAM
/// after runtime headroom, context-scaled KV charged at the compute reserve,
/// and lane-scaled recurrent state — over the ranges the stages actually
/// hold. For planner-produced placement this is idempotent: the planner never
/// emits a stage exceeding the same budget it planned with. For boundaries
/// moved after planning by `apply_initial_cut_override` it is the only real
/// check, because the planner never saw the overridden cut.
pub(super) fn validate_split_capacity(
    model_ref: &str,
    package: &skippy::SkippyPackageIdentity,
    participants: &[SplitParticipant],
    stages: &[RuntimeSliceStagePlan],
    excluded: &[SplitParticipantExclusion],
    capacity: &SplitCapacityModel,
) -> Result<()> {
    let total_vram_bytes = participants
        .iter()
        .map(|participant| participant.vram_bytes)
        .sum::<u64>();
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

    let vram_by_node = participants
        .iter()
        .map(|participant| (participant.node_id, participant.vram_bytes))
        .collect::<HashMap<_, _>>();
    let layer_weights = charged_layer_weight_bytes(package, capacity.final_stage_reserve_bytes);
    let recurrent_by_layer = planner_recurrent_bytes_by_layer(
        &capacity.recurrent_bytes_per_sequence_by_layer,
        package.layer_count,
    );
    let kv_per_layer = capacity
        .kv_bytes_per_token
        .div_ceil(u64::from(package.layer_count.max(1)));
    for stage in stages {
        let node_vram = vram_by_node
            .get(&stage.node_id)
            .copied()
            .unwrap_or_default();
        let headroom = if capacity.budgets_runtime_headroom {
            default_runtime_headroom_bytes(node_vram)
        } else {
            0
        };
        let usable_vram_bytes = node_vram.saturating_sub(headroom);
        let required_bytes = stage_required_bytes(
            stage,
            &layer_weights,
            &recurrent_by_layer,
            kv_per_layer,
            capacity.context_length,
            capacity.parallel_lanes,
        )
        .saturating_add(if stage.layer_end >= package.layer_count {
            context_scaled_kv_bytes(
                capacity.final_stage_kv_bytes_per_token,
                capacity.context_length,
                capacity.parallel_lanes,
            )
            .unwrap_or(u64::MAX)
        } else {
            0
        });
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
    }
    Ok(())
}

pub(super) fn format_aggregate_split_capacity_error(
    model_ref: &str,
    required_bytes: u64,
    available_bytes: u64,
    participants: &[SplitParticipant],
    excluded: &[SplitParticipantExclusion],
) -> String {
    SplitCapacityReadinessReport::new(required_bytes, available_bytes, participants, excluded)
        .error_message(model_ref)
}

pub(super) fn format_gb(bytes: u64) -> String {
    format!("{:.1}GB", bytes as f64 / 1e9)
}

pub(super) fn split_stage_plan_labels(stages: &[RuntimeSliceStagePlan]) -> Vec<String> {
    stages
        .iter()
        .map(|stage| {
            format!(
                "{}:{}:{}..{}",
                stage.stage_id,
                stage.node_id.fmt_short(),
                stage.layer_start,
                stage.layer_end
            )
        })
        .collect()
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct SplitCapacityReadinessReport {
    required_bytes: u64,
    available_bytes: u64,
    missing_bytes: u64,
    participants: Vec<SplitParticipant>,
    excluded: Vec<SplitParticipantExclusion>,
}

impl SplitCapacityReadinessReport {
    fn new(
        required_bytes: u64,
        available_bytes: u64,
        participants: &[SplitParticipant],
        excluded: &[SplitParticipantExclusion],
    ) -> Self {
        Self {
            required_bytes,
            available_bytes,
            missing_bytes: required_bytes.saturating_sub(available_bytes),
            participants: participants.to_vec(),
            excluded: excluded.to_vec(),
        }
    }

    fn error_message(&self, model_ref: &str) -> String {
        let mut message = format!(
            "split_capacity_shortfall: aggregate split capacity for {model_ref} requires {}, mesh has {} across {} participant(s), short by {}",
            format_gb(self.required_bytes),
            format_gb(self.available_bytes),
            self.participants.len(),
            format_gb(self.missing_bytes)
        );
        if !self.participants.is_empty() {
            message.push_str("; participants [");
            message.push_str(&split_participant_labels(&self.participants).join(", "));
            message.push(']');
        }
        if !self.excluded.is_empty() {
            message.push_str("; excluded [");
            message.push_str(&split_participant_exclusion_labels(&self.excluded).join(", "));
            message.push(']');
        }
        message
    }
}

#[cfg(test)]
mod tests {
    use super::super::local_package::SplitParticipantExclusionReason;
    use super::*;
    use iroh::SecretKey;
    use std::path::PathBuf;

    fn stage(index: u32, seed: u8, layer_start: u32, layer_end: u32) -> RuntimeSliceStagePlan {
        RuntimeSliceStagePlan {
            stage_id: format!("stage-{index}"),
            stage_index: index,
            node_id: make_id(seed),
            layer_start,
            layer_end,
            parameter_bytes: 0,
        }
    }

    #[test]
    fn node_headroom_covers_the_compute_graph_floor() {
        // 12 GB budget: the proportional 10% alone left a stage priced 3.3 GB
        // under what it went on to use.
        for vram_gb in [4u64, 8, 12, 16] {
            let vram = vram_gb * 1024 * 1024 * 1024;
            let headroom = default_runtime_headroom_bytes(vram);
            assert!(
                headroom >= 1024 * 1024 * 1024,
                "{vram_gb} GB node reserved {headroom} B, under the compute-graph floor"
            );
            assert!(
                headroom >= vram / 10,
                "{vram_gb} GB node lost the 10% share"
            );
            assert!(headroom < vram, "{vram_gb} GB node reserved everything");
        }
    }

    #[test]
    fn large_nodes_keep_the_proportional_share() {
        let eighty_gb = 80 * 1024 * 1024 * 1024;
        assert_eq!(default_runtime_headroom_bytes(eighty_gb), eighty_gb / 10);
    }

    #[test]
    fn small_nodes_are_not_reserved_out_of_existence() {
        let one_gb = 1024 * 1024 * 1024;
        assert_eq!(default_runtime_headroom_bytes(one_gb), one_gb / 2);
        assert_eq!(default_runtime_headroom_bytes(0), 0);
    }

    #[test]
    fn an_override_reprices_every_stage_for_its_new_range() {
        // validate_split_capacity prices a stage from parameter_bytes, so a
        // moved boundary with stale weights would be checked against a cut
        // that no longer exists.
        let mut pkg = package(36, 36 * 100);
        pkg.layer_weight_bytes = (0..36).map(|_| 100u64).collect();
        let mut stages = vec![stage(0, 1, 0, 18), stage(1, 2, 18, 36)];
        for s in stages.iter_mut() {
            s.parameter_bytes = 1_800;
        }
        apply_boundaries(&mut stages, &[12], 36);
        reprice_stages(&mut stages, &pkg);
        assert_eq!(stages[0].parameter_bytes, 12 * 100);
        assert_eq!(stages[1].parameter_bytes, 24 * 100);
    }

    #[test]
    fn repricing_falls_back_to_an_even_share_without_per_layer_weights() {
        let pkg = package(36, 3_600);
        let mut stages = vec![stage(0, 1, 0, 18), stage(1, 2, 18, 36)];
        apply_boundaries(&mut stages, &[12], 36);
        reprice_stages(&mut stages, &pkg);
        assert_eq!(stages[0].parameter_bytes, 12 * 100);
        assert_eq!(stages[1].parameter_bytes, 24 * 100);
    }

    const GIB: u64 = 1024 * 1024 * 1024;

    /// An overridden 12/24 cut of a 24-layer, 24 GiB model on two 20 GiB
    /// nodes: 12 GiB of weights per node leaves 6 GiB of usable budget for
    /// KV, compute reserve, and recurrent state.
    fn overridden_stages() -> (
        skippy::SkippyPackageIdentity,
        Vec<SplitParticipant>,
        Vec<RuntimeSliceStagePlan>,
    ) {
        let mut pkg = package(24, 24 * GIB);
        pkg.layer_weight_bytes = vec![GIB; 24];
        let participants = vec![participant(1, 20 * GIB), participant(2, 20 * GIB)];
        let mut stages = vec![stage(0, 1, 0, 12), stage(1, 2, 12, 24)];
        apply_boundaries(&mut stages, &[12], 24);
        reprice_stages(&mut stages, &pkg);
        (pkg, participants, stages)
    }

    fn capacity_model(
        kv_bytes_per_token: u64,
        recurrent_bytes_per_sequence_by_layer: Vec<u64>,
        context_length: u32,
        parallel_lanes: usize,
    ) -> SplitCapacityModel {
        SplitCapacityModel {
            kv_bytes_per_token,
            recurrent_bytes_per_sequence_by_layer,
            context_length,
            parallel_lanes,
            budgets_runtime_headroom: true,
            final_stage_reserve_bytes: 0,
            final_stage_kv_bytes_per_token: 0,
        }
    }

    #[test]
    fn an_overridden_cut_that_fits_the_planner_budget_validates() {
        let (pkg, participants, stages) = overridden_stages();
        validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &capacity_model(128, Vec::new(), 65_536, 1),
        )
        .expect("12 GiB of weights plus negligible KV fits an 18 GiB usable budget");
    }

    #[test]
    fn a_split_dflash_final_stage_is_charged_for_the_tensors_its_draft_borrows() {
        let (pkg, participants, stages) = overridden_stages();
        let charged = |reserve| SplitCapacityModel {
            final_stage_reserve_bytes: reserve,
            ..capacity_model(128, Vec::new(), 65_536, 1)
        };
        // 12 GiB of layers fit 18 GiB usable with room for a 1 GiB embedding.
        validate_split_capacity("model-a", &pkg, &participants, &stages, &[], &charged(GIB))
            .expect("the borrowed embeddings fit beside the final stage's layers");
        // 7 GiB more does not fit the final stage, though stage 0 is unchanged.
        let error = validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &charged(7 * GIB),
        )
        .expect_err("the final stage must pay for what its draft borrows");
        assert!(error.to_string().contains("stage-1"), "{error}");
        // The planner prices the same bytes into the final layer.
        assert_eq!(
            charged_layer_weight_bytes(&pkg, GIB).last(),
            Some(&(2 * GIB))
        );
    }

    #[test]
    fn a_split_dflash_final_stage_is_charged_for_its_draft_context() {
        let (pkg, participants, stages) = overridden_stages();
        let charged = |kv_bytes_per_token| SplitCapacityModel {
            final_stage_kv_bytes_per_token: kv_bytes_per_token,
            ..capacity_model(128, Vec::new(), 65_536, 1)
        };
        validate_split_capacity("model-a", &pkg, &participants, &stages, &[], &charged(0))
            .expect("the final stage fits without a draft context");
        // 128 KiB a token over 64K tokens is 8 GiB (9.4 with the compute
        // reserve), more than the final stage has left.
        let error = validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &charged(128 * 1024),
        )
        .expect_err("the final stage must pay for its draft's context");
        assert!(error.to_string().contains("stage-1"), "{error}");
    }

    #[test]
    fn an_override_that_fits_by_weights_but_exceeds_the_kv_budget_is_rejected() {
        let (pkg, participants, stages) = overridden_stages();
        // ~12.9 GB of context-scaled KV per stage on top of 12 GiB of weights
        // blows the 18 GiB usable budget even though the weights alone fit.
        let error = validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &capacity_model(4_000_000, Vec::new(), 65_536, 1),
        )
        .expect_err("weights that fit must not approve a cut exceeding the KV budget");
        assert!(
            error.to_string().contains("context-scaled KV"),
            "error should name the KV terms: {error}"
        );
    }

    #[test]
    fn an_override_that_exceeds_the_lane_scaled_kv_budget_is_rejected() {
        let (pkg, participants, stages) = overridden_stages();
        let kv_bytes_per_token = 24 * 4096;
        validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &capacity_model(kv_bytes_per_token, Vec::new(), 65_536, 1),
        )
        .expect("one lane of KV fits beside the weights");
        let error = validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &capacity_model(kv_bytes_per_token, Vec::new(), 65_536, 4),
        )
        .expect_err("four lanes of KV must exceed the same node budget");
        assert!(error.to_string().contains("context-scaled KV"));
    }

    #[test]
    fn an_override_that_exceeds_the_lane_scaled_recurrent_budget_is_rejected() {
        let (pkg, participants, stages) = overridden_stages();
        let recurrent = vec![256 * 1024 * 1024; 24];
        // One lane of recurrent state fits; four lanes of the same state do
        // not — recurrent cost scales with lanes, weights do not.
        validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &capacity_model(0, recurrent.clone(), 65_536, 1),
        )
        .expect("a single recurrent lane fits beside the weights");
        let error = validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &capacity_model(0, recurrent, 65_536, 4),
        )
        .expect_err("four recurrent lanes must exceed the budget the weights left");
        assert!(
            error.to_string().contains("recurrent state"),
            "error should name the recurrent terms: {error}"
        );
    }

    #[test]
    fn weights_that_only_fit_before_runtime_headroom_are_rejected() {
        // 13.5 GB of weights per stage on 13.9 GB nodes fit the old raw-VRAM
        // check; the planner's 10% headroom leaves 12.51 GB usable, so the
        // same placement is rejected.
        let weights_per_layer = 1_125_000_000u64;
        let mut pkg = package(24, weights_per_layer * 24);
        pkg.layer_weight_bytes = vec![weights_per_layer; 24];
        let participants = vec![
            participant(1, 13_900_000_000),
            participant(2, 13_900_000_000),
        ];
        let mut stages = vec![stage(0, 1, 0, 12), stage(1, 2, 12, 24)];
        apply_boundaries(&mut stages, &[12], 24);
        reprice_stages(&mut stages, &pkg);
        assert_eq!(stages[0].parameter_bytes, weights_per_layer * 12);
        let error = validate_split_capacity(
            "model-a",
            &pkg,
            &participants,
            &stages,
            &[],
            &capacity_model(0, Vec::new(), 1, 1),
        )
        .expect_err("weights sized against raw VRAM must fail once headroom is charged");
        assert!(
            error.to_string().contains("runtime headroom"),
            "error should name the headroom terms: {error}"
        );
    }

    /// A latency-shaped plan re-cuts but runs no controller, so the override
    /// must not touch it: there would be nothing to converge the arbitrary cut
    /// back, and the deliberate min-sum placement would be lost for the run.
    /// `--auto-balance` keeps the knob, since exercising the controller is what
    /// it is for.
    #[test]
    fn only_closed_loop_placement_accepts_the_controller_knob() {
        let latency = SplitPlacementPolicy::LATENCY_RECUT;
        assert!(latency.recuts(), "it does re-cut by speed");

        let pkg = package(36, 3_600);
        let original = vec![stage(0, 1, 0, 18), stage(1, 2, 18, 36)];
        let mut stages = original.clone();
        apply_initial_cut_override(&mut stages, &pkg, latency.closed_loop);
        assert_eq!(
            stages, original,
            "a plan with no controller must keep its own cut"
        );

        // Keyed on the closed loop, not on `recuts()`: the two policies differ
        // on exactly this field, which is what the override must read.
        assert_ne!(
            latency.closed_loop,
            SplitPlacementPolicy::AUTO_BALANCE.closed_loop,
            "the override's gate has to distinguish these two policies"
        );
    }

    #[test]
    fn a_fixed_split_ignores_the_override_entirely() {
        // The knob exists to exercise the controller. On a fixed split there
        // is no controller, so it must not move placement.
        let pkg = package(36, 3_600);
        let original = vec![stage(0, 1, 0, 18), stage(1, 2, 18, 36)];
        let mut stages = original.clone();
        apply_initial_cut_override(&mut stages, &pkg, false);
        assert_eq!(stages, original);
    }

    #[test]
    fn initial_cut_override_rewrites_boundaries_in_order() {
        let mut stages = vec![stage(0, 1, 0, 18), stage(1, 2, 18, 36)];
        apply_boundaries(&mut stages, &[12], 36);
        assert_eq!(
            stages
                .iter()
                .map(|s| (s.layer_start, s.layer_end))
                .collect::<Vec<_>>(),
            vec![(0, 12), (12, 36)]
        );
        // Nodes and order are untouched: only the cut moves.
        assert_eq!(stages[0].node_id, make_id(1));
        assert_eq!(stages[1].node_id, make_id(2));
    }

    #[test]
    fn initial_cut_override_ignores_a_cut_for_a_different_topology() {
        let original = vec![stage(0, 1, 0, 18), stage(1, 2, 18, 36)];
        for boundaries in [vec![12, 24], vec![36], vec![40]] {
            let mut stages = original.clone();
            apply_boundaries(&mut stages, &boundaries, 36);
            assert_eq!(
                stages, original,
                "boundaries {boundaries:?} should be ignored"
            );
        }
    }

    #[test]
    fn initial_cut_override_parses_only_sane_values() {
        assert_eq!(parse_initial_cut("12"), Some(vec![12]));
        assert_eq!(parse_initial_cut(" 12 , 24 "), Some(vec![12, 24]));
        assert_eq!(parse_initial_cut("0"), None, "a stage cannot be empty");
        assert_eq!(parse_initial_cut("24,12"), None, "must increase");
        assert_eq!(parse_initial_cut("memory"), None);
        assert_eq!(parse_initial_cut(""), None);
    }

    fn make_id(seed: u8) -> iroh::EndpointId {
        let mut bytes = [0u8; 32];
        bytes[0] = seed;
        SecretKey::from_bytes(&bytes).public()
    }

    fn package(layer_count: u32, source_model_bytes: u64) -> skippy::SkippyPackageIdentity {
        skippy::SkippyPackageIdentity {
            package_ref: "gguf:///models/qwen.gguf".to_string(),
            manifest_sha256: "manifest".to_string(),
            source_model_path: PathBuf::from("/models/qwen.gguf"),
            source_model_sha256: "source".to_string(),
            source_model_bytes,
            source_files: Vec::new(),
            layer_weight_bytes: Vec::new(),
            layer_count,
            activation_width: 896,
            tensor_count: 100,
            generation: None,
            publisher_defaults: None,
        }
    }

    fn participant(seed: u8, vram_bytes: u64) -> SplitParticipant {
        SplitParticipant::new(make_id(seed), vram_bytes, None)
    }

    /// The warning's decision, factored so the tests can assert on it without
    /// capturing a tracing subscriber. Mirrors the guard sequence exactly.
    fn would_warn(
        planned: Option<bool>,
        stages: &[RuntimeSliceStagePlan],
        participants: &[SplitParticipant],
    ) -> bool {
        planned == Some(true)
            && stages
                .iter()
                .max_by_key(|stage| stage.stage_index)
                .and_then(|final_stage| {
                    participants
                        .iter()
                        .find(|peer| peer.node_id == final_stage.node_id)
                })
                .is_some_and(|peer| !peer.decode_batch_policy_supported)
    }

    #[test]
    fn a_peer_without_the_decode_batch_feature_warns() {
        let stages = vec![stage(0, 1, 0, 1), stage(1, 2, 1, 2)];
        let participants = vec![
            participant(1, 16_000_000_000).with_decode_batch_policy(true),
            // The peer holding the OUTPUT layers is the one that reads the
            // policy, and this one cannot.
            participant(2, 16_000_000_000).with_decode_batch_policy(false),
        ];
        assert!(would_warn(Some(true), &stages, &participants));
    }

    #[test]
    fn a_supporting_final_stage_is_silent() {
        let stages = vec![stage(0, 1, 0, 1), stage(1, 2, 1, 2)];
        let participants = vec![
            // Deliberately the reverse of the case above: the peer that cannot
            // honour the policy holds stage 0, where nothing reads it.
            participant(1, 16_000_000_000).with_decode_batch_policy(false),
            participant(2, 16_000_000_000).with_decode_batch_policy(true),
        ];
        assert!(!would_warn(Some(true), &stages, &participants));
    }

    #[test]
    fn nothing_warns_when_batching_was_not_asked_for() {
        let stages = vec![stage(0, 1, 0, 1), stage(1, 2, 1, 2)];
        let participants = vec![
            participant(1, 16_000_000_000).with_decode_batch_policy(false),
            participant(2, 16_000_000_000).with_decode_batch_policy(false),
        ];
        // Unset and explicitly-false are both "not asked for": warning on them
        // would fire on every split that leaves the default alone.
        assert!(!would_warn(None, &stages, &participants));
        assert!(!would_warn(Some(false), &stages, &participants));
    }

    #[test]
    fn a_cutover_that_moves_the_final_stage_warns_again() {
        // Closed-loop placement can move which peer owns the output layers, so
        // the check cannot be a one-shot at first load.
        let participants = vec![
            participant(1, 16_000_000_000).with_decode_batch_policy(true),
            participant(2, 16_000_000_000).with_decode_batch_policy(false),
        ];
        let before = vec![stage(0, 2, 0, 1), stage(1, 1, 1, 2)];
        let after = vec![stage(0, 1, 0, 1), stage(1, 2, 1, 2)];
        assert!(!would_warn(Some(true), &before, &participants));
        assert!(would_warn(Some(true), &after, &participants));
    }

    fn participant_with_rtt(seed: u8, vram_bytes: u64, rtt_ms: u32) -> SplitParticipant {
        let mut participant = participant(seed, vram_bytes);
        participant.rtt_ms = Some(rtt_ms);
        participant
    }

    #[test]
    fn default_runtime_headroom_reserves_decode_margin() {
        // This fixed reserve is 1/10 (10%) of the advertised budget — the
        // context-independent half of the overhead model (OS/frontend margin +
        // advertised-vs-physical slack). The context-scaled half (compute-graph
        // buffers) is charged separately in the topology planner's KV term.
        // Regression guard for the zero-headroom bug that OOM'd stages / swapped
        // hosts.
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(default_runtime_headroom_bytes(0), 0);
        assert_eq!(
            default_runtime_headroom_bytes(20 * GIB),
            2 * GIB,
            "1/10 of a 20 GiB budget should be reserved"
        );
        // A ~115 GB advertised budget should reserve ~11 GB of headroom.
        let budget = 115_000_000_000u64;
        let headroom = default_runtime_headroom_bytes(budget);
        assert!(
            headroom >= 11_000_000_000 && headroom < budget,
            "expected ~11 GB headroom under the budget, got {headroom}"
        );
        // Headroom must scale with the budget so bigger nodes reserve more.
        assert!(
            default_runtime_headroom_bytes(64 * GIB) < default_runtime_headroom_bytes(128 * GIB)
        );
    }

    #[test]
    fn selects_participants_in_stage_order() {
        let a = participant(1, 24_000_000_000);
        let b = participant(2, 24_000_000_000);
        let stages = vec![
            RuntimeSliceStagePlan {
                stage_id: "stage-0".to_string(),
                stage_index: 0,
                node_id: b.node_id,
                layer_start: 0,
                layer_end: 10,
                parameter_bytes: 10_000_000,
            },
            RuntimeSliceStagePlan {
                stage_id: "stage-1".to_string(),
                stage_index: 1,
                node_id: a.node_id,
                layer_start: 10,
                layer_end: 20,
                parameter_bytes: 10_000_000,
            },
        ];

        let selected = split_participants_for_stages(&[a, b], &stages);

        assert_eq!(
            selected
                .iter()
                .map(|participant| participant.node_id)
                .collect::<Vec<_>>(),
            vec![b.node_id, a.node_id]
        );
    }

    #[test]
    fn resource_planner_returns_runtime_stage_shape() {
        let participants = vec![
            participant(1, 42_000_000_000),
            participant(2, 42_000_000_000),
            participant(3, 42_000_000_000),
        ];

        let plan = plan_runtime_slice_topology_with_resources(
            "topology-test",
            "model-a",
            &package(30, 60_000_000_000),
            &participants,
            &[],
            SplitTopologyResourceInputs {
                pairwise_rtt: None,
                native_context_length: 65_536,
                kv_bytes_per_token: 16 * 1024,
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: None,
                parallel_override: None,
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
            },
        )
        .expect("resource-aware topology");

        assert_eq!(plan.context_length, 65_536);
        assert_eq!(plan.stages.len(), 2);
        assert!(plan.slots > 0);
        assert_eq!(plan.stages.first().unwrap().layer_start, 0);
        assert_eq!(plan.stages.last().unwrap().layer_end, 30);
    }

    #[test]
    fn resource_planner_orders_stages_along_the_cheapest_measured_ring() {
        // Four nodes that all must serve. 2 and 3 sit 5 ms apart and 40+ ms
        // from the rest, so capacity/id order (1,2,3,4) is not the point: the
        // ring must keep 2 and 3 next to each other and put 1 next to 4.
        let participants = (1..=4)
            .map(|seed| participant(seed, 42_000_000_000))
            .collect::<Vec<_>>();
        let id = |seed: u8| participants[usize::from(seed - 1)].node_id.to_string();
        let mut rtt = PairwiseRtt::new();
        for (a, b, ms) in [
            (1, 2, 43),
            (1, 3, 43),
            (1, 4, 35),
            (2, 3, 5),
            (2, 4, 60),
            (3, 4, 32),
        ] {
            rtt.insert(&id(a), &id(b), ms);
        }
        let plan = plan_runtime_slice_topology_with_resources(
            "topology-test",
            "model-a",
            &package(40, 130_000_000_000),
            &participants,
            &[],
            SplitTopologyResourceInputs {
                pairwise_rtt: Some(rtt.clone()),
                native_context_length: 8_192,
                kv_bytes_per_token: 1024,
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: Some(8_192),
                parallel_override: Some(1),
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
            },
        )
        .expect("four-stage topology");
        let order = plan
            .stages
            .iter()
            .map(|stage| stage.node_id.to_string())
            .collect::<Vec<_>>();
        assert_eq!(order.len(), 4);
        let refs = order.iter().map(String::as_str).collect::<Vec<_>>();
        // Best ring 1-2-3-4-1 = 43 + 5 + 32 + 35 = 115.
        assert_eq!(rtt.ring_rtt_ms(&refs), Some(115), "{order:?}");
    }

    #[test]
    fn pairwise_rtt_joins_local_and_gossiped_measurements() {
        let gossiped =
            std::collections::BTreeMap::from([("c".to_string(), 7), ("b".to_string(), 1)]);
        let empty = std::collections::BTreeMap::new();
        let rtt = super::super::local_package::pairwise_rtt_from(
            "a",
            [
                ("b".to_string(), Some(30), &gossiped),
                ("d".to_string(), None, &empty),
            ],
        );
        assert_eq!(rtt.get("a", "b"), Some(30));
        assert_eq!(rtt.get("c", "b"), Some(7));
        assert!(!rtt.covers(&["b", "d"]), "self entries add nothing");
        assert_eq!(rtt.get("a", "d"), None, "unmeasured peers stay unknown");
    }

    #[test]
    fn resource_planner_uses_exact_package_layer_weights() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let participants = vec![participant(1, 12 * GIB), participant(2, 11 * GIB)];
        let mut package = package(4, 18 * GIB);
        package.layer_weight_bytes = vec![GIB / 8, GIB / 8, 9 * GIB, 8 * GIB];

        let plan = plan_runtime_slice_topology_with_resources(
            "topology-test",
            "model-a",
            &package,
            &participants,
            &[],
            SplitTopologyResourceInputs {
                pairwise_rtt: None,
                native_context_length: 1,
                kv_bytes_per_token: 1,
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: Some(1),
                parallel_override: Some(1),
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
            },
        )
        .expect("resource-aware topology with exact layer weights");

        assert_eq!(
            plan.stages
                .iter()
                .map(|stage| (stage.layer_start, stage.layer_end))
                .collect::<Vec<_>>(),
            vec![(0, 3), (3, 4)]
        );
        assert_eq!(plan.stages[0].parameter_bytes, 9 * GIB + GIB / 4);
        assert_eq!(plan.stages[1].parameter_bytes, 8 * GIB);
    }

    fn plan_package_v2_fixture(
        payloads: &[(&str, &str, &str)],
        layer_count: u32,
        nextn_predict_layers: u32,
    ) -> (skippy::SkippyPackageIdentity, PlannedRuntimeSliceTopology) {
        let root = tempfile::tempdir().unwrap();
        skippy::write_test_package_v2_fixture_with_layers(
            root.path(),
            "fixture/model",
            payloads,
            layer_count,
            nextn_predict_layers,
        )
        .unwrap();
        let package = skippy::identity_from_package_v2(root.path()).unwrap();
        let metadata = mesh_llm_skippy_adapter::package::identity_from_package_v2_metadata(
            &root.path().to_string_lossy(),
            &root.path().to_string_lossy(),
        )
        .unwrap();
        assert_eq!(metadata.layer_count, package.layer_count);
        assert_eq!(metadata.layer_weight_bytes, package.layer_weight_bytes);
        let plan = plan_runtime_slice_topology_with_resources(
            "topology-test",
            "model-a",
            &package,
            &[participant(1, 1 << 30), participant(2, 1 << 30)],
            &[],
            SplitTopologyResourceInputs {
                pairwise_rtt: None,
                native_context_length: 1,
                kv_bytes_per_token: 1,
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: Some(1),
                parallel_override: Some(1),
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
            },
        )
        .expect("package-v2 split topology");
        (package, plan)
    }

    #[test]
    fn resource_planner_keeps_native_mtp_layers_out_of_package_stage_ranges() {
        let (package, plan) = plan_package_v2_fixture(
            &[
                ("layer-0", "layers/layer-000.gguf", "blk.0.attn_norm.weight"),
                ("layer-1", "layers/layer-001.gguf", "blk.1.attn_norm.weight"),
                (
                    "layer-2",
                    "layers/layer-002.gguf",
                    "blk.2.nextn.eh_proj.weight",
                ),
            ],
            3,
            1,
        );

        assert_eq!(package.layer_count, 2);
        // The MTP block's bytes are charged to the stage that ends the trunk.
        assert_eq!(package.layer_weight_bytes, vec![4, 8]);
        assert_eq!(plan.stages.first().unwrap().layer_start, 0);
        assert_eq!(plan.stages.last().unwrap().layer_end, 2);
    }

    #[test]
    fn resource_planner_keeps_package_ranges_without_mtp() {
        let (package, plan) = plan_package_v2_fixture(
            &[
                ("layer-0", "layers/layer-000.gguf", "blk.0.attn_norm.weight"),
                ("layer-1", "layers/layer-001.gguf", "blk.1.attn_norm.weight"),
                ("layer-2", "layers/layer-002.gguf", "blk.2.attn_norm.weight"),
            ],
            3,
            0,
        );

        assert_eq!(package.layer_count, 3);
        assert_eq!(package.layer_weight_bytes, vec![4, 4, 4]);
        assert_eq!(plan.stages.last().unwrap().layer_end, 3);
    }

    #[test]
    fn resource_planner_assigns_mi300x_a_capacity_weighted_share() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mi300x = participant(1, 192 * GIB);
        let smaller_accelerator = participant(2, 48 * GIB);
        let participants = vec![mi300x, smaller_accelerator];
        let package = package(100, 200 * GIB);

        let plan = plan_runtime_slice_topology_with_resources(
            "mi300x-topology-test",
            "unsloth/Qwen3.5-122B-A10B-MTP-GGUF:UD-Q8_K_XL",
            &package,
            &participants,
            &[],
            SplitTopologyResourceInputs {
                pairwise_rtt: None,
                native_context_length: 1,
                kv_bytes_per_token: 1,
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: Some(1),
                parallel_override: Some(1),
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
            },
        )
        .expect("MI300X and smaller accelerator should form a valid topology");

        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].node_id, mi300x.node_id);
        assert_eq!(plan.stages[1].node_id, smaller_accelerator.node_id);
        assert!(
            plan.stages[0].parameter_bytes >= plan.stages[1].parameter_bytes * 3,
            "the 192 GiB MI300X should receive most of the model weight: {:?}",
            plan.stages
        );
    }

    #[test]
    fn resource_planner_prefers_lower_tpot_stage_count_from_participant_rtt() {
        // Node VRAM is sized so the 40GB model fits on two nodes at the minimum
        // context (65536) but needs three at the native context (262144), so
        // latency-aware planning should prefer the two-stage/min-context shape.
        // The budget must clear the two-node fit *after* both halves of the
        // overhead model: the 1/10 fixed node headroom (see
        // default_runtime_headroom_bytes) and the topology planner's KV compute
        // reserve (KV billed at 100/85). 26GB usable ≈ 23.4GB fits 20 layers at
        // 65536 (~22.5GB) but not at 131072 (~25GB), preserving the invariant.
        let participants = vec![
            participant_with_rtt(1, 26_000_000_000, 10),
            participant_with_rtt(2, 26_000_000_000, 10),
            participant_with_rtt(3, 26_000_000_000, 10),
            participant_with_rtt(4, 26_000_000_000, 10),
        ];

        let plan = plan_runtime_slice_topology_with_resources(
            "topology-test",
            "model-a",
            &package(40, 40_000_000_000),
            &participants,
            &[],
            SplitTopologyResourceInputs {
                pairwise_rtt: None,
                native_context_length: 262_144,
                kv_bytes_per_token: 64 * 1024,
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: None,
                parallel_override: None,
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
            },
        )
        .expect("latency-aware runtime topology");

        assert_eq!(plan.context_length, 65_536);
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages.first().unwrap().layer_start, 0);
        assert_eq!(plan.stages.last().unwrap().layer_end, 40);
    }

    #[test]
    fn capacity_report_includes_participants_and_exclusions() {
        let participants = vec![participant(1, 40_000_000_000)];
        let excluded = vec![SplitParticipantExclusion {
            node_id: make_id(2),
            reason: SplitParticipantExclusionReason::MissingVram,
        }];

        let message = format_aggregate_split_capacity_error(
            "model-a",
            100_000_000_000,
            40_000_000_000,
            &participants,
            &excluded,
        );

        assert!(message.contains("split_capacity_shortfall"));
        assert!(message.contains("model-a"));
        assert!(message.contains("short by 60.0GB"));
        assert!(message.contains("participants ["));
        assert!(message.contains("excluded ["));
        assert!(message.contains("missing_vram"));
    }

    #[test]
    fn topology_failure_reason_reports_floor_fit_capacity() {
        let participants = vec![participant(1, 8_000_000_000), participant(2, 8_000_000_000)];
        let excluded = vec![SplitParticipantExclusion {
            node_id: make_id(3),
            reason: SplitParticipantExclusionReason::MissingModelSource,
        }];

        let reason = split_topology_failure_reason(
            "model-a",
            &package(4, 40_000_000_000),
            &participants,
            &excluded,
            SplitTopologyResourceInputs {
                pairwise_rtt: None,
                native_context_length: 131_072,
                kv_bytes_per_token: 1024,
                recurrent_bytes_per_sequence_by_layer: Vec::new(),
                ctx_size_override: None,
                parallel_override: None,
                placement: Default::default(),
                final_stage_reserve_bytes: 0,
                final_stage_kv_bytes_per_token: 0,
            },
        );

        assert!(reason.contains("model-a"));
        assert!(reason.contains("minimum_context=65536"));
        assert!(reason.contains("evaluated_context=65536"));
        assert!(reason.contains("evaluated_lanes=1"));
        assert!(reason.contains("max_placeable_layers_at_evaluated_shape=0/4"));
        assert!(reason.contains("participants ["));
        assert!(reason.contains("max_layers=0"));
        assert!(reason.contains("missing_model_source"));
    }

    #[test]
    fn topology_failure_diagnostic_prices_every_kv_lane() {
        assert_eq!(split_candidate_bytes_per_layer(100, 85, 1, 1), 200);
        assert_eq!(split_candidate_bytes_per_layer(100, 85, 1, 4), 500);
    }
}
