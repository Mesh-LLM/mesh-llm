//! What the safety margin kept back on shared memory may cost a plan.
//!
//! [`context_planning_budget_bytes`] keeps the margin out of what the planner
//! fills, and the planner answers a smaller budget with a shorter context for
//! the same lanes: Qwen3-8B Q4_K_M in 8.5 GB of an integrated GPU's memory
//! plans four 1024-token lanes instead of four of 4096, too short for an
//! ordinary chat, while one lane still fits 4096. Lanes only bound how many
//! requests run at once, so they are given up first, and the margin never
//! refuses a model that loads without it.
//!
//! [`context_planning_budget_bytes`]: crate::runtime::local_memory_plan::context_planning_budget_bytes

use super::lane_fallback::fewer_lanes_for_measured_fit;
use crate::runtime::context_planning::{
    RuntimeResourcePlan, RuntimeResourcePlanInput, measured_rejection, plan_runtime_resources,
};

/// The context an auto-planned lane keeps when the device has room for it.
const KEPT_CONTEXT_LENGTH: u32 = 4096;

/// `plan`, sized by `input`, redone where the margin alone made it too small.
/// `capacity_bytes` is the budget with the margin still in it; when the two
/// are equal nothing was kept back and only the measured fit is checked.
pub(super) fn plan_beside_reserve(
    input: RuntimeResourcePlanInput<'_>,
    plan: RuntimeResourcePlan,
    capacity_bytes: u64,
) -> RuntimeResourcePlan {
    let plan = fewer_lanes_for_measured_fit(input, plan);
    if input.vram_bytes >= capacity_bytes {
        return plan;
    }
    let whole_input = RuntimeResourcePlanInput {
        vram_bytes: capacity_bytes,
        ..input
    };
    let whole = plan_runtime_resources(whole_input);
    if rejected(&plan) {
        return fewer_lanes_for_measured_fit(whole_input, whole);
    }
    if input.parallel_override.is_some() {
        return plan;
    }
    deeper_plan_on_fewer_lanes(input, plan, whole.context_length.min(KEPT_CONTEXT_LENGTH))
}

/// The widest plan that reaches `wanted` tokens per lane, or the deepest one
/// when none does. `plan` is kept when no lane count does better.
fn deeper_plan_on_fewer_lanes(
    input: RuntimeResourcePlanInput<'_>,
    plan: RuntimeResourcePlan,
    wanted: u32,
) -> RuntimeResourcePlan {
    let mut best = plan;
    for lanes in (1..plan.slots).rev() {
        if best.context_length >= wanted {
            break;
        }
        let mut fewer = plan_runtime_resources(RuntimeResourcePlanInput {
            parallel_override: Some(lanes),
            ..input
        });
        if rejected(&fewer) || fewer.context_length <= best.context_length {
            continue;
        }
        if let Some(breakdown) = fewer.breakdown.as_mut() {
            // The planner chose this lane count, not the operator.
            breakdown.slots_auto = true;
        }
        best = fewer;
    }
    best
}

fn rejected(plan: &RuntimeResourcePlan) -> bool {
    plan.breakdown.as_ref().is_some_and(measured_rejection)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gguf::{GgufCompactMeta, GgufKvCacheQuant};
    use crate::runtime::context_planning::{
        MeasuredBufferFootprint, RuntimeResourcePlanningProfile,
    };

    const MIB: u64 = 1024 * 1024;
    const MARGIN: u64 = 2048 * MIB;
    const QWEN3_8B: u64 = 5_027_783_488;

    /// Qwen3-8B Q4_K_M: 36 layers, 8 KV heads of 128.
    fn qwen3_8b() -> GgufCompactMeta {
        GgufCompactMeta {
            architecture: "qwen3".into(),
            context_length: 40_960,
            embedding_size: 4096,
            head_count: 32,
            kv_head_count: 8,
            layer_count: 36,
            key_length: 128,
            value_length: 128,
            ..Default::default()
        }
    }

    fn input(metadata: &GgufCompactMeta, vram_bytes: u64) -> RuntimeResourcePlanInput<'_> {
        RuntimeResourcePlanInput {
            ctx_size_override: None,
            parallel_override: None,
            model_bytes: QWEN3_8B,
            projector_bytes: 0,
            vram_bytes,
            metadata: Some(metadata),
            kv_cache_quant: GgufKvCacheQuant::F16,
            local_layer_fraction: None,
            planning_profile: RuntimeResourcePlanningProfile::DedicatedLocal,
            measured_buffers: None,
        }
    }

    fn beside_reserve(input: RuntimeResourcePlanInput<'_>, capacity: u64) -> RuntimeResourcePlan {
        plan_beside_reserve(input, plan_runtime_resources(input), capacity)
    }

    #[test]
    fn the_reserve_costs_lanes_before_context() {
        let meta = qwen3_8b();
        for capacity in [7_500_000_000, 8_000_000_000, 8_500_000_000, 9_000_000_000] {
            let reduced = input(&meta, capacity - MARGIN);
            let before = plan_runtime_resources(reduced);
            let whole = plan_runtime_resources(input(&meta, capacity));
            let kept = beside_reserve(reduced, capacity);

            assert!(before.context_length < whole.context_length, "{capacity}");
            assert!(kept.context_length > before.context_length, "{capacity}");
            assert!(kept.slots < before.slots, "{capacity}");
            assert!(kept.breakdown.unwrap().slots_auto);
            // The margin itself is still kept back.
            assert_eq!(kept.breakdown.unwrap().vram_bytes, capacity - MARGIN);
        }
    }

    #[test]
    fn a_plan_with_enough_context_keeps_its_lanes() {
        let meta = qwen3_8b();
        let capacity = 16_000_000_000;
        let reduced = input(&meta, capacity - MARGIN);
        let plan = plan_runtime_resources(reduced);
        assert!(plan.context_length >= KEPT_CONTEXT_LENGTH);
        assert_eq!(beside_reserve(reduced, capacity), plan);
    }

    #[test]
    fn device_memory_and_operator_lanes_are_left_alone() {
        let meta = qwen3_8b();
        let device = input(&meta, 6_500_000_000);
        assert_eq!(
            beside_reserve(device, 6_500_000_000),
            plan_runtime_resources(device)
        );

        let mut asked = input(&meta, 8_500_000_000 - MARGIN);
        asked.parallel_override = Some(4);
        assert_eq!(
            beside_reserve(asked, 8_500_000_000),
            plan_runtime_resources(asked)
        );
    }

    /// The first load is never refused on an estimate. The buffers it measured
    /// must not refuse the next one because of the margin alone.
    #[test]
    fn a_model_that_loaded_beside_the_reserve_loads_again() {
        let meta = qwen3_8b();
        let capacity = 7_000_000_000;
        let mut again = input(&meta, QWEN3_8B + 442 * MIB);
        again.parallel_override = Some(4);
        again.measured_buffers = Some(MeasuredBufferFootprint {
            compute_bytes: 652 * MIB,
            kv_bytes: 288 * MIB,
            context_length: 512,
            lane_count: 4,
        });

        assert!(rejected(&plan_runtime_resources(again)));
        let plan = beside_reserve(again, capacity);
        assert!(!rejected(&plan));
        assert_eq!(plan.slots, 4);

        // Without room for it in the whole memory, the refusal stands.
        assert!(rejected(&beside_reserve(again, QWEN3_8B + 600 * MIB)));
    }
}
