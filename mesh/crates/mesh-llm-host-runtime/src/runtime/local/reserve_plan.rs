//! What the safety margin kept back on shared memory may cost a plan.
//!
//! [`context_planning_budget_bytes`] keeps the margin out of what the planner
//! fills, and the planner answers a smaller budget with a shorter context for
//! the same lanes: Qwen3-8B Q4_K_M in 8 GB of an integrated GPU's memory plans
//! four 512-token lanes instead of four of 2048, too short for an ordinary
//! chat. Lanes only bound how many requests run at once, so they are given up
//! first. When one lane is still too short, or the load is refused, the margin
//! gives back no more than the plan needs.
//!
//! [`context_planning_budget_bytes`]: crate::runtime::local_memory_plan::context_planning_budget_bytes

use super::lane_fallback::fewer_lanes_for_measured_fit;
use crate::runtime::context_planning::{
    RuntimeResourcePlan, RuntimeResourcePlanInput, measured_rejection, plan_runtime_resources,
};

/// The context an auto-planned lane keeps when the device has room for it.
const KEPT_CONTEXT_LENGTH: u32 = 4096;

/// The margin is given back in this many equal parts, one at a time.
const MARGIN_PARTS: u64 = 8;

/// `plan`, sized by `input`, redone where the margin alone made it too small.
/// `capacity_bytes` is the budget with the margin still in it; when the two
/// are equal nothing was kept back and only the measured fit is checked.
pub(super) fn plan_beside_reserve(
    input: RuntimeResourcePlanInput<'_>,
    plan: RuntimeResourcePlan,
    capacity_bytes: u64,
) -> RuntimeResourcePlan {
    let plan = fewer_lanes_for_measured_fit(input, plan);
    let margin = capacity_bytes.saturating_sub(input.vram_bytes);
    if margin == 0 {
        return plan;
    }
    if let Some(same) = first_plan_again(input, capacity_bytes) {
        return same;
    }
    let wanted = wanted_context(input, capacity_bytes);
    let beside_margin = deeper_plan_on_fewer_lanes(input, plan, wanted);
    let enough = |plan: &RuntimeResourcePlan| !rejected(plan) && plan.context_length >= wanted;
    if enough(&beside_margin) {
        return beside_margin;
    }
    (1..=MARGIN_PARTS)
        .map(|parts| {
            let input = RuntimeResourcePlanInput {
                vram_bytes: with_margin_parts(input, capacity_bytes, parts),
                ..input
            };
            let plan = fewer_lanes_for_measured_fit(input, plan_runtime_resources(input));
            deeper_plan_on_fewer_lanes(input, plan, wanted)
        })
        .find(enough)
        .unwrap_or(beside_margin)
}

/// The plan made before any load of this model was measured, when that is what
/// loaded and its measured buffers fit. The planner charges those buffers per
/// lane, so what one lane measured makes four look too big, and planning again
/// from there would change the context the next time the model is loaded.
fn first_plan_again(
    input: RuntimeResourcePlanInput<'_>,
    capacity_bytes: u64,
) -> Option<RuntimeResourcePlan> {
    let loaded = input.measured_buffers?;
    if input.ctx_size_override.is_some() || input.parallel_override.is_some() {
        return None;
    }
    let unmeasured = RuntimeResourcePlanInput {
        measured_buffers: None,
        ..input
    };
    let first = plan_beside_reserve(
        unmeasured,
        plan_runtime_resources(unmeasured),
        capacity_bytes,
    );
    // The load may have fallen back to one lane, or asked for its own shape.
    if (loaded.lane_count as usize, loaded.context_length) != (first.slots, first.context_length) {
        return None;
    }
    (0..=MARGIN_PARTS)
        .map(|parts| {
            let mut again = plan_runtime_resources(RuntimeResourcePlanInput {
                ctx_size_override: Some(first.context_length),
                parallel_override: Some(first.slots),
                vram_bytes: with_margin_parts(input, capacity_bytes, parts),
                ..input
            });
            if let Some(breakdown) = again.breakdown.as_mut() {
                // The planner chose this shape, not the operator.
                breakdown.slots_auto = true;
                breakdown.context_auto = true;
            }
            again
        })
        .find(|again| !rejected(again))
}

/// The budget with `parts` of [`MARGIN_PARTS`] of the margin given back.
fn with_margin_parts(input: RuntimeResourcePlanInput<'_>, capacity_bytes: u64, parts: u64) -> u64 {
    let margin = capacity_bytes.saturating_sub(input.vram_bytes);
    input.vram_bytes + margin * parts / MARGIN_PARTS
}

/// What a lane would hold without the margin, up to [`KEPT_CONTEXT_LENGTH`].
/// A lane count the operator set keeps whatever context the margin leaves it.
fn wanted_context(input: RuntimeResourcePlanInput<'_>, capacity_bytes: u64) -> u32 {
    if input.parallel_override.is_some() {
        return 0;
    }
    let whole = RuntimeResourcePlanInput {
        vram_bytes: capacity_bytes,
        ..input
    };
    fewer_lanes_for_measured_fit(whole, plan_runtime_resources(whole))
        .context_length
        .min(KEPT_CONTEXT_LENGTH)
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

    /// Qwen3-8B Q4_K_M: 36 layers, 8 KV heads of 128. The vocabulary sizes the
    /// logits buffer, 593 MiB here.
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
            vocab_size: 151_936,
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

    /// The production budget: the margin is kept out, but not of the weights.
    fn reduced_budget(capacity: u64) -> u64 {
        (capacity - MARGIN).max(QWEN3_8B * 11 / 10)
    }

    fn beside_reserve(input: RuntimeResourcePlanInput<'_>, capacity: u64) -> RuntimeResourcePlan {
        plan_beside_reserve(input, plan_runtime_resources(input), capacity)
    }

    /// Lanes and tokens per lane: without the margin, with it kept whole, and
    /// planned beside it.
    #[test]
    fn the_reserve_costs_lanes_before_context() {
        let meta = qwen3_8b();
        let shape = |plan: &RuntimeResourcePlan| (plan.slots, plan.context_length);
        for (capacity, without, with, beside) in [
            (7_000_000_000, (4, 1024), (4, 512), (1, 1024)),
            (7_500_000_000, (4, 2048), (4, 512), (1, 2048)),
            (8_000_000_000, (4, 2048), (4, 512), (1, 2048)),
            (8_500_000_000, (4, 2048), (4, 512), (1, 2048)),
            (9_000_000_000, (4, 4096), (4, 1024), (1, 4096)),
            (10_000_000_000, (4, 4096), (4, 2048), (2, 4096)),
            (12_000_000_000, (4, 8192), (4, 4096), (4, 4096)),
        ] {
            let reduced = input(&meta, reduced_budget(capacity));
            let whole = plan_runtime_resources(input(&meta, capacity));
            let kept = beside_reserve(reduced, capacity);
            assert_eq!(shape(&whole), without, "{capacity}");
            assert_eq!(shape(&plan_runtime_resources(reduced)), with, "{capacity}");
            assert_eq!(shape(&kept), beside, "{capacity}");

            let (whole, kept) = (whole.breakdown.unwrap(), kept.breakdown.unwrap());
            assert!(kept.slots_auto && !kept.fit.is_rejected(), "{capacity}");
            assert!(kept.planned_kv_bytes < whole.planned_kv_bytes, "{capacity}");
        }
    }

    /// Under about 8 GB no lane count gets past 512 tokens beside the margin.
    #[test]
    fn the_margin_gives_back_only_what_one_lane_needs() {
        let meta = qwen3_8b();
        let budget = |capacity| {
            let kept = beside_reserve(input(&meta, reduced_budget(capacity)), capacity);
            kept.breakdown.unwrap().vram_bytes
        };
        for capacity in [7_000_000_000, 7_500_000_000, 8_000_000_000] {
            let given_back = budget(capacity) - reduced_budget(capacity);
            assert!(given_back > 0, "{capacity}");
            assert!(given_back <= (capacity - reduced_budget(capacity)) / 2);
        }
        for capacity in [8_500_000_000, 10_000_000_000] {
            assert_eq!(budget(capacity), capacity - MARGIN);
        }
    }

    #[test]
    fn a_plan_with_enough_context_keeps_its_lanes() {
        let meta = qwen3_8b();
        let capacity = 16_000_000_000;
        let reduced = input(&meta, reduced_budget(capacity));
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

        let mut asked = input(&meta, reduced_budget(8_500_000_000));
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
        for capacity in [7_000_000_000, 8_000_000_000] {
            let mut again = input(&meta, reduced_budget(capacity));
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
            // The shape that loaded, not a deeper one paid by the margin.
            assert_eq!((plan.slots, plan.context_length), (4, 512));
            assert!(plan.breakdown.unwrap().vram_bytes < capacity);
        }
    }

    /// Unloading a model and loading it again must not change what it serves.
    /// The compute buffers measured here do not depend on the lane count.
    #[test]
    fn a_model_loaded_again_keeps_its_shape() {
        let meta = qwen3_8b();
        for capacity in (6_600_000_000..=14_000_000_000).step_by(100_000_000) {
            let reduced = input(&meta, reduced_budget(capacity));
            let first = beside_reserve(reduced, capacity);
            for compute in [616, 652] {
                let mut again = reduced;
                again.measured_buffers = Some(MeasuredBufferFootprint {
                    compute_bytes: compute * MIB,
                    kv_bytes: first.breakdown.unwrap().planned_kv_bytes,
                    context_length: first.context_length,
                    lane_count: first.slots as u32,
                });
                let second = beside_reserve(again, capacity);
                assert!(!rejected(&second), "{capacity} {compute}");
                assert_eq!(
                    (second.slots, second.context_length),
                    (first.slots, first.context_length),
                    "{capacity} {compute}"
                );
            }
        }
    }

    /// Lanes that failed to load are not worth the margin.
    #[test]
    fn a_load_that_fell_back_to_one_lane_leaves_the_margin_alone() {
        let meta = qwen3_8b();
        let capacity = 12_000_000_000;
        let mut again = input(&meta, reduced_budget(capacity));
        assert_eq!(beside_reserve(again, capacity).slots, 4);
        again.measured_buffers = Some(MeasuredBufferFootprint {
            compute_bytes: 652 * MIB,
            kv_bytes: 576 * MIB,
            context_length: 4096,
            lane_count: 1,
        });
        let plan = beside_reserve(again, capacity);
        assert!(!rejected(&plan) && plan.slots < 4);
        assert_eq!(plan.breakdown.unwrap().vram_bytes, capacity - MARGIN);
    }

    #[test]
    fn a_model_too_big_for_the_whole_memory_stays_refused() {
        let meta = qwen3_8b();
        let mut again = input(&meta, QWEN3_8B + 442 * MIB);
        again.parallel_override = Some(4);
        again.measured_buffers = Some(MeasuredBufferFootprint {
            compute_bytes: 652 * MIB,
            kv_bytes: 288 * MIB,
            context_length: 512,
            lane_count: 4,
        });
        assert!(rejected(&beside_reserve(again, QWEN3_8B + 600 * MIB)));
    }
}
