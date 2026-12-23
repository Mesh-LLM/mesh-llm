//! Fewer, longer lanes where the safety margin on shared memory made them short.
//!
//! [`context_planning_budget_bytes`] keeps the margin out of what the planner
//! fills, and the planner answers a smaller budget with a shorter context for
//! the same lanes: Qwen3-8B Q4_K_M in 8 GB of an integrated GPU's memory plans
//! four 512-token lanes, too short for an ordinary chat. Lanes only bound how
//! many requests run at once, so they are given up first: one lane of 2048
//! tokens holds the same KV cache, and the margin, built in or set by the
//! operator, loses nothing to it.
//!
//! [`context_planning_budget_bytes`]: crate::runtime::local_memory_plan::context_planning_budget_bytes

use super::lane_fallback::fewer_lanes_for_measured_fit;
use crate::runtime::context_planning::{
    RuntimeResourcePlan, RuntimeResourcePlanInput, measured_rejection, plan_runtime_resources,
};

/// The context an auto-planned lane gets before a second lane does.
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
    if capacity_bytes <= input.vram_bytes {
        return plan;
    }
    first_plan_again(input, &plan, capacity_bytes)
        .unwrap_or_else(|| same_kv_on_fewer_lanes(input, plan))
}

/// The plan made before any load of this model was measured, when that is what
/// loaded and its measured buffers fit the whole budget. The planner charges
/// those buffers per lane, so what one lane measured makes four look too big,
/// and planning again from there would change the shape on the next load.
fn first_plan_again(
    input: RuntimeResourcePlanInput<'_>,
    plan: &RuntimeResourcePlan,
    capacity_bytes: u64,
) -> Option<RuntimeResourcePlan> {
    let loaded = input.measured_buffers?;
    let unmeasured = RuntimeResourcePlanInput {
        measured_buffers: None,
        ..input
    };
    let first = same_kv_on_fewer_lanes(unmeasured, plan_runtime_resources(unmeasured));
    // The load may have fallen back to one lane, or asked for its own shape.
    if (loaded.lane_count as usize, loaded.context_length) != (first.slots, first.context_length) {
        return None;
    }
    let mut again = plan_runtime_resources(RuntimeResourcePlanInput {
        ctx_size_override: Some(first.context_length),
        parallel_override: Some(first.slots),
        vram_bytes: capacity_bytes,
        ..input
    });
    if rejected(&again) {
        // An automatic plan that loaded is not refused for want of a smaller one.
        return (is_automatic(&first) && rejected(plan)).then_some(first);
    }
    // The same shape, priced with what its load measured.
    if let (Some(again), Some(first)) = (again.breakdown.as_mut(), first.breakdown) {
        again.slots_auto = first.slots_auto;
        again.context_auto = first.context_auto;
    }
    Some(again)
}

/// The KV cache of an automatic `plan` as fewer lanes, each up to
/// [`KEPT_CONTEXT_LENGTH`] or the model's own window.
fn same_kv_on_fewer_lanes(
    input: RuntimeResourcePlanInput<'_>,
    plan: RuntimeResourcePlan,
) -> RuntimeResourcePlan {
    let wanted = input
        .metadata
        .map(|metadata| metadata.context_length)
        .filter(|&native| native > 0)
        .map_or(KEPT_CONTEXT_LENGTH, |native| {
            native.min(KEPT_CONTEXT_LENGTH)
        });
    if !is_automatic(&plan) || plan.context_length >= wanted {
        return plan;
    }
    let tokens = plan.context_length * plan.slots as u32;
    let context_length = tokens.min(wanted);
    let mut fewer = plan_runtime_resources(RuntimeResourcePlanInput {
        ctx_size_override: Some(context_length),
        parallel_override: Some((tokens / context_length) as usize),
        ..input
    });
    if let Some(breakdown) = fewer.breakdown.as_mut() {
        // The planner chose this shape, not the operator.
        breakdown.slots_auto = true;
        breakdown.context_auto = true;
    }
    fewer
}

/// Whether the planner chose both the lanes and the context.
fn is_automatic(plan: &RuntimeResourcePlan) -> bool {
    plan.breakdown
        .is_some_and(|breakdown| breakdown.slots_auto && breakdown.context_auto)
}

fn rejected(plan: &RuntimeResourcePlan) -> bool {
    plan.breakdown.as_ref().is_some_and(measured_rejection)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gguf::{GgufCompactMeta, GgufKvCacheQuant};
    use crate::runtime::context_planning::{
        CostAuthority, MeasuredBufferFootprint, RuntimeResourcePlanningProfile,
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

    /// The production budget: `margin` is kept out, but not of the weights.
    fn input(
        metadata: &GgufCompactMeta,
        capacity: u64,
        margin: u64,
    ) -> RuntimeResourcePlanInput<'_> {
        RuntimeResourcePlanInput {
            ctx_size_override: None,
            parallel_override: None,
            model_bytes: QWEN3_8B,
            projector_bytes: 0,
            vram_bytes: (capacity - margin).max(QWEN3_8B * 11 / 10),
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

    fn shape(plan: &RuntimeResourcePlan) -> (usize, u32) {
        (plan.slots, plan.context_length)
    }

    /// What the load of `plan` measured, with `compute_mib` of compute buffers.
    fn measured(plan: &RuntimeResourcePlan, compute_mib: u64) -> Option<MeasuredBufferFootprint> {
        Some(MeasuredBufferFootprint {
            compute_bytes: compute_mib * MIB,
            kv_bytes: plan.breakdown.unwrap().planned_kv_bytes,
            context_length: plan.context_length,
            lane_count: plan.slots as u32,
        })
    }

    /// Lanes and tokens per lane, as the planner answers and as they are
    /// served. The last row is a margin the operator set to 8 GB.
    #[test]
    fn the_reserve_costs_lanes_before_context() {
        let meta = qwen3_8b();
        for (capacity, margin, planned, served) in [
            (7_000_000_000, MARGIN, (4, 512), (1, 2048)),
            (7_500_000_000, MARGIN, (4, 512), (1, 2048)),
            (8_000_000_000, MARGIN, (4, 512), (1, 2048)),
            (8_500_000_000, MARGIN, (4, 512), (1, 2048)),
            (9_000_000_000, MARGIN, (4, 1024), (1, 4096)),
            (10_000_000_000, MARGIN, (4, 2048), (2, 4096)),
            (12_000_000_000, MARGIN, (4, 4096), (4, 4096)),
            (14_800_000_000, 4 * MARGIN, (4, 512), (1, 2048)),
        ] {
            let input = input(&meta, capacity, margin);
            let plan = plan_runtime_resources(input);
            let kept = beside_reserve(input, capacity);
            assert_eq!(
                (shape(&plan), shape(&kept)),
                (planned, served),
                "{capacity}"
            );

            let (plan, kept) = (plan.breakdown.unwrap(), kept.breakdown.unwrap());
            assert_eq!(kept.planned_kv_bytes, plan.planned_kv_bytes, "{capacity}");
            assert_eq!(kept.vram_bytes, plan.vram_bytes, "{capacity}");
            assert!(kept.slots_auto && kept.context_auto, "{capacity}");
        }
    }

    #[test]
    fn a_short_native_window_keeps_its_lanes() {
        let mut meta = qwen3_8b();
        meta.context_length = 2048;
        let input = input(&meta, 10_000_000_000, MARGIN);
        assert_eq!(shape(&beside_reserve(input, 10_000_000_000)), (4, 2048));
    }

    #[test]
    fn device_memory_and_operator_shapes_are_left_alone() {
        let meta = qwen3_8b();
        let capacity = 8_500_000_000;
        let auto = input(&meta, capacity, MARGIN);
        for (input, capacity) in [
            (auto, auto.vram_bytes),
            (
                RuntimeResourcePlanInput {
                    parallel_override: Some(4),
                    ..auto
                },
                capacity,
            ),
            (
                RuntimeResourcePlanInput {
                    ctx_size_override: Some(512),
                    ..auto
                },
                capacity,
            ),
        ] {
            assert_eq!(
                beside_reserve(input, capacity),
                plan_runtime_resources(input)
            );
        }
    }

    /// Unloading a model and loading it again must not refuse it or change
    /// what it serves. The compute buffers do not depend on the lane count here.
    #[test]
    fn a_model_loaded_again_keeps_its_shape() {
        let meta = qwen3_8b();
        for (ctx, lanes, from) in [
            (None, None, 5_600_000_000),
            (None, Some(4), 6_200_000_000),
            (Some(2048), None, 7_200_000_000),
        ] {
            for capacity in (from..=14_000_000_000).step_by(100_000_000) {
                let mut input = input(&meta, capacity, MARGIN);
                (input.ctx_size_override, input.parallel_override) = (ctx, lanes);
                let first = beside_reserve(input, capacity);
                for compute in [616, 652] {
                    input.measured_buffers = measured(&first, compute);
                    let second = beside_reserve(input, capacity);
                    assert!(!rejected(&second), "{ctx:?} {lanes:?} {capacity} {compute}");
                    assert_eq!(
                        shape(&second),
                        shape(&first),
                        "{ctx:?} {lanes:?} {capacity}"
                    );
                    let (first, second) = (first.breakdown.unwrap(), second.breakdown.unwrap());
                    assert_eq!(
                        (second.slots_auto, second.context_auto),
                        (first.slots_auto, first.context_auto),
                        "{ctx:?} {lanes:?} {capacity}"
                    );
                }
            }
        }
    }

    /// The plan log says whether a measurement priced the plan it reports.
    #[test]
    fn a_reload_checked_against_a_measurement_reports_it() {
        let meta = qwen3_8b();
        let capacity = 8_000_000_000;
        let mut input = input(&meta, capacity, MARGIN);
        let first = beside_reserve(input, capacity);
        input.measured_buffers = measured(&first, 616);
        let second = beside_reserve(input, capacity);
        assert_eq!(shape(&second), (1, 2048));
        let second = second.breakdown.unwrap();
        assert_eq!(second.cost_authority, CostAuthority::Measured);
        assert_eq!(second.compute_charge_bytes, 616 * MIB);
    }

    /// Lanes that failed to load are not worth the margin.
    #[test]
    fn a_load_that_fell_back_to_one_lane_leaves_the_margin_alone() {
        let meta = qwen3_8b();
        let capacity = 12_000_000_000;
        let mut input = input(&meta, capacity, MARGIN);
        let mut loaded = beside_reserve(input, capacity);
        assert_eq!(shape(&loaded), (4, 4096));
        loaded.slots = 1;
        input.measured_buffers = measured(&loaded, 652).map(|four| MeasuredBufferFootprint {
            kv_bytes: four.kv_bytes / 4,
            ..four
        });
        let plan = beside_reserve(input, capacity);
        assert!(!rejected(&plan) && plan.slots < 4);
        assert_eq!(plan.breakdown.unwrap().vram_bytes, capacity - MARGIN);
    }

    #[test]
    fn operator_lanes_too_big_for_the_whole_memory_stay_refused() {
        let meta = qwen3_8b();
        let capacity = QWEN3_8B + 600 * MIB;
        let mut input = input(&meta, capacity, 100 * MIB);
        input.parallel_override = Some(4);
        input.measured_buffers = measured(&plan_runtime_resources(input), 652);
        assert!(rejected(&beside_reserve(input, capacity)));
    }
}
