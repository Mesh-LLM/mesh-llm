pub(super) use skippy_coordinator::resource_plan::CostAuthority;
pub(super) use skippy_coordinator::resource_planning::{
    MeasuredBufferFootprint, PlannedSpeculativeDraft, RuntimeResourcePlan,
    RuntimeResourcePlanBreakdown, RuntimeResourcePlanFit, RuntimeResourcePlanInput,
    RuntimeResourcePlanningProfile, plan_runtime_resources, plan_runtime_resources_with_draft,
};

/// Whether a measurement priced `breakdown` and found the shape doesn't fit: what Skippy reported
/// as `measured_fit == Some(false)` before it folded the verdict into `fit`.
pub(super) fn measured_rejection(breakdown: &RuntimeResourcePlanBreakdown) -> bool {
    breakdown.cost_authority == CostAuthority::Measured && breakdown.fit.is_rejected()
}

/// The verdict for a model loaded directly rather than planned: `lanes` lanes of
/// `context_length` tokens. The static estimate includes both the weights and
/// the compute reserve in `total_resident_bytes`.
pub(super) fn direct_load_fit(
    budget_bytes: u64,
    model_bytes: u64,
    total_resident_bytes: u64,
    lanes: usize,
    context_length: u32,
) -> RuntimeResourcePlanFit {
    use skippy_coordinator::resource_plan::{
        ContextConstraint, FitVerdict, LaneConstraint, LayerSpan, MemoryFootprint,
        ResourceDecision, ResourceShape, ResourceView,
    };
    use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
    let lanes = NonZeroUsize::new(lanes).unwrap_or(NonZeroUsize::MIN);
    let context_length = NonZeroU32::new(context_length).unwrap_or(NonZeroU32::MIN);
    let view = ResourceView {
        device_budget_bytes: NonZeroU64::new(budget_bytes).unwrap_or(NonZeroU64::MIN),
        model_bytes,
        projector_bytes: 0,
        draft: None,
        native_context: None,
        context: ContextConstraint::Exact(context_length),
        lanes: LaneConstraint::Exact(lanes),
        stage_layers: LayerSpan::Full,
    };
    let footprint = MemoryFootprint {
        resident_bytes: model_bytes,
        kv_bytes: 0,
        recurrent_bytes: 0,
        compute_bytes: total_resident_bytes.saturating_sub(model_bytes),
        kv_bytes_per_token: 0,
        authority: CostAuthority::StaticEstimate,
    };
    match ResourceDecision::new(
        &view,
        ResourceShape {
            context_length,
            lanes,
        },
        footprint,
        budget_bytes.saturating_sub(model_bytes),
        FitVerdict::VerifiedFit,
    ) {
        Ok(decision) => RuntimeResourcePlanFit::VerifiedFit(decision),
        Err(error) => RuntimeResourcePlanFit::Rejected(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_load_charges_compute_once() {
        let RuntimeResourcePlanFit::VerifiedFit(decision) = direct_load_fit(80, 40, 80, 1, 512)
        else {
            panic!("weights and compute fit exactly");
        };

        assert_eq!(decision.footprint().resident_bytes, 40);
        assert_eq!(decision.footprint().compute_bytes, 40);
        assert_eq!(decision.usable_post_weight_budget_bytes(), 40);
        assert!(direct_load_fit(79, 40, 80, 1, 512).is_rejected());
    }
}
