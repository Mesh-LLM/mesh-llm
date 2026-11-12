//! Whole-range page admission. This planner never calls CUDA or modifies page slots.
use super::{PagePlan, missing_pages};
use crate::engine::context_budget::{CapacityError, ContextBudget, Lease};
use anyhow::{Context as _, Result, ensure};
use std::ops::Range;

pub(super) struct Reservation {
    pub(super) indices: Vec<usize>,
    credit: Option<Lease>,
}

impl Reservation {
    pub(super) fn new<T>(
        plan: &PagePlan,
        slots: &[Option<T>],
        ranges: &[Range<usize>],
        budget: Option<&ContextBudget>,
    ) -> Result<Self> {
        ensure!(
            slots.len() == plan.page_count(),
            "VMM page table extent mismatch"
        );
        // Validate the entire request before acquiring credit or mapping any page.
        let mut spans = ranges
            .iter()
            .map(|range| plan.pages(range.clone()))
            .collect::<Result<Vec<_>>>()?;
        spans.sort_unstable_by_key(|span| span.start);
        let mut indices = Vec::new();
        let mut through = 0;
        for span in spans {
            let start = span.start.max(through);
            if start < span.end {
                indices.extend(missing_pages(slots, start..span.end));
                through = span.end;
            }
        }
        let bytes = indices
            .len()
            .checked_mul(plan.granularity)
            .context("VMM admission size overflow")?;
        let credit = budget.map(|budget| budget.try_reserve(bytes)).transpose()?;
        Ok(Self { indices, credit })
    }

    pub(super) fn page_credit(&mut self, bytes: usize) -> Result<Option<Lease>, CapacityError> {
        self.credit
            .as_mut()
            .map(|credit| credit.split(bytes))
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;

    #[test]
    fn complete_delta_deduplicates_planes_and_excludes_mapped_holes() {
        let plan = PagePlan::new(40, 8).unwrap();
        let slots = [Some(()), None, Some(()), None, None];
        let budget = ContextBudget::new(NonZeroUsize::new(24).unwrap());
        let mut request =
            Reservation::new(&plan, &slots, &[7..25, 8..16, 24..40, 0..0], Some(&budget)).unwrap();
        assert_eq!(request.indices, [1, 3, 4]);
        assert_eq!(budget.used_bytes(), 24);
        let page = request.page_credit(8).unwrap().unwrap();
        assert_eq!(page.bytes(), 8);
        assert_eq!(budget.used_bytes(), 24);
        drop(request);
        assert_eq!(budget.used_bytes(), 8);
        drop(page);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn quota_denial_precedes_all_slot_mutation_and_releases_no_other_owner() {
        let plan = PagePlan::new(32, 8).unwrap();
        let slots = [None::<()>, None, None, None];
        let budget = ContextBudget::new(NonZeroUsize::new(24).unwrap());
        let other = budget.try_reserve(8).unwrap();
        let error = Reservation::new(&plan, &slots, &[0..8, 16..32], Some(&budget))
            .err()
            .unwrap();
        assert_eq!(
            error.downcast_ref::<CapacityError>(),
            Some(&CapacityError::Exhausted {
                requested: 24,
                available: 16
            })
        );
        assert_eq!(slots, [None, None, None, None]);
        assert_eq!(budget.used_bytes(), 8);
        drop(other);
        let admitted = Reservation::new(&plan, &slots, &[0..8, 16..32], Some(&budget)).unwrap();
        assert_eq!(admitted.indices, [0, 2, 3]);
        assert_eq!(budget.used_bytes(), 24);
        drop(admitted);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn invalid_later_range_and_all_mapped_requests_do_not_spend_credit() {
        let plan = PagePlan::new(17, 8).unwrap();
        let budget = ContextBudget::new(NonZeroUsize::new(8).unwrap());
        let slots = [None::<()>, None, None];
        assert!(Reservation::new(&plan, &slots, &[0..8, 16..18], Some(&budget)).is_err());
        assert!(super::super::byte_range(usize::MAX, 1).is_err());
        assert!(PagePlan::new(usize::MAX, 8).is_err());
        assert_eq!(budget.used_bytes(), 0);
        let mapped = [Some(()), Some(()), Some(())];
        let empty = Reservation::new(
            &plan,
            &mapped,
            std::slice::from_ref(&(0..17)),
            Some(&budget),
        )
        .unwrap();
        assert!(empty.indices.is_empty());
        assert_eq!(budget.used_bytes(), 0);
        let unlimited =
            Reservation::new(&plan, &slots, std::slice::from_ref(&(16..17)), None).unwrap();
        assert_eq!(unlimited.indices, [2]);
    }

    #[test]
    fn whole_fork_and_restore_units_cannot_spend_a_plane_at_a_time() {
        let plan = PagePlan::new(40, 8).unwrap();
        let source = [Some(()), None, Some(()), None, Some(())];
        let destination = [None::<()>, None, None, None, None];
        let budget = ContextBudget::new(NonZeroUsize::new(16).unwrap());
        let fork_ranges = [0..8, 16..24, 32..40];
        assert!(Reservation::new(&plan, &destination, &fork_ranges, Some(&budget)).is_err());
        let restore_ranges = [0..4, 16..20, 32..36];
        assert!(Reservation::new(&plan, &destination, &restore_ranges, Some(&budget)).is_err());
        assert_eq!(budget.used_bytes(), 0);
        assert!(destination.iter().all(Option::is_none));
        assert_eq!(source.iter().filter(|p| p.is_some()).count(), 3);
        let first_plane =
            Reservation::new(&plan, &destination, &restore_ranges[..1], Some(&budget)).unwrap();
        assert_eq!(budget.used_bytes(), 8);
        drop(first_plane);
        assert_eq!(budget.used_bytes(), 0);
    }

    #[test]
    fn transferred_page_credit_survives_unused_unit_credit_cleanup() {
        let plan = PagePlan::new(24, 8).unwrap();
        let budget = ContextBudget::new(NonZeroUsize::new(24).unwrap());
        let mut slots: [Option<Lease>; 3] = [None, None, None];
        let mut unit =
            Reservation::new(&plan, &slots, std::slice::from_ref(&(0..24)), Some(&budget)).unwrap();
        slots[0] = unit.page_credit(8).unwrap();
        drop(unit);
        assert_eq!(budget.used_bytes(), 8);
        assert_eq!(slots[0].as_ref().unwrap().bytes(), 8);
        assert!(slots[1].is_none() && slots[2].is_none());
        drop(slots[0].take());
        assert_eq!(budget.used_bytes(), 0);
    }
}
