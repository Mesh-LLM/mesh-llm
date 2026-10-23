use super::MAX_PROPOSALS;
use anyhow::{Result, ensure};

/// Enqueued slots in the current generation, not a GPU completion fence.
pub(super) struct ProducedPrefix {
    capacity: usize,
    produced: usize,
    origin: Option<Origin>,
    failed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    Seed,
    Suffix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SlotPlan {
    pub(super) input: Option<usize>,
    pub(super) output: usize,
    origin: Origin,
}

impl ProducedPrefix {
    pub(super) fn new(capacity: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_PROPOSALS).contains(&capacity),
            "device token capacity must be 1..={MAX_PROPOSALS} (found {capacity})"
        );
        Ok(Self {
            capacity,
            produced: 0,
            origin: None,
            failed: false,
        })
    }

    pub(super) fn seed(&self, routed: bool) -> Result<SlotPlan> {
        ensure!(!self.failed, "device token chain has a failed route");
        ensure!(!routed, "device token routes cannot nest");
        ensure!(self.produced == 0, "device token seed is still unread");
        Ok(SlotPlan {
            input: None,
            output: 0,
            origin: Origin::Seed,
        })
    }

    pub(super) fn start_suffix(&self, routed: bool) -> Result<SlotPlan> {
        ensure!(!self.failed, "device token chain has a failed route");
        ensure!(!routed, "device token routes cannot nest");
        ensure!(self.produced == 0, "device token suffix is still unread");
        Ok(SlotPlan {
            input: None,
            output: 0,
            origin: Origin::Suffix,
        })
    }

    pub(super) fn recursive(&self, routed: bool) -> Result<SlotPlan> {
        ensure!(!self.failed, "device token chain has a failed route");
        ensure!(!routed, "device token routes cannot nest");
        ensure!(
            self.produced > 0 && self.produced < self.capacity,
            "device token recursion requires a seed and a free slot"
        );
        Ok(SlotPlan {
            input: Some(self.produced - 1),
            output: self.produced,
            origin: self
                .origin
                .ok_or_else(|| anyhow::anyhow!("device token prefix has no origin"))?,
        })
    }

    pub(super) fn complete(&mut self, plan: SlotPlan) {
        self.produced = plan.output + 1;
        self.origin = Some(plan.origin);
    }

    /// Reserve consecutive recursive slots without publishing a partial prefix.
    pub(super) fn recursive_span(&self, routed: bool, count: usize) -> Result<SlotPlan> {
        ensure!(
            (1..=2).contains(&count),
            "recursive graph takes one or two steps"
        );
        let mut plan = self.recursive(routed)?;
        self.validate_count(plan.output + count)?;
        plan.output += count - 1;
        Ok(plan)
    }

    pub(super) fn validate_count(&self, count: usize) -> Result<()> {
        ensure!(!self.failed, "device token chain has a failed route");
        ensure!(
            (1..=self.capacity).contains(&count),
            "device token proposal count {count} exceeds capacity {}",
            self.capacity
        );
        Ok(())
    }

    pub(super) fn validate_read(&self, count: usize) -> Result<()> {
        self.validate_count(count)?;
        ensure!(
            count == self.produced,
            "device token read count {count} differs from produced prefix {}",
            self.produced
        );
        Ok(())
    }

    pub(super) fn decode(
        &mut self,
        bytes: &[u8],
        count: usize,
        target_id: impl Fn(usize) -> Option<u32>,
    ) -> Result<Vec<u32>> {
        self.validate_read(count)?;
        let proposals = super::decode_proposals(bytes, count, target_id)?;
        self.produced = 0;
        self.origin = None;
        Ok(proposals)
    }

    pub(super) fn validate_round(&self, count: usize) -> Result<()> {
        self.validate_count(count)?;
        ensure!(
            self.has_unread_seed(),
            "device proposal round requires one unread seed"
        );
        Ok(())
    }

    pub(super) const fn has_unread_seed(&self) -> bool {
        !self.failed && matches!(self.origin, Some(Origin::Seed)) && self.produced == 1
    }

    pub(super) fn validate_suffix_round(&self, count: usize) -> Result<()> {
        self.validate_count(count)?;
        ensure!(self.produced == 0, "device token suffix is still unread");
        Ok(())
    }

    pub(super) fn fail_route(&mut self) {
        self.failed = true;
    }
}

#[cfg(test)]
mod suffix_tests;
#[cfg(test)]
mod tests;
