//! Session-owned second GDN recurrent bank for speculative target verification.

use super::{Buffer, Context, Layout, ResidentState};
use crate::engine::context_budget::Lease;
use crate::kernels::bench_gdn_state_digest::{StateDigest, digest_planes};
use crate::kernels::gdn_state_banks::{
    admit_bank, bank_layout, recurrent, require_canonical_bank, require_canonical_range,
};
use anyhow::{Context as _, Result};

pub(super) struct Banks<'ctx> {
    buffer: Buffer<'ctx>,
    layout: Layout,
    pub(super) alternate: bool,
    previous_is_snapshot: bool,
    // The reservation lives with the bank, including while a session is parked for reuse.
    _credit: Option<Lease>,
}

impl Banks<'_> {
    pub(super) fn pointer(&self, name: &str) -> Result<u64> {
        self.buffer
            .pointer()
            .checked_add(self.layout.region(name)?.offset)
            .context("alternate GDN state pointer overflow")
    }

    pub(super) fn reset(&mut self) {
        self.alternate = false;
        self.previous_is_snapshot = false;
    }
}

impl<'ctx> ResidentState<'ctx> {
    pub(in crate::kernels::cuda) fn require_canonical_gdn_bank(&self) -> Result<()> {
        require_canonical_bank(self.alternate_gdn_is_current())
    }

    pub(super) fn require_canonical_gdn_range(&self, start: usize, bytes: usize) -> Result<()> {
        let start = u64::try_from(start)?;
        require_canonical_range(
            self.alternate_gdn_is_current(),
            &self.layout,
            start..start + u64::try_from(bytes)?,
        )
    }

    fn alternate_gdn_is_current(&self) -> bool {
        self.gdn_banks.as_ref().is_some_and(|bank| bank.alternate)
    }

    pub(super) fn current_gdn_bank(&self, name: &str) -> Option<&Banks<'ctx>> {
        self.gdn_banks
            .as_ref()
            .filter(|banks| banks.alternate && recurrent(name))
    }

    /// Read only committed GDN planes, after the caller drains the request.
    pub(in crate::kernels::cuda) fn gdn_state_digest(&self) -> Result<StateDigest> {
        let regions = self.layout.regions.iter();
        let recurrent = digest_planes(
            regions.clone().filter(|r| recurrent(&r.name)),
            |r, bytes| {
                if let Some(bank) = self.current_gdn_bank(&r.name) {
                    let offset = bank.layout.region(&r.name)?.offset;
                    bank.buffer.download_at(usize::try_from(offset)?, bytes)
                } else {
                    self.arena.download_at(usize::try_from(r.offset)?, bytes)
                }
            },
        )?;
        let history = digest_planes(
            regions.filter(|r| r.name.ends_with(".gdn.history")),
            |r, bytes| self.arena.download_at(usize::try_from(r.offset)?, bytes),
        )?;
        Ok(StateDigest { recurrent, history })
    }

    /// Allocate before speculative decode and outside any graph capture.
    /// The first admitted recurrence overwrites the entire alternate bank.
    pub(in crate::kernels::cuda) fn enable_gdn_banks(&mut self, ctx: &'ctx Context) -> Result<()> {
        if self.gdn_banks.is_none() {
            let layout = bank_layout(&self.layout)?;
            let (bytes, credit) = admit_bank(&layout, ctx.target_vmm_budget())?;
            let buffer = Buffer::new(ctx, bytes)?;
            self.gdn_banks = Some(Banks {
                buffer,
                layout,
                alternate: false,
                previous_is_snapshot: false,
                _credit: credit,
            });
        }
        Ok(())
    }

    pub(in crate::kernels::cuda) fn gdn_alternate_bank_bytes(&self) -> Option<usize> {
        self.gdn_banks.as_ref().map(|bank| bank.buffer.len())
    }

    pub(in crate::kernels::cuda) fn gdn_binding(&self) -> Option<(u64, bool)> {
        self.gdn_banks
            .as_ref()
            .map(|b| (b.buffer.pointer(), b.alternate))
    }

    /// Commit only after the recorded verify launch and its readback completed.
    pub(in crate::kernels::cuda) fn commit_gdn_forward(&mut self, split: bool) {
        if let Some(banks) = &mut self.gdn_banks {
            banks.alternate ^= split;
            banks.previous_is_snapshot = split;
        }
    }

    /// The noncurrent bank: final destination before verify, snapshot after it.
    pub(in crate::kernels::cuda) fn other_gdn_state(&self, name: &str) -> Result<u64> {
        let banks = self
            .gdn_banks
            .as_ref()
            .context("missing alternate GDN state")?;
        if banks.alternate {
            self.arena
                .pointer()
                .checked_add(self.layout.region(name)?.offset)
                .context("canonical GDN state pointer overflow")
        } else {
            banks.pointer(name)
        }
    }

    pub(in crate::kernels::cuda) fn gdn_split_snapshot(&self) -> bool {
        self.gdn_banks
            .as_ref()
            .is_some_and(|b| b.previous_is_snapshot)
    }
}
