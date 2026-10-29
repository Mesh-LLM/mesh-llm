//! Narrow live GDN T5 override; the existing paired entry must decline these shapes.
use super::super::{
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::ProjectionWeights,
};
use super::{Pointers, Schedule};
use crate::kernels::{
    cuda::driver::{Function, Module},
    verify_gdn_projection as selection,
};
use anyhow::{Context as _, Result};
use serde_json::{Value, json};
use std::cell::Cell;

pub(super) struct GdnProjection<'m, 'ctx> {
    requested: selection::Schedule,
    function: Option<Function<'m, 'ctx>>,
    applied: Cell<usize>,
}

impl<'m, 'ctx> GdnProjection<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>, parent: Schedule) -> Result<Self> {
        let requested = selection::current()?;
        anyhow::ensure!(
            requested == selection::Schedule::Legacy || parent.is_ninfer(),
            "{}=ninfer-t16 requires MESH_SPECIALIZE_VERIFY_SCHEDULE=ninfer",
            selection::ENV
        );
        let function = if requested == selection::Schedule::NinferT16 && parent.is_ninfer() {
            let function = module.function(selection::KERNEL)?;
            function.set_max_dynamic_shared(selection::SHARED_BYTES)?;
            Some(function)
        } else {
            None
        };
        Ok(Self {
            requested,
            function,
            applied: Cell::new(0),
        })
    }

    pub(super) fn selected(&self, parent: Schedule, rows: usize, w: &ProjectionWeights) -> bool {
        self.requested
            .admits(parent.is_ninfer(), rows, w.width, w.channels)
    }

    pub(super) fn report(&self) -> Result<Value> {
        Ok(json!({
            "env": selection::ENV, "requested": self.requested.name(),
            "classification": "CHANGED", "kernel": selection::KERNEL,
            "actual_enqueues": self.applied.get(), "resolved": self.function.is_some(),
            "counts_are": "successful host enqueues including capture, excluding graph replays",
            "live_scope": "ninfer verify schedule, T5, K5120, N10240 or N6144; pair declined then singles",
            "block": [selection::THREADS,1,1], "grid": "[N/16,1,1]",
            "dynamic_shared_bytes": selection::SHARED_BYTES,
            "max_dynamic_shared_attribute_set": self.function.is_some(),
            "resources": self.function.as_ref().map(Function::resources).transpose()?,
        }))
    }
}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn verify_gdn_projection(
        &self,
        w: &ProjectionWeights,
        input: u64,
        s: &ProjectionSlots,
        rows: usize,
    ) -> Result<bool> {
        let verify = &self.kernels.verify;
        let candidate = &verify.gdn_projection;
        if !candidate.selected(verify.schedule, rows, w) {
            return Ok(false);
        }
        let pointers = Pointers {
            input,
            weight: w.weight,
            scale: w.scale,
            values: s.values,
            raw: s.raw,
        };
        anyhow::ensure!(
            pointers.aligned(2),
            "selected GDN T16 projection requires aligned operands"
        );
        let function = candidate
            .function
            .as_ref()
            .context("selected GDN T16 function unresolved")?;
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, s.values, s.raw])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(w.width)?)
            .u32(to_u32(rows)?);
        self.launch_shared(
            function,
            [[to_u32(w.channels / 16)?, 1, 1], [selection::THREADS, 1, 1]],
            selection::SHARED_BYTES,
            args,
        )?;
        candidate
            .applied
            .set(candidate.applied.get().saturating_add(1));
        Ok(true)
    }
}
