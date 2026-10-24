//! Launch-owned tail workspace and projection dispatch. Disabled leaves old launches intact.
use super::{
    fp8_prefill_tma::{Fp8Tma, Tile},
    ops::{Args, Enqueue, to_u32},
    program::ProjectionSlots,
    weights::ProjectionWeights,
};
use crate::kernels::{
    cuda::driver::{Buffer, Context, Function, Module},
    fp8_gemm_tail::{self, Plan, TILE},
};
use anyhow::Result;
use std::cell::RefCell;

pub(super) struct Tail<'m, 'ctx> {
    partial: Function<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
    workspace: RefCell<Option<Buffer<'ctx>>>,
}

impl<'m, 'ctx> Tail<'m, 'ctx> {
    pub fn load(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        if !fp8_gemm_tail::current()? {
            return Ok(None);
        }
        let partial = module.function("fp8_gemm_tail_partial")?;
        partial.set_max_dynamic_shared(99_392)?;
        Ok(Some(Self {
            partial,
            reduce: module.function("fp8_gemm_tail_reduce")?,
            workspace: RefCell::new(None),
        }))
    }

    fn workspace(&self, context: &'ctx Context, plan: Plan) -> Result<u64> {
        let bytes = plan.partials * TILE * 4;
        let mut slot = self.workspace.borrow_mut();
        if slot.as_ref().is_none_or(|buffer| buffer.len() < bytes) {
            *slot = Some(Buffer::new(context, bytes)?);
        }
        Ok(slot.as_ref().map_or(0, Buffer::pointer))
    }
}

pub(super) struct Projection<'a> {
    pub matrices: &'a [(&'a ProjectionWeights, &'a ProjectionSlots)],
    pub input: [u64; 2],
    pub rows: usize,
}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn fp8_tail(
        &self,
        tma: &Fp8Tma<'_, '_>,
        tile: Tile<'_, '_, '_>,
        projection: Projection<'_>,
    ) -> Result<bool> {
        let Some(tail) = &tma.tail else {
            return Ok(false);
        };
        if tile.tokens != 128 || tile.rows != 256 || projection.matrices.len() > 2 {
            return Ok(false);
        }
        let channels: usize = projection.matrices.iter().map(|(w, _)| w.channels).sum();
        let w = projection.matrices[0].0;
        let Some(plan) = Plan::new(tile.tiles(projection.rows, channels), w.width) else {
            return Ok(false);
        };
        let workspace = tail.workspace(tma.context(), plan)?;
        let mut args = Args::new()
            .ptr(projection.input[1])
            .u32(to_u32(projection.rows)?)
            .u32(to_u32(w.width)?)
            .ptr(tma.map(projection.input[0], projection.rows, w.width, 128)?);
        for &(w, s) in projection.matrices {
            args = args
                .ptrs(&[w.scale, s.values, if tma.raw { s.raw } else { 0 }])
                .u32(to_u32(w.channels)?)
                .ptr(tma.map(w.weight, w.channels, w.width, 256)?);
        }
        if projection.matrices.len() == 1 {
            args = args.ptrs(&[0, 0, 0]).u32(0).ptr(0);
        }
        let args = args
            .ptr(workspace)
            .u32(to_u32(plan.full)?)
            .u32(to_u32(plan.tail)?)
            .u32(to_u32(plan.partials)?);
        self.launch_shared(
            &tail.partial,
            [[to_u32(plan.full + plan.partials)?, 1, 1], [256, 1, 1]],
            99_392,
            args.clone(),
        )?;
        self.launch(
            &tail.reduce,
            [to_u32(plan.tail * 32)?, 1, 1],
            [256, 1, 1],
            args,
        )?;
        Ok(true)
    }
}
