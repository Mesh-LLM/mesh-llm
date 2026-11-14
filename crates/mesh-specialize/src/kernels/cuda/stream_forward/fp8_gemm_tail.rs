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
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};

const PRODUCER: &str = "fp8_gemm_tail_partial_producer";
use crate::kernels::ptx_launch_bounds::fp8_mainloop::{HINT_KERNEL, MAX_REGISTERS};

pub(super) struct Tail<'m, 'ctx> {
    partial: Function<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
    /// `MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=on`: producer-warp form of every 128x256 launch.
    producer: Option<Function<'m, 'ctx>>,
    /// Loaded producer symbol (`PRODUCER` or, under B-2, `HINT_KERNEL`).
    producer_name: &'static str,
    /// Producer launches as `[unsplit, split]`.
    launches: Cell<[usize; 2]>,
    workspace: RefCell<Option<Buffer<'ctx>>>,
}

impl<'m, 'ctx> Tail<'m, 'ctx> {
    pub fn load(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        let mainloop = fp8_gemm_tail::mainloop()?;
        let explicit = fp8_gemm_tail::mainloop_hint()?;
        // Unset follows the mainloop (B-2 default on); only an explicit `on` can conflict.
        let hint = explicit.unwrap_or(mainloop);
        if hint && !mainloop {
            bail!(
                "{}=on needs {}=on",
                fp8_gemm_tail::MAINLOOP_HINT_ENV,
                fp8_gemm_tail::MAINLOOP_ENV
            );
        }
        let producer_name = if hint { HINT_KERNEL } else { PRODUCER };
        if !fp8_gemm_tail::current()? {
            if mainloop {
                bail!(
                    "{}=on needs {}=on",
                    fp8_gemm_tail::MAINLOOP_ENV,
                    fp8_gemm_tail::ENV
                );
            }
            return Ok(None);
        }
        let partial = module.function("fp8_gemm_tail_partial")?;
        partial.set_max_dynamic_shared(99_392)?;
        let producer = if mainloop {
            let producer = module.function(producer_name)?;
            producer.set_max_dynamic_shared(99_392)?;
            if hint {
                let r = producer.resources()?;
                anyhow::ensure!(
                    r.local_bytes == 0
                        && u32::try_from(r.registers).is_ok_and(|g| g <= MAX_REGISTERS),
                    "{}=on needs <= {MAX_REGISTERS} registers and zero local bytes, got {r:?}",
                    fp8_gemm_tail::MAINLOOP_HINT_ENV
                );
            }
            Some(producer)
        } else {
            None
        };
        Ok(Some(Self {
            partial,
            reduce: module.function("fp8_gemm_tail_reduce")?,
            producer,
            producer_name,
            launches: Cell::new([0; 2]),
            workspace: RefCell::new(None),
        }))
    }

    pub fn report(&self) -> Value {
        let [unsplit, split] = self.launches.get();
        json!({
            "env": fp8_gemm_tail::MAINLOOP_ENV,
            "mode": if self.producer.is_some() { "on" } else { "off" },
            "kernel": self.producer.as_ref().map(|_| self.producer_name),
            "hint_env": fp8_gemm_tail::MAINLOOP_HINT_ENV,
            "threads": if self.producer.is_some() { 288 } else { 256 },
            "resources": self.producer.as_ref().and_then(|f| f.resources().ok())
                .map(|r| [r.registers, r.local_bytes]),
            "unsplit_launches": unsplit,
            "split_launches": split,
            "arithmetic_class": "EXACT",
        })
    }

    fn workspace(&self, context: &'ctx Context, plan: Plan) -> Result<u64> {
        if plan.partials == 0 {
            return Ok(0);
        }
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
        let tiles = tile.tiles(projection.rows, channels);
        // The producer also runs unsplit grids: `tail == partials == 0`, no reduce.
        let (plan, function) = match (Plan::new(tiles, w.width), &tail.producer) {
            (Some(plan), producer) => (plan, producer.as_ref().unwrap_or(&tail.partial)),
            (None, Some(producer)) => (
                Plan {
                    full: tiles,
                    tail: 0,
                    partials: 0,
                },
                producer,
            ),
            (None, None) => return Ok(false),
        };
        let threads = if tail.producer.is_some() {
            let [unsplit, split] = tail.launches.get();
            let split_plan = plan.tail > 0;
            tail.launches.set([
                unsplit + usize::from(!split_plan),
                split + usize::from(split_plan),
            ]);
            288
        } else {
            256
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
            function,
            [[to_u32(plan.full + plan.partials)?, 1, 1], [threads, 1, 1]],
            99_392,
            args.clone(),
        )?;
        if plan.tail == 0 {
            return Ok(true);
        }
        self.launch(
            &tail.reduce,
            [to_u32(plan.tail * 32)?, 1, 1],
            [256, 1, 1],
            args,
        )?;
        Ok(true)
    }
}
