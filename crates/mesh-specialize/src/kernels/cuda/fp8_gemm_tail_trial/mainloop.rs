//! Producer-warp 128x256 mainloop (`MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=on`) against the
//! current entries: bitwise equality with `fp8_gemm_tail_partial`/`_reduce` (split plans) and
//! `fp8_a8_prefill_tma_mxf8_t128r256[_pair]` (unsplit grids), plus the independent host FP64
//! oracle at the established tail tolerance on every output. GDN qkv+z widths, K=5120.
use super::super::driver::{Buffer, Context, Function, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::{Plan, TILE, WAVE, tolerance};
use crate::kernels::ptx_launch_bounds::fp8_mainloop::{KERNEL, MAX_REGISTERS, THREADS};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const WIDTHS: [usize; 2] = [10_240, 6144];
const K: usize = 5120;
const SHARED: u32 = 99_392;
const ROWS: [usize; 4] = [1, 2047, 2048, 2049];

fn launch(
    function: &Function<'_, '_>,
    grid: usize,
    block: [u32; 2],
    slots: &mut [u64],
) -> Result<()> {
    let mut args: Vec<*mut c_void> = slots
        .iter_mut()
        .map(|v| std::ptr::from_mut(v).cast())
        .collect();
    // SAFETY: Slots pack each entry's flat ABI (8-byte pointers, u32 in low bytes); every
    // allocation outlives the synchronize that follows.
    unsafe {
        function.launch(
            [u32::try_from(grid)?, 1, 1],
            [block[0], 1, 1],
            block[1],
            &mut args,
        )
    }
}

struct Handles<'m, 'ctx> {
    single: Function<'m, 'ctx>,
    pair: Function<'m, 'ctx>,
    partial: Function<'m, 'ctx>,
    reduce: Function<'m, 'ctx>,
    producer: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Handles<'m, 'ctx> {
    fn new(module: &'m Module<'ctx>) -> Result<Self> {
        let handles = Self {
            single: module.function("fp8_a8_prefill_tma_mxf8_t128r256")?,
            pair: module.function("fp8_a8_prefill_tma_mxf8_t128r256_pair")?,
            partial: module.function("fp8_gemm_tail_partial")?,
            reduce: module.function("fp8_gemm_tail_reduce")?,
            producer: module.function(KERNEL)?,
        };
        for f in [
            &handles.single,
            &handles.pair,
            &handles.partial,
            &handles.producer,
        ] {
            f.set_max_dynamic_shared(SHARED)?;
        }
        Ok(handles)
    }
}

/// `pair` runs qkv+z in one grid, else qkv alone. `split` uses the production tail plan when
/// admitted, else a forced two-part tail; `!split` runs the whole grid unsplit. Together they
/// cover both producer paths (split plan and unsplit grid) at every row count.
#[derive(Clone, Copy)]
struct Case {
    m: usize,
    pair: bool,
    split: bool,
}

impl Case {
    fn widths(self) -> &'static [usize] {
        if self.pair { &WIDTHS } else { &WIDTHS[..1] }
    }

    fn tiles(self) -> usize {
        self.m.div_ceil(128) * self.widths().iter().sum::<usize>() / 256
    }

    /// `(plan, production admitted)`; `tail == 0` means the unsplit grid.
    fn plan(self) -> (Plan, bool) {
        let tiles = self.tiles();
        let admitted = Plan::new(tiles, K);
        if !self.split {
            let unsplit = Plan {
                full: tiles,
                tail: 0,
                partials: 0,
            };
            return (unsplit, admitted.is_some());
        }
        if let Some(plan) = admitted {
            return (plan, true);
        }
        let tail = match tiles % WAVE {
            0 => tiles.min(WAVE),
            tail => tail,
        };
        (
            Plan {
                full: tiles - tail,
                tail,
                partials: 2 * tail,
            },
            false,
        )
    }
}

struct Fixture<'a> {
    case: Case,
    plan: Plan,
    a: Buffer<'a>,
    w: [Buffer<'a>; 2],
    amap: Buffer<'a>,
    wmaps: [Buffer<'a>; 2],
    scales: Buffer<'a>,
    weights: Buffer<'a>,
}

impl<'a> Fixture<'a> {
    fn new(ctx: &'a Context, case: Case) -> Result<Self> {
        let m = case.m;
        let all = codes((WIDTHS[0] + WIDTHS[1]) * K, 11);
        let a = upload(ctx, &codes(m * K, 3))?;
        let w = [
            upload(ctx, &all[..WIDTHS[0] * K])?,
            upload(ctx, &all[WIDTHS[0] * K..])?,
        ];
        let wmaps = [
            map(ctx, &w[0], [WIDTHS[0], K, 256])?,
            map(ctx, &w[1], [WIDTHS[1], K, 256])?,
        ];
        Ok(Self {
            case,
            plan: case.plan().0,
            amap: map(ctx, &a, [m, K, 128])?,
            a,
            w,
            wmaps,
            scales: upload(ctx, &1.0_f32.to_le_bytes().repeat(m))?,
            weights: upload(ctx, &0x3f80_u16.to_le_bytes().repeat(WIDTHS[0] + WIDTHS[1]))?,
        })
    }

    /// Leading `(scales, m, k, map)` then one `(weight_scales, out, raw, n, map)` per matrix.
    fn shared_slots(&self, out: &[Guarded<'_>]) -> Result<Vec<u64>> {
        let mut slots = vec![
            self.scales.pointer(),
            u64::try_from(self.case.m)?,
            u64::try_from(K)?,
            self.amap.pointer(),
        ];
        for (j, &width) in self.case.widths().iter().enumerate() {
            slots.extend([
                self.weights.pointer() + 2 * (j * WIDTHS[0]) as u64,
                out[j].pointer(),
                0,
                u64::try_from(width)?,
                self.wmaps[j].pointer(),
            ]);
        }
        Ok(slots)
    }

    /// The tail entry ABI (`fp8_gemm_tail_partial` and the producer entry).
    fn tail_slots(&self, out: &[Guarded<'_>], workspace: &Guarded<'_>) -> Result<Vec<u64>> {
        let mut slots = self.shared_slots(out)?;
        if !self.case.pair {
            slots.extend([0; 5]);
        }
        slots.extend([
            workspace.pointer(),
            u64::try_from(self.plan.full)?,
            u64::try_from(self.plan.tail)?,
            u64::try_from(self.plan.partials)?,
        ]);
        Ok(slots)
    }

    /// The current entry this plan uses in production.
    fn current(
        &self,
        h: &Handles<'_, '_>,
        out: &[Guarded<'_>],
        workspace: &Guarded<'_>,
    ) -> Result<()> {
        let plan = self.plan;
        if plan.tail > 0 {
            let mut slots = self.tail_slots(out, workspace)?;
            launch(
                &h.partial,
                plan.full + plan.partials,
                [256, SHARED],
                &mut slots,
            )?;
            return launch(&h.reduce, plan.tail * 32, [256, 0], &mut slots);
        }
        if self.case.pair {
            let mut slots = self.shared_slots(out)?;
            return launch(&h.pair, self.case.tiles(), [256, SHARED], &mut slots);
        }
        let m = u64::try_from(self.case.m)?;
        let mut slots = [
            self.a.pointer(),
            self.w[0].pointer(),
            self.scales.pointer(),
            self.weights.pointer(),
            out[0].pointer(),
            0,
            m,
            u64::try_from(WIDTHS[0])?,
            u64::try_from(K)?,
            self.amap.pointer(),
            self.wmaps[0].pointer(),
        ];
        launch(&h.single, self.case.tiles(), [256, SHARED], &mut slots)
    }

    fn candidate(
        &self,
        h: &Handles<'_, '_>,
        out: &[Guarded<'_>],
        workspace: &Guarded<'_>,
    ) -> Result<()> {
        let mut slots = self.tail_slots(out, workspace)?;
        launch(
            &h.producer,
            self.plan.full + self.plan.partials,
            [THREADS, SHARED],
            &mut slots,
        )?;
        if self.plan.tail > 0 {
            launch(&h.reduce, self.plan.tail * 32, [256, 0], &mut slots)?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Tally {
    mismatches: usize,
    failures: usize,
    max_abs: f64,
    max_oracle: f64,
    finite: bool,
    guards: bool,
}

impl Tally {
    fn compare(
        &mut self,
        case: Case,
        current: &[Guarded<'_>],
        candidate: &[Guarded<'_>],
    ) -> Result<()> {
        let mut memo = vec![f64::NAN; 208 * 208];
        for (j, (o, c)) in current.iter().zip(candidate).enumerate() {
            let ((old, old_guard), (new, new_guard)) = (o.read()?, c.read()?);
            self.guards &= old_guard && new_guard;
            let width = case.widths()[j];
            let words = old.as_chunks::<2>().0.iter().zip(new.as_chunks::<2>().0);
            for (index, (x, y)) in words.enumerate() {
                let (row, col) = (index / width, j * WIDTHS[0] + index % width);
                let key = (row * K % 208) * 208 + col * K % 208;
                if memo[key].is_nan() {
                    memo[key] = oracle(row, col, K);
                }
                let (prev, cand, expected) = (bf16(x), bf16(y), memo[key]);
                self.mismatches += usize::from(x != y);
                self.finite &= prev.is_finite() && cand.is_finite();
                self.max_abs = self.max_abs.max((prev - cand).abs());
                self.max_oracle = self.max_oracle.max((expected - cand).abs());
                self.failures += usize::from((expected - cand).abs() > tolerance(expected));
            }
        }
        Ok(())
    }
}

fn outputs(ctx: &Context, case: Case) -> Result<Vec<Guarded<'_>>> {
    case.widths()
        .iter()
        .map(|n| Guarded::new(ctx, case.m * n * 2))
        .collect()
}

fn run_case(ctx: &Context, h: &Handles<'_, '_>, case: Case) -> Result<Value> {
    let f = Fixture::new(ctx, case)?;
    let (plan, admitted) = case.plan();
    let (current, candidate) = (outputs(ctx, case)?, outputs(ctx, case)?);
    let workspaces = [
        Guarded::new(ctx, plan.partials.max(1) * TILE * 4)?,
        Guarded::new(ctx, plan.partials.max(1) * TILE * 4)?,
    ];
    f.current(h, &current, &workspaces[0])?;
    f.candidate(h, &candidate, &workspaces[1])?;
    ctx.synchronize()?;
    let mut tally = Tally {
        finite: true,
        guards: true,
        ..Tally::default()
    };
    tally.compare(case, &current, &candidate)?;
    for workspace in &workspaces {
        tally.guards &= workspace.read()?.1;
    }
    let passed = tally.finite && tally.guards && tally.failures == 0 && tally.mismatches == 0;
    Ok(
        json!({"rows":case.m,"pair":case.pair,"widths":case.widths(),"tiles":case.tiles(),
        "plan":{"full":plan.full,"tail":plan.tail,"partials":plan.partials},
        "split":case.split,"production_admitted":admitted,"forced_split":case.split && !admitted,
        "bit_mismatch_count":tally.mismatches,"max_abs_diff_current":tally.max_abs,
        "max_abs_fp64":tally.max_oracle,"fp64_tolerance_failures":tally.failures,
        "finite":tally.finite,"guards":tally.guards,"all_passed":passed}),
    )
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    let module = Module::load(&ctx, ptx)?;
    let handles = Handles::new(&module)?;
    let resources = handles.producer.resources()?;
    let mut cases = Vec::new();
    for m in ROWS {
        for (pair, split) in [(true, false), (true, true), (false, false), (false, true)] {
            cases.push(run_case(&ctx, &handles, Case { m, pair, split })?);
        }
    }
    let spill_free = resources.local_bytes == 0;
    let bounded = u32::try_from(resources.registers).is_ok_and(|r| r <= MAX_REGISTERS)
        && u32::try_from(resources.max_threads_per_block).is_ok_and(|t| t >= THREADS);
    let passed = spill_free && bounded && cases.iter().all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"fp8-prefill-mainloop-check","arithmetic_class":"EXACT","all_passed":passed,
        "producer_resources":resources,"spill_free":spill_free,"register_bound":bounded,
        "cases":cases,"gpu":ctx.info(),
        "reference":"bitwise vs fp8_gemm_tail_partial/_reduce and fp8_a8_prefill_tma_mxf8_t128r256[_pair]; host FP64 on exact E4M3 operands, tolerance max(1 BF16 ulp, 2e-3 rel)"}),
    )
}
