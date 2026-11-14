//! B-1/B-2 (`prefill-wave2-20261114`) zero-tolerance checks and kernel-only timing.
//!
//! - B-2: `fp8_gemm_tail_partial_producer_hint` vs the default `fp8_gemm_tail_partial_producer`
//!   at every 128x256 FP8 prefill projection shape (GDN qkv+z pair, attention Q+gate, K+V pair,
//!   output K=6144, FP8 MLP down K=17,408), split and unsplit plans, BF16 and raw FP32 planes.
//!   Third way: the host FP64 oracle at the established tail tolerance.
//! - B-1: `fp8_a8_swiglu_prefill_tma_t128r256_producer[_hint]` vs the default 256-thread
//!   `fp8_a8_swiglu_prefill_tma_t128r256` (N=17,408, K=5,120). Third way: the cp.async
//!   `fp8_a8_swiglu_prefill_mxf8` at the existing `fp8-swiglu-tma-check` bound.
//!
//! Timings are CUDA-event kernel time on synthetic operands, not model prefill.
use super::super::driver::{Buffer, Context, Event, Function, Module};
use super::{Guarded, bf16, codes, map, oracle, upload};
use crate::kernels::fp8_gemm_tail::{Plan, TILE, tolerance};
use crate::kernels::ptx_launch_bounds::fp8_mainloop::{
    HINT_KERNEL, KERNEL, MAX_REGISTERS, SWIGLU_HINT_KERNEL, SWIGLU_KERNEL, THREADS,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::ffi::c_void;

const SHARED: u32 = 99_392;
const WARMUPS: usize = 5;
const TIMED: usize = 50;
/// `(label, widths, K)` of every projection routed to the 128x256 producer mainloop.
const SHAPES: [(&str, &[usize], usize); 5] = [
    ("gdn_qkv_z", &[10_240, 6144], 5120),
    ("attention_q_gate", &[12_288], 5120),
    ("attention_k_v", &[1024, 1024], 5120),
    ("output_k6144", &[5120], 6144),
    ("mlp_down_k17408", &[5120], 17_408),
];
const TAIL_ROWS: [usize; 4] = [193, 1024, 2047, 2048];
const SWIGLU_N: usize = 17_408;
const SWIGLU_K: usize = 5120;
const SWIGLU_ROWS: [usize; 5] = [193, 512, 1025, 2047, 2048];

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
    // SAFETY: Slots pack each entry's flat ABI (8-byte pointers, u32 in the low bytes); every
    // allocation outlives the caller's synchronize.
    unsafe {
        function.launch(
            [u32::try_from(grid)?, 1, 1],
            [block[0], 1, 1],
            block[1],
            &mut args,
        )
    }
}

fn function<'m, 'ctx>(module: &'m Module<'ctx>, name: &str) -> Result<Function<'m, 'ctx>> {
    let function = module.function(name)?;
    function.set_max_dynamic_shared(SHARED)?;
    Ok(function)
}

/// Resources of a 288-thread entry and whether they fit 168 registers, no spill, 288 threads.
fn fits(function: &Function<'_, '_>) -> Result<(Value, bool)> {
    let r = function.resources()?;
    let ok = r.local_bytes == 0
        && u32::try_from(r.registers).is_ok_and(|g| g <= MAX_REGISTERS)
        && u32::try_from(r.max_threads_per_block).is_ok_and(|t| t >= THREADS);
    Ok((json!({"resources":r,"fits":ok}), ok))
}

/// One projection launch set: activation, weights and maps for `widths` at `m` rows.
struct Tail<'a> {
    m: usize,
    k: usize,
    widths: &'a [usize],
    plan: Plan,
    scales: Buffer<'a>,
    weights: Buffer<'a>,
    amap: Buffer<'a>,
    wmaps: Vec<Buffer<'a>>,
    _data: Vec<Buffer<'a>>,
}

impl<'a> Tail<'a> {
    fn new(ctx: &'a Context, m: usize, widths: &'a [usize], k: usize, split: bool) -> Result<Self> {
        let a = upload(ctx, &codes(m * k, 3))?;
        let all = codes(widths.iter().sum::<usize>() * k, 11);
        let mut data = Vec::new();
        let mut wmaps = Vec::new();
        let mut offset = 0;
        for &n in widths {
            let w = upload(ctx, &all[offset * k..(offset + n) * k])?;
            wmaps.push(map(ctx, &w, [n, k, 256])?);
            data.push(w);
            offset += n;
        }
        let tiles = m.div_ceil(128) * widths.iter().sum::<usize>() / 256;
        let plan = match (split, Plan::new(tiles, k)) {
            (true, Some(plan)) => plan,
            _ => Plan {
                full: tiles,
                tail: 0,
                partials: 0,
            },
        };
        Ok(Self {
            m,
            k,
            widths,
            plan,
            scales: upload(ctx, &1.0_f32.to_le_bytes().repeat(m))?,
            weights: upload(ctx, &0x3f80_u16.to_le_bytes().repeat(offset))?,
            amap: map(ctx, &a, [m, k, 128])?,
            wmaps,
            _data: {
                data.push(a);
                data
            },
        })
    }

    fn slots(&self, outs: &[(u64, u64)], workspace: u64) -> Result<Vec<u64>> {
        let mut slots = vec![
            self.scales.pointer(),
            u64::try_from(self.m)?,
            u64::try_from(self.k)?,
            self.amap.pointer(),
        ];
        let mut column = 0;
        for (j, &n) in self.widths.iter().enumerate() {
            slots.extend([
                self.weights.pointer() + 2 * column as u64,
                outs[j].0,
                outs[j].1,
                u64::try_from(n)?,
                self.wmaps[j].pointer(),
            ]);
            column += n;
        }
        if self.widths.len() == 1 {
            slots.extend([0; 5]);
        }
        slots.extend([
            workspace,
            u64::try_from(self.plan.full)?,
            u64::try_from(self.plan.tail)?,
            u64::try_from(self.plan.partials)?,
        ]);
        Ok(slots)
    }

    fn run<'c>(
        &self,
        ctx: &'c Context,
        entry: &Function<'_, '_>,
        reduce: &Function<'_, '_>,
    ) -> Result<Planes<'c>> {
        let planes = Planes {
            bf16: self
                .widths
                .iter()
                .map(|n| Guarded::new(ctx, self.m * n * 2))
                .collect::<Result<_>>()?,
            raw: self
                .widths
                .iter()
                .map(|n| Guarded::new(ctx, self.m * n * 4))
                .collect::<Result<_>>()?,
            workspace: Guarded::new(ctx, self.plan.partials.max(1) * TILE * 4)?,
        };
        let outs: Vec<_> = planes
            .bf16
            .iter()
            .zip(&planes.raw)
            .map(|(b, r)| (b.pointer(), r.pointer()))
            .collect();
        let mut slots = self.slots(&outs, planes.workspace.pointer())?;
        launch(
            entry,
            self.plan.full + self.plan.partials,
            [THREADS, SHARED],
            &mut slots,
        )?;
        if self.plan.tail > 0 {
            launch(reduce, self.plan.tail * 32, [256, 0], &mut slots)?;
        }
        ctx.synchronize()?;
        Ok(planes)
    }
}

struct Planes<'a> {
    bf16: Vec<Guarded<'a>>,
    raw: Vec<Guarded<'a>>,
    workspace: Guarded<'a>,
}

fn tail_case(
    ctx: &Context,
    h: [&Function<'_, '_>; 3],
    shape: (&str, &[usize], usize),
    m: usize,
    split: bool,
) -> Result<Value> {
    let (label, widths, k) = shape;
    let tail = Tail::new(ctx, m, widths, k, split)?;
    let [default, hint, reduce] = h;
    let (old, new) = (
        tail.run(ctx, default, reduce)?,
        tail.run(ctx, hint, reduce)?,
    );
    let (mut mismatches, mut raw_mismatches, mut failures, mut guards) = (0, 0, 0, true);
    let mut memo = std::collections::HashMap::new();
    let mut column0 = 0;
    for (j, &n) in widths.iter().enumerate() {
        let ((a, ga), (b, gb)) = (old.bf16[j].read()?, new.bf16[j].read()?);
        let ((ra, gra), (rb, grb)) = (old.raw[j].read()?, new.raw[j].read()?);
        guards &= ga && gb && gra && grb;
        raw_mismatches += ra.iter().zip(&rb).filter(|(x, y)| x != y).count();
        for (index, (x, y)) in a
            .as_chunks::<2>()
            .0
            .iter()
            .zip(b.as_chunks::<2>().0)
            .enumerate()
        {
            mismatches += usize::from(x != y);
            let (row, col) = (index / n, column0 + index % n);
            let key = ((row * k) % 208, (col * k) % 208);
            let expected = *memo.entry(key).or_insert_with(|| oracle(row, col, k));
            failures += usize::from((expected - bf16(y)).abs() > tolerance(expected));
        }
        column0 += n;
    }
    for planes in [&old, &new] {
        guards &= planes.workspace.read()?.1;
    }
    let passed = mismatches == 0 && raw_mismatches == 0 && failures == 0 && guards;
    Ok(
        json!({"shape":label,"widths":widths,"k":k,"rows":m,"split":split,
        "plan":{"full":tail.plan.full,"tail":tail.plan.tail,"partials":tail.plan.partials},
        "bit_mismatch_count":mismatches,"raw_bit_mismatch_count":raw_mismatches,
        "fp64_tolerance_failures":failures,"guards":guards,"all_passed":passed}),
    )
}

/// SwiGLU operands for `m` rows (gate/up N=17,408, K=5,120) and its three maps.
struct Swiglu<'a> {
    m: usize,
    buffers: [Buffer<'a>; 6],
    maps: [Buffer<'a>; 3],
}

impl<'a> Swiglu<'a> {
    fn new(ctx: &'a Context, m: usize) -> Result<Self> {
        let scale = |seed: usize| -> Vec<u8> {
            (0..SWIGLU_N)
                .flat_map(|i| {
                    crate::entry_reference::round_bf16(0.0625 + ((i * seed % 31) as f32) / 512.0)
                        .to_le_bytes()
                })
                .collect()
        };
        let a = upload(ctx, &codes(m * SWIGLU_K, 5))?;
        let gate = upload(ctx, &codes(SWIGLU_N * SWIGLU_K, 13))?;
        let up = upload(ctx, &codes(SWIGLU_N * SWIGLU_K, 17))?;
        let maps = [
            map(ctx, &a, [m, SWIGLU_K, 128])?,
            map(ctx, &gate, [SWIGLU_N, SWIGLU_K, 32])?,
            map(ctx, &up, [SWIGLU_N, SWIGLU_K, 32])?,
        ];
        let rows: Vec<u8> = (0..m)
            .flat_map(|i| (0.0625 + (i % 19) as f32 / 512.0).to_le_bytes())
            .collect();
        Ok(Self {
            m,
            maps,
            buffers: [
                a,
                gate,
                upload(ctx, &scale(17))?,
                up,
                upload(ctx, &scale(23))?,
                upload(ctx, &rows)?,
            ],
        })
    }

    fn slots(&self, out: u64, tma: bool) -> Result<Vec<u64>> {
        let b = &self.buffers;
        let mut slots = vec![
            b[0].pointer(),
            b[1].pointer(),
            b[2].pointer(),
            b[3].pointer(),
            b[4].pointer(),
            b[5].pointer(),
            out,
            u64::try_from(self.m)?,
            u64::try_from(SWIGLU_N)?,
            u64::try_from(SWIGLU_K)?,
        ];
        if tma {
            slots.extend(self.maps.iter().map(Buffer::pointer));
        }
        Ok(slots)
    }

    /// `(grid, block, shared, tma)` of an entry; `threads == 0` marks the cp.async reference.
    fn geometry(&self, threads: u32) -> (usize, [u32; 2], bool) {
        if threads == 0 {
            (SWIGLU_N / 64 * self.m.div_ceil(64), [256, 0], false)
        } else {
            (
                SWIGLU_N / 128 * self.m.div_ceil(128),
                [threads, SHARED],
                true,
            )
        }
    }

    fn run(
        &self,
        ctx: &Context,
        function: &Function<'_, '_>,
        threads: u32,
    ) -> Result<(Vec<u8>, bool)> {
        let out = Guarded::new(ctx, self.m * SWIGLU_N * 2)?;
        let (grid, block, tma) = self.geometry(threads);
        let mut slots = self.slots(out.pointer(), tma)?;
        launch(function, grid, block, &mut slots)?;
        ctx.synchronize()?;
        out.read()
    }
}

/// Fraction-of-outputs-outside-one-BF16-ULP bound of `fp8-swiglu-tma-check`.
fn within_ulp(actual: &[u8], expected: &[u8]) -> (usize, bool) {
    let mut outside = 0;
    let mut count = 0;
    for (a, b) in actual
        .as_chunks::<2>()
        .0
        .iter()
        .zip(expected.as_chunks::<2>().0)
    {
        let (a, b) = (u16::from_le_bytes(*a), u16::from_le_bytes(*b));
        let (av, bv) = (
            f32::from_bits(u32::from(a) << 16),
            f32::from_bits(u32::from(b) << 16),
        );
        let ulp = 2.0_f32.powi(i32::from((b >> 7) & 255).max(1) - 134);
        outside += usize::from(!(av - bv).abs().is_finite() || (av - bv).abs() > ulp);
        count += 1;
    }
    (outside, outside * 1000 <= count)
}

fn swiglu_case(ctx: &Context, h: [&Function<'_, '_>; 4], m: usize) -> Result<Value> {
    let [default, producer, hint, reference] = h;
    let s = Swiglu::new(ctx, m)?;
    let (base, base_guard) = s.run(ctx, default, 256)?;
    let (cp_async, cp_guard) = s.run(ctx, reference, 0)?;
    let (outside, ulp_ok) = within_ulp(&base, &cp_async);
    let mut arms = Vec::new();
    let mut passed = base_guard && cp_guard && ulp_ok;
    for (name, function) in [(SWIGLU_KERNEL, producer), (SWIGLU_HINT_KERNEL, hint)] {
        let (out, guard) = s.run(ctx, function, THREADS)?;
        let mismatches = out
            .as_chunks::<2>()
            .0
            .iter()
            .zip(base.as_chunks::<2>().0)
            .filter(|(a, b)| a != b)
            .count();
        passed &= guard && mismatches == 0;
        arms.push(json!({"entry":name,"bit_mismatch_count":mismatches,"guards":guard}));
    }
    Ok(
        json!({"rows":m,"arms":arms,"reference_outside_one_ulp":outside,
        "reference_bound_ok":ulp_ok,"all_passed":passed}),
    )
}

fn context(device: i32) -> Result<Context> {
    let ctx = Context::new(device)?;
    ensure!(
        (ctx.info().major, ctx.info().minor) == (12, 0),
        "requires SM120"
    );
    Ok(ctx)
}

pub(in crate::kernels) fn run(ptx: &str, device: i32) -> Result<Value> {
    let ctx = context(device)?;
    let module = Module::load(&ctx, ptx)?;
    let (default, hint) = (function(&module, KERNEL)?, function(&module, HINT_KERNEL)?);
    let reduce = module.function("fp8_gemm_tail_reduce")?;
    let mut resources = Vec::new();
    let mut fit = true;
    let swiglu = [
        function(&module, "fp8_a8_swiglu_prefill_tma_t128r256")?,
        function(&module, SWIGLU_KERNEL)?,
        function(&module, SWIGLU_HINT_KERNEL)?,
        module.function("fp8_a8_swiglu_prefill_mxf8")?,
    ];
    for (name, f) in [
        (HINT_KERNEL, &hint),
        (SWIGLU_KERNEL, &swiglu[1]),
        (SWIGLU_HINT_KERNEL, &swiglu[2]),
    ] {
        let (report, ok) = fits(f)?;
        fit &= ok;
        resources.push(json!({"entry":name,"report":report}));
    }
    let mut tail_cases = Vec::new();
    for shape in SHAPES {
        for m in TAIL_ROWS {
            for split in [false, true] {
                tail_cases.push(tail_case(
                    &ctx,
                    [&default, &hint, &reduce],
                    shape,
                    m,
                    split,
                )?);
            }
        }
    }
    let mut swiglu_cases = Vec::new();
    for m in SWIGLU_ROWS {
        swiglu_cases.push(swiglu_case(
            &ctx,
            [&swiglu[0], &swiglu[1], &swiglu[2], &swiglu[3]],
            m,
        )?);
    }
    let passed = fit
        && tail_cases
            .iter()
            .chain(&swiglu_cases)
            .all(|c| c["all_passed"] == true);
    Ok(
        json!({"kind":"fp8-prefill-wave2-exact-check","arithmetic_class":"EXACT","all_passed":passed,
        "resources":resources,"resources_fit":fit,"b2_tail_cases":tail_cases,"b1_swiglu_cases":swiglu_cases,
        "gpu":ctx.info(),"tolerance":"zero vs the default entry; FP64 oracle / cp.async bound as third way"}),
    )
}

fn median_us(ctx: &Context, mut body: impl FnMut() -> Result<()>) -> Result<Value> {
    for _ in 0..WARMUPS {
        body()?;
    }
    ctx.synchronize()?;
    let (start, end) = (Event::new(ctx)?, Event::new(ctx)?);
    let mut samples = Vec::with_capacity(TIMED);
    for _ in 0..TIMED {
        start.record()?;
        body()?;
        end.record()?;
        end.synchronize()?;
        samples.push(f64::from(end.elapsed_since(&start)?) * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    Ok(
        json!({"median_us":(samples[TIMED / 2 - 1] + samples[TIMED / 2]) * 0.5,
        "p10_us":samples[TIMED / 10],"p90_us":samples[TIMED * 9 / 10]}),
    )
}

/// Kernel-only time at 2,048 rows (the 32K chunk launch): every tail shape with its production
/// plan (default vs B-2), and the SwiGLU Bulk (default vs B-1 vs B-1 + hint).
pub(in crate::kernels) fn timing(ptx: &str, device: i32) -> Result<Value> {
    let ctx = context(device)?;
    let module = Module::load(&ctx, ptx)?;
    let reduce = module.function("fp8_gemm_tail_reduce")?;
    let mut cases = Vec::new();
    for (label, widths, k) in SHAPES {
        let tail = Tail::new(&ctx, 2048, widths, k, true)?;
        let planes = tail.run(&ctx, &function(&module, KERNEL)?, &reduce)?;
        let outs: Vec<_> = planes.bf16.iter().map(|b| (b.pointer(), 0)).collect();
        let mut arms = Vec::new();
        for name in [KERNEL, HINT_KERNEL] {
            let f = function(&module, name)?;
            let mut slots = tail.slots(&outs, planes.workspace.pointer())?;
            let grid = tail.plan.full + tail.plan.partials;
            arms.push(json!({"entry":name,"timing":median_us(&ctx, || {
                launch(&f, grid, [THREADS, SHARED], &mut slots)?;
                if tail.plan.tail > 0 { launch(&reduce, tail.plan.tail * 32, [256, 0], &mut slots)?; }
                Ok(())
            })?}));
        }
        cases.push(json!({"shape":label,"rows":2048,"plan_tail":tail.plan.tail,"arms":arms}));
    }
    let s = Swiglu::new(&ctx, 2048)?;
    let out = Buffer::new(&ctx, 2048 * SWIGLU_N * 2)?;
    let mut arms = Vec::new();
    for (name, threads) in [
        ("fp8_a8_swiglu_prefill_tma_t128r256", 256),
        (SWIGLU_KERNEL, THREADS),
        (SWIGLU_HINT_KERNEL, THREADS),
    ] {
        let f = function(&module, name)?;
        let (grid, block, _) = s.geometry(threads);
        let mut slots = s.slots(out.pointer(), true)?;
        arms.push(json!({"entry":name,"threads":threads,
            "timing":median_us(&ctx, || launch(&f, grid, block, &mut slots))?}));
    }
    cases.push(json!({"shape":"fp8_swiglu","rows":2048,"arms":arms}));
    let timed = crate::kernels::cuda::timing_verdict::medians_valid(
        cases
            .iter()
            .flat_map(|c| c["arms"].as_array().into_iter().flatten())
            .map(|arm| &arm["timing"]),
    );
    Ok(
        json!({"kind":"fp8-prefill-wave2-timing","warmups":WARMUPS,"timed":TIMED,"cases":cases,
        "all_passed":timed,"all_passed_scope":crate::kernels::cuda::timing_verdict::SCOPE,
        "gpu":ctx.info(),"scope":"kernel-only CUDA-event time, synthetic operands; not model prefill"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_cover_the_measured_128x256_grids_at_2048_rows() {
        // The 32K-trace grids: 1036 (GDN, split tail), 768, 128, 320 and 320 CTAs.
        let tiles: Vec<_> = SHAPES
            .iter()
            .map(|(_, w, _)| 16 * w.iter().sum::<usize>() / 256)
            .collect();
        assert_eq!(tiles, [1024, 768, 128, 320, 320]);
        assert_eq!(
            Plan::new(1024, 5120).map(|p| p.full + p.partials),
            Some(1036)
        );
        assert!(SWIGLU_ROWS.iter().all(|m| (193..=2048).contains(m)));
    }
}
