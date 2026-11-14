//! Producer-warp form of `fp8_gemm_tail::run` (`MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=on`).
//! NInfer 2c94555b `fp8_a8_tma_mma.cuh:138-177` (one producer warp issues every TMA tile; the
//! eight consumer warps never wait on the empty barriers), `fp8_a8_mma_common.cuh:59-91` (one
//! fragment base per K32 step plus constant tile offsets, column-outer MMA order) and
//! `:166-223` (scale loads hoisted out of the fragment stores). Fragments, K slices, the
//! per-accumulator MMA order (K32 steps ascending over the CTA's K range), FP32
//! partials, scale arithmetic and BF16 rounding equal `fp8_gemm_tail::run`, so every output
//! is bit-identical to `fp8_gemm_tail_partial`.
use super::gemm_tail::{Input, Matrix, Plan, issue, matrix};
use super::t128r256::Acc;
use crate::fp8_a8_prefill::instructions::mma_mxf8;
use super::{Lane, Maps, Output, ptx, scale};
use core::arch::asm;

const STAGE_BYTES: u32 = 49_152;
const STAGE_A: u32 = 16_384;
const BARRIER: u32 = 98_304;
const ELEMENTS: u64 = 128 * 256;
/// Threads 0..256 are the eight consumer warps; warp 8 is the producer.
const CONSUMERS: u32 = 256;

/// `ldmatrix.x4` at `address + OFF` (the constant folds into the address operand).
#[inline(always)]
fn x4<const OFF: u32>(address: u32) -> [u32; 4] {
    let (d0, d1, d2, d3): (u32, u32, u32, u32);
    // SAFETY: Converged consumer warp; `address + OFF` is the same aligned swizzled 16-byte
    // row segment `Lane::a` addresses, inside a stage whose full barrier was waited on.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{d0}, {d1}, {d2}, {d3}}}, [{address} + {off}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            address = in(reg32) address, off = const OFF, options(nostack));
    }
    [d0, d1, d2, d3]
}

/// `ldmatrix.x2` at `address + OFF`; lanes 16..32 pass valid addresses the hardware ignores.
#[inline(always)]
fn x2<const OFF: u32>(address: u32) -> [u32; 2] {
    let (d0, d1): (u32, u32);
    // SAFETY: As `x4`, for the `Lane::b` row segments of the weight box.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{d0}, {d1}}}, [{address} + {off}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1,
            address = in(reg32) address, off = const OFF, options(nostack));
    }
    [d0, d1]
}

/// Lane-invariant parts of `Lane::a` / `Lane::b`. Every fragment row of a lane has
/// `row & 7 == lane & 7` (warp origins, MMA tiles and the A half are multiples of 8), stage
/// bases are 1,024-aligned and row bases multiples of 128, so the 128-byte swizzle of K32
/// `step` is `(stage + base) ^ (step * 32)` and tile `mt` / `mr` adds `mt * 2048` / `mr * 1024`
/// (NInfer's per-step `LOP3` with an immediate).
#[derive(Clone, Copy)]
pub(super) struct Bases {
    a: u32,
    b: u32,
}

impl Bases {
    #[inline(always)]
    pub(super) fn new(lane: Lane) -> Self {
        let matrix = lane.lane >> 3;
        let low = lane.lane & 7;
        Self {
            a: (lane.token0 + low + (matrix & 1) * 8) * 128 + (((matrix >> 1) ^ low) * 16),
            b: STAGE_A + (lane.row0 + low) * 128 + ((((lane.lane >> 3) & 1) ^ low) * 16),
        }
    }

    /// One K32 step of the warp's 64x64 sub-tile from the stage at `stage`, column-outer as
    /// NInfer's SASS: four A fragments stay live while each B fragment feeds four MMAs, so at
    /// most 16 + 2 fragment registers are needed. Each accumulator still adds the steps in
    /// ascending order (`compute` order), so results equal `t128r256::compute`.
    #[inline(always)]
    pub(super) fn step(self, acc: &mut Acc, stage: u32, step: u32) {
        let a = (stage + self.a) ^ (step * 32);
        let b = (stage + self.b) ^ (step * 32);
        let f = [x4::<0>(a), x4::<2048>(a), x4::<4096>(a), x4::<6144>(a)];
        macro_rules! column { ($r:literal, $offset:literal) => {{
            let w = x2::<$offset>(b);
            acc[0][$r] = mma_mxf8(f[0], w, acc[0][$r]);
            acc[1][$r] = mma_mxf8(f[1], w, acc[1][$r]);
            acc[2][$r] = mma_mxf8(f[2], w, acc[2][$r]);
            acc[3][$r] = mma_mxf8(f[3], w, acc[3][$r]);
        }}; }
        column!(0, 0); column!(1, 1024); column!(2, 2048); column!(3, 3072);
        column!(4, 4096); column!(5, 5120); column!(6, 6144); column!(7, 7168);
    }
}

/// `Output::pair` with caller-supplied scales: same scale order, FP32 plane and BF16 store.
///
/// # Safety
/// As `Output::pair`; `valid` is `token < m` for this pair's token.
#[inline(always)]
unsafe fn pair(output: &Output, local: [u32; 2], acc: [f32; 2], scales: [f32; 3], valid: bool) {
    let [token_local, column_local] = local;
    let [activation, w0, w1] = scales;
    let (v0, v1) = if valid {
        (scale(acc[0], activation, w0), scale(acc[1], activation, w1))
    } else {
        (0.0, 0.0)
    };
    if valid && !output.unrounded.is_null() {
        let index = u64::from(output.token_begin + token_local) * u64::from(output.n)
            + u64::from(output.row_begin + column_local);
        // SAFETY: Accumulator mapping gives each FP32 output one writer; token < m.
        unsafe {
            output.unrounded.add(index as usize).write(v0);
            output.unrounded.add((index + 1) as usize).write(v1);
        }
    }
    let destination = output.shared + (token_local * (output.tile_rows + 8) + column_local) * 2;
    // SAFETY: Unique BF16 pair in the aliased shared epilogue tile after all MMA reads.
    unsafe {
        asm!(
            "{{ .reg .b16 h0, h1; .reg .b32 pair;",
            "cvt.rn.bf16.f32 h0, {v0};", "cvt.rn.bf16.f32 h1, {v1};",
            "mov.b32 pair, {{h0, h1}};", "st.shared.b32 [{destination}], pair; }}",
            v0 = in(reg32) v0, v1 = in(reg32) v1,
            destination = in(reg32) destination, options(nostack));
    }
}

/// Full-tile epilogue: per 16-token MMA row, two activation scales; per column pair, two
/// weight scales (NInfer `fp8_finish_mma_tile` order, at most four scale registers live).
///
/// # Safety
/// Consumer threads only, after every MMA read of the aliased stages.
#[inline(always)]
unsafe fn stage_full(output: &Output, lane: Lane, acc: &Acc) {
    let first = lane.token0 + (lane.lane >> 2);
    let scale_at = |token: u32| {
        let valid = output.token_begin + token < output.m;
        // SAFETY: Guarded token (< m).
        let value = if valid { unsafe { *output.row_scales.add((output.token_begin + token) as usize) } }
            else { 0.0 };
        (value, valid)
    };
    macro_rules! tokens { ($t:literal) => {{
        let token = first + $t * 16;
        let ((s0, v0), (s1, v1)) = (scale_at(token), scale_at(token + 8));
        macro_rules! column { ($r:literal) => {{
            let local = lane.row0 + $r * 8 + 2 * (lane.lane & 3);
            let column = (output.row_begin + local) as usize;
            // SAFETY: Paired columns are inside a full-N tile (n % 256 == 0).
            let w = unsafe { [*output.weight_scales.add(column), *output.weight_scales.add(column + 1)] };
            let [w0, w1] = w.map(|w| f32::from_bits(u32::from(w) << 16));
            let a = acc[$t][$r];
            // SAFETY: Disjoint fragment pairs of this lane inside the tile.
            unsafe {
                pair(output, [token, local], [a[0], a[1]], [s0, w0, w1], v0);
                pair(output, [token + 8, local], [a[2], a[3]], [s1, w0, w1], v1);
            }
        }}; }
        column!(0); column!(1); column!(2); column!(3); column!(4); column!(5); column!(6); column!(7);
    }}; }
    tokens!(0); tokens!(1); tokens!(2); tokens!(3);
}

/// Split CTA: raw FP32 accumulators, exactly as `fp8_gemm_tail::run`.
///
/// # Safety
/// `partial` < plan partials; the workspace holds a full FP32 tile per partial CTA.
#[inline(always)]
unsafe fn stage_partial(workspace: *mut f32, partial: u32, lane: Lane, acc: &Acc) {
    macro_rules! store { ($t:literal, $r:literal) => {{
        let t = lane.token0 + $t * 16 + (lane.lane >> 2);
        let r = lane.row0 + $r * 8 + 2 * (lane.lane & 3);
        let index = u64::from(partial) * ELEMENTS + u64::from(t * 256 + r);
        let a = acc[$t][$r];
        // SAFETY: Unique fragment pairs inside a full per-CTA FP32 tile, including padded rows.
        unsafe {
            workspace.add(index as usize).cast::<[f32; 2]>().write([a[0], a[1]]);
            workspace.add((index + 8 * 256) as usize).cast::<[f32; 2]>().write([a[2], a[3]]);
        }
    }}; }
    macro_rules! row { ($t:literal) => { store!($t,0); store!($t,1); store!($t,2); store!($t,3);
        store!($t,4); store!($t,5); store!($t,6); store!($t,7); }; }
    row!(0); row!(1); row!(2); row!(3);
}

/// # Safety
/// Entry ABI as `fp8_gemm_tail_partial`, block of 288 threads.
#[inline(always)]
unsafe fn run<const HINT: bool>(input: Input, matrices: [Matrix; 2], sink: (*mut f32, Plan)) {
    let (workspace, plan) = sink;
    let [thread, block, ..] = ptx::coordinates();
    let (tile, part, parts) = plan.tile(block);
    let (matrix, tile) = matrix(input, matrices, tile);
    let token = tile % input.m.div_ceil(128) * 128;
    let row = tile / input.m.div_ceil(128) * 256;
    let first = input.k / 128 * part / parts;
    let count = input.k / 128 * (part + 1) / parts - first;
    let base = (ptx::shared_base() + 1023) & !1023;
    if thread == 0 {
        for s in 0..2 {
            ptx::init_barrier(base + BARRIER + s * 8, 1);
            ptx::init_barrier(base + BARRIER + 16 + s * 8, 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    if thread >= CONSUMERS {
        if thread == CONSUMERS {
            let maps = Maps { a: input.map, w: matrix.map };
            for kt in 0..count {
                // A fresh barrier's preceding (odd) phase counts as complete.
                ptx::wait::<HINT>(base + BARRIER + 16 + (kt % 2) * 8, ((kt / 2) & 1) ^ 1);
                // SAFETY: Every consumer warp released this stage (or it was never read).
                unsafe { issue(maps, [base, token, row], [kt, first + kt]) };
            }
        }
        return;
    }
    let lane = Lane { lane: thread & 31, token0: (thread / 32 / 4) * 64, row0: (thread / 32 % 4) * 64 };
    let bases = Bases::new(lane);
    let mut acc: Acc = [[[0.0; 4]; 8]; 4];
    for kt in 0..count {
        let s = kt % 2;
        ptx::wait::<HINT>(base + BARRIER + s * 8, (kt / 2) & 1);
        let stage = base + s * STAGE_BYTES;
        bases.step(&mut acc, stage, 0);
        bases.step(&mut acc, stage, 1);
        bases.step(&mut acc, stage, 2);
        bases.step(&mut acc, stage, 3);
        // Release only after every lane of this warp has finished its shared reads.
        ptx::sync_warp();
        if lane.lane == 0 { ptx::arrive(base + BARRIER + 16 + s * 8); }
    }
    // Every issued tile was waited on by every consumer, so no TMA write is in flight.
    ptx::sync_consumers();
    if block >= plan.full {
        // SAFETY: Split CTA index below plan partials.
        unsafe { stage_partial(workspace, block - plan.full, lane, &acc) };
        return;
    }
    let output = Output { row_scales: input.scales, weight_scales: matrix.scales,
        out: matrix.out, unrounded: matrix.raw, m: input.m, n: matrix.n,
        shared: base, token_begin: token, row_begin: row,
        tile_tokens: 128, tile_rows: 256, threads: CONSUMERS };
    // SAFETY: Stages are retired; each lane owns its fragments.
    unsafe { stage_full(&output, lane, &acc) };
    ptx::sync_consumers();
    // SAFETY: All BF16 pairs are staged; vector stores guard the token extent.
    unsafe { output.finish(thread) };
}

/// Producer-warp `fp8_gemm_tail_partial`: identical ABI, grid and outputs. With
/// `tail == partials == 0` it is the unsplit `fp8_a8_prefill_tma_mxf8_t128r256[_pair]` grid.
/// # Safety
/// SM120a; 288 threads (`.maxntid 288` / `.maxnreg 168` from the loader transform), 99392
/// dynamic shared, grid full+partials; otherwise the `fp8_gemm_tail_partial` contract.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_gemm_tail_partial_producer(
    scales: *const f32, m: u32, k: u32, map: *const u8,
    ws0: *const u16, out0: *mut u16, raw0: *mut f32, n0: u32, map0: *const u8,
    ws1: *const u16, out1: *mut u16, raw1: *mut f32, n1: u32, map1: *const u8,
    workspace: *mut f32, full: u32, tail: u32, partials: u32,
) {
    let [_, block, ..] = ptx::coordinates();
    // `tail == partials == 0` runs every tile unsplit (the `t128r256` grids without a plan).
    let split = tail > 0 && partials >= tail * 2;
    if m == 0 || k == 0 || k % 128 != 0 || n0 % 256 != 0 || n1 % 256 != 0
        || !(split || (tail == 0 && partials == 0)) || block >= full + partials { return; }
    let input = Input { scales, m, k, map };
    let matrices = [Matrix { scales: ws0, out: out0, raw: raw0, n: n0, map: map0 },
        Matrix { scales: ws1, out: out1, raw: raw1, n: n1, map: map1 }];
    // SAFETY: Uniform valid block, full tile maps, and caller-sized workspace.
    unsafe { run::<false>(input, matrices, (workspace, Plan { full, tail, partials })) };
}

/// B-2 (`prefill-wave2-20261114`): `fp8_gemm_tail_partial_producer` whose consumer full waits
/// and producer empty waits carry NInfer's suspend-time hint (`pipeline.cuh:87-100`,
/// `0x989680`). A wait returns only after the same phase completes, so fragments, MMA order,
/// partials and outputs equal the unhinted entry bit for bit.
/// # Safety
/// As `fp8_gemm_tail_partial_producer` (same ABI, grid, 288 threads, bounds, shared).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_gemm_tail_partial_producer_hint(
    scales: *const f32, m: u32, k: u32, map: *const u8,
    ws0: *const u16, out0: *mut u16, raw0: *mut f32, n0: u32, map0: *const u8,
    ws1: *const u16, out1: *mut u16, raw1: *mut f32, n1: u32, map1: *const u8,
    workspace: *mut f32, full: u32, tail: u32, partials: u32,
) {
    let [_, block, ..] = ptx::coordinates();
    let split = tail > 0 && partials >= tail * 2;
    if m == 0 || k == 0 || k % 128 != 0 || n0 % 256 != 0 || n1 % 256 != 0
        || !(split || (tail == 0 && partials == 0)) || block >= full + partials { return; }
    let input = Input { scales, m, k, map };
    let matrices = [Matrix { scales: ws0, out: out0, raw: raw0, n: n0, map: map0 },
        Matrix { scales: ws1, out: out1, raw: raw1, n: n1, map: map1 }];
    // SAFETY: Uniform valid block, full tile maps, and caller-sized workspace.
    unsafe { run::<true>(input, matrices, (workspace, Plan { full, tail, partials })) };
}
