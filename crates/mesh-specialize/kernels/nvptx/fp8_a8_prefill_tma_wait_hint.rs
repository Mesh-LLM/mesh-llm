// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/fp8/fp8_a8_tma_mma.cuh (+ common/mbarrier.cuh)
// and NInfer 2c94555b src/ops/common/cuda/pipeline.cuh (`cta_mbarrier_wait`, suspend-time hint
// 0x989680) via `fp8_a8_prefill_tma`.
// Modification notice: the 256-thread, three-stage `fp8_a8_prefill_tma_mxf8_pair` main loop
// with (1) NInfer's hinted `mbarrier.try_wait.parity` on the full and empty barriers, (2) the
// stage index and phase parity carried as counters instead of `k_tile % 3` / `(k_tile / 3) & 1`,
// and (3) per-lane `ldmatrix` offsets hoisted per K32 step, so each step's token half and weight
// row group are constant byte offsets of one base (NInfer's `[R+0x800]` / `[R+0x400]` form).
// The ldmatrix addresses, tile order, fragments, MMA sequence and epilogue are unchanged.
use super::{Maps, STAGE_A, STAGE_BYTES, Work, empty, epilogue, full, issue};
use crate::fp8_a8_prefill::instructions::{Fragments, mma_mxf8, swizzle};
use crate::nvfp4_a4_swiglu_tma::ptx;
use core::arch::asm;

const STAGES: u32 = 3;
/// NInfer `cta_mbarrier_wait` `kSuspendTicks` (10,000,000 ns).
const SUSPEND_TICKS: u32 = 0x0098_9680;
/// `Layout::a`: the second 16-token half is 16 rows of 128 bytes further.
const TOKEN_HALF: u32 = 16 * 128;
/// `Layout::b`: each 8-row weight group is 8 rows of 128 bytes further.
const ROW_GROUP: u32 = 8 * 128;

/// Stage-relative byte offset of this lane's activation (`a`) and weight (`b`) ldmatrix row for
/// each K32 step: `row * 128 + swizzle(row, step * 32 + half * 16)` exactly as `Layout`. The
/// token half and row group only add multiples of 8 rows, so `row & 7` (the swizzle key) is the
/// same for all of them and they become constant offsets.
struct Offsets {
    a: [u32; 4],
    b: [u32; 4],
}

impl Offsets {
    #[inline(always)]
    fn new(lane: u32, warp_token: u32, warp_row: u32) -> Self {
        // `Layout::a`: matrix = lane >> 3; row adds (matrix & 1) * 8, column (matrix >> 1) * 16.
        let a_row = warp_token * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
        let a_half = (lane >> 4) * 16;
        // `Layout::b`: row = warp_row * 32 + (lane & 7), column ((lane >> 3) & 1) * 16.
        let b_row = warp_row * 32 + (lane & 7);
        let b_half = ((lane >> 3) & 1) * 16;
        let a = |step: u32| a_row * 128 + swizzle(a_row, step * 32 + a_half);
        let b = |step: u32| STAGE_A + b_row * 128 + swizzle(b_row, step * 32 + b_half);
        Self {
            a: [a(0), a(1), a(2), a(3)],
            b: [b(0), b(1), b(2), b(3)],
        }
    }

    /// `Layout::load(stage, stage + STAGE_A, STEP)` from the hoisted offsets.
    #[inline(always)]
    fn load<const STEP: usize>(&self, stage: u32) -> Fragments {
        let (a, b) = (stage + self.a[STEP], stage + self.b[STEP]);
        Fragments {
            a0: x4(a),
            a1: x4(a + TOKEN_HALF),
            b0: x2(b),
            b1: x2(b + ROW_GROUP),
            b2: x2(b + 2 * ROW_GROUP),
            b3: x2(b + 3 * ROW_GROUP),
        }
    }
}

/// `Layout::a`'s ldmatrix at a precomputed address.
#[inline(always)]
fn x4(address: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes load four aligned 8x8 matrices from a completed stage.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{address}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1,
            r2 = out(reg32) r2, r3 = out(reg32) r3,
            address = in(reg32) address, options(nostack));
    }
    [r0, r1, r2, r3]
}

/// `Layout::b`'s ldmatrix at a precomputed address.
#[inline(always)]
fn x2(address: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    // SAFETY: All lanes execute x2; lanes 0..15 provide the two aligned matrices.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{r0}, {r1}}}, [{address}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1,
            address = in(reg32) address, options(nostack));
    }
    [r0, r1]
}

/// `consume::<true, 3>` with the hinted waits, carried stage/phase and hoisted offsets.
///
/// # Safety
/// As `consume`: called uniformly by all 256 threads after barrier initialization; thread 0
/// also issues the tiles. The entry contract covers `maps` and the epilogue pointers.
#[inline(always)]
unsafe fn consume(maps: Maps, work: Work, output: &epilogue::Output, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let offsets = Offsets::new(lane, warp / 4, warp % 4);
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES.min(tiles) {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { issue::<STAGES>(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    let mut accumulators = [[0.0_f32; 4]; 8];
    // `stage == k_tile % STAGES` and `phase == (k_tile / STAGES) & 1` at every iteration.
    let (mut stage, mut phase) = (0, 0);
    for k_tile in 0..tiles {
        ptx::wait_barrier_suspend(full::<STAGES>(work.base, stage), phase, SUSPEND_TICKS);
        let activation = work.base + stage * STAGE_BYTES;
        let f0 = offsets.load::<0>(activation);
        macro_rules! compute {
            ($f:ident) => {{
                accumulators[0] = mma_mxf8($f.a0, $f.b0, accumulators[0]);
                accumulators[1] = mma_mxf8($f.a0, $f.b1, accumulators[1]);
                accumulators[2] = mma_mxf8($f.a0, $f.b2, accumulators[2]);
                accumulators[3] = mma_mxf8($f.a0, $f.b3, accumulators[3]);
                accumulators[4] = mma_mxf8($f.a1, $f.b0, accumulators[4]);
                accumulators[5] = mma_mxf8($f.a1, $f.b1, accumulators[5]);
                accumulators[6] = mma_mxf8($f.a1, $f.b2, accumulators[6]);
                accumulators[7] = mma_mxf8($f.a1, $f.b3, accumulators[7]);
            }};
        }
        let f1 = offsets.load::<1>(activation);
        compute!(f0);
        let f2 = offsets.load::<2>(activation);
        compute!(f1);
        let f3 = offsets.load::<3>(activation);
        compute!(f2);
        compute!(f3);
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty::<STAGES>(work.base, stage));
        }
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier_suspend(empty::<STAGES>(work.base, stage), phase, SUSPEND_TICKS);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue::<STAGES>(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
        stage += 1;
        if stage == STAGES {
            stage = 0;
            phase ^= 1;
        }
    }
    // SAFETY: The entry contract covers the row and weight scales of this tile.
    let scales = unsafe { output.scales() };
    ptx::sync_consumers();
    macro_rules! store {
        ($index:literal, $token:literal, $row:literal) => {
            // SAFETY: Each lane owns distinct accumulator coordinates; M tails are guarded.
            unsafe { output.stage::<$token, $row>(&scales, accumulators[$index]) };
        };
    }
    store!(0, 0, 0);
    store!(1, 0, 1);
    store!(2, 0, 2);
    store!(3, 0, 3);
    store!(4, 1, 0);
    store!(5, 1, 1);
    store!(6, 1, 2);
    store!(7, 1, 3);
    ptx::sync_consumers();
    // SAFETY: All BF16 pairs are staged; vector stores guard the public token extent.
    unsafe { output.finish(thread) };
}

/// `fp8_a8_prefill_tma_mxf8_pair` with NInfer's suspend-hinted mbarrier waits and a folded
/// main-loop address schedule (opt-in `MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT=on`). Same matrix
/// selection, TokenFast raster, TMA boxes, ldmatrix addresses, tile order, MMA sequence and
/// epilogue, so both outputs are bit-identical to the default pair entry.
///
/// # Safety
/// As `fp8_a8_prefill_tma_mxf8_pair`: grid `[ceil(m/64) * (n0 + n1)/128,1,1]`, block
/// `[256,1,1]`, dynamic shared 74,816 bytes; `mbarrier.try_wait` needs SM90+ (SM120a here).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_pair_wait_hint(
    row_scales: *const f32,
    m: u32,
    k: u32,
    map_a: *const u8,
    weight_scales0: *const u16,
    out0: *mut u16,
    unrounded0: *mut f32,
    n0: u32,
    map_w0: *const u8,
    weight_scales1: *const u16,
    out1: *mut u16,
    unrounded1: *mut f32,
    n1: u32,
    map_w1: *const u8,
) {
    if m == 0 || n0 % 128 != 0 || n1 % 128 != 0 || k % 128 != 0 || k == 0 {
        return;
    }
    let [thread, global_block, ..] = ptx::coordinates();
    let token_tiles = m.div_ceil(64);
    let split = token_tiles * (n0 / 128);
    let (block, weight_scales, out, unrounded, n, map_w) = if global_block < split {
        (global_block, weight_scales0, out0, unrounded0, n0, map_w0)
    } else {
        (
            global_block - split,
            weight_scales1,
            out1,
            unrounded1,
            n1,
            map_w1,
        )
    };
    if block >= token_tiles * (n / 128) {
        return;
    }
    let token_begin = (block % token_tiles) * 64;
    let row_begin = (block / token_tiles) * 128;
    let base = (ptx::shared_base() + 1023) & !1023;
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full::<STAGES>(base, stage), 1);
            ptx::init_barrier(empty::<STAGES>(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let (lane, warp) = (thread & 31, thread / 32);
    let output = epilogue::Output {
        row_scales,
        weight_scales,
        out,
        unrounded,
        m,
        n,
        shared: base,
        token_begin,
        row_begin,
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    let maps = Maps { a: map_a, w: map_w };
    let work = Work {
        base,
        token_begin,
        row_begin,
        k,
    };
    // SAFETY: Block-uniform selection; all 256 threads call with one matrix's operands,
    // which the entry contract covers exactly as for `fp8_a8_prefill_tma_mxf8`.
    unsafe { consume(maps, work, &output, thread) };
}
