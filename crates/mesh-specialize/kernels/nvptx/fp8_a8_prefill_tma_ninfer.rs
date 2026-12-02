// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer 2c94555b, src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh
// (`fp8_a8_tma_mma_kernel` with `Fp8A8TmaMmaSchedule<64,128,128,2,4,2,1>`, TokenFast raster) and
// src/ops/common/cuda/pipeline.cuh (`cta_mbarrier_wait`, suspend-time hint 0x989680).
// Modification notice: the parent's two-stage producer-warp body (`run::<2>`), re-stated with
// NInfer's hinted `mbarrier.try_wait.parity` on both the full and the empty barriers. Same matrix
// selection, TokenFast raster, TMA boxes, tile order, fragments, MMA sequence and epilogue, so
// every output is bit-identical to the 256-thread `fp8_a8_prefill_tma_mxf8` entries.
use super::super::{Maps, STAGE_A, STAGE_BYTES, Work, empty, epilogue, full, issue};
use super::{CONSUMERS, Input, Matrix, owns};
use crate::fp8_a8_prefill::instructions::{Layout, mma_mxf8};
use crate::nvfp4_a4_swiglu_tma::ptx;
use core::arch::asm;

/// NInfer's `Stages = 2`: two 24,576-byte stages, so two CTAs share an SM.
const STAGES: u32 = 2;
/// NInfer `cta_mbarrier_wait` `kSuspendTicks` (10,000,000 ns).
const SUSPEND_TICKS: u32 = 0x0098_9680;
const _: () = assert!(2 * STAGES * 8 <= 64 && 64 * 136 * 2 <= STAGES * STAGE_BYTES);

/// Waits for the phase of `parity` with NInfer's suspend-time hint: a waiting thread may sleep
/// until the phase completes instead of re-polling. Completion semantics are those of the
/// unhinted `ptx::wait_barrier`; only the waiting thread's scheduling changes.
#[inline(always)]
fn wait(address: u32, parity: u32) {
    loop {
        let done: u32;
        // SAFETY: `address` is an initialized mbarrier in the dynamic window; the braced block
        // scopes its predicate, and the retry loop is plain Rust (as `ptx::wait_barrier`).
        unsafe {
            asm!("{{",
                ".reg .pred ready;",
                "mbarrier.try_wait.parity.shared::cta.b64 ready, [{address}], {parity}, {ticks};",
                "selp.u32 {done}, 1, 0, ready;",
                "}}",
                address = in(reg32) address, parity = in(reg32) parity,
                ticks = in(reg32) SUSPEND_TICKS, done = out(reg32) done, options(nostack));
        }
        if done != 0 {
            return;
        }
    }
}

/// The parent producer's loop with the hinted wait: tile `k` waits for the empty phase of the
/// tile that last used its stage (parity 1 on a fresh barrier passes immediately).
///
/// # Safety
/// Producer thread only, after barrier initialization; maps per the entry contract.
#[inline(always)]
unsafe fn produce(maps: Maps, work: Work) {
    for k_tile in 0..work.k / 128 {
        let stage = k_tile % STAGES;
        wait(
            empty::<STAGES>(work.base, stage),
            ((k_tile / STAGES) & 1) ^ 1,
        );
        // SAFETY: The empty wait retired every reader of this stage.
        unsafe { issue::<STAGES>(maps, work, k_tile) };
    }
}

/// The parent producer's `consume::<2>` with the hinted full wait: the same fragments, MMA
/// order, release and epilogue.
///
/// # Safety
/// Called uniformly by the 256 consumer threads after barrier initialization.
#[inline(always)]
unsafe fn consume(work: Work, output: &epilogue::Output, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let fragments = Layout {
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    let mut accumulators = [[0.0_f32; 4]; 8];
    for k_tile in 0..work.k / 128 {
        let stage = k_tile % STAGES;
        wait(full::<STAGES>(work.base, stage), (k_tile / STAGES) & 1);
        let activation = work.base + stage * STAGE_BYTES;
        let weight = activation + STAGE_A;
        let f0 = fragments.load(activation, weight, 0);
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
        let f1 = fragments.load(activation, weight, 1);
        compute!(f0);
        let f2 = fragments.load(activation, weight, 2);
        compute!(f1);
        let f3 = fragments.load(activation, weight, 3);
        compute!(f2);
        compute!(f3);
        // Release only after every lane of this warp has finished its shared reads.
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty::<STAGES>(work.base, stage));
        }
    }
    // Every issued tile was waited on by every consumer, so no TMA write is in flight when the
    // epilogue tile reuses the stages; named barrier 1 counts the 256 consumers only.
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

/// The parent producer's `run::<2>` with the hinted waits: TokenFast raster, barrier init,
/// warp 8 produces, warps 0..8 consume.
///
/// # Safety
/// All 288 threads, block-uniform arguments meeting the calling entry's contract.
#[inline(always)]
unsafe fn run(input: Input, thread: u32, selected: Result<(u32, Matrix), u32>) {
    let token_tiles = input.m.div_ceil(64);
    let Ok((block, matrix)) = selected else {
        return;
    };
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
    let work = Work {
        base,
        token_begin,
        row_begin,
        k: input.k,
    };
    if thread >= CONSUMERS {
        if thread == CONSUMERS {
            let maps = Maps {
                a: input.map_a,
                w: matrix.map_w,
            };
            // SAFETY: Single producer thread after the init barrier; maps per the contract.
            unsafe { produce(maps, work) };
        }
        return;
    }
    let (lane, warp) = (thread & 31, thread / 32);
    let output = epilogue::Output {
        row_scales: input.row_scales,
        weight_scales: matrix.weight_scales,
        out: matrix.out,
        unrounded: matrix.unrounded,
        m: input.m,
        n: matrix.n,
        shared: base,
        token_begin,
        row_begin,
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    // SAFETY: Uniform call by the 256 consumers; the contract covers the outputs.
    unsafe { consume(work, &output, thread) };
}

/// NInfer's `<64,128,128,2,4,2,1>` schedule for the paired prefill projections (opt-in
/// `MESH_SPECIALIZE_FP8_PREFILL_RASTER=ninfer`, 65..=128 rows): 288 threads, two TMA stages,
/// hinted mbarrier waits, TokenFast raster. Bit-identical to `fp8_a8_prefill_tma_mxf8_pair`.
///
/// # Safety
/// As `fp8_a8_prefill_tma_mxf8_pair` except block `[288,1,1]` and dynamic shared
/// `S2_SHARED_BYTES` (49,216, relying on the 1,024-byte-aligned dynamic shared extern); the
/// loader applies `.maxntid 288` and `.maxnreg 96`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_pair_ninfer(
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
    let input = Input {
        row_scales,
        m,
        k,
        map_a,
    };
    let [thread, block, ..] = ptx::coordinates();
    let tiles = m.div_ceil(64);
    let first = Matrix {
        weight_scales: weight_scales0,
        out: out0,
        unrounded: unrounded0,
        n: n0,
        map_w: map_w0,
    };
    let second = Matrix {
        weight_scales: weight_scales1,
        out: out1,
        unrounded: unrounded1,
        n: n1,
        map_w: map_w1,
    };
    let selected = owns(block, tiles, first).or_else(|block| owns(block, tiles, second));
    // SAFETY: The entry contract above.
    unsafe { run(input, thread, selected) };
}

/// NInfer's 224-CTA N=14336 schedule at 106 rows (opt-in
/// `MESH_SPECIALIZE_FP8_PREFILL_N_TILE=ninfer`, 97..=128 rows): attention Q|gate, K and V in one TokenFast grid
/// on `<64,128,128,2,4,2,1>`, 288 threads, two TMA stages, hinted mbarrier waits. Bit-identical to
/// `fp8_a8_prefill_tma_mxf8_triple`, the Q single and the K/V pair.
///
/// # Safety
/// As `fp8_a8_prefill_tma_mxf8_triple` except block `[288,1,1]` and dynamic shared
/// `S2_SHARED_BYTES` (49,216); the loader applies `.maxntid 288` and `.maxnreg 96`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_triple_ninfer(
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
    weight_scales2: *const u16,
    out2: *mut u16,
    unrounded2: *mut f32,
    n2: u32,
    map_w2: *const u8,
) {
    if m == 0 || n0 % 128 != 0 || n1 % 128 != 0 || n2 % 128 != 0 || k % 128 != 0 || k == 0 {
        return;
    }
    let input = Input {
        row_scales,
        m,
        k,
        map_a,
    };
    let [thread, block, ..] = ptx::coordinates();
    let tiles = m.div_ceil(64);
    let first = Matrix {
        weight_scales: weight_scales0,
        out: out0,
        unrounded: unrounded0,
        n: n0,
        map_w: map_w0,
    };
    let second = Matrix {
        weight_scales: weight_scales1,
        out: out1,
        unrounded: unrounded1,
        n: n1,
        map_w: map_w1,
    };
    let third = Matrix {
        weight_scales: weight_scales2,
        out: out2,
        unrounded: unrounded2,
        n: n2,
        map_w: map_w2,
    };
    let selected = owns(block, tiles, first)
        .or_else(|block| owns(block, tiles, second))
        .or_else(|block| owns(block, tiles, third));
    // SAFETY: The entry contract above.
    unsafe { run(input, thread, selected) };
}
