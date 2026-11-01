// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer 2c94555b, src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh (producer warp,
// `kProducerThreads = 32`). Modification notice: producer-warp form of the parent module's
// t64r128 entries (`fp8_a8_prefill_tma_mxf8`, `_pair`, `_triple`). Warp 8 issues every TMA tile
// after its empty-barrier wait; the eight consumer warps never wait on `empty`. Same tile,
// fragments, MMA sequence, per-accumulator K order and epilogue, so outputs are bit-identical
// to the 256-thread entries. Pattern: `fp8_gemm_tail_producer.rs`.
use super::{empty, epilogue, full, issue, Maps, Work, STAGE_A, STAGE_BYTES};
use crate::fp8_a8_prefill::instructions::{mma_mxf8, Layout};
use crate::nvfp4_a4_swiglu_tma::ptx;

const STAGES: u32 = 3;
/// Consumer threads (warps 0..8); thread `CONSUMERS` is the producer.
const CONSUMERS: u32 = 256;

/// One weight matrix of a single, pair or triple launch.
#[derive(Clone, Copy)]
struct Matrix {
    weight_scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    map_w: *const u8,
}

/// The activation operand shared by every matrix of a launch.
#[derive(Clone, Copy)]
struct Input {
    row_scales: *const f32,
    m: u32,
    k: u32,
    map_a: *const u8,
}

/// `Ok` with `matrix`'s local block when it owns `block`, else `Err` with `block` rebased for
/// the next matrix. Branch-only, so no operand array is indexed dynamically (a dynamically
/// indexed array lands in local memory).
#[inline(always)]
fn owns(block: u32, token_tiles: u32, matrix: Matrix) -> Result<(u32, Matrix), u32> {
    let blocks = token_tiles * (matrix.n / 128);
    if block < blocks {
        Ok((block, matrix))
    } else {
        Err(block - blocks)
    }
}

/// Issues every K128 tile in order, each after the empty barrier of the tile that last used
/// its stage. For `k_tile < STAGES` the expected parity is 1 on a fresh barrier, which counts
/// as the completed preceding phase, so the first three issues pass immediately.
///
/// # Safety
/// Producer thread only, after barrier initialization; maps per the entry contract.
#[inline(always)]
unsafe fn produce(maps: Maps, work: Work) {
    for k_tile in 0..work.k / 128 {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(
            empty::<STAGES>(work.base, stage),
            ((k_tile / STAGES) & 1) ^ 1,
        );
        // SAFETY: The empty wait retired every reader of this stage.
        unsafe { issue::<STAGES>(maps, work, k_tile) };
    }
}

/// The parent's `consume::<true, 3>` without the thread-0 issue and refill: the same
/// fragments, MMA order, release and epilogue.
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
        ptx::wait_barrier(full::<STAGES>(work.base, stage), (k_tile / STAGES) & 1);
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
    // Every issued tile was waited on by every consumer, so no TMA write is in flight when
    // the epilogue tile reuses stage 0; named barrier 1 counts the 256 consumers only.
    // Loaded before the barrier so the global reads overlap it.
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

/// Block body shared by the three entries.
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
            // SAFETY: Single producer thread after the init barrier; maps per the contract.
            unsafe {
                produce(
                    Maps {
                        a: input.map_a,
                        w: matrix.map_w,
                    },
                    work,
                )
            };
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

/// Producer-warp form of `fp8_a8_prefill_tma_mxf8` (opt-in
/// `MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP=on`): bit-identical outputs.
///
/// # Safety
/// As `fp8_a8_prefill_tma_mxf8` (same arguments, grid, maps and 74,816 dynamic shared bytes)
/// except block `[288,1,1]`; the loader applies `.maxntid 288` and `.maxnreg 168`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_producer(
    _a: *const u8,
    _w: *const u8,
    row_scales: *const f32,
    weight_scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    map_a: *const u8,
    map_w: *const u8,
) {
    if m == 0 || n % 128 != 0 || k % 128 != 0 || k == 0 {
        return;
    }
    let input = Input { row_scales, m, k, map_a };
    let [thread, block, ..] = ptx::coordinates();
    let matrix = Matrix { weight_scales, out, unrounded, n, map_w };
    // SAFETY: The entry contract above.
    unsafe { run(input, thread, owns(block, m.div_ceil(64), matrix)) };
}

/// Producer-warp form of `fp8_a8_prefill_tma_mxf8_pair`: bit-identical outputs.
///
/// # Safety
/// As `fp8_a8_prefill_tma_mxf8_pair` except block `[288,1,1]` (`.maxntid 288`, `.maxnreg 168`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_pair_producer(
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
    let input = Input { row_scales, m, k, map_a };
    let [thread, block, ..] = ptx::coordinates();
    let tiles = m.div_ceil(64);
    let selected = owns(block, tiles, Matrix {
        weight_scales: weight_scales0,
        out: out0,
        unrounded: unrounded0,
        n: n0,
        map_w: map_w0,
    })
        .or_else(|block| owns(block, tiles, Matrix {
        weight_scales: weight_scales1,
        out: out1,
        unrounded: unrounded1,
        n: n1,
        map_w: map_w1,
    }));
    // SAFETY: The entry contract above.
    unsafe { run(input, thread, selected) };
}

/// Producer-warp form of `fp8_a8_prefill_tma_mxf8_triple`: bit-identical outputs.
///
/// # Safety
/// As `fp8_a8_prefill_tma_mxf8_triple` except block `[288,1,1]` (`.maxntid 288`,
/// `.maxnreg 168`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_tma_mxf8_triple_producer(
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
    let input = Input { row_scales, m, k, map_a };
    let [thread, block, ..] = ptx::coordinates();
    let tiles = m.div_ceil(64);
    let selected = owns(block, tiles, Matrix {
        weight_scales: weight_scales0,
        out: out0,
        unrounded: unrounded0,
        n: n0,
        map_w: map_w0,
    })
        .or_else(|block| owns(block, tiles, Matrix {
        weight_scales: weight_scales1,
        out: out1,
        unrounded: unrounded1,
        n: n1,
        map_w: map_w1,
    }))
        .or_else(|block| owns(block, tiles, Matrix {
        weight_scales: weight_scales2,
        out: out2,
        unrounded: unrounded2,
        n: n2,
        map_w: map_w2,
    }));
    // SAFETY: The entry contract above.
    unsafe { run(input, thread, selected) };
}
