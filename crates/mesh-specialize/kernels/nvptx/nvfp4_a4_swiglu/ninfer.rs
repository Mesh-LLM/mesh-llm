// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer 2c94555b, src/ops/linear/kernels/nvfp4/{nvfp4_a4_mma.cuh,nvfp4_schedule.cuh}
// and src/ops/linear/swiglu/nvfp4/shapes/n34816_k5120/a4.cu
// (`Nvfp4ScheduleInstance<Nvfp4A4MmaSchedule<128, 128, 256, 4, 4, 2, 1, Cache::cg, Cache::cg>, 5120>`).
// Modification notice: `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16` with NInfer's compile-time K
// (`kStaticK = 5120`: `kKTiles = 20`, constant code/scale row strides and scale-tile offsets) and the
// K256 loop unrolled by the two pipeline stages, so each half addresses a fixed shared slot. Staging
// (`issue_r128_by::<512>`), the `k64_w16!` operand/MMA sequence, the commit/wait/barrier order and
// the SwiGLU epilogue are the default entry's; each accumulator still receives K64 blocks
// `4 * tile + k64` in ascending order, so every output is bit-identical.
use super::{epilogue, staging, staging_r128};
use crate::nvfp4_a4_prefill::{
    accumulate_loaded_for, activation_ldm_r128_for, staging as base, weight_ldm_r128_layout_for,
    Acc, ZERO,
};

/// NInfer's static K of the Qwen gate/up projection (`n34816_k5120`, `Instance<_, 5120>`).
const K: u32 = 5120;
/// K256 tiles per launch (`kKTiles`); even, so the two-slot unrolled loop has no remainder.
const TILES: u32 = K / 256;
const TOKENS: u32 = 128;
const THREADS: u32 = 512;
const _: () = assert!(TILES == 20 && TILES % 2 == 0);

/// `[rb, cb, lane]`: the warp's first token row and first W row (without the `lane / 4` term) on
/// the 4 x 4 warp grid, and the lane, exactly as `run_r128_w16`.
#[inline(always)]
fn lanes(thread: u32) -> [u32; 3] {
    let warp = thread / 32;
    let (wm, wn) = (warp / 4, warp % 4);
    [wm * 32, (wn / 2) * 64 + (wn % 2) * 16, thread & 31]
}

/// One tile of the default w16 loop at a fixed slot: wait for its group, run its four K64 steps,
/// retire its readers, then refill the slot with `tile + 2` or commit an empty tail group.
///
/// # Safety
/// As `run`; `slot` holds K256 tile `tile` (`tile < TILES`).
#[inline(always)]
unsafe fn step(
    inputs: staging::Inputs,
    mut acc: [[Acc; 4]; 2],
    [tile, thread, slot]: [u32; 3],
    [rb, cb, lane]: [u32; 3],
) -> [[Acc; 4]; 2] {
    base::wait_by::<1>();
    for k64 in 0..4 {
        k64_w16!(acc, slot, rb, cb, lane, k64);
    }
    base::barrier();
    if tile + 2 < TILES {
        // SAFETY: All readers retired; refill only the just-consumed slot.
        unsafe { staging_r128::issue_r128_by::<THREADS>(inputs, TOKENS, [tile + 2, thread, slot]) };
    } else {
        // Keep two groups in flight, including empty tail groups.
        base::commit();
    }
    acc
}

/// `run_r128_w16` with K fixed at 5,120 and the K256 loop unrolled by its two stages: tile `t`
/// always lives in slot `t % 2`, now a compile-time choice per half.
///
/// # Safety
/// As `run_r128_w16`: called uniformly by all 512 threads, `inputs.k == K`, a window of two
/// `r128_stage_bytes(128)` stages at `shared`.
#[inline(always)]
unsafe fn run(inputs: staging::Inputs, epilogue: epilogue::Epilogue, [thread, shared]: [u32; 2]) {
    let stage_bytes = base::r128_stage_bytes(TOKENS);
    let at = lanes(thread);
    let [rb, _, lane] = at;
    let mut acc = [[ZERO; 4]; 2];
    // SAFETY: K = 5120 gives twenty K256 tiles; slots have no readers yet.
    unsafe {
        staging_r128::issue_r128_by::<THREADS>(inputs, TOKENS, [0, thread, shared]);
        staging_r128::issue_r128_by::<THREADS>(inputs, TOKENS, [1, thread, shared + stage_bytes]);
    }
    let mut tile = 0;
    while tile < TILES {
        // SAFETY: Forwarded contract; even tiles use slot 0, odd tiles slot 1.
        unsafe {
            acc = step(inputs, acc, [tile, thread, shared], at);
            acc = step(inputs, acc, [tile + 1, thread, shared + stage_bytes], at);
        }
        tile += 2;
    }
    base::drain();
    let rm = rb + lane / 4;
    let wn = (thread / 32) % 4;
    let channel = (wn / 2) * 32 + (wn % 2) * 16 + (lane & 3) * 2;
    pairs!(stage_w16, acc, epilogue, rm, channel, 0);
    pairs!(stage_w16, acc, epilogue, rm, channel, 1);
    base::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish_by::<TOKENS, THREADS>(thread) };
}

/// `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16` with NInfer's compile-time K = 5,120 and the K256
/// loop unrolled by its two stages (`Nvfp4ScheduleInstance<M128N128, 5120>`). Identical arguments,
/// grid, block, shared window, operands, per-accumulator K order and epilogue, hence identical
/// output bits. Launches with `k != 5120` return without writing.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16`: SM120a, grid `[n/64, ceil(m/128), 1]`, block
/// `[512,1,1]`, dynamic shared 73,728 bytes with the function's limit raised before launch, `sa`
/// 16-byte aligned; the loader applies `.maxntid 512` and `.maxnreg 128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t128ldm_r128_w16_k5120(
    a: *const u8,
    sa: *const u8,
    gate_w: *const u8,
    gate_sw: *const u8,
    up_w: *const u8,
    up_sw: *const u8,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = base::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k != K || tile_n * 64 >= n || tile_m * TOKENS >= m {
        return;
    }
    let inputs = staging::Inputs {
        a,
        sa,
        w: [gate_w, up_w],
        sw: [gate_sw, up_sw],
        m,
        k: K,
        row: tile_m * TOKENS,
        channel: tile_n * 64,
    };
    let epilogue = epilogue::Epilogue {
        shared,
        factor: global_factor,
        out,
        shape: [m, n],
        origin: [inputs.row, inputs.channel],
    };
    // SAFETY: The guards above and the contract cover every `run` requirement.
    unsafe { run(inputs, epilogue, [thread, shared]) };
}
