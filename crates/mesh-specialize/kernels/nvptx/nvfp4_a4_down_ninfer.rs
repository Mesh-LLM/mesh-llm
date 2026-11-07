// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer 2c94555b, src/ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh and
// src/ops/linear/add/nvfp4/shapes/n5120_k17408.cu
// (`Nvfp4ScheduleInstance<Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>, 17408>`).
// Modification notice: Rust NVPTX form of `nvfp4_a4_linear_add_prefill_t32ldm_r128` with NInfer's
// compile-time K (`kStaticK = 17408`, so `kKTiles = 68` and every row stride is a constant) and the
// K256 tile loop unrolled by the two pipeline stages, so each half addresses a fixed shared slot.
// Staging (`staging::issue_r128`), operand readers, MMA, commit/wait/barrier sequence and the
// residual-add epilogue are the default entry's, unchanged; each accumulator still receives K64
// blocks `4 * tile + k64` in ascending order, so results are bit-identical.
use crate::nvfp4_a4_prefill::{
    Acc, Fragment, ZERO, accumulate_loaded_for, activation_ldm_r128_for, staging,
    weight_ldm_r128_for,
};
#[path = "nvfp4_a4_down_ninfer/folded_address.rs"]
mod folded_address;
#[path = "nvfp4_a4_linear_add/epilogue.rs"]
mod linear_add_epilogue;
#[path = "nvfp4_a4_down_ninfer/uniform_address.rs"]
mod uniform_address;

/// NInfer's static K of the Qwen MLP down projection (`n5120_k17408.cu`, `Instance<_, 17408>`).
const K: u32 = 17_408;
/// K256 tiles per launch (`kKTiles`); even, so the two-slot unrolled loop has no remainder.
const TILES: u32 = K / 256;
const TOKENS: u32 = 32;
const _: () = assert!(TILES == 68 && TILES % 2 == 0);
/// Same window as `SHARED_BYTES_T32_R128`: two r128 stages of 23,040 bytes.
pub const SHARED_BYTES: u32 = 2 * staging::r128_stage_bytes(TOKENS);
const _: () = assert!(SHARED_BYTES == 46_080 && TOKENS * 136 * 2 <= SHARED_BYTES);

/// `[first token row, column group]` of this thread: two 16-token groups (warp / 4) times four
/// 32-row column groups (warp % 4), as `nvfp4_a4_small::position::<1>`.
#[inline(always)]
fn position(thread: u32) -> [u32; 2] {
    let warp = thread / 32;
    [(warp / 4) * 16 + (thread & 31) / 4, warp % 4]
}

/// One W group's MMA for K64 index `k64`: W rows `wc * 32 + 8 * group` (the default's
/// `weight_row::<false>([wc, 0], group)`), the default's operands and order.
#[inline(always)]
fn group(a: Fragment, [base, lane, wc, k64]: [u32; 4], group: u32, acc: Acc) -> Acc {
    let w = weight_ldm_r128_for::<TOKENS>(base, [wc * 32 + group * 8, lane, k64]);
    accumulate_loaded_for(a, w, acc)
}

/// The four K64 steps of the waited stage at `base`: per step one activation fragment, then
/// W groups 0..4 each followed by its MMA (`group_r128!` order).
#[inline(always)]
fn consume(
    [mut g0, mut g1, mut g2, mut g3]: [Acc; 4],
    base: u32,
    [rb, lane, wc]: [u32; 3],
) -> [Acc; 4] {
    for k64 in 0..4 {
        let a = activation_ldm_r128_for::<TOKENS>(base, [rb, lane, k64]);
        let at = [base, lane, wc, k64];
        g0 = group(a, at, 0, g0);
        g1 = group(a, at, 1, g1);
        g2 = group(a, at, 2, g2);
        g3 = group(a, at, 3, g3);
    }
    [g0, g1, g2, g3]
}

/// One tile of the default r128 loop at a fixed slot: wait for its group, consume it, retire its
/// readers, then refill the slot with `tile + 2` or commit an empty tail group.
///
/// # Safety
/// As `mainloop`; `slot` holds K256 tile `tile` (`tile < TILES`).
#[inline(always)]
unsafe fn step(
    issue: &impl Fn([u32; 3]),
    acc: [Acc; 4],
    [tile, thread, slot]: [u32; 3],
    lanes: [u32; 3],
) -> [Acc; 4] {
    staging::wait_by::<1>();
    let acc = consume(acc, slot, lanes);
    staging::barrier();
    if tile + 2 < TILES {
        // All readers retired; refill only the just-consumed slot.
        issue([tile + 2, thread, slot]);
    } else {
        // Keep two groups in flight, including empty tail groups.
        staging::commit();
    }
    acc
}

/// Two-stage K256 mainloop with static K, unrolled by the stage count: tile `t` always lives in
/// slot `t % 2`, now a compile-time choice per half. Same issue/commit/wait/barrier sequence and
/// per-accumulator K64 order as `nvfp4_a4_small::mainloop_r128_with::<32, 1, false>`.
///
/// # Safety
/// Every thread of the 256-thread CTA calls this uniformly; `shared` is a window of two
/// `r128_stage_bytes(32)` stages; `issue([tile, thread, base])` publishes K256 tile `tile` into
/// the slot at `base` whenever that slot has no readers.
#[inline(always)]
unsafe fn mainloop(issue: impl Fn([u32; 3]), [thread, shared]: [u32; 2]) -> [Acc; 4] {
    let stage = staging::r128_stage_bytes(TOKENS);
    let lane = thread & 31;
    let [rm, wc] = position(thread);
    let lanes = [rm - lane / 4, lane, wc];
    let mut acc = [ZERO; 4];
    issue([0, thread, shared]);
    issue([1, thread, shared + stage]);
    let mut tile = 0;
    while tile < TILES {
        // SAFETY: Forwarded contract; even tiles use slot 0, odd tiles slot 1.
        unsafe {
            acc = step(&issue, acc, [tile, thread, shared], lanes);
            acc = step(&issue, acc, [tile + 1, thread, shared + stage], lanes);
        }
        tile += 2;
    }
    staging::drain();
    acc
}

/// `nvfp4_a4_linear_add_prefill_t32ldm_r128` with NInfer's compile-time K = 17,408 and the K256
/// loop unrolled by its two stages (`Nvfp4ScheduleInstance<M32N128, 17408>`). Identical arguments,
/// grid, block, shared window, operands, per-accumulator K order and epilogue, hence identical
/// output bits. Launches with `k != 17408` return without writing.
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/32), 1]`, block `[256,1,1]`, dynamic shared 46,080 bytes
/// (`SHARED_BYTES`) with the function's limit raised before launch, `sa` 16-byte aligned. Operand,
/// residual and output contracts are those of `nvfp4_a4_linear_add_prefill_t32ldm_r128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408(
    a: *const u8,
    w: *const u8,
    sa: *const u8,
    sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 128 != 0 || k != K || tile_n * 128 >= n || tile_m * TOKENS >= m {
        return;
    }
    let inputs = staging::Inputs {
        a,
        w,
        sa,
        sw,
        m,
        k: K,
        row: tile_m * TOKENS,
        column: tile_n * 128,
    };
    let epilogue = linear_add_epilogue::Epilogue {
        shared,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [inputs.row, inputs.column],
    };
    let issue = |slot: [u32; 3]| {
        // SAFETY: `mainloop` calls this only for tile < k / 256 into slots without readers;
        // admitted full N/K tiles and the M guard bound every copy.
        unsafe { staging::issue_r128(inputs, TOKENS, slot) }
    };
    // SAFETY: The guards above and the entry contract cover every `mainloop` requirement.
    let [g0, g1, g2, g3] = unsafe { mainloop(issue, [thread, shared]) };
    let [token, wc] = position(thread);
    let column = wc * 32 + (thread & 3) * 2;
    // SAFETY: The MMA loop ended with a barrier; each group and lane owns four distinct
    // elements, and rows past m are guarded inside `stage`.
    unsafe {
        epilogue.stage([token, column], g0);
        epilogue.stage([token, column + 8], g1);
        epilogue.stage([token, column + 16], g2);
        epilogue.stage([token, column + 24], g3);
    }
    staging::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<TOKENS>(thread) };
}
