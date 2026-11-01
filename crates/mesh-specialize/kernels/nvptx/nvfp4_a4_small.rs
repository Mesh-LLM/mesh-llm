// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_mma.cuh
// (Nvfp4A4MmaSchedule M32/M64/M96 x N128).
// Modification notice: Rust NVPTX small-token prefill entries (32 and 64 tokens x
// 128 output channels) for the residual-add and SwiGLU A4 GEMMs. They reuse the
// cooperative three-stage staging, the block-scaled MMA helpers and the epilogues of
// nvfp4_a4_prefill, nvfp4_a4_linear_add and nvfp4_a4_swiglu unchanged; only the warp
// partition differs (two token groups of `TOKENS / 2` tokens x four column groups of
// 32 W rows, instead of four x two), because 32 tokens do not divide into the
// four 16-row token groups of the t128 mainloop. The per-element K order (tile, then
// half), the MMA and the epilogue arithmetic are those of the t128 entries, so every
// token's result is bit-identical. The SwiGLU form gives each warp 16 gate and the 16
// matching up rows so the existing gate/up epilogue pairing is unchanged.
use crate::nvfp4_a4_prefill::{
    accumulate_for, accumulate_loaded_for, activation_for, activation_ldm_for,
    activation_ldm_r128_for, staging, weight_ldm_r128_for,
    weight_ldm_layout_for, Acc, ZERO,
};
#[path = "nvfp4_a4_linear_add/epilogue.rs"]
mod linear_add_epilogue;
#[path = "nvfp4_a4_swiglu/epilogue.rs"]
mod swiglu_epilogue;
#[path = "nvfp4_a4_swiglu/staging.rs"]
mod swiglu_staging;

/// Dynamic shared bytes of the 32-token entries: three 11,520-byte stages.
pub const SHARED_BYTES_T32: u32 = 3 * staging::stage_bytes(32);
/// Dynamic shared bytes of the 64-token entries: three 13,824-byte stages.
pub const SHARED_BYTES_T64: u32 = 3 * staging::stage_bytes(64);
const _: () = assert!(SHARED_BYTES_T32 == 34_560 && SHARED_BYTES_T64 == 41_472);
/// Dynamic shared bytes of the 32-token K256 entry: two stages of two K128 sub-stages.
pub const SHARED_BYTES_T32_K256: u32 = 2 * 2 * staging::stage_bytes(32);
const _: () = assert!(SHARED_BYTES_T32_K256 == 46_080 && 32 * 136 * 2 <= SHARED_BYTES_T32_K256);
/// Dynamic shared bytes of the 32-token r128 entry: two NInfer-layout K256 stages.
pub const SHARED_BYTES_T32_R128: u32 = 2 * staging::r128_stage_bytes(32);
const _: () = assert!(SHARED_BYTES_T32_R128 == 46_080 && 32 * 136 * 2 <= SHARED_BYTES_T32_R128);
/// Dynamic shared bytes of the 64-token r128 entry: two NInfer-layout K256 stages.
pub const SHARED_BYTES_T64_R128: u32 = 2 * staging::r128_stage_bytes(64);
const _: () = assert!(SHARED_BYTES_T64_R128 == 55_296 && 64 * 136 * 2 <= SHARED_BYTES_T64_R128);
// The epilogue tile (TOKENS x 136 BF16 for linear+add, TOKENS x 72 for SwiGLU)
// aliases the stages after the last MMA read.
const _: () = assert!(32 * 136 * 2 <= SHARED_BYTES_T32 && 64 * 136 * 2 <= SHARED_BYTES_T64);
const _: () = assert!(32 * 72 * 2 <= SHARED_BYTES_T32 && 64 * 72 * 2 <= SHARED_BYTES_T64);

// Each expansion names literal indices, so LLVM need not materialize a local
// accumulator array. JIT register/spill qualification remains the parent's gate.
macro_rules! groups {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
    };
}
macro_rules! channels {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
    };
}
macro_rules! update {
    ($acc:ident, $a:ident, $base:ident, $lane:ident, $half:ident, $wc:ident, $r:literal, $g:literal) => {
        $acc[$r][$g] = accumulate_for::<TOKENS>($a,
            [$base, weight_row::<PAIRED>([$wc, $lane], $g), $lane, $half], $acc[$r][$g]);
    };
}
macro_rules! row {
    ($acc:ident, $base:ident, $rm:ident, $lane:ident, $half:ident, $wc:ident, $r:literal) => {
        let a = activation_for::<TOKENS>($base, [$rm + $r * 16, $lane, $half]);
        groups!(update, $acc, a, $base, $lane, $half, $wc, $r);
    };
}
macro_rules! fuse {
    ($acc:ident, $epilogue:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: The MMA loop ended with a barrier; each literal tile and lane owns
        // four distinct elements, and rows past m are guarded inside `stage`.
        unsafe { $epilogue.stage([$rm + $r * 16, $cn + $c * 8], $acc[$r][$c]) };
    };
}
// `ldmatrix` form, column-outer (as the promoted t128ldm tile): per K64 half each warp
// loads its token-row activation fragments once, then each 8-row W group once (codes and
// scale) for all of its rows. Each accumulator still sees tile, then half, in order.
macro_rules! group_ldm {
    ($acc:ident, $a:ident, $base:ident, $lane:ident, $half:ident, $wc:ident, $g:literal) => {
        // Linear-add stages weight scales in NInfer's quartile order; SwiGLU stays row-major.
        let args = [weight_row::<PAIRED>([$wc, 0], $g), $lane, $half];
        let w = if PAIRED {
            weight_ldm_layout_for::<TOKENS, false>($base, args)
        } else {
            weight_ldm_layout_for::<TOKENS, true>($base, args)
        };
        $acc[0][$g] = accumulate_loaded_for($a[0], w, $acc[0][$g]);
        if ROWS > 1 {
            $acc[1][$g] = accumulate_loaded_for($a[1], w, $acc[1][$g]);
        }
        if ROWS > 2 {
            $acc[2][$g] = accumulate_loaded_for($a[2], w, $acc[2][$g]);
        }
    };
}
// r128 form of `group_ldm` (unpaired linear-add only): one W group per K64 index `$k64`.
macro_rules! group_r128 {
    ($acc:ident, $a:ident, $base:ident, $lane:ident, $k64:ident, $wc:ident, $g:literal) => {
        let w = weight_ldm_r128_for::<TOKENS>($base, [weight_row::<false>([$wc, 0], $g), $lane, $k64]);
        $acc[0][$g] = accumulate_loaded_for($a[0], w, $acc[0][$g]);
        if ROWS > 1 {
            $acc[1][$g] = accumulate_loaded_for($a[1], w, $acc[1][$g]);
        }
        if ROWS > 2 {
            $acc[2][$g] = accumulate_loaded_for($a[2], w, $acc[2][$g]);
        }
    };
}
// Fragment c (columns 0..2) is gate, fragment c + 2 the up rows of the same channels.
macro_rules! gate_up {
    ($acc:ident, $epilogue:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: The MMA loop ended with a barrier; each lane owns four distinct elements.
        unsafe {
            $epilogue.stage([$rm + $r * 16, $cn + $c * 8], [$acc[$r][$c], $acc[$r][$c + 2]])
        };
    };
}

/// `[first token row, column group]` of this thread: two token groups of `ROWS * 16`
/// tokens (warp / 4) times four column groups (warp % 4); `ROWS * 32 == TOKENS`.
#[inline(always)]
fn position<const ROWS: usize>(thread: u32) -> [u32; 2] {
    let warp = thread / 32;
    [(warp / 4) * (ROWS as u32 * 16) + (thread & 31) / 4, warp % 4]
}

/// CTA-local W row of 8-row `group` (0..4) for column group `wc` and this lane's
/// B-fragment column. Plain: 32 contiguous rows. `PAIRED` (SwiGLU): groups 0..2 are 16
/// gate rows `64*(wc/2) + 16*(wc%2)`, groups 2..4 the up rows of the same channels,
/// 32 rows further on (the staging maps rows `64w + 0..32` gate, `64w + 32..64` up).
#[inline(always)]
fn weight_row<const PAIRED: bool>([wc, lane]: [u32; 2], group: u32) -> u32 {
    let first = if PAIRED {
        (wc / 2) * 64 + (wc % 2) * 16 + (group % 2) * 8 + (group / 2) * 32
    } else { wc * 32 + group * 8 };
    first + lane / 4
}

/// Three-stage K128 mainloop of a `TOKENS` x 128 tile (`TOKENS == ROWS * 32`): each
/// warp owns `ROWS` fragment rows x four 8-row W groups. Per-element K order is tile,
/// half, exactly as `nvfp4_a4_prefill::mainloop`. Ends after `staging::drain`.
///
/// # Safety
/// Every thread of the 256-thread CTA calls this uniformly; `k` is a multiple of 256
/// and at least 384; `shared` is a dynamic window of three `stage_bytes(TOKENS)`
/// stages; `issue([tile, thread, base])` publishes K128 tile `tile < k / 128` into the
/// slot at `base`, which it may do whenever that slot has no readers.
#[inline(always)]
unsafe fn mainloop<
    const TOKENS: u32, const ROWS: usize, const PAIRED: bool, const LDM: bool,
    const STAGES: u32, const K_TILES: u32,
>(
    issue: impl Fn([u32; 3]), [k, thread, shared]: [u32; 3],
) -> [[Acc; 4]; ROWS] {
    const { assert!(ROWS as u32 * 32 == TOKENS) };
    const { assert!((STAGES == 3 && K_TILES == 1) || (STAGES == 2 && K_TILES == 2)) };
    // A K-stage is `K_TILES` consecutive K128 sub-stages of `stage_bytes(TOKENS)`.
    let sub = staging::stage_bytes(TOKENS);
    let stage = K_TILES * sub;
    let tiles = k / (128 * K_TILES);
    let lane = thread & 31;
    let [rm, wc] = position::<ROWS>(thread);
    // The warp's first token row without the `lane / 4` term (`ldmatrix` row base).
    let rb = rm - lane / 4;
    let mut acc = [[ZERO; 4]; ROWS];
    for s in 0..STAGES {
        issue([s, thread, shared + s * stage]);
    }
    for tile in 0..tiles {
        if STAGES == 3 {
            staging::wait_by::<2>();
        } else {
            staging::wait_by::<1>();
        }
        let stage_base = shared + (tile % STAGES) * stage;
        // K128 sub-tiles `tile * K_TILES + j` ascending, each K64 half 0 then 1: the same
        // per-accumulator K64 order as one K128 tile per iteration.
        for j in 0..K_TILES {
            let base = stage_base + j * sub;
            for half in 0..2 {
                if LDM {
                    let a0 = activation_ldm_for::<TOKENS>(base, [rb, lane, half]);
                    let a1 = if ROWS > 1 { activation_ldm_for::<TOKENS>(base, [rb + 16, lane, half]) } else { a0 };
                    let a2 = if ROWS > 2 { activation_ldm_for::<TOKENS>(base, [rb + 32, lane, half]) } else { a0 };
                    let a = [a0, a1, a2];
                    groups!(group_ldm, acc, a, base, lane, half, wc);
                } else {
                    row!(acc, base, rm, lane, half, wc, 0);
                    if ROWS > 1 {
                        row!(acc, base, rm, lane, half, wc, 1);
                    }
                    if ROWS > 2 {
                        row!(acc, base, rm, lane, half, wc, 2);
                    }
                }
            }
        }
        staging::barrier();
        if tile + STAGES < tiles {
            // All readers retired; refill only the just-consumed slot.
            issue([tile + STAGES, thread, stage_base]);
        } else {
            // Keep STAGES groups in flight, including empty tail groups.
            staging::commit();
        }
    }
    staging::drain();
    acc
}

/// Two-stage K256 mainloop over NInfer-layout r128 stages (`staging::issue_r128`): four K64 steps
/// per stage, global K64 index `4 * tile + k64` ascending, the same per-accumulator order as
/// `mainloop` (K128 tile, then half). Ends after `staging::drain`.
///
/// # Safety
/// As `mainloop` with `k % 256 == 0 && k >= 512`, a window of two `r128_stage_bytes(TOKENS)`
/// stages, and `issue([tile, thread, base])` publishing K256 tile `tile` via `issue_r128`.
#[inline(always)]
unsafe fn mainloop_r128_with<const TOKENS: u32, const ROWS: usize, const HOIST: bool>(
    issue: impl Fn([u32; 3]), [k, thread, shared]: [u32; 3],
) -> [[Acc; 4]; ROWS] {
    const { assert!(ROWS as u32 * 32 == TOKENS) };
    let stage = staging::r128_stage_bytes(TOKENS);
    let tiles = k / 256;
    let lane = thread & 31;
    let [rm, wc] = position::<ROWS>(thread);
    let rb = rm - lane / 4;
    let mut acc = [[ZERO; 4]; ROWS];
    issue([0, thread, shared]);
    issue([1, thread, shared + stage]);
    for tile in 0..tiles {
        staging::wait_by::<1>();
        let base = shared + (tile % 2) * stage;
        for k64 in 0..4 {
            let a0 = activation_ldm_r128_for::<TOKENS>(base, [rb, lane, k64]);
            let a1 = if ROWS > 1 { activation_ldm_r128_for::<TOKENS>(base, [rb + 16, lane, k64]) } else { a0 };
            let a2 = if ROWS > 2 { activation_ldm_r128_for::<TOKENS>(base, [rb + 32, lane, k64]) } else { a0 };
            let a = [a0, a1, a2];
            if HOIST {
                let w: [_; 4] = core::array::from_fn(|g| {
                    weight_ldm_r128_for::<TOKENS>(base, [weight_row::<false>([wc, 0], g as u32), lane, k64])
                });
                for g in 0..4 {
                    for r in 0..ROWS {
                        acc[r][g] = accumulate_loaded_for(a[r], w[g], acc[r][g]);
                    }
                }
            } else {
                groups!(group_r128, acc, a, base, lane, k64, wc);
            }
        }
        staging::barrier();
        if tile + 2 < tiles {
            // All readers retired; refill only the just-consumed slot.
            issue([tile + 2, thread, base]);
        } else {
            // Keep two groups in flight, including empty tail groups.
            staging::commit();
        }
    }
    staging::drain();
    acc
}

#[derive(Clone, Copy)]
struct LinearAdd {
    a: *const u8,
    w: *const u8,
    sa: *const u8,
    sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    /// `[m, n, k]`.
    shape: [u32; 3],
    factor: f32,
}

/// Guards, mainloop and residual-add epilogue for one `TOKENS` x 128 CTA tile.
///
/// # Safety
/// The entry contract of `nvfp4_a4_linear_add_prefill_t128` holds with `TOKENS`
/// token tiles and `3 * stage_bytes(TOKENS)` dynamic shared bytes.
#[inline(always)]
unsafe fn linear_add<
    const TOKENS: u32, const ROWS: usize, const LDM: bool, const STAGES: u32, const K_TILES: u32,
    const R128: bool, const HOIST: bool,
>(p: LinearAdd) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    let [m, n, k] = p.shape;
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 128 * K_TILES * STAGES
        || tile_n * 128 >= n || tile_m * TOKENS >= m {
        return;
    }
    const { assert!((LDM || K_TILES == 1) && (!R128 || (LDM && STAGES == 2 && K_TILES == 2))) };
    let inputs = staging::Inputs { a: p.a, w: p.w, sa: p.sa, sw: p.sw, m, k,
        row: tile_m * TOKENS, column: tile_n * 128 };
    let epilogue = linear_add_epilogue::Epilogue { shared, factor: p.factor,
        residual: p.residual, out: p.out, shape: [m, n],
        origin: [inputs.row, inputs.column] };
    let issue = |slot: [u32; 3]| {
        // SAFETY: `mainloop` calls this only for tile < k / 128 into slots without
        // readers; admitted full N/K tiles and the M guard bound every copy.
        unsafe {
            if R128 {
                staging::issue_r128(inputs, TOKENS, slot)
            } else if LDM {
                staging::issue_sw64_tiles::<K_TILES>(inputs, TOKENS, slot)
            } else {
                staging::issue(inputs, TOKENS, slot)
            }
        }
    };
    // SAFETY: The guards above and the entry contract cover every `mainloop` requirement.
    // SAFETY: The guards above and the entry contract cover every mainloop requirement.
    let acc = unsafe {
        if R128 {
            mainloop_r128_with::<TOKENS, ROWS, HOIST>(issue, [k, thread, shared])
        } else {
            mainloop::<TOKENS, ROWS, false, LDM, STAGES, K_TILES>(issue, [k, thread, shared])
        }
    };
    let [token, wc] = position::<ROWS>(thread);
    let column = wc * 32 + (thread & 3) * 2;
    groups!(fuse, acc, epilogue, token, column, 0);
    if ROWS > 1 {
        groups!(fuse, acc, epilogue, token, column, 1);
    }
    if ROWS > 2 {
        groups!(fuse, acc, epilogue, token, column, 2);
    }
    staging::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<TOKENS>(thread) };
}

/// 32-token-tile form of `nvfp4_a4_linear_add_prefill_t128` (NInfer M32N128): identical
/// arguments, arithmetic and per-token results.
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/32), 1]`, block `[256,1,1]`, dynamic shared 34,560
/// bytes (`SHARED_BYTES_T32`) with the function's dynamic shared limit raised before
/// launch. Guards and operand contracts are those of `nvfp4_a4_linear_add_prefill_t128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<32, 1, false, 3, 1, false, false>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// 64-token-tile form of `nvfp4_a4_linear_add_prefill_t128` (NInfer M64N128): identical
/// arguments, arithmetic and per-token results.
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/64), 1]`, block `[256,1,1]`, dynamic shared 41,472
/// bytes (`SHARED_BYTES_T64`) with the function's dynamic shared limit raised before
/// launch. Guards and operand contracts are those of `nvfp4_a4_linear_add_prefill_t128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t64(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<64, 2, false, 3, 1, false, false>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

#[derive(Clone, Copy)]
struct Swiglu {
    a: *const u8,
    sa: *const u8,
    gate_w: *const u8,
    gate_sw: *const u8,
    up_w: *const u8,
    up_sw: *const u8,
    out: *mut u16,
    /// `[m, n, k]`.
    shape: [u32; 3],
    factor: f32,
}

/// Guards, gate/up mainloop and SwiGLU epilogue for one `TOKENS` x 128 W-row CTA tile
/// (64 output channels).
///
/// # Safety
/// The entry contract of `nvfp4_a4_swiglu_prefill_t128` holds with `TOKENS` token
/// tiles and `3 * stage_bytes(TOKENS)` dynamic shared bytes.
#[inline(always)]
unsafe fn swiglu<const TOKENS: u32, const ROWS: usize, const LDM: bool>(p: Swiglu) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    let [m, n, k] = p.shape;
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
        || tile_n * 64 >= n || tile_m * TOKENS >= m {
        return;
    }
    let inputs = swiglu_staging::Inputs { a: p.a, sa: p.sa, w: [p.gate_w, p.up_w],
        sw: [p.gate_sw, p.up_sw], m, k, row: tile_m * TOKENS, channel: tile_n * 64 };
    let epilogue = swiglu_epilogue::Epilogue { shared, factor: p.factor, out: p.out,
        shape: [m, n], origin: [inputs.row, inputs.channel] };
    let issue = |slot: [u32; 3]| {
        // SAFETY: `mainloop` calls this only for tile < k / 128 into slots without
        // readers; `channel + 64 <= n` and the M guard bound every copy.
        unsafe {
            if LDM {
                swiglu_staging::issue_by::<256, true>(inputs, TOKENS, slot)
            } else {
                swiglu_staging::issue(inputs, TOKENS, slot)
            }
        }
    };
    // SAFETY: The guards above and the entry contract cover every `mainloop` requirement.
    let acc = unsafe { mainloop::<TOKENS, ROWS, true, LDM, 3, 1>(issue, [k, thread, shared]) };
    let [token, wc] = position::<ROWS>(thread);
    let channel = (wc / 2) * 32 + (wc % 2) * 16 + (thread & 3) * 2;
    channels!(gate_up, acc, epilogue, token, channel, 0);
    if ROWS > 1 {
        channels!(gate_up, acc, epilogue, token, channel, 1);
    }
    if ROWS > 2 {
        channels!(gate_up, acc, epilogue, token, channel, 2);
    }
    staging::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<TOKENS>(thread) };
}

/// 32-token-tile form of `nvfp4_a4_swiglu_prefill_t128` (NInfer M32N128): identical
/// arguments, arithmetic and per-token results.
///
/// # Safety
/// SM120a. Grid `[n/64, ceil(m/32), 1]`, block `[256,1,1]`, dynamic shared 34,560
/// bytes (`SHARED_BYTES_T32`) with the function's dynamic shared limit raised before
/// launch. Guards and operand contracts are those of `nvfp4_a4_swiglu_prefill_t128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t32(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `swiglu`'s contract.
    unsafe { swiglu::<32, 1, false>(Swiglu { a, sa, gate_w, gate_sw, up_w, up_sw, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// 64-token-tile form of `nvfp4_a4_swiglu_prefill_t128` (NInfer M64N128): identical
/// arguments, arithmetic and per-token results.
///
/// # Safety
/// SM120a. Grid `[n/64, ceil(m/64), 1]`, block `[256,1,1]`, dynamic shared 41,472
/// bytes (`SHARED_BYTES_T64`) with the function's dynamic shared limit raised before
/// launch. Guards and operand contracts are those of `nvfp4_a4_swiglu_prefill_t128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t64(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `swiglu`'s contract.
    unsafe { swiglu::<64, 2, false>(Swiglu { a, sa, gate_w, gate_sw, up_w, up_sw, out,
        shape: [m, n, k], factor: global_factor }) };
}

// `ldmatrix` forms of the four entries above (column-outer operand loads, 64B-swizzled
// code staging): identical arguments, grids, shared windows and per-token results.

/// `nvfp4_a4_linear_add_prefill_t32` with `ldmatrix` operands.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t32`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32ldm(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<32, 1, true, 3, 1, false, false>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_linear_add_prefill_t64` with `ldmatrix` operands.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t64`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t64ldm(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<64, 2, true, 3, 1, false, false>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_swiglu_prefill_t32` with `ldmatrix` operands.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_t32`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t32ldm(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `swiglu`'s contract.
    unsafe { swiglu::<32, 1, true>(Swiglu { a, sa, gate_w, gate_sw, up_w, up_sw, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_swiglu_prefill_t64` with `ldmatrix` operands.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_t64`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t64ldm(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `swiglu`'s contract.
    unsafe { swiglu::<64, 2, true>(Swiglu { a, sa, gate_w, gate_sw, up_w, up_sw, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_linear_add_prefill_t32ldm` staging K256 per stage (two K128 sub-stages) with
/// two stages instead of K128 with three, NInfer's M32N128 `BlockK 256, Stages 2`: half
/// the mainloop iterations and block barriers, identical per-accumulator K64 order,
/// operands and epilogue, hence identical results.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t32ldm`, with dynamic shared 46,080 bytes
/// (`SHARED_BYTES_T32_K256`) and `k % 256 == 0 && k >= 512`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32ldm_k256(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<32, 1, true, 2, 2, false, false>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_linear_add_prefill_t32ldm` in NInfer's `nvfp4_a4_mma` shared layout for
/// `Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>`: K256 stages of 128-byte code rows (chunk XOR
/// `row & 7`), 16-byte activation- and weight-scale copies, two stages. Identical per-accumulator
/// K64 order, operands and epilogue, hence identical results.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t32ldm`, with dynamic shared 46,080 bytes
/// (`SHARED_BYTES_T32_R128`), `k % 256 == 0 && k >= 512`, and `sa` 16-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32ldm_r128(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<32, 1, true, 2, 2, true, false>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_linear_add_prefill_t64ldm` in NInfer's `nvfp4_a4_mma` shared layout
/// (`Nvfp4A4MmaSchedule<64, 128, 256, ..>`, two stages): as `_t32ldm_r128` with 64-token tiles.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t64ldm`, with dynamic shared 55,296 bytes
/// (`SHARED_BYTES_T64_R128`), `k % 256 == 0 && k >= 512`, and `sa` 16-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t64ldm_r128(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<64, 2, true, 2, 2, true, false>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_linear_add_prefill_t32ldm_r128` with each K64 step's A and W fragments all loaded
/// before its MMAs (NInfer's order); identical operands and per-accumulator order.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t32ldm_r128` (`SHARED_BYTES_T32_R128`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32ldm_r128h(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<32, 1, true, 2, 2, true, true>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}

/// `nvfp4_a4_linear_add_prefill_t64ldm_r128` with each K64 step's A and W fragments all loaded
/// before its MMAs (NInfer's order); identical operands and per-accumulator order.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_t64ldm_r128` (`SHARED_BYTES_T64_R128`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t64ldm_r128h(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    // SAFETY: The entry contract above is `linear_add`'s contract.
    unsafe { linear_add::<64, 2, true, 2, 2, true, true>(LinearAdd { a, w, sa, sw, residual, out,
        shape: [m, n, k], factor: global_factor }) };
}
