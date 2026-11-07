// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/nvfp4/{nvfp4_linear_swiglu_a4.cu,nvfp4_linear_swiglu_epilogue.cuh},
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh.
// Modification notice: Rust NVPTX fusion of two nvfp4_a4_prefill mainloops (gate and
// up as separate tensors, 256x128x128 tile, 64 output channels per CTA) with the
// SwiGLU epilogue; reuses that kernel's staging and MMA helpers. Also a 128-token
// (128x128x128) variant: the mainloop, staging and epilogue are generic over the token
// tile, changing only the CTA/warp partition and not the per-element arithmetic.
// Gate/up weight scales are read in NInfer's native M128x4 swizzled layout.
use crate::nvfp4_a4_prefill::{
    accumulate_for, accumulate_loaded_for, activation_for, activation_ldm_for,
    activation_ldm_r128_for, staging as base, token_row, weight_ldm_for, weight_ldm_r128_layout_for,
    SHARED_BYTES_T128 as PREFILL_T128, ZERO,
};
#[path = "nvfp4_a4_swiglu/epilogue.rs"]
mod epilogue;
#[path = "nvfp4_a4_swiglu/staging.rs"]
mod staging;
#[path = "nvfp4_a4_swiglu/staging_r128.rs"]
mod staging_r128;

/// Dynamic shared bytes: three 27,648-byte stages (82,944); the epilogue tile
/// (256 x 72 BF16 = 36,864) aliases them after the last MMA read.
pub const SHARED_BYTES: u32 = 3 * base::STAGE_BYTES;
const _: () = assert!(SHARED_BYTES <= 99 * 1024 && 256 * 72 * 2 <= SHARED_BYTES);

/// Dynamic shared bytes of the 128-token variant: three 18,432-byte stages (55,296);
/// the epilogue tile (128 x 72 BF16 = 18,432) aliases them after the last MMA read.
pub const SHARED_BYTES_T128: u32 = PREFILL_T128;
const _: () = assert!(SHARED_BYTES_T128 == 3 * base::stage_bytes(128)
    && 128 * 72 * 2 <= SHARED_BYTES_T128 && SHARED_BYTES_T128 <= 99 * 1024);

/// Dynamic shared bytes of the 128-token r128 entry: two NInfer-layout K256 stages
/// (`Nvfp4A4MmaSchedule<128, 128, 256, ..>` `kStagingBytes`).
pub const SHARED_BYTES_T128_R128: u32 = 2 * base::r128_stage_bytes(128);
const _: () = assert!(SHARED_BYTES_T128_R128 == 73_728
    && 128 * 72 * 2 <= SHARED_BYTES_T128_R128 && SHARED_BYTES_T128_R128 <= 99 * 1024);

// Each expansion names literal indices, so LLVM need not materialize a local
// accumulator array. JIT register/spill qualification remains the parent's gate.
macro_rules! columns {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
        $action!($($args),*, 4);
        $action!($($args),*, 5);
        $action!($($args),*, 6);
        $action!($($args),*, 7);
    };
}
macro_rules! channels {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
    };
}
macro_rules! update {
    ($acc:ident, $a:ident, $base:ident, $col:ident, $lane:ident, $half:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate_for::<TOKENS>($a, [$base, $col + $c * 8, $lane, $half], $acc[$r][$c]);
    };
}
macro_rules! row {
    ($acc:ident, $base:ident, $rm:ident, $cn:ident, $lane:ident, $half:ident, $r:literal) => {
        let a = activation_for::<TOKENS>($base, [$rm + $r * 16, $lane, $half]);
        columns!(update, $acc, a, $base, $cn, $lane, $half, $r);
    };
}
// `ldmatrix` form, column-outer: per K64 half the warp loads its token-row activation
// fragments once, then each W group once (codes and scale) for all of its rows, as in
// NInfer's MMA schedule. `$rb`/`$cb` are the warp's first token row and W row without
// the `lane / 4` term. Every accumulator still sees tile, then half, in order.
macro_rules! column_ldm {
    ($acc:ident, $a:ident, $base:ident, $cb:ident, $lane:ident, $half:ident, $c:literal) => {
        let w = weight_ldm_for::<TOKENS>($base, [$cb + $c * 8, $lane, $half]);
        $acc[0][$c] = accumulate_loaded_for($a[0], w, $acc[0][$c]);
        $acc[1][$c] = accumulate_loaded_for($a[1], w, $acc[1][$c]);
        if ROWS > 2 {
            $acc[2][$c] = accumulate_loaded_for($a[2], w, $acc[2][$c]);
            $acc[3][$c] = accumulate_loaded_for($a[3], w, $acc[3][$c]);
        }
    };
}
macro_rules! half_ldm {
    ($acc:ident, $base:ident, $rb:ident, $cb:ident, $lane:ident, $half:ident) => {
        let a0 = activation_ldm_for::<TOKENS>($base, [$rb, $lane, $half]);
        let a1 = activation_ldm_for::<TOKENS>($base, [$rb + 16, $lane, $half]);
        let (a2, a3) = if ROWS > 2 {
            (activation_ldm_for::<TOKENS>($base, [$rb + 32, $lane, $half]),
                activation_ldm_for::<TOKENS>($base, [$rb + 48, $lane, $half]))
        } else { (a0, a1) };
        let a = [a0, a1, a2, a3];
        columns!(column_ldm, $acc, a, $base, $cb, $lane, $half);
    };
}
// r128 twins of `column_ldm`/`half_ldm`: K64 index `$k64` (0..4) in place of the half.
macro_rules! column_r128 {
    ($acc:ident, $a:ident, $base:ident, $cb:ident, $lane:ident, $k64:ident, $c:literal) => {
        let w = weight_ldm_r128_layout_for::<TOKENS, false>($base, [$cb + $c * 8, $lane, $k64]);
        $acc[0][$c] = accumulate_loaded_for($a[0], w, $acc[0][$c]);
        $acc[1][$c] = accumulate_loaded_for($a[1], w, $acc[1][$c]);
        if ROWS > 2 {
            $acc[2][$c] = accumulate_loaded_for($a[2], w, $acc[2][$c]);
            $acc[3][$c] = accumulate_loaded_for($a[3], w, $acc[3][$c]);
        }
    };
}
macro_rules! k64_r128 {
    ($acc:ident, $base:ident, $rb:ident, $cb:ident, $lane:ident, $k64:ident) => {
        let a0 = activation_ldm_r128_for::<TOKENS>($base, [$rb, $lane, $k64]);
        let a1 = activation_ldm_r128_for::<TOKENS>($base, [$rb + 16, $lane, $k64]);
        let (a2, a3) = if ROWS > 2 {
            (activation_ldm_r128_for::<TOKENS>($base, [$rb + 32, $lane, $k64]),
                activation_ldm_r128_for::<TOKENS>($base, [$rb + 48, $lane, $k64]))
        } else { (a0, a1) };
        let a = [a0, a1, a2, a3];
        columns!(column_r128, $acc, a, $base, $cb, $lane, $k64);
    };
}
// 4 x 4 warp grid (NInfer `kWarpsTokens = kWarpsRows = 4`): each warp owns 32 tokens and 32 W
// rows as the small tile's PAIRED groups: columns 0..2 are gate rows `cb + c * 8`, columns 2..4
// the up rows of the same channels, 32 rows further on.
macro_rules! column_w16 {
    ($acc:ident, $a:ident, $base:ident, $cb:ident, $lane:ident, $k64:ident, $c:literal) => {
        let w = weight_ldm_r128_layout_for::<TOKENS, false>(
            $base, [$cb + ($c % 2) * 8 + ($c / 2) * 32, $lane, $k64]);
        $acc[0][$c] = accumulate_loaded_for($a[0], w, $acc[0][$c]);
        $acc[1][$c] = accumulate_loaded_for($a[1], w, $acc[1][$c]);
    };
}
macro_rules! k64_w16 {
    ($acc:ident, $base:ident, $rb:ident, $cb:ident, $lane:ident, $k64:ident) => {
        let a = [activation_ldm_r128_for::<TOKENS>($base, [$rb, $lane, $k64]),
            activation_ldm_r128_for::<TOKENS>($base, [$rb + 16, $lane, $k64])];
        channels!(column_w16, $acc, a, $base, $cb, $lane, $k64);
    };
}
// Fragment c (columns 0..2) is gate, fragment c + 2 the up rows of the same channels.
macro_rules! stage_w16 {
    ($acc:ident, $epilogue:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: The MMA loop ended with a barrier; each lane owns four distinct elements.
        unsafe {
            $epilogue.stage([$rm + $r * 16, $cn + $c * 8], [$acc[$r][$c], $acc[$r][$c + 2]])
        };
    };
}
macro_rules! pairs {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
    };
}
// Fragment c (columns 0..4) is gate, fragment c + 4 the up rows of the same channels.
macro_rules! stage {
    ($acc:ident, $epilogue:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: The MMA loop ended with a barrier; each lane owns four distinct elements.
        unsafe {
            $epilogue.stage([$rm + $r * 16, $cn + $c * 8], [$acc[$r][$c], $acc[$r][$c + 4]])
        };
    };
}

/// One 256-thread stage publish: the 64B-swizzled layout for the `ldmatrix` readers when
/// `SW64`, otherwise the existing `staging::issue` layout.
///
/// # Safety
/// As `staging::issue`.
#[inline(always)]
unsafe fn issue_stage<const SW64: bool>(inputs: staging::Inputs, tokens: u32, args: [u32; 3]) {
    // SAFETY: Forwarded contract.
    unsafe {
        if SW64 {
            staging::issue_by::<256, true>(inputs, tokens, args)
        } else {
            staging::issue(inputs, tokens, args)
        }
    }
}

/// Three-stage K128 gate/up mainloop, SwiGLU staging and tile store for one
/// `TOKENS` x 128 CTA tile: four warps along tokens times two along columns, each
/// owning `TOKENS / 4` tokens x 64 W rows as `ROWS` (= `TOKENS / 64`) fragment rows.
/// Per-element K order is tile, half, independent of `TOKENS`.
///
/// # Safety
/// The entry contracts of `nvfp4_a4_swiglu_prefill` and its `_t128` form hold:
/// uniform CTA call, admitted K, a `3 * stage_bytes(TOKENS)` shared window.
#[inline(always)]
unsafe fn run<const TOKENS: u32, const ROWS: usize>(
    inputs: staging::Inputs, epilogue: epilogue::Epilogue, args: [u32; 2],
) {
    // SAFETY: Forwarded contract.
    unsafe { run_with::<TOKENS, ROWS, false>(inputs, epilogue, args) };
}

/// `run` with `ldmatrix` code operands when `LDM` (same words, scales, MMAs and K order);
/// `LDM` also stages code rows in the 64B swizzle the `ldmatrix` readers address.
///
/// # Safety
/// As `run`.
#[inline(always)]
unsafe fn run_with<const TOKENS: u32, const ROWS: usize, const LDM: bool>(
    inputs: staging::Inputs, epilogue: epilogue::Epilogue, [thread, shared]: [u32; 2],
) {
    const { assert!(ROWS as u32 * 64 == TOKENS) };
    let stage_bytes = base::stage_bytes(TOKENS);
    let lane = thread & 31;
    let warp = thread / 32;
    let rm = token_row::<TOKENS>(thread);
    let cn = (warp % 2) * 64 + lane / 4;
    let rb = (warp / 2) * (TOKENS / 4);
    let cb = (warp % 2) * 64;
    let mut acc = [[ZERO; 8]; ROWS];
    // SAFETY: k >= 384 gives at least three K128 tiles; slots have no readers.
    unsafe {
        issue_stage::<LDM>(inputs, TOKENS, [0, thread, shared]);
        issue_stage::<LDM>(inputs, TOKENS, [1, thread, shared + stage_bytes]);
        issue_stage::<LDM>(inputs, TOKENS, [2, thread, shared + 2 * stage_bytes]);
    }
    for tile in 0..inputs.k / 128 {
        base::wait();
        let stage_base = shared + (tile % 3) * stage_bytes;
        for half in 0..2 {
            if LDM {
                half_ldm!(acc, stage_base, rb, cb, lane, half);
            } else {
                row!(acc, stage_base, rm, cn, lane, half, 0);
                row!(acc, stage_base, rm, cn, lane, half, 1);
                if ROWS > 2 {
                    row!(acc, stage_base, rm, cn, lane, half, 2);
                    row!(acc, stage_base, rm, cn, lane, half, 3);
                }
            }
        }
        base::barrier();
        if tile + 3 < inputs.k / 128 {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { issue_stage::<LDM>(inputs, TOKENS, [tile + 3, thread, stage_base]) };
        } else {
            // Keep three groups in flight, including empty tail groups.
            base::commit();
        }
    }
    base::drain();
    let token = rm;
    let channel = (warp % 2) * 32 + (lane & 3) * 2;
    channels!(stage, acc, epilogue, token, channel, 0);
    channels!(stage, acc, epilogue, token, channel, 1);
    if ROWS > 2 {
        channels!(stage, acc, epilogue, token, channel, 2);
        channels!(stage, acc, epilogue, token, channel, 3);
    }
    base::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<TOKENS>(thread) };
}

/// `run_with::<TOKENS, ROWS, true>` over NInfer-layout K256 stages (`staging::issue_r128`):
/// two stages, four K64 steps per stage; global K64 `4 * tile + k64` ascending is the same
/// per-accumulator order as `2 * tile + half`, so results are unchanged.
///
/// # Safety
/// As `run`, with `k % 256 == 0 && k >= 512` and a `2 * r128_stage_bytes(TOKENS)` window.
#[inline(always)]
unsafe fn run_r128<const TOKENS: u32, const ROWS: usize>(
    inputs: staging::Inputs, epilogue: epilogue::Epilogue, [thread, shared]: [u32; 2],
) {
    const { assert!(ROWS as u32 * 64 == TOKENS) };
    let stage_bytes = base::r128_stage_bytes(TOKENS);
    let tiles = inputs.k / 256;
    let lane = thread & 31;
    let warp = thread / 32;
    let rm = token_row::<TOKENS>(thread);
    let rb = (warp / 2) * (TOKENS / 4);
    let cb = (warp % 2) * 64;
    let mut acc = [[ZERO; 8]; ROWS];
    // SAFETY: k >= 512 gives at least two K256 tiles; slots have no readers.
    unsafe {
        staging_r128::issue_r128(inputs, TOKENS, [0, thread, shared]);
        staging_r128::issue_r128(inputs, TOKENS, [1, thread, shared + stage_bytes]);
    }
    for tile in 0..tiles {
        base::wait_by::<1>();
        let stage_base = shared + (tile % 2) * stage_bytes;
        for k64 in 0..4 {
            k64_r128!(acc, stage_base, rb, cb, lane, k64);
        }
        base::barrier();
        if tile + 2 < tiles {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { staging_r128::issue_r128(inputs, TOKENS, [tile + 2, thread, stage_base]) };
        } else {
            // Keep two groups in flight, including empty tail groups.
            base::commit();
        }
    }
    base::drain();
    let token = rm;
    let channel = (warp % 2) * 32 + (lane & 3) * 2;
    channels!(stage, acc, epilogue, token, channel, 0);
    channels!(stage, acc, epilogue, token, channel, 1);
    if ROWS > 2 {
        channels!(stage, acc, epilogue, token, channel, 2);
        channels!(stage, acc, epilogue, token, channel, 3);
    }
    base::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<TOKENS>(thread) };
}

/// `run_r128::<128, 2>` on NInfer's 4 x 4 warp grid (`Nvfp4A4MmaSchedule<128,128,256,4,4,2,1>`,
/// 512 threads): each warp owns 32 tokens x 32 W rows (16 gate rows and the 16 matching up rows,
/// 16 accumulators). Same stage layout, operands, per-accumulator K64 order and `swiglu`, so every
/// output is unchanged; only the warp partition and thread strides differ.
///
/// # Safety
/// As `run_r128::<128, 2>`, called uniformly by all 512 threads of the CTA.
#[inline(always)]
unsafe fn run_r128_w16(
    inputs: staging::Inputs, epilogue: epilogue::Epilogue, [thread, shared]: [u32; 2],
) {
    const TOKENS: u32 = 128;
    let stage_bytes = base::r128_stage_bytes(TOKENS);
    let tiles = inputs.k / 256;
    let lane = thread & 31;
    let warp = thread / 32;
    let (wm, wn) = (warp / 4, warp % 4);
    let rb = wm * 32;
    let rm = rb + lane / 4;
    let cb = (wn / 2) * 64 + (wn % 2) * 16;
    let mut acc = [[ZERO; 4]; 2];
    // SAFETY: k >= 512 gives at least two K256 tiles; slots have no readers.
    unsafe {
        staging_r128::issue_r128_by::<512>(inputs, TOKENS, [0, thread, shared]);
        staging_r128::issue_r128_by::<512>(inputs, TOKENS, [1, thread, shared + stage_bytes]);
    }
    for tile in 0..tiles {
        base::wait_by::<1>();
        let stage_base = shared + (tile % 2) * stage_bytes;
        for k64 in 0..4 {
            k64_w16!(acc, stage_base, rb, cb, lane, k64);
        }
        base::barrier();
        if tile + 2 < tiles {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { staging_r128::issue_r128_by::<512>(inputs, TOKENS, [tile + 2, thread, stage_base]) };
        } else {
            // Keep two groups in flight, including empty tail groups.
            base::commit();
        }
    }
    base::drain();
    let channel = (wn / 2) * 32 + (wn % 2) * 16 + (lane & 3) * 2;
    pairs!(stage_w16, acc, epilogue, rm, channel, 0);
    pairs!(stage_w16, acc, epilogue, rm, channel, 1);
    base::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish_by::<TOKENS, 512>(thread) };
}

/// Fused NVFP4 A4 gate/up GEMM with SwiGLU, from NInfer's 256x128x128 schedule.
///
/// `out[t * n + c] = bf16_rne(silu(gate(t, c) * f) * (up(t, c) * f))` where
/// `gate(t, c) = sum_k A[t][k] * gate_w[c][k]` (block-scaled MMA) and `f` is
/// `global_factor`. A CTA's 128 W rows yield 64 channels: per 64-row warp block, rows
/// 0..32 are gate channels `64*x + 32*w + 0..32` and rows 32..64 the same up channels.
///
/// # Safety
/// SM120a. Grid `[n/64, ceil(m/256), 1]`, block `[256,1,1]`, dynamic shared
/// 82,944 bytes (`SHARED_BYTES`) with the function's dynamic shared limit raised
/// before launch. Returns without work when `m == 0`, `n % 64 != 0`, `k % 256 != 0`
/// or `k < 384`. Otherwise `a`/`sa` hold m*k/2 and m*k/16 bytes, `gate_w`/`up_w` hold
/// n*k/2 and `gate_sw`/`up_sw` n*k/16 bytes (M128x4 swizzled), in `nvfp4_a4_prefill`'s layouts and
/// alignments (codes 16-byte, scales 8-byte). `out` covers m*n BF16, 16-byte aligned.
/// All allocations are disjoint and live until completion. Factor is positive finite.
/// Numeric casts below widen u32 to NVPTX usize under these bounded extents.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = base::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
        || tile_n * 64 >= n || tile_m * 256 >= m {
        return;
    }
    let inputs = staging::Inputs { a, sa, w: [gate_w, up_w], sw: [gate_sw, up_sw], m, k,
        row: tile_m * 256, channel: tile_n * 64 };
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, out,
        shape: [m, n], origin: [inputs.row, inputs.channel] };
    // SAFETY: The guards above and the contract cover every `run` requirement.
    unsafe { run::<256, 4>(inputs, epilogue, [thread, shared]) };
}

/// 128-token-tile form of `nvfp4_a4_swiglu_prefill`: identical arguments, arithmetic and
/// per-element results; only the CTA/warp partition differs (four warps along tokens x
/// two along columns, each 32 tokens x 64 W rows = 32 gate + 32 matching up rows).
///
/// # Safety
/// SM120a. Grid `[n/64, ceil(m/128), 1]`, block `[256,1,1]`, dynamic shared
/// 55,296 bytes (`SHARED_BYTES_T128`) with the function's dynamic shared limit raised
/// before launch. Guards and operand contracts are those of
/// `nvfp4_a4_swiglu_prefill`, with `ceil(m/128)` token tiles.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t128(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = base::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
        || tile_n * 64 >= n || tile_m * 128 >= m {
        return;
    }
    let inputs = staging::Inputs { a, sa, w: [gate_w, up_w], sw: [gate_sw, up_sw], m, k,
        row: tile_m * 128, channel: tile_n * 64 };
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, out,
        shape: [m, n], origin: [inputs.row, inputs.channel] };
    // SAFETY: The guards above and the contract cover every `run` requirement.
    unsafe { run::<128, 2>(inputs, epilogue, [thread, shared]) };
}

/// 16-warp mainloop of the 128x128 tile (NInfer's 512-thread gate/up schedule shape):
/// eight warps along tokens times two along columns, each owning 16 tokens x 64 W rows
/// (one fragment row, eight MMA columns, 32 accumulator registers). Staging, K order
/// (tile, then half), MMAs and the SwiGLU epilogue are those of `run::<128, 2>`, so
/// every output element is bit-identical; only the warp partition and thread strides
/// differ.
///
/// # Safety
/// As `run::<128, 2>`, called uniformly by all 512 threads of the CTA.
#[inline(always)]
unsafe fn run_w16(
    inputs: staging::Inputs, epilogue: epilogue::Epilogue, [thread, shared]: [u32; 2],
) {
    const TOKENS: u32 = 128;
    let stage_bytes = base::stage_bytes(TOKENS);
    let lane = thread & 31;
    let warp = thread / 32;
    let rm = (warp / 2) * 16 + lane / 4;
    let cn = (warp % 2) * 64 + lane / 4;
    let mut acc = [[ZERO; 8]; 1];
    // SAFETY: k >= 384 gives at least three K128 tiles; slots have no readers.
    unsafe {
        staging::issue_by::<512, false>(inputs, TOKENS, [0, thread, shared]);
        staging::issue_by::<512, false>(inputs, TOKENS, [1, thread, shared + stage_bytes]);
        staging::issue_by::<512, false>(inputs, TOKENS, [2, thread, shared + 2 * stage_bytes]);
    }
    for tile in 0..inputs.k / 128 {
        base::wait();
        let stage_base = shared + (tile % 3) * stage_bytes;
        for half in 0..2 {
            row!(acc, stage_base, rm, cn, lane, half, 0);
        }
        base::barrier();
        if tile + 3 < inputs.k / 128 {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { staging::issue_by::<512, false>(inputs, TOKENS, [tile + 3, thread, stage_base]) };
        } else {
            // Keep three groups in flight, including empty tail groups.
            base::commit();
        }
    }
    base::drain();
    let channel = (warp % 2) * 32 + (lane & 3) * 2;
    channels!(stage, acc, epilogue, rm, channel, 0);
    base::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish_by::<TOKENS, 512>(thread) };
}

/// `nvfp4_a4_swiglu_prefill_t128` with 512 threads (16 warps, one 16-token fragment row
/// each): identical arguments, grid, shared window and per-element results.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_t128`, but block `[512,1,1]`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t128w16(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = base::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
        || tile_n * 64 >= n || tile_m * 128 >= m {
        return;
    }
    let inputs = staging::Inputs { a, sa, w: [gate_w, up_w], sw: [gate_sw, up_sw], m, k,
        row: tile_m * 128, channel: tile_n * 64 };
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, out,
        shape: [m, n], origin: [inputs.row, inputs.channel] };
    // SAFETY: The guards above and the contract cover every `run_w16` requirement.
    unsafe { run_w16(inputs, epilogue, [thread, shared]) };
}

/// `nvfp4_a4_swiglu_prefill_t128` with `ldmatrix.x4`/`x2` code operands (one instruction
/// per fragment instead of four or two scalar loads plus their swizzle arithmetic):
/// identical arguments, grid, block, shared window and per-element results.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_t128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t128ldm(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = base::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
        || tile_n * 64 >= n || tile_m * 128 >= m {
        return;
    }
    let inputs = staging::Inputs { a, sa, w: [gate_w, up_w], sw: [gate_sw, up_sw], m, k,
        row: tile_m * 128, channel: tile_n * 64 };
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, out,
        shape: [m, n], origin: [inputs.row, inputs.channel] };
    // SAFETY: The guards above and the contract cover every `run_with` requirement.
    unsafe { run_with::<128, 2, true>(inputs, epilogue, [thread, shared]) };
}

/// `nvfp4_a4_swiglu_prefill_t128ldm` in NInfer's `nvfp4_a4_mma` K256 shared layout for a paired
/// `RowPolicy` (`Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>`, two stages): identical
/// operands, MMAs, per-accumulator K64 order and epilogue, hence identical results.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_t128ldm`, with dynamic shared 73,728 bytes
/// (`SHARED_BYTES_T128_R128`), `k % 256 == 0 && k >= 512`, and `sa` 16-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t128ldm_r128(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = base::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 512
        || tile_n * 64 >= n || tile_m * 128 >= m {
        return;
    }
    let inputs = staging::Inputs { a, sa, w: [gate_w, up_w], sw: [gate_sw, up_sw], m, k,
        row: tile_m * 128, channel: tile_n * 64 };
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, out,
        shape: [m, n], origin: [inputs.row, inputs.channel] };
    // SAFETY: The guards above and the contract cover every `run_r128` requirement.
    unsafe { run_r128::<128, 2>(inputs, epilogue, [thread, shared]) };
}

/// `nvfp4_a4_swiglu_prefill_t128ldm_r128` on NInfer's 4 x 4 warp grid (512 threads,
/// `Nvfp4A4MmaSchedule<128,128,256,4,4,2,1>`): identical operands, MMAs, per-accumulator K64
/// order and epilogue, hence identical results.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_t128ldm_r128` except block `[512,1,1]`; the loader applies
/// `.maxntid 512` and `.maxnreg 128`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_t128ldm_r128_w16(
    a: *const u8, sa: *const u8, gate_w: *const u8, gate_sw: *const u8,
    up_w: *const u8, up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = base::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 512
        || tile_n * 64 >= n || tile_m * 128 >= m {
        return;
    }
    let inputs = staging::Inputs { a, sa, w: [gate_w, up_w], sw: [gate_sw, up_sw], m, k,
        row: tile_m * 128, channel: tile_n * 64 };
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, out,
        shape: [m, n], origin: [inputs.row, inputs.channel] };
    // SAFETY: The guards above and the contract cover every `run_r128_w16` requirement.
    unsafe { run_r128_w16(inputs, epilogue, [thread, shared]) };
}

// Opt-in static-K candidate (`MESH_SPECIALIZE_NVFP4_SWIGLU_NINFER`); declared last so the
// `k64_w16!`, `pairs!` and `stage_w16!` macros above are in textual scope.
#[path = "nvfp4_a4_swiglu/ninfer.rs"]
mod ninfer;
