// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu and
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh.
// Modification notice: Rust NVPTX fusion of two fp8_a8_prefill mainloops (gate and up
// as separate E4M3 tensors, 64x128x128 tile, 64 output channels per CTA) with the
// SwiGLU epilogue; reuses that kernel's coordinates, ldmatrix, MMA, barrier and wait
// helpers, and replaces its FP32 output with a single BF16 write.
// `fp8_a8_swiglu_prefill_mxf8` differs only in issuing the block-scaled `kind::mxf8f6f4`
// MMA at unit UE8M0 scales (`instructions::mma_mxf8`), as `fp8_a8_prefill_tma_mxf8`.
use crate::fp8_a8_prefill::instructions;
#[path = "fp8_a8_swiglu/staging.rs"]
mod staging;
#[path = "fp8_a8_swiglu/epilogue.rs"]
pub(crate) mod epilogue;

/// Shared body of both entries; `MXF8` selects `instructions::mma_mxf8` (unit UE8M0
/// scales) over the legacy `instructions::mma`. Fragments, K order and epilogue are
/// identical.
///
/// # Safety
/// The `fp8_a8_swiglu_prefill` entry contract, called from an entry by all 256 threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn swiglu<const MXF8: bool>(
    a: *const u8,
    gate_w: *const u8,
    gate_scales: *const u16,
    up_w: *const u8,
    up_scales: *const u16,
    row_scales: *const f32,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
) {
    if !(9..=2048).contains(&m) || n % 64 != 0 || k % 128 != 0 || k < 256 || n != 17408 || k != 5120 {
        return;
    }
    let (thread, block, shared) = instructions::coordinates();
    let token_tiles = m.div_ceil(64);
    // TokenFast raster, as in the pinned instance; a row tile covers 64 output channels.
    let token_begin = (block % token_tiles) * 64;
    let channel_begin = (block / token_tiles) * 64;
    if channel_begin >= n {
        return;
    }
    let tile = staging::Tile { a, gate_w, up_w, m, k, token_begin, channel_begin, thread, shared };
    // SAFETY: k >= 256 gives at least two complete K128 tiles; channel_begin + 64 <= n.
    unsafe {
        tile.stage(0, 0);
        tile.stage(1, 1);
    }
    let lane = thread & 31;
    let warp = thread / 32;
    let fragments = instructions::Layout { lane, warp_token: warp / 4, warp_row: warp % 4 };
    let mut accumulators = [[0.0_f32; 4]; 8];
    let tiles_k = k / 128;
    let mut tile_k = 0;
    while tile_k < tiles_k {
        instructions::wait(tile_k + 2 <= tiles_k);
        instructions::barrier();
        let activation = shared + (tile_k & 1) * 8192;
        let weight = shared + 16384 + (tile_k & 1) * 16384;
        let f0 = fragments.load(activation, weight, 0);
        // Literal accumulator indices survive Rust codegen without indexed local depots.
        // `MXF8` is a const generic, so each entry keeps exactly one MMA form.
        let mma = |a: [u32; 4], b: [u32; 2], c: [f32; 4]| {
            if MXF8 { instructions::mma_mxf8(a, b, c) } else { instructions::mma(a, b, c) }
        };
        macro_rules! compute {
            ($f:ident) => {{
                accumulators[0] = mma($f.a0, $f.b0, accumulators[0]);
                accumulators[1] = mma($f.a0, $f.b1, accumulators[1]);
                accumulators[2] = mma($f.a0, $f.b2, accumulators[2]);
                accumulators[3] = mma($f.a0, $f.b3, accumulators[3]);
                accumulators[4] = mma($f.a1, $f.b0, accumulators[4]);
                accumulators[5] = mma($f.a1, $f.b1, accumulators[5]);
                accumulators[6] = mma($f.a1, $f.b2, accumulators[6]);
                accumulators[7] = mma($f.a1, $f.b3, accumulators[7]);
            }};
        }
        // Ping-pong fragments: load the next K32 before computing the current K32.
        let f1 = fragments.load(activation, weight, 1);
        compute!(f0);
        let f2 = fragments.load(activation, weight, 2);
        compute!(f1);
        let f3 = fragments.load(activation, weight, 3);
        compute!(f2);
        compute!(f3);
        instructions::barrier();
        if tile_k + 2 < tiles_k {
            // SAFETY: Readers have finished; the recycled stage receives a full K tile.
            unsafe { tile.stage(tile_k & 1, tile_k + 2) };
        }
        tile_k += 1;
    }
    let output = epilogue::Output {
        row_scales, gate_scales, up_scales, out, m, n, shared,
        token_begin, channel_begin, lane, warp_token: warp / 4, warp_row: warp % 4,
    };
    // Accumulator index = token * 4 + row frag; row frags 0..2 are gate, 2..4 the up
    // rows of the same channels, so gate and up meet in the same thread.
    macro_rules! store {
        ($token:literal, $row:literal, $gate:literal, $up:literal) => {
            // SAFETY: Each lane owns distinct pairs; M tails are guarded; channels are in range.
            unsafe { output.stage::<$token, $row>(accumulators[$gate], accumulators[$up]) };
        };
    }
    store!(0, 0, 0, 2);
    store!(0, 1, 1, 3);
    store!(1, 0, 4, 6);
    store!(1, 1, 5, 7);
    instructions::barrier();
    // SAFETY: All BF16 pairs are staged; vector stores guard the public token extent.
    unsafe { output.finish(thread) };
}

/// Fused FP8 A8 gate/up GEMM with SwiGLU, from NInfer's 64x128x128 schedule.
///
/// `out[t * n + c] = bf16_rne(silu(g) * u)` with `g = (acc_gate * row_scales[t]) *
/// gate_scale[c]` and `u = (acc_up * row_scales[t]) * up_scale[c]`, all `mul.rn.f32`,
/// `silu(x) = x / (1 + exp(-x))` in FP32. A CTA's 128 local weight rows yield 64
/// channels: warp block `warp % 4` owns channels `64*row_tile + 16*warp_row + 0..16`;
/// its first 16 rows are those gate rows and the last 16 the up rows of the same channels.
///
/// # Safety
/// SM120a. Launch grid `[n/64 * ceil(m/64),1,1]` (token tile = block % ceil(m/64), row
/// tile = block / ceil(m/64)), block `[256,1,1]`, dynamic shared 0; static shared is
/// 49152 bytes (the 9216-byte BF16 epilogue tile aliases it after the last MMA read).
/// Returns CTA-uniformly without work unless 9<=m<=2048, n%64==0, k%128==0, k>=256,
/// and (n,k)==(17408,5120), the only admitted shape. `a` covers row-major E4M3FN
/// [m,k]; `gate_w` and `up_w` each cover E4M3FN [n,k]; all are 16-byte aligned and
/// finite. `row_scales` covers m FP32, `gate_scales` and `up_scales` each n BF16,
/// finite. `out` covers m*n BF16, 16-byte aligned. All allocations are disjoint,
/// element-aligned, and live until completion. Device address arithmetic must fit usize.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_swiglu_prefill(
    a: *const u8,
    gate_w: *const u8,
    gate_scales: *const u16,
    up_w: *const u8,
    up_scales: *const u16,
    row_scales: *const f32,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
) {
    // SAFETY: The caller upholds this entry's contract, which is the body's contract.
    unsafe { swiglu::<false>(a, gate_w, gate_scales, up_w, up_scales, row_scales, out, m, n, k) };
}

/// `fp8_a8_swiglu_prefill` with the block-scaled `kind::mxf8f6f4` MMA at unit UE8M0 scales
/// (opt-in `MESH_SPECIALIZE_FP8_SWIGLU_MMA=mxf8`). Same tile, fragments, K order and SwiGLU
/// epilogue; see `findings/prefill-gemm-regs-20261011.md` for the numerics argument made
/// for `fp8_a8_prefill_tma_mxf8`.
///
/// # Safety
/// As `fp8_a8_swiglu_prefill` (same arguments, grid, block, admission and 49,152 static
/// shared bytes); the device must support `kind::mxf8f6f4` (SM120a).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_swiglu_prefill_mxf8(
    a: *const u8,
    gate_w: *const u8,
    gate_scales: *const u16,
    up_w: *const u8,
    up_scales: *const u16,
    row_scales: *const f32,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
) {
    // SAFETY: As `fp8_a8_swiglu_prefill`; the contract is identical.
    unsafe { swiglu::<true>(a, gate_w, gate_scales, up_w, up_scales, row_scales, out, m, n, k) };
}
