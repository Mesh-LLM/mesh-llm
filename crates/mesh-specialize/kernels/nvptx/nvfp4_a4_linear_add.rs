// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_add/nvfp4/nvfp4_linear_add_a4.cu (LinearResidualAddEpilogue) plus
// our nvfp4_a4_prefill (256x128x128 three-stage cooperative GEMM).
// Modification notice: Rust NVPTX nvfp4_a4_prefill mainloop with a residual-add
// epilogue (BF16 out only, no raw FP32 output); reuses that kernel's staging and MMA
// helpers exactly as nvfp4_a4_swiglu does.
use crate::nvfp4_a4_prefill::{accumulate, activation, staging, ZERO};
#[path = "nvfp4_a4_linear_add/epilogue.rs"]
mod epilogue;

/// Dynamic shared bytes: three 27,648-byte stages (82,944); the epilogue tile
/// (256 x 136 BF16 = 69,632) aliases them after the last MMA read.
pub const SHARED_BYTES: u32 = 3 * staging::STAGE_BYTES;
const _: () = assert!(SHARED_BYTES == 82_944 && 256 * 136 * 2 <= SHARED_BYTES);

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
macro_rules! update {
    ($acc:ident, $a:ident, $base:ident, $col:ident, $lane:ident, $half:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate($a, [$base, $col + $c * 8, $lane, $half], $acc[$r][$c]);
    };
}
macro_rules! row {
    ($acc:ident, $base:ident, $rm:ident, $cn:ident, $lane:ident, $half:ident, $r:literal) => {
        let a = activation($base, [$rm + $r * 16, $lane, $half]);
        columns!(update, $acc, a, $base, $cn, $lane, $half, $r);
    };
}
macro_rules! fuse {
    ($acc:ident, $epilogue:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: The MMA loop ended with a barrier; each literal tile and lane owns
        // four distinct elements, and rows past m are guarded inside `stage`.
        unsafe { $epilogue.stage([$rm + $r * 16, $cn + $c * 8], $acc[$r][$c]) };
    };
}

/// NVFP4 A4 prefill GEMM with a residual-add epilogue, from NInfer's 256x128x128 schedule.
///
/// `out[t * n + c] = bf16_rne(mul.rn(acc(t, c), f) + bf16(residual[t * n + c]))`
/// where `acc(t, c) = sum_k A[t][k] * W[c][k]` (block-scaled MMA) and `f` is
/// `global_factor`. The FP32 sum is rounded once, to BF16 nearest-even.
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/256), 1]`, block `[256,1,1]`, dynamic shared
/// 82,944 bytes (`SHARED_BYTES`) with the function's dynamic shared limit raised
/// before launch. Returns without work (CTA-uniform) when `m == 0`, `n % 128 != 0`,
/// `k % 256 != 0` or `k < 384`. Otherwise `a`/`sa` hold m*k/2 and m*k/16 bytes,
/// `w`/`sw` n*k/2 and n*k/16 bytes, in `nvfp4_a4_prefill`'s layouts and alignments
/// (codes 16-byte, scales 8-byte). `residual` and `out` each cover m*n BF16, 16-byte
/// aligned, and are distinct allocations (`residual` is still read before `out` is
/// written for the same element). All allocations are disjoint and live until
/// completion. Factor is positive finite. Numeric casts below widen u32 to NVPTX
/// usize under these bounded extents.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 384
        || tile_n * 128 >= n || tile_m * 256 >= m {
        return;
    }
    let inputs = staging::Inputs { a, w, sa, sw, m, k,
        row: tile_m * 256, column: tile_n * 128 };
    let lane = thread & 31;
    let warp = thread / 32;
    let rm = (warp / 2) * 64 + lane / 4;
    let cn = (warp % 2) * 64 + lane / 4;
    let mut acc = [[ZERO; 8]; 4];
    // SAFETY: k >= 384 gives at least three K128 tiles; slots have no readers.
    unsafe {
        staging::issue(inputs, [0, thread, shared]);
        staging::issue(inputs, [1, thread, shared + staging::STAGE_BYTES]);
        staging::issue(inputs, [2, thread, shared + 2 * staging::STAGE_BYTES]);
    }
    for tile in 0..k / 128 {
        staging::wait();
        let base = shared + (tile % 3) * staging::STAGE_BYTES;
        for half in 0..2 {
            row!(acc, base, rm, cn, lane, half, 0);
            row!(acc, base, rm, cn, lane, half, 1);
            row!(acc, base, rm, cn, lane, half, 2);
            row!(acc, base, rm, cn, lane, half, 3);
        }
        staging::barrier();
        if tile + 3 < k / 128 {
            // SAFETY: All readers retired; refill only the just-consumed slot.
            unsafe { staging::issue(inputs, [tile + 3, thread, base]) };
        } else {
            // Keep three groups in flight, including empty tail groups.
            staging::commit();
        }
    }
    staging::drain();
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, residual, out,
        shape: [m, n], origin: [inputs.row, inputs.column] };
    // CTA-local token and column of this lane's first element.
    let token = rm;
    let column = (warp % 2) * 64 + (lane & 3) * 2;
    columns!(fuse, acc, epilogue, token, column, 0);
    columns!(fuse, acc, epilogue, token, column, 1);
    columns!(fuse, acc, epilogue, token, column, 2);
    columns!(fuse, acc, epilogue, token, column, 3);
    staging::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish(thread) };
}
