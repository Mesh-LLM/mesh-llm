// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_add/nvfp4/nvfp4_linear_add_a4.cu (LinearResidualAddEpilogue) plus
// our nvfp4_a4_prefill (256x128x128 three-stage cooperative GEMM).
// Modification notice: Rust NVPTX nvfp4_a4_prefill mainloop with a residual-add
// epilogue (BF16 out only, no raw FP32 output); reuses that kernel's staging and MMA
// helpers exactly as nvfp4_a4_swiglu does. Also a 128-token (T128R128) variant that
// shares the generic mainloop and epilogue, changing only the CTA/warp partition.
// Weight scales are read in NInfer's native M128x4 swizzled layout.
use crate::nvfp4_a4_prefill::{mainloop, staging, SHARED_BYTES_T128 as PREFILL_T128, token_row};
#[path = "nvfp4_a4_linear_add/epilogue.rs"]
mod epilogue;

/// Dynamic shared bytes: three 27,648-byte stages (82,944); the epilogue tile
/// (256 x 136 BF16 = 69,632) aliases them after the last MMA read.
pub const SHARED_BYTES: u32 = 3 * staging::STAGE_BYTES;
const _: () = assert!(SHARED_BYTES == 82_944 && 256 * 136 * 2 <= SHARED_BYTES);

/// Dynamic shared bytes of the 128-token variant: three 18,432-byte stages (55,296);
/// the epilogue tile (128 x 136 BF16 = 34,816) aliases them after the last MMA read.
pub const SHARED_BYTES_T128: u32 = PREFILL_T128;
const _: () = assert!(SHARED_BYTES_T128 == 3 * staging::stage_bytes(128)
    && 128 * 136 * 2 <= SHARED_BYTES_T128 && SHARED_BYTES_T128 <= 99 * 1024);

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
macro_rules! fuse {
    ($acc:ident, $epilogue:ident, $rm:ident, $cn:ident, $r:literal, $c:literal) => {
        // SAFETY: The MMA loop ended with a barrier; each literal tile and lane owns
        // four distinct elements, and rows past m are guarded inside `stage`.
        unsafe { $epilogue.stage([$rm + $r * 16, $cn + $c * 8], $acc[$r][$c]) };
    };
}

/// Mainloop plus residual-add epilogue for one `TOKENS` x 128 CTA tile.
///
/// # Safety
/// The entry contracts of `nvfp4_a4_linear_add_prefill` and its `_t128` form hold:
/// uniform CTA call, admitted K, a `3 * stage_bytes(TOKENS)` shared window.
#[inline(always)]
unsafe fn run<const TOKENS: u32, const ROWS: usize>(
    inputs: staging::Inputs, epilogue: epilogue::Epilogue, [thread, shared]: [u32; 2],
) {
    // SAFETY: Forward the entry's uniform-call, K and shared-window contracts.
    let acc = unsafe { mainloop::<TOKENS, ROWS>(inputs, thread, shared) };
    // CTA-local token and column of this lane's first element.
    let token = token_row::<TOKENS>(thread);
    let column = ((thread / 32) % 2) * 64 + ((thread & 31) & 3) * 2;
    columns!(fuse, acc, epilogue, token, column, 0);
    columns!(fuse, acc, epilogue, token, column, 1);
    if ROWS > 2 {
        columns!(fuse, acc, epilogue, token, column, 2);
        columns!(fuse, acc, epilogue, token, column, 3);
    }
    staging::barrier();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<TOKENS>(thread) };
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
/// `w`/`sw` n*k/2 and n*k/16 bytes (`sw` M128x4 swizzled), in `nvfp4_a4_prefill`'s layouts and alignments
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
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, residual, out,
        shape: [m, n], origin: [inputs.row, inputs.column] };
    // SAFETY: The guards above and the contract cover every `run` requirement.
    unsafe { run::<256, 4>(inputs, epilogue, [thread, shared]) };
}

/// 128-token-tile form of `nvfp4_a4_linear_add_prefill` (NInfer T128R128): identical
/// arguments, arithmetic and per-element results; only the CTA/warp partition differs
/// (four warps along tokens x two along columns, each 32 tokens x 64 columns).
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/128), 1]`, block `[256,1,1]`, dynamic shared
/// 55,296 bytes (`SHARED_BYTES_T128`) with the function's dynamic shared limit raised
/// before launch. Guards and operand contracts are those of
/// `nvfp4_a4_linear_add_prefill`, with `ceil(m/128)` token tiles.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t128(
    a: *const u8, w: *const u8, sa: *const u8, sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
) {
    let (thread, tile_n, tile_m, shared) = staging::coordinates();
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 384
        || tile_n * 128 >= n || tile_m * 128 >= m {
        return;
    }
    let inputs = staging::Inputs { a, w, sa, sw, m, k,
        row: tile_m * 128, column: tile_n * 128 };
    let epilogue = epilogue::Epilogue { shared, factor: global_factor, residual, out,
        shape: [m, n], origin: [inputs.row, inputs.column] };
    // SAFETY: The guards above and the contract cover every `run` requirement.
    unsafe { run::<128, 2>(inputs, epilogue, [thread, shared]) };
}
