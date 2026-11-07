// SPDX-License-Identifier: Apache-2.0
// Address-only static-K variant. Reuses uniform_address's precomputed lane bases and
// explicit [register + constant] loads, without its next-K64 operand prefetch.
use super::{K, TOKENS, linear_add_epilogue, position, uniform_address};
use crate::nvfp4_a4_prefill::staging;

/// Static K=17408 down projection with folded shared operand addresses. The same stage
/// contents, ascending K64/group MMA order, and shared epilogue as the default r128 entry.
/// Lane-dependent chunk XORs are computed once before the loop; slot, group and scale
/// offsets remain literal asm operands, so LLVM cannot turn them into per-tile ORs.
///
/// # Safety
/// As `super::nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408`: SM120a, 256 threads,
/// grid `[n/128, ceil(m/32), 1]`, dynamic shared `super::SHARED_BYTES`, aligned operands.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408_fold(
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
        // SAFETY: The mainloop issues only admitted K256 tiles into retired slots.
        unsafe { staging::issue_r128(inputs, TOKENS, slot) }
    };
    // SAFETY: Uniform guards and entry contract cover the unchanged staging protocol.
    let [g0, g1, g2, g3] = unsafe { uniform_address::mainloop::<true>(issue, [thread, shared]) };
    let [token, wc] = position(thread);
    let column = wc * 32 + (thread & 3) * 2;
    // SAFETY: Mainloop drained; each group owns distinct elements, with M tails guarded.
    unsafe {
        epilogue.stage([token, column], g0);
        epilogue.stage([token, column + 8], g1);
        epilogue.stage([token, column + 16], g2);
        epilogue.stage([token, column + 24], g3);
    }
    staging::barrier();
    // SAFETY: All staged pairs published; output and residual may alias as in the default.
    unsafe { epilogue.finish::<TOKENS>(thread) };
}
