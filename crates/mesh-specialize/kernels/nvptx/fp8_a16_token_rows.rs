// SPDX-License-Identifier: Apache-2.0
//! Inactive candidate: independent token CTAs with ordinary FP8 A16 arithmetic.
use super::fp8_a16_decode::{mainloop, store_projection, warp_rows};
use core::arch::asm;

/// Lift ordinary `fp8_a16_decode` without changing its K traversal or epilogue.
///
/// # Safety
/// Launch `[ceil(n/16), tokens, 1]` with `[256, 1, 1]`, zero shared bytes,
/// `1 <= tokens <= 5`, nonzero N and K, K divisible by 256. Input is dense
/// `[tokens,K]` BF16, weights `[N,K]` finite E4M3FN, scales `[N]` finite BF16.
/// Outputs are dense `[tokens,N]` BF16 and FP32. Input is 16-byte aligned,
/// weights 8-byte aligned, other pointers element-aligned, all disjoint and
/// live until completion. Extra grid.y CTAs return before accessing memory.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_token_rows(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
) {
    let token: u32;
    // SAFETY: Register-only read of this CTA's token coordinate.
    unsafe {
        asm!("mov.u32 {token}, %ctaid.y;", token = out(reg32) token,
            options(pure, nomem, nostack));
    }
    if token >= tokens {
        return;
    }
    let Some(warp) = warp_rows(n) else {
        return;
    };
    // SAFETY: Each token selects an aligned input row and disjoint output rows;
    // the ordinary mainloop retains its clamped channel-tail reads and guards.
    unsafe {
        let acc = mainloop(input.add(token as usize * k as usize), weight, &warp, k);
        store_projection(
            &warp,
            acc,
            weight_scale,
            out.add(token as usize * n as usize),
            unrounded.add(token as usize * n as usize),
        );
    }
}
