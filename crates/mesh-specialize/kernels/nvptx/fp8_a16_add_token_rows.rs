// SPDX-License-Identifier: Apache-2.0
//! Inactive token-CTA lift of ordinary fused FP8 residual-add decode.
//! Arithmetic attribution and source pin: `fp8_a16_linear_add.rs`.
use super::fp8_a16_decode::{
    bf16_rn, chain_total, fma_rn, load_scale, mainloop, warp_reduce_sum, warp_rows,
};
use super::fp8_a16_linear_add::{linear_add_static, load_bf16};
use core::arch::asm;

#[inline(always)]
fn token() -> usize {
    let token: u32;
    // SAFETY: Register-only CTA coordinate read, no pointer accesses.
    unsafe {
        asm!("mov.u32 {token}, %ctaid.y;", token = out(reg32) token,
            options(pure, nomem, nostack));
    }
    token as usize
}

/// Ordinary dynamic M1 arithmetic, independently addressed by token CTA.
///
/// # Safety
/// Grid `[ceil(N/16), T, 1]`, block `[256,1,1]`, zero shared bytes;
/// N>0, K>0 divisible by 256, 1<=T<=5. Dense input `[T,K]` BF16 is
/// 16-byte aligned; weights `[N,K]` finite E4M3FN are 8-byte aligned;
/// scales `[N]` and residual `[T,N]` are finite, element-aligned BF16.
/// Output `[T,N]` is writable BF16. Output may exactly equal residual;
/// partial overlap and all other pointer overlap are forbidden. Allocations
/// remain live through completion. Extra token/channel CTAs are permitted.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_add_token_rows(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    k: u32,
    tokens: u32,
) {
    let t = token();
    if t >= tokens as usize {
        return;
    }
    let Some(warp) = warp_rows(n) else {
        return;
    };
    // SAFETY: Dense token planes satisfy the ordinary aligned mainloop contract.
    let acc = unsafe { mainloop(input.add(t * k as usize), weight, &warp, k) };
    for (row, chains) in warp.rows.into_iter().zip(acc) {
        let total = warp_reduce_sum(chain_total(chains));
        if warp.lane == 0 && row < warp.n {
            // SAFETY: One lane owns this token/channel; read precedes aliased write.
            unsafe {
                let scale = load_scale(weight_scale.add(row));
                let sum = fma_rn(total, scale, load_bf16(residual.add(t * n as usize + row)));
                out.add(t * n as usize + row).write(bf16_rn(sum));
            }
        }
    }
}

/// Static K=6144 lift. Same ABI as the dynamic lift; K must equal 6144,
/// N must be divisible by 16. Other safety requirements are identical.
///
/// # Safety
/// Caller supplies the stated static shape and the dynamic entry's allocations.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_add_token_rows_k6144(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
    tokens: u32,
) {
    let t = token();
    if t >= tokens as usize {
        return;
    }
    // SAFETY: Token planes are independent; static shape and alignments are caller-owned.
    unsafe {
        linear_add_static::<6144>(
            input.add(t * 6144),
            weight,
            weight_scale,
            residual.add(t * n as usize),
            out.add(t * n as usize),
            n,
        );
    }
}

/// Static K=17408 lift, with the dynamic entry's ABI and allocation contract.
///
/// # Safety
/// K must equal 17408 and N must be divisible by 16; other requirements as above.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_add_token_rows_k17408(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
    tokens: u32,
) {
    let t = token();
    if t >= tokens as usize {
        return;
    }
    // SAFETY: Token planes are independent; static shape and alignments are caller-owned.
    unsafe {
        linear_add_static::<17408>(
            input.add(t * 17408),
            weight,
            weight_scale,
            residual.add(t * n as usize),
            out.add(t * n as usize),
            n,
        );
    }
}
