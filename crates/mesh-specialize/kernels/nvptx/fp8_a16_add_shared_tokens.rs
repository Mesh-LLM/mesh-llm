// SPDX-License-Identifier: Apache-2.0
//! Default-off shared-weight form of `fp8_a16_add_token_rows_k6144` / `_k17408`.
//! Arithmetic attribution and source pin: `fp8_a16_linear_add.rs`.
//!
//! One CTA loads each FP8 weight pack once per rolled two-phase iteration and
//! applies it to up to five independent token chains. Every token runs the M1
//! `mainloop_static` per-phase order (`accumulate_rows` phase 0 then phase 1),
//! the unchanged `chain_total` / `warp_reduce_sum` reduction and the M1 fused
//! `fma.rn(total, scale, residual)` epilogue, so each output equals
//! `fp8_a16_linear_add_decode_k{6144,17408}` run on that token alone.
use super::fp8_a16_decode::{
    ACCUMULATOR_CHAINS, Accumulators, ROWS_PER_WARP, STATIC_VALUES_PER_ITERATION, VALUES_PER_LANE,
    VALUES_PER_PHASE, WarpRows, accumulate_rows, bf16_rn, chain_total, fma_rn,
    load_activation_pairs_ordered, load_codes_ordered, load_scale, opaque_u32, warp_reduce_sum,
    warp_rows,
};
use super::fp8_a16_linear_add::load_bf16;
use core::arch::asm;

const MAX_TOKENS: u32 = 5;
const ZERO: Accumulators = [[0.0; ACCUMULATOR_CHAINS]; ROWS_PER_WARP];

// Named fields only: a runtime-indexed token array is placed in local memory.
#[derive(Clone, Copy)]
struct Tokens {
    t1: Accumulators,
    t2: Accumulators,
    t3: Accumulators,
    t4: Accumulators,
    t5: Accumulators,
}

#[inline(always)]
fn grid_row_is_zero() -> bool {
    let (y, z): (u32, u32);
    // SAFETY: Register-only CTA coordinate reads, no pointer access.
    unsafe {
        asm!("mov.u32 {y}, %ctaid.y;", "mov.u32 {z}, %ctaid.z;",
            y = out(reg32) y, z = out(reg32) z, options(pure, nomem, nostack));
    }
    y == 0 && z == 0
}

/// `mainloop_static::<K>` with each iteration's four code packs loaded once and
/// applied to every active token's own chains in the M1 phase order.
///
/// # Safety
/// Both warp rows are below N (`n % 16 == 0`); `input` covers `tokens` dense
/// 16-byte aligned BF16 rows of K; `weight` covers `warp.n * K` immutable,
/// 8-byte aligned E4M3 codes.
#[inline(always)]
unsafe fn shared_mainloop_static<const K: usize>(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
    tokens: u32,
) -> Tokens {
    const {
        assert!(K > 0 && K.is_multiple_of(STATIC_VALUES_PER_ITERATION));
        assert!(K / STATIC_VALUES_PER_ITERATION <= u32::MAX as usize);
    };
    const PHASE: usize = VALUES_PER_PHASE;
    let lane_value = warp.lane * VALUES_PER_LANE;
    // SAFETY: Row 0 is below N, and lane offsets are below one 256-value phase.
    let (mut codes, mut activations) = unsafe {
        (
            weight.add(warp.rows[0] * K + lane_value),
            input.add(lane_value),
        )
    };
    let mut remaining = opaque_u32((K / STATIC_VALUES_PER_ITERATION) as u32);
    let mut acc = Tokens {
        t1: ZERO,
        t2: ZERO,
        t3: ZERO,
        t4: ZERO,
        t5: ZERO,
    };
    loop {
        // SAFETY: One whole iteration remains below K for every active token row,
        // and row 1 (`codes + K`) is below N.
        unsafe {
            let phase0 = [load_codes_ordered(codes), load_codes_ordered(codes.add(K))];
            let phase1 = [
                load_codes_ordered(codes.add(PHASE)),
                load_codes_ordered(codes.add(K + PHASE)),
            ];
            macro_rules! token {
                ($i:literal, $field:ident) => {
                    if tokens > $i {
                        let row = activations.add($i * K);
                        let pairs0 = load_activation_pairs_ordered(row);
                        let pairs1 = load_activation_pairs_ordered(row.add(PHASE));
                        acc.$field = accumulate_rows(phase0, pairs0, acc.$field);
                        acc.$field = accumulate_rows(phase1, pairs1, acc.$field);
                    }
                };
            }
            token!(0, t1);
            token!(1, t2);
            token!(2, t3);
            token!(3, t4);
            token!(4, t5);
        }
        // The advanced pointers are never dereferenced after the last iteration.
        codes = codes.wrapping_add(STATIC_VALUES_PER_ITERATION);
        activations = activations.wrapping_add(STATIC_VALUES_PER_ITERATION);
        remaining -= 1;
        if remaining == 0 {
            break;
        }
    }
    acc
}

/// `linear_add_static`'s epilogue for one token, with constant row indices.
///
/// # Safety
/// Lane 0 of this warp exclusively owns both rows of this token; `residual` and
/// `out` are this token's rows (exactly equal or disjoint); `weight_scale` covers N.
#[inline(always)]
unsafe fn store_token(
    warp: &WarpRows,
    acc: Accumulators,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
) {
    let first = warp_reduce_sum(chain_total(acc[0]));
    let second = warp_reduce_sum(chain_total(acc[1]));
    if warp.lane != 0 {
        return;
    }
    let [row0, row1] = warp.rows;
    // SAFETY: Both rows are below N; each residual element is read before the
    // (possibly aliased) write of the same element by this same lane.
    unsafe {
        let sum = fma_rn(
            first,
            load_scale(weight_scale.add(row0)),
            load_bf16(residual.add(row0)),
        );
        out.add(row0).write(bf16_rn(sum));
        let sum = fma_rn(
            second,
            load_scale(weight_scale.add(row1)),
            load_bf16(residual.add(row1)),
        );
        out.add(row1).write(bf16_rn(sum));
    }
}

#[inline(always)]
unsafe fn add_shared<const K: usize>(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
) {
    if tokens == 0 || tokens > MAX_TOKENS || !grid_row_is_zero() {
        return;
    }
    let Some(warp) = warp_rows(n) else {
        return;
    };
    // SAFETY: Launch contract: static K, `n % 16 == 0`, dense token planes.
    let acc = unsafe { shared_mainloop_static::<K>(input, weight, &warp, tokens) };
    let n = n as usize;
    macro_rules! finish {
        ($i:literal, $field:ident) => {
            if tokens > $i {
                // SAFETY: Token `$i` owns residual/out row `$i`; guard precedes formation.
                unsafe {
                    store_token(
                        &warp,
                        acc.$field,
                        weight_scale,
                        residual.add($i * n),
                        out.add($i * n),
                    );
                }
            }
        };
    }
    finish!(0, t1);
    finish!(1, t2);
    finish!(2, t3);
    finish!(3, t4);
    finish!(4, t5);
}

/// Shared K=6144 fused residual add, bit-identical per token to
/// `fp8_a16_linear_add_decode_k6144` and `fp8_a16_add_token_rows_k6144`.
///
/// # Safety
/// `fp8_a16_add_token_rows_k6144`'s ABI and contract (K=6144, N%16==0, 1<=T<=5,
/// output may exactly equal residual), except the grid is `[N/16, 1, 1]`.
/// Extra Y/Z CTAs and invalid token counts exit before any memory access.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_add_shared_tokens_k6144(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
    tokens: u32,
) {
    // SAFETY: Forwarded launch contract with K = 6144.
    unsafe { add_shared::<6144>(input, weight, weight_scale, residual, out, n, tokens) }
}

/// Shared K=17408 fused residual add, bit-identical per token to
/// `fp8_a16_linear_add_decode_k17408` and `fp8_a16_add_token_rows_k17408`.
///
/// # Safety
/// As `fp8_a16_add_shared_tokens_k6144` with K = 17408.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_add_shared_tokens_k17408(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    _k: u32,
    tokens: u32,
) {
    // SAFETY: Forwarded launch contract with K = 17408.
    unsafe { add_shared::<17408>(input, weight, weight_scale, residual, out, n, tokens) }
}
