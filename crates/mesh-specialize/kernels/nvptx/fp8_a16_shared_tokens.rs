// SPDX-License-Identifier: Apache-2.0
//! Inactive candidate: one FP8 weight load per phase, shared by up to five tokens.
use super::fp8_a16_decode::{
    ACCUMULATOR_CHAINS, Accumulators, ROWS_PER_WARP, VALUES_PER_LANE, VALUES_PER_PHASE, WarpRows,
    accumulate_rows, bf16_rn, chain_total, load_activation_pairs, load_codes, load_scale, mul_rn,
    warp_reduce_sum, warp_rows,
};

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

/// Same arithmetic as `fp8_a16_token_rows`, with weight codes loaded once per phase.
///
/// Each token keeps its own accumulators and runs the unchanged ordinary
/// `accumulate_rows`, phase order and epilogue, so every row is bit-identical
/// to the per-token kernel; only the duplicated weight loads are removed.
///
/// # Safety
/// Launch `[ceil(n/16), 1, 1]` with `[256, 1, 1]`, zero shared bytes,
/// `1 <= tokens <= 5`, nonzero N and K, K divisible by 256. Input is dense
/// `[tokens,K]` BF16, weights `[N,K]` finite E4M3FN, scales `[N]` finite BF16.
/// Outputs are dense `[tokens,N]` BF16 and FP32. Input is 16-byte aligned,
/// weights 8-byte aligned, other pointers element-aligned, all disjoint and
/// live until completion.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn project(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
) {
    if tokens == 0 || tokens > MAX_TOKENS {
        return;
    }
    let Some(warp) = warp_rows(n) else {
        return;
    };
    let k = k as usize;
    // SAFETY: Rows clamp to the last valid row, so every code load stays in bounds,
    // and each token's activation slice lies inside the dense `[tokens,K]` input.
    let acc = unsafe { shared_mainloop(input, weight, &warp, k, tokens) };
    let n = warp.n;
    // SAFETY: Each token owns a disjoint output row of length N, and the scales
    // and both output planes cover `warp.n` aligned elements.
    unsafe {
        store_token(&warp, acc.t1, weight_scale, out, unrounded);
        if tokens > 1 {
            store_token(&warp, acc.t2, weight_scale, out.add(n), unrounded.add(n));
        }
        if tokens > 2 {
            store_token(
                &warp,
                acc.t3,
                weight_scale,
                out.add(2 * n),
                unrounded.add(2 * n),
            );
        }
        if tokens > 3 {
            store_token(
                &warp,
                acc.t4,
                weight_scale,
                out.add(3 * n),
                unrounded.add(3 * n),
            );
        }
        if tokens > 4 {
            store_token(
                &warp,
                acc.t5,
                weight_scale,
                out.add(4 * n),
                unrounded.add(4 * n),
            );
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_shared_tokens(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
) {
    // SAFETY: Caller meets `project`'s documented launch contract.
    unsafe { project(input, weight, weight_scale, out, unrounded, n, k, tokens) }
}

/// `fp8_a16_shared_tokens` compiled under an 80-register cap for narrow widths.
///
/// # Safety
/// Identical contract to `fp8_a16_shared_tokens`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a16_shared_tokens_r80(
    input: *const u16,
    weight: *const u8,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    n: u32,
    k: u32,
    tokens: u32,
) {
    // SAFETY: Caller meets `project`'s documented launch contract.
    unsafe { project(input, weight, weight_scale, out, unrounded, n, k, tokens) }
}

/// The ordinary phase walk, unrolled by two, with codes shared across tokens.
#[inline(always)]
unsafe fn shared_mainloop(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
    k: usize,
    tokens: u32,
) -> Tokens {
    let last = warp.n - 1;
    let lane_value = warp.lane * VALUES_PER_LANE;
    // SAFETY: Clamped rows are below N, and lane offsets are below one phase.
    let (sources, activations) = unsafe {
        (
            warp.rows
                .map(|row| weight.add(row.min(last) * k + lane_value)),
            input.add(lane_value),
        )
    };
    let phases = k / VALUES_PER_PHASE;
    let mut acc = Tokens {
        t1: ZERO,
        t2: ZERO,
        t3: ZERO,
        t4: ZERO,
        t5: ZERO,
    };
    let mut current = 0;
    while current + 2 <= phases {
        // SAFETY: Both phases end at or below K.
        unsafe {
            acc = shared_phase(
                sources,
                activations,
                k,
                tokens,
                current * VALUES_PER_PHASE,
                acc,
            );
            let next = (current + 1) * VALUES_PER_PHASE;
            acc = shared_phase(sources, activations, k, tokens, next, acc);
        }
        current += 2;
    }
    if current < phases {
        // SAFETY: The final odd phase ends at K.
        let offset = current * VALUES_PER_PHASE;
        acc = unsafe { shared_phase(sources, activations, k, tokens, offset, acc) };
    }
    acc
}

/// One 256-value phase: load both rows' codes once, then accumulate each token.
#[inline(always)]
unsafe fn shared_phase(
    sources: [*const u8; ROWS_PER_WARP],
    activations: *const u16,
    k: usize,
    tokens: u32,
    offset: usize,
    mut acc: Tokens,
) -> Tokens {
    // SAFETY: The caller keeps `offset + 8` within K for each lane-relative
    // pointer, and token `t` reads only its own dense K-length activation row.
    unsafe {
        let codes = [
            load_codes(sources[0].add(offset)),
            load_codes(sources[1].add(offset)),
        ];
        let row = |token: usize| load_activation_pairs(activations.add(token * k + offset));
        acc.t1 = accumulate_rows(codes, row(0), acc.t1);
        if tokens > 1 {
            acc.t2 = accumulate_rows(codes, row(1), acc.t2);
        }
        if tokens > 2 {
            acc.t3 = accumulate_rows(codes, row(2), acc.t3);
        }
        if tokens > 3 {
            acc.t4 = accumulate_rows(codes, row(3), acc.t4);
        }
        if tokens > 4 {
            acc.t5 = accumulate_rows(codes, row(4), acc.t5);
        }
    }
    acc
}

/// The ordinary `store_projection` epilogue, with each row's index written literally.
#[inline(always)]
unsafe fn store_token(
    warp: &WarpRows,
    acc: Accumulators,
    weight_scale: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
) {
    let first = warp_reduce_sum(chain_total(acc[0]));
    let second = warp_reduce_sum(chain_total(acc[1]));
    if warp.lane != 0 {
        return;
    }
    let [row0, row1] = warp.rows;
    // SAFETY: Lane 0 of this warp exclusively owns its in-range rows, and the
    // scales and both output planes cover `warp.n` aligned elements.
    unsafe {
        if row0 < warp.n {
            let scaled = mul_rn(first, load_scale(weight_scale.add(row0)));
            unrounded.add(row0).write(scaled);
            out.add(row0).write(bf16_rn(scaled));
        }
        if row1 < warp.n {
            let scaled = mul_rn(second, load_scale(weight_scale.add(row1)));
            unrounded.add(row1).write(scaled);
            out.add(row1).write(bf16_rn(scaled));
        }
    }
}
