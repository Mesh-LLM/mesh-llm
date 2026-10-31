// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' RMSNorm implementation at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/kernel/rmsnorm.cuh (`rmsnorm_cta_bf16x2_kernel`).
// Modification notice: Rust NVPTX port of the launch structure only (one 512-thread CTA
// per row, bf16x2 loads held in registers with the weight prefetched in the same pass,
// warp butterfly reduction then one cross-warp step, single BF16 write per output).
// The per-element arithmetic is this crate's legacy `residual_norm_bf16` /
// `embedding_norm_bf16` arithmetic (`add.rn`/`mul.rn`/`div.rn`/`sqrt.rn`, epsilon added
// to the mean, BF16 RNE at the same points), not NInfer's `rsqrtf` epilogue. The FP32
// `unrounded` output is not written. Only the sum-of-squares reduction order differs
// from legacy, so normalized outputs are not guaranteed bit-identical.

use super::embedding_norm::{
    decode_bf16, encode_bf16_rne, fp32_add_rn, fp32_multiply_rn, inverse_rms_rn, load_partial,
    reduction_barrier, store_partial, thread_and_row,
};
use core::arch::asm;

const BLOCK_THREADS: u32 = 512;
const WARPS: u32 = BLOCK_THREADS / 32;
/// bf16x2 words held per thread; admitted widths are even and 2..=512 * 2 * 6 (6144).
/// Qwen 27B hidden 5120 uses exactly 5 slots on every thread.
const PAIRS_PER_THREAD: usize = 6;

#[inline(always)]
fn residual_partials_base() -> u32 {
    let base: u32;
    // SAFETY: Declares this CTA's 16-slot FP32 per-warp array under a module-unique name
    // and returns its shared address. Called once per kernel; no memory is accessed.
    unsafe {
        asm!(
            ".shared .align 4 .b8 residual_norm_v2_partials[64];",
            "mov.u32 {base}, residual_norm_v2_partials;",
            base = out(reg32) base,
            options(nostack),
        )
    };
    base
}

#[inline(always)]
fn embedding_partials_base() -> u32 {
    let base: u32;
    // SAFETY: Declares this CTA's 16-slot FP32 per-warp array under a module-unique name
    // and returns its shared address. Called once per kernel; no memory is accessed.
    unsafe {
        asm!(
            ".shared .align 4 .b8 embedding_norm_v2_partials[64];",
            "mov.u32 {base}, embedding_norm_v2_partials;",
            base = out(reg32) base,
            options(nostack),
        )
    };
    base
}

/// Full-warp butterfly sum. IEEE addition is commutative, so every lane ends with the
/// same bits (lane `i` and lane `i ^ offset` add the same two operands at every step).
#[inline(always)]
pub(super) fn warp_butterfly_sum(mut value: f32) -> f32 {
    let mut offset = 16_u32;
    while offset > 0 {
        let other: f32;
        // SAFETY: Every lane of every warp reaches this shuffle unconditionally with the
        // full member mask; it reads only registers.
        unsafe {
            asm!(
                "shfl.sync.bfly.b32 {other}, {value}, {offset}, 31, -1;",
                other = out(reg32) other,
                value = in(reg32) value,
                offset = in(reg32) offset,
                options(nomem, nostack),
            )
        };
        value = fp32_add_rn(value, other);
        offset /= 2;
    }
    value
}

/// Block sum: butterfly within each warp, lane 0 publishes its warp total, one barrier,
/// then every thread adds the 16 warp totals in ascending warp order. All threads get
/// the same bits. `base` must address a 16-slot shared array used by nothing else.
#[inline(always)]
fn block_sum(partial: f32, base: u32, thread: u32) -> f32 {
    let warp_total = warp_butterfly_sum(partial);
    if thread % 32 == 0 {
        store_partial(base, thread / 32, warp_total);
    }
    reduction_barrier();
    let mut total = load_partial(base, 0);
    let mut warp = 1;
    while warp < WARPS {
        total = fp32_add_rn(total, load_partial(base, warp));
        warp += 1;
    }
    total
}

#[inline(always)]
pub(super) fn low(word: u32) -> f32 {
    decode_bf16(word as u16)
}

#[inline(always)]
pub(super) fn high(word: u32) -> f32 {
    decode_bf16((word >> 16) as u16)
}

#[inline(always)]
pub(super) fn pack(low_bits: u16, high_bits: u16) -> u32 {
    low_bits as u32 | (high_bits as u32) << 16
}

#[inline(always)]
pub(super) fn add_square(partial: f32, value: f32) -> f32 {
    fp32_add_rn(partial, fp32_multiply_rn(value, value))
}

/// Legacy epilogue: `bf16((value * factor) * (1 + weight))`, each step `.rn` FP32.
#[inline(always)]
fn normalize(value: f32, weight: f32, factor: f32) -> u16 {
    let normalized_value = fp32_multiply_rn(value, factor);
    let centered_weight = fp32_add_rn(1.0_f32, weight);
    encode_bf16_rne(fp32_multiply_rn(normalized_value, centered_weight))
}

#[inline(always)]
pub(super) fn normalize_pair(word: u32, weight: u32, factor: f32) -> u32 {
    pack(
        normalize(low(word), low(weight), factor),
        normalize(high(word), high(weight), factor),
    )
}

/// Single-pass `residual_norm_bf16`: same `sum` and `normalized` contract, no `unrounded`.
///
/// Each element's `residual + branch` is added in FP32 and rounded to BF16 exactly as in
/// legacy; `sum` is therefore bit-identical to legacy. Squares of the rounded sums are
/// accumulated per thread (pair slots ascending, low element before high), then reduced
/// by `block_sum`. `normalized` uses the legacy epilogue with the resulting factor.
///
/// # Safety
/// Launch exactly `grid = [rows, 1, 1]` and `block = [512, 1, 1]`. `width` must be even
/// and 2..=6144; `epsilon` must be positive and finite. `residual`, `branch`, `weight`,
/// `sum` and `normalized` must be 4-byte aligned. `residual` and `branch` must each
/// cover `rows * width` readable BF16 values, `weight` `width` readable values, and
/// `sum` and `normalized` `rows * width` writable values. `unrounded` is ignored and
/// may be any value. Pointers must be mutually disjoint and live until completion;
/// index arithmetic must fit `usize`. The host validates finite inputs.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn residual_norm_bf16_v2(
    residual: *const u16,
    branch: *const u16,
    weight: *const u16,
    sum: *mut u16,
    normalized: *mut u16,
    _unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    crate::grid_dependency::wait();
    let shared = residual_partials_base();
    let (thread, row) = thread_and_row();
    let pairs = width / 2;
    let row_start = row as usize * pairs as usize;
    let (residual, branch, weight) = (
        residual.cast::<u32>(),
        branch.cast::<u32>(),
        weight.cast::<u32>(),
    );
    let (sum, normalized) = (sum.cast::<u32>(), normalized.cast::<u32>());

    // All loads first, weight included, so up to 18 requests per thread are in flight.
    let mut residual_words = [0_u32; PAIRS_PER_THREAD];
    let mut branch_words = [0_u32; PAIRS_PER_THREAD];
    let mut weight_words = [0_u32; PAIRS_PER_THREAD];
    let mut slot = 0;
    while slot < PAIRS_PER_THREAD {
        let pair = thread + BLOCK_THREADS * slot as u32;
        if pair < pairs {
            let index = row_start + pair as usize;
            // SAFETY: Even width, 4-byte alignment and the row grid keep every bf16x2
            // word inside the validated `[rows, width]` inputs and `[width]` weight.
            unsafe {
                residual_words[slot] = *residual.add(index);
                branch_words[slot] = *branch.add(index);
                weight_words[slot] = *weight.add(pair as usize);
            }
        }
        slot += 1;
    }

    let mut sum_words = [0_u32; PAIRS_PER_THREAD];
    let mut partial = 0.0_f32;
    slot = 0;
    while slot < PAIRS_PER_THREAD {
        let pair = thread + BLOCK_THREADS * slot as u32;
        if pair < pairs {
            let (r, b) = (residual_words[slot], branch_words[slot]);
            let low_bits = encode_bf16_rne(fp32_add_rn(low(r), low(b)));
            let high_bits = encode_bf16_rne(fp32_add_rn(high(r), high(b)));
            let word = pack(low_bits, high_bits);
            sum_words[slot] = word;
            // SAFETY: This CTA owns the row and this thread owns the distinct pair.
            unsafe { sum.add(row_start + pair as usize).write(word) };
            partial = add_square(add_square(partial, low(word)), high(word));
        }
        slot += 1;
    }

    let factor = inverse_rms_rn(block_sum(partial, shared, thread), width, epsilon);
    slot = 0;
    while slot < PAIRS_PER_THREAD {
        let pair = thread + BLOCK_THREADS * slot as u32;
        if pair < pairs {
            let word = normalize_pair(sum_words[slot], weight_words[slot], factor);
            // SAFETY: This CTA owns the row and this thread owns the distinct pair.
            unsafe { normalized.add(row_start + pair as usize).write(word) };
        }
        slot += 1;
    }
    crate::grid_dependency::launch_dependents();
}

/// Single-pass `embedding_norm_bf16`: same `residual` and `normalized` contract, no
/// `unrounded`.
///
/// Gathers the token's BF16 row as bf16x2 words, copies the exact bits to `residual`,
/// accumulates squares per thread (pair slots ascending, low before high), reduces with
/// `block_sum`, and writes `normalized` with the legacy epilogue. `residual` is
/// bit-identical to legacy.
///
/// # Safety
/// `embedding_norm_bf16`'s contract applies (validated token IDs, table/weight extents,
/// disjoint live pointers, and the single permitted alias `table == residual` with
/// identity token IDs), with these changes: launch `block = [512, 1, 1]`; `width` must
/// be even and 2..=6144; `table`, `weight`, `residual` and `normalized` must be 4-byte
/// aligned; `unrounded` is ignored. The alias stays safe because every thread loads all
/// of its table words before writing any residual word, and writes back the same bits.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embedding_norm_bf16_v2(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    _unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    crate::grid_dependency::wait();
    let shared = embedding_partials_base();
    let (thread, row) = thread_and_row();
    let pairs = width / 2;
    let output_start = row as usize * pairs as usize;
    // SAFETY: The launch contract provides one valid token index for each grid row.
    let token = unsafe { *tokens.add(row as usize) };
    let table_start = token as usize * pairs as usize;
    let (table, weight) = (table.cast::<u32>(), weight.cast::<u32>());
    let (residual, normalized) = (residual.cast::<u32>(), normalized.cast::<u32>());

    let mut table_words = [0_u32; PAIRS_PER_THREAD];
    let mut weight_words = [0_u32; PAIRS_PER_THREAD];
    let mut slot = 0;
    while slot < PAIRS_PER_THREAD {
        let pair = thread + BLOCK_THREADS * slot as u32;
        if pair < pairs {
            // SAFETY: The validated token, even width and 4-byte alignment keep both
            // bf16x2 words inside the table row and the weight vector.
            unsafe {
                table_words[slot] = *table.add(table_start + pair as usize);
                weight_words[slot] = *weight.add(pair as usize);
            }
        }
        slot += 1;
    }

    let mut partial = 0.0_f32;
    slot = 0;
    while slot < PAIRS_PER_THREAD {
        let pair = thread + BLOCK_THREADS * slot as u32;
        if pair < pairs {
            let word = table_words[slot];
            // SAFETY: This CTA owns the output row and this thread the distinct pair;
            // under the identity alias the same bits already loaded are written back.
            unsafe { residual.add(output_start + pair as usize).write(word) };
            partial = add_square(add_square(partial, low(word)), high(word));
        }
        slot += 1;
    }

    let factor = inverse_rms_rn(block_sum(partial, shared, thread), width, epsilon);
    slot = 0;
    while slot < PAIRS_PER_THREAD {
        let pair = thread + BLOCK_THREADS * slot as u32;
        if pair < pairs {
            let word = normalize_pair(table_words[slot], weight_words[slot], factor);
            // SAFETY: This CTA owns the output row and this thread the distinct pair.
            unsafe { normalized.add(output_start + pair as usize).write(word) };
        }
        slot += 1;
    }
    crate::grid_dependency::launch_dependents();
}
