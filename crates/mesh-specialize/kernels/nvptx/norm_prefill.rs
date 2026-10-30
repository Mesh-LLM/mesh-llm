// Prefill-only RMSNorm entries for the 5120-wide hidden rows
// (`MESH_SPECIALIZE_PREFILL_RESIDUAL_NORM=on`).
//
// Design reference (structure only, no source copied): NInfer's `rmsnorm_cta_bf16x2_kernel`
// at D=5120 runs 256 threads per row with ten bf16x2 words per thread, loads x and the weight
// in one pass and reduces with one cross-warp step. These entries use the same 256-thread,
// ten-word row geometry but keep this crate's `norm_v2` arithmetic bit for bit: a thread
// owns two "virtual" 512-thread lanes (`thread` and `thread + 256`), accumulates each lane's
// five pair slots in the v2 order, runs the v2 warp butterfly per virtual warp, publishes
// 16 warp totals, and every thread adds them in ascending warp order. The only
// differences from `norm_v2` are the thread count, the compile-time width, and an optional
// elided residual copy (`embedding_norm_bf16_prefill`, null `residual`).

use super::embedding_norm::{
    encode_bf16_rne, fp32_add_rn, inverse_rms_rn, load_partial, reduction_barrier, store_partial,
    thread_and_row,
};
use super::norm_v2::{add_square, high, low, normalize_pair, pack, warp_butterfly_sum};
use super::prefill_small_ops::unroll;
use core::arch::asm;

const HALF_STRIDE: usize = 256;
const SLOT_STRIDE: usize = 512;
const PAIRS: usize = 2560;
const WARPS_PER_HALF: u32 = 8;
const WARPS: u32 = 16;

#[inline(always)]
fn residual_partials_base() -> u32 {
    let base: u32;
    // SAFETY: Declares this CTA's 16-slot FP32 per-warp array under a module-unique name
    // and returns its shared address. Called once per kernel; no memory is accessed.
    unsafe {
        asm!(
            ".shared .align 4 .b8 prefill_residual_norm_partials[64];",
            "mov.u32 {base}, prefill_residual_norm_partials;",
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
            ".shared .align 4 .b8 prefill_embedding_norm_partials[64];",
            "mov.u32 {base}, prefill_embedding_norm_partials;",
            base = out(reg32) base,
            options(nostack),
        )
    };
    base
}

/// The v2 block sum for 512 virtual threads: warp `w` of the lower half is virtual warp
/// `w`, of the upper half virtual warp `w + 8`. Totals are added in ascending warp order.
#[inline(always)]
pub(super) fn block_sum_halves(partials: [f32; 2], base: u32, thread: u32) -> f32 {
    let lower = warp_butterfly_sum(partials[0]);
    let upper = warp_butterfly_sum(partials[1]);
    if thread % 32 == 0 {
        store_partial(base, thread / 32, lower);
        store_partial(base, thread / 32 + WARPS_PER_HALF, upper);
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

/// Pair index of `slot` in virtual half `half` for `thread`.
#[inline(always)]
pub(super) fn pair_of(thread: u32, half: usize, slot: usize) -> usize {
    thread as usize + half * HALF_STRIDE + slot * SLOT_STRIDE
}

/// Prefill `residual_norm_bf16_v2` for width 5120: same ABI and result bits, 256 threads.
///
/// # Safety
/// Launch exactly `grid = [rows, 1, 1]` and `block = [256, 1, 1]`. `width` must be 5120 and
/// `epsilon` positive and finite. `residual`, `branch`, `weight`, `sum` and `normalized` must
/// be 4-byte aligned; `residual` and `branch` cover `rows * 5120` readable BF16 values,
/// `weight` 5120, `sum` and `normalized` `rows * 5120` writable values, all mutually
/// disjoint and live until completion. `_unrounded` is ignored.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn residual_norm_bf16_prefill(
    residual: *const u16,
    branch: *const u16,
    weight: *const u16,
    sum: *mut u16,
    normalized: *mut u16,
    _unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: The entry's launch contract is the common body's contract.
    unsafe {
        residual_body::<false>(
            residual, branch, weight, sum, normalized, _unrounded, width, epsilon,
        )
    };
}

#[inline(always)]
pub(super) unsafe fn residual_body<const RSQRT: bool>(
    residual: *const u16,
    branch: *const u16,
    weight: *const u16,
    sum: *mut u16,
    normalized: *mut u16,
    _unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    let shared = residual_partials_base();
    let (thread, row) = thread_and_row();
    let row_start = row as usize * PAIRS;
    let (residual, branch, weight) = (
        residual.cast::<u32>(),
        branch.cast::<u32>(),
        weight.cast::<u32>(),
    );
    let (sum, normalized) = (sum.cast::<u32>(), normalized.cast::<u32>());

    let mut residual_words = [[0_u32; 5]; 2];
    let mut branch_words = [[0_u32; 5]; 2];
    let mut weight_words = [[0_u32; 5]; 2];
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let pair = pair_of(thread, half, slot);
            // SAFETY: Width 5120 and the row grid keep every bf16x2 word inside the
            // validated `[rows, 5120]` inputs and the `[5120]` weight.
            unsafe {
                residual_words[half][slot] = *residual.add(row_start + pair);
                branch_words[half][slot] = *branch.add(row_start + pair);
                weight_words[half][slot] = *weight.add(pair);
            }
        });
    });

    let mut sum_words = [[0_u32; 5]; 2];
    let mut partials = [0.0_f32; 2];
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let (r, b) = (residual_words[half][slot], branch_words[half][slot]);
            let word = pack(
                encode_bf16_rne(fp32_add_rn(low(r), low(b))),
                encode_bf16_rne(fp32_add_rn(high(r), high(b))),
            );
            sum_words[half][slot] = word;
            // SAFETY: This CTA owns the row and this thread the distinct pair.
            unsafe { sum.add(row_start + pair_of(thread, half, slot)).write(word) };
            partials[half] = add_square(add_square(partials[half], low(word)), high(word));
        });
    });

    let factor = inverse::<RSQRT>(block_sum_halves(partials, shared, thread), width, epsilon);
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let word = normalize_pair(sum_words[half][slot], weight_words[half][slot], factor);
            // SAFETY: This CTA owns the row and this thread the distinct pair.
            unsafe { normalized.add(row_start + pair_of(thread, half, slot)).write(word) };
        });
    });
}

/// Prefill `embedding_norm_bf16_v2` for width 5120: same ABI and result bits, 256 threads.
/// A null `residual` skips the residual copy (a dead slot, or the identity alias of
/// `table`, whose rewrite is a no-op).
///
/// # Safety
/// `embedding_norm_bf16_v2`'s contract applies with `block = [256, 1, 1]`, `width == 5120`,
/// and `residual` either null or valid as there (including the `table == residual`
/// identity alias, which stays safe because every table word is loaded before any
/// residual word is written).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embedding_norm_bf16_prefill(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    _unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: The entry's launch contract is the common body's contract.
    unsafe {
        embedding_body::<false>(
            table, tokens, weight, residual, normalized, _unrounded, width, epsilon,
        )
    };
}

#[inline(always)]
pub(super) unsafe fn embedding_body<const RSQRT: bool>(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    _unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    let shared = embedding_partials_base();
    let (thread, row) = thread_and_row();
    let output_start = row as usize * PAIRS;
    // SAFETY: The launch contract provides one valid token index for each grid row.
    let token = unsafe { *tokens.add(row as usize) };
    let table_start = token as usize * PAIRS;
    let copy_residual = !residual.is_null();
    let (table, weight) = (table.cast::<u32>(), weight.cast::<u32>());
    let (residual, normalized) = (residual.cast::<u32>(), normalized.cast::<u32>());

    let mut table_words = [[0_u32; 5]; 2];
    let mut weight_words = [[0_u32; 5]; 2];
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let pair = pair_of(thread, half, slot);
            // SAFETY: The validated token and width 5120 keep both bf16x2 words inside the
            // table row and the weight vector.
            unsafe {
                table_words[half][slot] = *table.add(table_start + pair);
                weight_words[half][slot] = *weight.add(pair);
            }
        });
    });

    let mut partials = [0.0_f32; 2];
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let word = table_words[half][slot];
            if copy_residual {
                // SAFETY: This CTA owns the output row and this thread the distinct pair;
                // under the identity alias the same bits already loaded are written back.
                unsafe { residual.add(output_start + pair_of(thread, half, slot)).write(word) };
            }
            partials[half] = add_square(add_square(partials[half], low(word)), high(word));
        });
    });

    let factor = inverse::<RSQRT>(block_sum_halves(partials, shared, thread), width, epsilon);
    unroll!(slot in [0, 1, 2, 3, 4] {
        unroll!(half in [0, 1] {
            let word = normalize_pair(table_words[half][slot], weight_words[half][slot], factor);
            // SAFETY: This CTA owns the output row and this thread the distinct pair.
            unsafe { normalized.add(output_start + pair_of(thread, half, slot)).write(word) };
        });
    });
}

#[inline(always)]
fn inverse<const RSQRT: bool>(sum: f32, width: u32, epsilon: f32) -> f32 {
    if RSQRT {
        super::prefill_norm_rsqrt::inverse_rms(sum, width, epsilon)
    } else {
        inverse_rms_rn(sum, width, epsilon)
    }
}
