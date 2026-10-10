// Modification notice: fuses `embedding_norm_bf16` (embedding_norm.rs) with
// `fp8_quantize_bf16` (fp8_quantize.rs) in one kernel. The norm arithmetic, the BF16
// rounding, and the FP8 quantization arithmetic are the functions of those files,
// reused through crate paths; only the CTA scratch array and the row-amax reduction
// are new.
use super::embedding_norm::{
    decode_bf16, encode_bf16_rne, fp32_add_rn, fp32_multiply_rn, inverse_rms_rn, load_partial,
    reduction_barrier, store_partial, thread_and_row,
};
use super::fp8_a16_decode::warp_reduce_sum;
use super::fp8_quantize::{encode_e4m3fn_rne, fp32_abs_max, fp32_div_rn};
use core::arch::asm;

const BLOCK_THREADS: u32 = 256;
const WARP_SLOTS: u32 = 32;
/// Slot (after the 256 tree partials) that carries the sum of squares to every thread.
/// The tree partials are reused for the amax reduction, so the total needs its own slot.
const TOTAL_SLOT: u32 = BLOCK_THREADS;
const FP8_MAX: f32 = 448.0;

#[inline(always)]
fn fused_partials_base() -> u32 {
    let base: u32;
    // SAFETY: Declares this CTA's 257-slot FP32 scratch array (256 tree partials plus
    // `TOTAL_SLOT`) under a name unique in the module and returns its shared address.
    unsafe {
        asm!(
            ".shared .align 4 .b8 embedding_norm_fp8_partials[1028];",
            "mov.u32 {base}, embedding_norm_fp8_partials;",
            base = out(reg32) base,
            options(nostack),
        )
    };
    base
}

/// The FP32 norm output of one element, exactly as `embedding_norm_bf16` computes it.
#[inline(always)]
fn norm_output(embedding_bits: u16, weight_bits: u16, factor: f32) -> f32 {
    let decoded = decode_bf16(embedding_bits);
    let decoded_weight = decode_bf16(weight_bits);
    let normalized_value = fp32_multiply_rn(decoded, factor);
    let centered_weight = fp32_add_rn(1.0_f32, decoded_weight);
    fp32_multiply_rn(normalized_value, centered_weight)
}

/// The FP8 code `fp8_quantize_bf16` assigns to one BF16 element under `scale`.
#[inline(always)]
fn fp8_code(bf16_bits: u16, scale: f32) -> u8 {
    let scaled = fp32_div_rn(decode_bf16(bf16_bits), scale);
    let magnitude = f32::from_bits(scaled.to_bits() & 0x7fff_ffff);
    let sign = ((bf16_bits & 0x8000) >> 8) as u8;
    sign | encode_e4m3fn_rne(magnitude)
}

/// Row amax of the BF16-rounded outputs, delivered to every thread.
///
/// Strides 128, 64 and 32 run through shared memory like `fp8_quantize_bf16`; each
/// thread then folds the 32 surviving slots itself. Max is exact and order
/// independent, so the result equals the full tree, and no barrier sits inside a
/// branch or follows a divergent region.
#[inline(always)]
fn block_amax(shared: u32, thread: u32, partial_max: f32) -> f32 {
    store_partial(shared, thread, partial_max);
    reduction_barrier();
    let mut stride = BLOCK_THREADS / 2;
    while stride >= WARP_SLOTS {
        if thread < stride {
            let left = load_partial(shared, thread);
            let right = load_partial(shared, thread + stride);
            store_partial(shared, thread, fp32_abs_max(left, right));
        }
        reduction_barrier();
        stride /= 2;
    }
    let mut amax = 0.0_f32;
    let mut slot = 0;
    while slot < WARP_SLOTS {
        amax = fp32_abs_max(amax, load_partial(shared, slot));
        slot += 1;
    }
    amax
}

/// Look up BF16 embeddings, apply zero-centered RMSNorm, and quantize each row to FP8.
///
/// Equivalent to `embedding_norm_bf16` followed by `fp8_quantize_bf16` on its
/// `normalized` output: `residual`, `normalized` and `unrounded` are the former's
/// outputs, `codes` and `scales` the latter's. The amax is taken over the BF16-rounded
/// normalized values, the scale is `amax / 448` (one for an all-zero row), and the
/// FP8 quantization arithmetic is `fp8_quantize_bf16`'s. The third pass recomputes
/// each normalized value from `table` and `weight` with the same operations instead
/// of reading `normalized` back.
///
/// # Safety
/// The contract of `embedding_norm_bf16` applies unchanged, and additionally the
/// contract of `fp8_quantize_bf16`: `codes` must cover exactly `rows * width`
/// writable bytes and `scales` exactly `rows` writable FP32 values, both correctly
/// aligned, live until kernel completion, and disjoint from every other pointer.
/// Launch `grid = [rows, 1, 1]` with `rows > 0` and `block = [256, 1, 1]`. The host
/// must reject inputs whose normalized output is non-finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embedding_norm_fp8_bf16(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
    codes: *mut u8,
    scales: *mut f32,
) {
    let shared = fused_partials_base();
    let (thread, row) = thread_and_row();
    let width_usize = width as usize;
    let output_row_start = row as usize * width_usize;

    // SAFETY: The launch contract provides one valid token index for each grid row.
    let token = unsafe { *tokens.add(row as usize) };
    let table_row_start = token as usize * width_usize;

    let mut partial = 0.0_f32;
    let mut column = thread;
    while column < width {
        let table_index = table_row_start + column as usize;
        // SAFETY: The host-validated token and width keep this index inside the table.
        let embedding_bits = unsafe { *table.add(table_index) };
        let decoded = decode_bf16(embedding_bits);
        // SAFETY: Each CTA owns its row, and threads write distinct residual columns.
        unsafe {
            residual
                .add(output_row_start + column as usize)
                .write(embedding_bits)
        };
        let square = fp32_multiply_rn(decoded, decoded);
        partial = fp32_add_rn(partial, square);
        column += BLOCK_THREADS;
    }
    store_partial(shared, thread, partial);
    reduction_barrier();

    // Same tree as `embedding_norm_bf16`: strides 128, 64 and 32 in shared memory, then
    // an unconditional shuffle tail in every warp so no branch surrounds the last tree
    // barrier (LLVM duplicated that `bar.sync` into both arms of such a branch, which
    // synccheck reports as divergent). Warp 0's total goes to its own slot.
    let mut stride = BLOCK_THREADS / 2;
    while stride >= WARP_SLOTS {
        if thread < stride {
            let left = load_partial(shared, thread);
            let right = load_partial(shared, thread + stride);
            store_partial(shared, thread, fp32_add_rn(left, right));
        }
        reduction_barrier();
        stride /= 2;
    }
    let total = warp_reduce_sum(load_partial(shared, thread % WARP_SLOTS));
    if thread == 0 {
        store_partial(shared, TOTAL_SLOT, total);
    }
    reduction_barrier();

    // Every read of the tree slots is behind the barrier above, so the amax pass may
    // overwrite them; `TOTAL_SLOT` is never rewritten.
    let sum_squares = load_partial(shared, TOTAL_SLOT);
    let factor = inverse_rms_rn(sum_squares, width, epsilon);
    let mut partial_max = 0.0_f32;
    column = thread;
    while column < width {
        let table_index = table_row_start + column as usize;
        let output_index = output_row_start + column as usize;
        // SAFETY: Table and weight extents cover each column for every valid token row.
        let (embedding_bits, weight_bits) =
            unsafe { (*table.add(table_index), *weight.add(column as usize)) };
        let output_value = norm_output(embedding_bits, weight_bits, factor);
        let rounded_bits = encode_bf16_rne(output_value);
        // SAFETY: Each CTA owns its output row and each thread writes distinct columns.
        unsafe {
            unrounded.add(output_index).write(output_value);
            normalized.add(output_index).write(rounded_bits);
        }
        let magnitude = f32::from_bits(decode_bf16(rounded_bits).to_bits() & 0x7fff_ffff);
        partial_max = fp32_abs_max(partial_max, magnitude);
        column += BLOCK_THREADS;
    }

    let amax = block_amax(shared, thread, partial_max);
    let raw_scale = fp32_div_rn(amax, FP8_MAX);
    let scale = if raw_scale == 0.0 { 1.0_f32 } else { raw_scale };
    if thread == 0 {
        // SAFETY: CTA row indexes one of the `rows` output scales.
        unsafe { scales.add(row as usize).write(scale) };
    }

    column = thread;
    while column < width {
        let table_index = table_row_start + column as usize;
        // SAFETY: Table and weight extents cover each column for every valid token row.
        let (embedding_bits, weight_bits) =
            unsafe { (*table.add(table_index), *weight.add(column as usize)) };
        let output_value = norm_output(embedding_bits, weight_bits, factor);
        let code = fp8_code(encode_bf16_rne(output_value), scale);
        // SAFETY: CTA rows and thread columns map to distinct output bytes.
        unsafe { codes.add(output_row_start + column as usize).write(code) };
        column += BLOCK_THREADS;
    }
}
