// Register-resident variant of `embedding_norm_bf16` (embedding_norm.rs) for decode and
// short verify forwards, where the grid has one to eight CTAs and every launch is bound by
// the latency of one thread's serial column loop. Each thread issues all of its table and
// weight loads before the first FP operation and keeps them in registers, so the second
// pass rereads neither the table nor the weight. The column-to-thread assignment
// (`thread + 256 * k`), the per-thread accumulation order (ascending `k`), the shared
// tree (strides 128, 64, 32), the warp-0 shuffle tail and every rounded FP32 operation
// are the functions of `embedding_norm.rs`, reused through crate paths, so outputs are
// bit-identical to `embedding_norm_bf16` for every admitted width.
use super::embedding_norm::{
    decode_bf16, encode_bf16_rne, fp32_add_rn, fp32_multiply_rn, inverse_rms_rn, load_partial,
    reduction_barrier, store_partial, thread_and_row,
};
use super::fp8_a16_decode::warp_reduce_sum;
use core::arch::asm;

const BLOCK_THREADS: u32 = 256;
const TOTAL_SLOT: u32 = 32;
/// Columns held per thread; admitted widths are 1..=256 * 24 (6144). Qwen 27B uses 20.
const COLUMNS_PER_THREAD: usize = 24;

#[inline(always)]
fn wide_partials_base() -> u32 {
    let base: u32;
    // SAFETY: Declares this CTA's 256-slot FP32 partial array under a name unique in the
    // module and returns its shared address. No memory is read or written here.
    unsafe {
        asm!(
            ".shared .align 4 .b8 embedding_norm_wide_partials[1024];",
            "mov.u32 {base}, embedding_norm_wide_partials;",
            base = out(reg32) base,
            options(nostack),
        )
    };
    base
}

/// Same contract and outputs as `embedding_norm_bf16`, restricted to `width <= 6144`.
///
/// # Safety
/// All of `embedding_norm_bf16`'s launch contract applies unchanged (`grid = [rows, 1, 1]`,
/// `block = [256, 1, 1]`, validated token IDs, extents, alignment, liveness, and the single
/// permitted alias `table == residual` with identity token IDs). In addition `width` must
/// be 1..=6144. The alias stays safe here because every thread loads all of its table
/// elements before it writes any residual element, and it writes back the same bits.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embedding_norm_bf16_wide(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    let shared = wide_partials_base();
    let (thread, row) = thread_and_row();
    let width_usize = width as usize;
    let output_row_start = row as usize * width_usize;
    // SAFETY: The launch contract provides one valid token index for each grid row.
    let token = unsafe { *tokens.add(row as usize) };
    let table_row_start = token as usize * width_usize;

    // All loads first: independent addresses let the SM keep up to 48 requests in flight.
    let mut embedding = [0_u16; COLUMNS_PER_THREAD];
    let mut weights = [0_u16; COLUMNS_PER_THREAD];
    let mut slot = 0;
    while slot < COLUMNS_PER_THREAD {
        let column = thread + BLOCK_THREADS * slot as u32;
        if column < width {
            // SAFETY: The host-validated token and width keep both indices in bounds.
            unsafe {
                embedding[slot] = *table.add(table_row_start + column as usize);
                weights[slot] = *weight.add(column as usize);
            }
        }
        slot += 1;
    }

    // Ascending `slot` is ascending column for this thread: the legacy accumulation order.
    let mut partial = 0.0_f32;
    slot = 0;
    while slot < COLUMNS_PER_THREAD {
        let column = thread + BLOCK_THREADS * slot as u32;
        if column < width {
            // SAFETY: Each CTA owns its row, and threads write distinct residual columns.
            unsafe {
                residual
                    .add(output_row_start + column as usize)
                    .write(embedding[slot])
            };
            let decoded = decode_bf16(embedding[slot]);
            partial = fp32_add_rn(partial, fp32_multiply_rn(decoded, decoded));
        }
        slot += 1;
    }
    store_partial(shared, thread, partial);
    reduction_barrier();

    // Identical tree to `embedding_norm_bf16`: strides 128, 64, 32 in shared memory,
    // then the full-mask shuffle tail over slots 0..32 in every warp (no branch around
    // the last barrier), with warp 0's total published in `TOTAL_SLOT`.
    let mut stride = BLOCK_THREADS / 2;
    while stride >= 32 {
        if thread < stride {
            let left = load_partial(shared, thread);
            let right = load_partial(shared, thread + stride);
            store_partial(shared, thread, fp32_add_rn(left, right));
        }
        reduction_barrier();
        stride /= 2;
    }
    let total = warp_reduce_sum(load_partial(shared, thread % 32));
    if thread == 0 {
        store_partial(shared, TOTAL_SLOT, total);
    }
    reduction_barrier();

    let factor = inverse_rms_rn(load_partial(shared, TOTAL_SLOT), width, epsilon);
    slot = 0;
    while slot < COLUMNS_PER_THREAD {
        let column = thread + BLOCK_THREADS * slot as u32;
        if column < width {
            let output_index = output_row_start + column as usize;
            let normalized_value = fp32_multiply_rn(decode_bf16(embedding[slot]), factor);
            let centered_weight = fp32_add_rn(1.0_f32, decode_bf16(weights[slot]));
            let output_value = fp32_multiply_rn(normalized_value, centered_weight);
            // SAFETY: Each CTA owns its output row and each thread writes distinct columns.
            unsafe {
                unrounded.add(output_index).write(output_value);
                normalized
                    .add(output_index)
                    .write(encode_bf16_rne(output_value));
            }
        }
        slot += 1;
    }
}
