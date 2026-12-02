//! Literal-index, register-resident exact width-5120 norms for native MTP rows.
use super::attention_prompt_pipelined::unroll;
use super::embedding_norm::{
    decode_bf16, encode_bf16_rne, fp32_add_rn, fp32_multiply_rn, inverse_rms_rn, load_partial,
    reduction_barrier, store_partial, thread_and_row,
};
use super::fp8_a16_decode::warp_reduce_sum;
use core::arch::asm;

/// Preserve the scalar kernel's lane assignment, sum order and rounded operations.
///
/// # Safety
/// Same six-pointer ABI and disjoint extents as residual_norm_bf16; width exactly
/// 5120, grid [rows,1,1], block [256,1,1]. Every input is finite and every output
/// covers rows*5120 elements. All owners survive completion on the same stream.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_residual_norm_wide(
    residual: *const u16,
    branch: *const u16,
    weight: *const u16,
    sum: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: This entry always requires full output planes.
    unsafe {
        residual_norm::<false>(
            residual, branch, weight, sum, normalized, unrounded, width, epsilon,
        )
    };
}

/// Same launch as `mtp_residual_norm_wide`; the unrounded plane may be null.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_small_residual_norm(
    residual: *const u16,
    branch: *const u16,
    weight: *const u16,
    sum: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: The shared implementation guards its optional store.
    unsafe {
        residual_norm::<true>(
            residual, branch, weight, sum, normalized, unrounded, width, epsilon,
        )
    };
}

#[inline(always)]
unsafe fn residual_norm<const OPTIONAL: bool>(
    residual: *const u16,
    branch: *const u16,
    weight: *const u16,
    sum: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    crate::grid_dependency::wait();
    if width != 5120 {
        return;
    }
    let (thread, row) = thread_and_row();
    let base: u32;
    // SAFETY: One aligned 256-word shared allocation per CTA.
    unsafe {
        asm!(".shared .align 4 .b8 mtp_norm_partials[1024];",
        "mov.u32 {base}, mtp_norm_partials;", base=out(reg32)base, options(nostack));
    }
    let mut left = [0_u16; 20];
    let mut right = [0_u16; 20];
    let mut weights = [0_u16; 20];
    let mut values = [0_u16; 20];
    unroll!(slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
        let column = thread as usize + slot * 256;
        let index = row as usize * 5120 + column;
        // SAFETY: Each thread owns twenty distinct validated columns.
        unsafe {
            left[slot] = residual.add(index).read();
            right[slot] = branch.add(index).read();
            weights[slot] = weight.add(column).read();
        }
    });
    let mut partial = 0.0_f32;
    unroll!(slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
        let value = encode_bf16_rne(fp32_add_rn(
            decode_bf16(left[slot]),
            decode_bf16(right[slot]),
        ));
        values[slot] = value;
        let decoded = decode_bf16(value);
        partial = fp32_add_rn(partial, fp32_multiply_rn(decoded, decoded));
    });
    store_partial(base, thread, partial);
    reduction_barrier();
    for stride in [128, 64, 32] {
        if thread < stride {
            store_partial(
                base,
                thread,
                fp32_add_rn(
                    load_partial(base, thread),
                    load_partial(base, thread + stride),
                ),
            );
        }
        reduction_barrier();
    }
    let total = warp_reduce_sum(load_partial(base, thread % 32));
    if thread == 0 {
        store_partial(base, 32, total);
    }
    reduction_barrier();
    let factor = inverse_rms_rn(load_partial(base, 32), width, epsilon);
    unroll!(slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
        let index = row as usize * 5120 + thread as usize + slot * 256;
        let output = fp32_multiply_rn(
            fp32_multiply_rn(decode_bf16(values[slot]), factor),
            fp32_add_rn(1.0, decode_bf16(weights[slot])),
        );
        // SAFETY: Each CTA/thread owns its output row/columns; inputs were loaded before stores.
        unsafe {
            sum.add(index).write(values[slot]);
            normalized.add(index).write(encode_bf16_rne(output));
            if !OPTIONAL || !unrounded.is_null() {
                unrounded.add(index).write(output);
            }
        }
    });
    crate::grid_dependency::launch_dependents();
}

#[inline(always)]
fn mtp_partials_base() -> u32 {
    let base: u32;
    // SAFETY: One aligned 256-word shared array per embedding CTA.
    unsafe {
        asm!(".shared .align 4 .b8 mtp_embedding_partials[1024];", "mov.u32 {base}, mtp_embedding_partials;", base=out(reg32)base, options(nostack));
    }
    base
}
/// Same outputs as `embedding_norm_bf16`, specialized to width 5120.
///
/// # Safety
/// All of `embedding_norm_bf16`'s launch contract applies unchanged (`grid = [rows, 1, 1]`,
/// `block = [256, 1, 1]`, validated token IDs, extents, alignment, liveness, and the single
/// permitted alias `table == residual` with identity token IDs). In addition `width` must
/// be exactly 5120. The alias stays safe here because every thread loads all of its table
/// elements before it writes any residual element, and it writes back the same bits.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_embedding_norm_wide(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: This entry always requires full output planes.
    unsafe {
        embedding_norm::<false>(
            table, tokens, weight, residual, normalized, unrounded, width, epsilon,
        )
    };
}

/// Same launch as `mtp_embedding_norm_wide`; residual and unrounded may be null.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mtp_small_embedding_norm(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    // SAFETY: The shared implementation guards both optional stores.
    unsafe {
        embedding_norm::<true>(
            table, tokens, weight, residual, normalized, unrounded, width, epsilon,
        )
    };
}

#[inline(always)]
unsafe fn embedding_norm<const OPTIONAL: bool>(
    table: *const u16,
    tokens: *const u32,
    weight: *const u16,
    residual: *mut u16,
    normalized: *mut u16,
    unrounded: *mut f32,
    width: u32,
    epsilon: f32,
) {
    crate::grid_dependency::wait();
    if width != 5120 {
        return;
    }
    let shared = mtp_partials_base();
    let (thread, row) = thread_and_row();
    let width_usize = width as usize;
    let output_row_start = row as usize * width_usize;
    // SAFETY: The launch contract provides one valid token index for each grid row.
    let token = unsafe { *tokens.add(row as usize) };
    let table_row_start = token as usize * width_usize;

    // Literal slot indices expose forty independent input/weight loads to register allocation.
    let mut embedding = [0_u16; 20];
    let mut weights = [0_u16; 20];
    unroll!(slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
        let column = thread + 256 * slot as u32;
        if column < width {
            // SAFETY: The host-validated token and width keep both indices in bounds.
            unsafe {
                embedding[slot] = *table.add(table_row_start + column as usize);
                weights[slot] = *weight.add(column as usize);
            }
        }
    });

    // Ascending `slot` is ascending column for this thread: the legacy accumulation order.
    let mut partial = 0.0_f32;
    unroll!(slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
        let column = thread + 256 * slot as u32;
        if column < width {
            // SAFETY: Each CTA owns its row, and threads write distinct residual columns.
            if !OPTIONAL || !residual.is_null() {
                unsafe { residual.add(output_row_start + column as usize).write(embedding[slot]) };
            }
            let decoded = decode_bf16(embedding[slot]);
            partial = fp32_add_rn(partial, fp32_multiply_rn(decoded, decoded));
        }
    });
    store_partial(shared, thread, partial);
    reduction_barrier();

    // Identical tree to `embedding_norm_bf16`: strides 128, 64, 32 in shared memory,
    // then the full-mask shuffle tail over slots 0..32 in every warp (no branch around
    // the last barrier), with warp 0's total published in `32`.
    let mut stride = 256 / 2;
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
        store_partial(shared, 32, total);
    }
    reduction_barrier();

    let factor = inverse_rms_rn(load_partial(shared, 32), width, epsilon);
    unroll!(slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
        let column = thread + 256 * slot as u32;
        if column < width {
            let output_index = output_row_start + column as usize;
            let normalized_value = fp32_multiply_rn(decode_bf16(embedding[slot]), factor);
            let centered_weight = fp32_add_rn(1.0_f32, decode_bf16(weights[slot]));
            let output_value = fp32_multiply_rn(normalized_value, centered_weight);
            // SAFETY: Each CTA owns its output row and each thread writes distinct columns.
            unsafe {
                if !OPTIONAL || !unrounded.is_null() {
                    unrounded.add(output_index).write(output_value);
                }
                normalized
                    .add(output_index)
                    .write(encode_bf16_rne(output_value));
            }
        }
    });
    crate::grid_dependency::launch_dependents();
}
