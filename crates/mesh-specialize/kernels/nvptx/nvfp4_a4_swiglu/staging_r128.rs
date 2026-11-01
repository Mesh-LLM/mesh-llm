// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer 2c94555b src/ops/linear/kernels/nvfp4/nvfp4_a4_mma.cuh (stage_nvfp4_a4_activation,
// stage_nvfp4_a4_weight with a paired RowPolicy). Modification notice: r128 staging for the fused
// gate/up SwiGLU tile; kept out of `staging.rs` because `nvfp4_a4_small` includes that file too.
use super::staging::{Inputs, weight_row};
use crate::nvfp4_a4_prefill::staging::{
    commit, copy, r128_activation_scale_offset, r128_weight_code_offset, r128_weight_scale_offset,
};
use crate::nvfp4_linear::swizzled_scale_offset;

/// Publish K256 tile `tile` into the r128 stage at `base` (NInfer `nvfp4_a4_mma.cuh` for a
/// paired `RowPolicy`, `kContiguous == false`): 128-byte code rows with chunk XOR `row & 7`,
/// one 16-byte activation-scale copy per row, and one 4-byte weight-scale copy per (row, K64)
/// into row-major `[row][k64]` words (a 32-row gate/up run needs one quartile per M128x4 line,
/// so NInfer's 16-byte quartile copies do not apply); then one commit group.
///
/// # Safety
/// As `issue_by::<256, true>` for one K256 tile (`tile < k / 256`), called by all 256 threads
/// with `tokens <= 256`, `sa` and its row stride 16-byte aligned and an `r128_stage_bytes(tokens)`
/// window at `base`.
#[inline(always)]
pub(super) unsafe fn issue_r128(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
    // 256 threads, a multiple of 8 chunks per row: each thread keeps one chunk column and visits
    // rows `first + 32 * i`, so the segment, the chunk XOR (`row & 7 == first & 7`) and the byte
    // column within the K tile are loop invariants instead of per-task divisions.
    let segment = thread % 8;
    let first = thread / 8;
    let swizzle = (segment ^ (first & 7)) * 16;
    let column = (tile * 128 + segment * 16) as usize;
    let row_bytes = (p.k / 2) as usize;
    let mut row = first;
    while row < tokens {
        let global_row = p.row + row;
        let valid = global_row < p.m;
        let source = if valid {
            // SAFETY: Admitted full K tile and the M guard bound this 16B chunk.
            unsafe { p.a.add(global_row as usize * row_bytes + column) }
        } else {
            p.a
        };
        // SAFETY: The XOR permutes each row's eight aligned, uniquely owned chunks.
        unsafe { copy::<16>(base + row * 128 + swizzle, source, valid) };
        row += 32;
    }
    let weights = base + r128_weight_code_offset(tokens);
    let mut row = first;
    while row < 128 {
        let (up, channel) = weight_row(row, p.channel);
        let codes = if up { p.w[1] } else { p.w[0] };
        // SAFETY: Admitted full N/K tiles bound this 16B chunk.
        let source = unsafe { codes.add(channel as usize * row_bytes + column) };
        // SAFETY: As above; weight rows own disjoint chunks.
        unsafe { copy::<16>(weights + row * 128 + swizzle, source, true) };
        row += 32;
    }
    if thread < tokens {
        let global_row = p.row + thread;
        let valid = global_row < p.m;
        let source = if valid {
            // SAFETY: A 16-byte-aligned row stride (k % 256 == 0) and tile give an aligned span.
            unsafe { p.sa.add((global_row * (p.k / 16) + tile * 16) as usize) }
        } else {
            p.sa
        };
        // SAFETY: Each producer owns one disjoint aligned 16-byte slot.
        unsafe { copy::<16>(base + r128_activation_scale_offset(tokens) + thread * 16, source, valid) };
    }
    // Weight scales: tasks `thread` and `thread + 256` of NInfer's row-outer, K64-inner order.
    // Rows step by 64, so the K64 index and the gate/up side are per-thread constants.
    let k64 = thread % 4;
    let group = ((tile * 4 + k64) * 4) as usize;
    let scales_base = base + r128_weight_scale_offset(tokens) + k64 * 4;
    let mut row = thread / 4;
    while row < 128 {
        let (up, channel) = weight_row(row, p.channel);
        let scales = if up { p.sw[1] } else { p.sw[0] };
        let source = swizzled_scale_offset(channel as usize, group, p.k as usize);
        // SAFETY: `channel + 64 <= channels` bounds the swizzled word; each task owns its slot.
        unsafe { copy::<4>(scales_base + row * 16, scales.add(source), true) };
        row += 64;
    }
    commit();
}
