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
/// As `issue_by::<256, true>` for one K256 tile (`tile < k / 256`), with `sa` and its row
/// stride 16-byte aligned and an `r128_stage_bytes(tokens)` window at `base`.
#[inline(always)]
pub(super) unsafe fn issue_r128(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
    let activation_chunks = tokens * 8;
    let mut task = thread;
    while task < activation_chunks + 1024 {
        let activation = task < activation_chunks;
        let local = if activation { task } else { task - activation_chunks };
        let row = local / 8;
        let segment = local % 8;
        let (up, channel) = weight_row(row, p.channel);
        let global_row = if activation { p.row + row } else { channel };
        let valid = !activation || global_row < p.m;
        let source_base = if activation { p.a } else if up { p.w[1] } else { p.w[0] };
        let source = if valid {
            // SAFETY: Admitted full N/K tiles and the M guard bound this 16B chunk.
            unsafe { source_base.add((global_row * (p.k / 2) + tile * 128 + segment * 16) as usize) }
        } else {
            source_base
        };
        let destination = base + if activation { 0 } else { r128_weight_code_offset(tokens) }
            + row * 128 + (segment ^ (row & 7)) * 16;
        // SAFETY: The XOR permutes each row's eight aligned, uniquely owned chunks.
        unsafe { copy::<16>(destination, source, valid) };
        task += 256;
    }
    let mut task = thread;
    while task < tokens + 512 {
        if task < tokens {
            let global_row = p.row + task;
            let valid = global_row < p.m;
            let source = if valid {
                // SAFETY: A 16-byte-aligned row stride (k % 256 == 0) and tile give an aligned span.
                unsafe { p.sa.add((global_row * (p.k / 16) + tile * 16) as usize) }
            } else {
                p.sa
            };
            let destination = base + r128_activation_scale_offset(tokens) + task * 16;
            // SAFETY: Each producer owns one disjoint aligned 16-byte slot.
            unsafe { copy::<16>(destination, source, valid) };
        } else {
            // NInfer's task order: row-outer, K64-inner.
            let t = task - tokens;
            let (row, k64) = (t / 4, t % 4);
            let (up, channel) = weight_row(row, p.channel);
            let scales = if up { p.sw[1] } else { p.sw[0] };
            let source = swizzled_scale_offset(channel as usize, (tile * 4 + k64) as usize * 4, p.k as usize);
            let destination = base + r128_weight_scale_offset(tokens) + row * 16 + k64 * 4;
            // SAFETY: `channel + 64 <= channels` bounds the swizzled word; each task owns its slot.
            unsafe { copy::<4>(destination, scales.add(source), true) };
        }
        task += 256;
    }
    commit();
}
