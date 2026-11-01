// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh (SwiGluTokenMajorMmaRows)
// and src/ops/linear/nvfp4/nvfp4_a4_mma.cuh.
// Modification notice: the nvfp4_a4_prefill stage layout with the 128 W rows taken
// from two tensors: per 64-row warp block, 32 gate rows then the 32 matching up rows.
// The activation tile is parameterized by token count (256, or the 128-token variant),
// using nvfp4_a4_prefill's stage offsets. Gate/up weight scales are read in NInfer's
// native M128x4 swizzled layout (two 4-byte cp.async copies per row per K128 tile).
use crate::nvfp4_a4_prefill::staging::{
    activation_scale_offset, commit, copy, copy_weight_scales, weight_code_offset,
    weight_scale_offset,
};

#[derive(Clone, Copy)]
pub(super) struct Inputs {
    pub a: *const u8,
    pub sa: *const u8,
    /// `[gate, up]` packed codes, `[channels][k / 2]`.
    pub w: [*const u8; 2],
    /// `[gate, up]` M128x4 swizzled E4M3 scales over `channels` rows (a multiple of 128).
    pub sw: [*const u8; 2],
    pub m: u32,
    pub k: u32,
    pub row: u32,
    pub channel: u32,
}

/// Map a CTA-local weight row (0..128) to `(is_up, channel)`. Rows `64*w + 0..32`
/// are gate channels `channel + 32*w + 0..32`; rows `64*w + 32..64` are the up rows
/// of the same channels (NInfer `SwiGluTokenMajorMmaRows::weight_row`).
#[inline(always)]
pub(super) fn weight_row(local: u32, channel_base: u32) -> (bool, u32) {
    let within = local % 64;
    (within >= 32, channel_base + (local / 64) * 32 + within % 32)
}

/// Publish one stage of a `tokens`-row activation tile (256 or 128). Caller proves
/// slot retirement and tile < K/128; `tokens` is a multiple of 64 and at most 256.
///
/// # Safety
/// Same contract as `nvfp4_a4_prefill`'s staging: full K128 tile, aligned sources,
/// `channel + 64 <= channels` for both weight tensors, M guarded by `p.m`.
#[inline(always)]
pub(super) unsafe fn issue(p: Inputs, tokens: u32, args: [u32; 3]) {
    // SAFETY: Forwarded contract; a 256-thread CTA covers every chunk at stride 256.
    unsafe { issue_by::<256, false>(p, tokens, args) }
}

/// Publish one stage of a `tokens`-row activation tile (256 or 128) from a
/// `THREADS`-thread CTA, chunks distributed at stride `THREADS`. Caller proves slot
/// retirement and tile < K/128; `tokens` is a multiple of 64 and at most 256. With `SW64` each code row's four 16-byte chunks are XORed with
/// `(row >> 1) & 3` (NInfer's 64B swizzle) instead of `row & 3`, so the eight rows one
/// `ldmatrix` matrix reads occupy eight distinct 16-byte bank slots; readers must use
/// `nvfp4_a4_prefill::code_address_sw64`.
///
/// # Safety
/// Same contract as `nvfp4_a4_prefill`'s staging: full K128 tile, aligned sources,
/// `channel + 64 <= channels` for both weight tensors, M guarded by `p.m`; called
/// uniformly by all `THREADS` threads (`thread < THREADS`).
#[inline(always)]
pub(super) unsafe fn issue_by<const THREADS: u32, const SW64: bool>(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
    // `tokens * 4` A chunks, then 512 W chunks (1536 distinct chunks for 256 tokens).
    let activation_chunks = tokens * 4;
    let mut task = thread;
    while task < activation_chunks + 512 {
        let activation = task < activation_chunks;
        let local = if activation { task } else { task - activation_chunks };
        let row = local / 4;
        let segment = local % 4;
        let (up, channel) = weight_row(row, p.channel);
        let global_row = if activation { p.row + row } else { channel };
        let valid = !activation || global_row < p.m;
        let source_base = if activation { p.a } else if up { p.w[1] } else { p.w[0] };
        let source = if valid {
            // SAFETY: Admitted full N/K tiles and the M guard bound this 16B chunk.
            unsafe { source_base.add((global_row * (p.k / 2) + tile * 64 + segment * 16) as usize) }
        } else { source_base };
        let destination = base + if activation { 0 } else { weight_code_offset(tokens) }
            + row * 64 + (segment ^ if SW64 { (row >> 1) & 3 } else { row & 3 }) * 16;
        // SAFETY: XOR permutes each row's four aligned, uniquely owned chunks.
        unsafe { copy::<16>(destination, source, valid) };
        task += THREADS;
    }
    // Eight consecutive K16 scales per row. Activation scales are row-major (one
    // 8-byte copy); gate/up weight scales are M128x4 swizzled (two 4-byte copies),
    // landing in the same row-major eight-byte shared slot.
    let mut task = thread;
    while task < tokens + 128 {
        let activation = task < tokens;
        let row = if activation { task } else { task - tokens };
        if activation {
            let global_row = p.row + row;
            let valid = global_row < p.m;
            let source = if valid {
                // SAFETY: Admitted row stride and tile provide an aligned eight-byte span.
                unsafe { p.sa.add((global_row * (p.k / 16) + tile * 8) as usize) }
            } else { p.sa };
            let destination = base + activation_scale_offset(tokens) + row * 8;
            // SAFETY: Each producer owns one disjoint aligned scale word pair.
            unsafe { copy::<8>(destination, source, valid) };
        } else {
            let (up, channel) = weight_row(row, p.channel);
            let scales = if up { p.sw[1] } else { p.sw[0] };
            let destination = base + weight_scale_offset(tokens) + row * 8;
            // SAFETY: `channel + 64 <= channels` bounds both swizzled words; each
            // producer owns one disjoint aligned shared scale slot.
            unsafe { copy_weight_scales(destination, scales, channel, p.k, tile) };
        }
        task += THREADS;
    }
    commit();
}
