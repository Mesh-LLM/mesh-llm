// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d:
// src/ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu and
// src/ops/linear_swiglu/token_major_mma_epilogue.cuh (SwiGluTokenMajorMmaRows).
// Modification notice: the fp8_a8_prefill two-stage cp.async layout with the 128 W
// rows gathered from two tensors: per 32-row warp block, 16 gate rows then the 16
// matching up rows.
use core::arch::asm;
use crate::fp8_a8_prefill::instructions::swizzle;

#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub a: *const u8,
    pub gate_w: *const u8,
    pub up_w: *const u8,
    pub m: u32,
    pub k: u32,
    pub token_begin: u32,
    pub channel_begin: u32,
    pub thread: u32,
    pub shared: u32,
}

/// Map a CTA-local weight row (0..128) to `(is_up, channel)`. Warp block
/// `w = local / 32` owns channels `channel_begin + 16*w + 0..16`: its rows 0..16 are
/// those gate channels and rows 16..32 the up rows of the same channels (NInfer
/// `SwiGluTokenMajorMmaRows::weight_row`).
#[inline(always)]
fn weight_row(local: u32, channel_begin: u32) -> (bool, u32) {
    let within = local % 32;
    (within >= 16, channel_begin + (local / 32) * 16 + within % 16)
}

impl Tile {
    /// Caller guarantees stage in 0..2, tile_k<k/128, aligned full matrices, and
    /// `channel_begin + 64 <= n` for both weight tensors.
    #[inline(always)]
    pub(super) unsafe fn stage(&self, stage: u32, tile_k: u32) {
        let mut task = self.thread;
        while task < 1536 {
            let (pointer, base, row, global_row, valid) = if task < 512 {
                let row = task / 8;
                let token = self.token_begin + row;
                (self.a, self.shared + stage * 8192, row, if token < self.m { token } else { 0 }, token < self.m)
            } else {
                let row = (task - 512) / 8;
                let (up, channel) = weight_row(row, self.channel_begin);
                let pointer = if up { self.up_w } else { self.gate_w };
                (pointer, self.shared + 16384 + stage * 16384, row, channel, true)
            };
            let byte = (task & 7) * 16;
            let destination = base + row * 128 + swizzle(row, byte);
            // SAFETY: Invalid tokens use row zero's in-allocation source with zero fill.
            // u64 offsets fit the 64-bit NVPTX usize under the bounded ABI extents.
            let source = unsafe { pointer.add((u64::from(global_row) * u64::from(self.k) + u64::from(tile_k * 128 + byte)) as usize) };
            let bytes = if valid { 16_u32 } else { 0_u32 };
            // SAFETY: Unique aligned shared vectors and aligned readable global sources.
            unsafe {
                asm!(
                    "cvta.to.global.u64 {global}, {source};",
                    "cp.async.cg.shared.global [{destination}], [{global}], 16, {bytes};",
                    global = out(reg64) _, source = in(reg64) source,
                    destination = in(reg32) destination, bytes = in(reg32) bytes,
                    options(nostack),
                );
            }
            task += 256;
        }
        // SAFETY: Every thread commits one group for this complete stage.
        unsafe { asm!("cp.async.commit_group;", options(nostack)) };
    }
}
