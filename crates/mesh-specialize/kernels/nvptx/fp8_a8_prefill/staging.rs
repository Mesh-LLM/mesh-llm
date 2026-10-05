// SPDX-License-Identifier: Apache-2.0
// NInfer e31bc99b two-stage A8 copies, modified for Rust and guarded token tails.
use core::arch::asm;
use super::instructions::swizzle;

pub(super) struct Tile {
    pub a: *const u8,
    pub w: *const u8,
    pub m: u32,
    pub k: u32,
    pub token_begin: u32,
    pub row_begin: u32,
    pub thread: u32,
    pub shared: u32,
}

impl Tile {
    /// Caller guarantees stage in 0..2, tile_k<k/128, and aligned full matrices.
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
                (self.w, self.shared + 16384 + stage * 16384, row, self.row_begin + row, true)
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
