use super::ops;

pub(super) const WIDTH: u32 = 256;
pub(super) const TILE_ROWS: u32 = 64;
pub(super) const TILE_BYTES: u32 = TILE_ROWS * ops::ROW_BYTES;

#[derive(Clone, Copy)]
pub(super) struct Bases {
    pub(super) query: u32,
    pub(super) key: u32,
    pub(super) value: u32,
    pub(super) query_chunk: u32,
    pub(super) query_row: u32,
    pub(super) key_chunk: u32,
    pub(super) key_row: u32,
    pub(super) value_chunk: u32,
    pub(super) value_row: u32,
}

impl Bases {
    #[inline(always)]
    pub(super) fn new(shared: u32, lane: u32, warp_row: u32) -> Self {
        let matrix = lane >> 3;
        let row = lane & 7;
        Self {
            query: shared + (warp_row + row + ((matrix & 1) << 3)) * ops::ROW_BYTES,
            query_chunk: (matrix >> 1) << 4,
            query_row: row << 4,
            key: shared + TILE_BYTES + row * ops::ROW_BYTES + ((lane >> 4) << 12),
            key_chunk: ((lane >> 3) & 1) << 4,
            key_row: row << 4,
            value: shared + 2 * TILE_BYTES + ((lane >> 3) & 1) * 4096 + row * ops::ROW_BYTES,
            value_chunk: (lane >> 4) << 4,
            value_row: row << 4,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Source {
    pub(super) pointer: *const u16,
    pub(super) heads: u32,
    pub(super) head: u32,
    pub(super) end: u32,
    pub(super) thread: u32,
}

impl Source {
    /// Stage bits unchanged: BF16 Q/K or FP16 V. Tail rows become positive zero.
    /// # Safety
    /// `pointer` covers `end*heads*256` initialized elements, aligned to 16 bytes;
    /// destination is a free 32768-byte swizzled tile in this CTA's shared window.
    #[inline(always)]
    pub(super) unsafe fn stage(self, destination: u32, start: u32) {
        let full = start + TILE_ROWS <= self.end;
        let mut chunk = self.thread;
        while chunk < TILE_ROWS * 32 {
            let row = chunk >> 5;
            let channel = (chunk & 31) << 3;
            let address = destination + ops::swizzle(row, channel);
            if full || start + row < self.end {
                let offset = ((start + row) * self.heads + self.head) as usize * WIDTH as usize
                    + channel as usize;
                // SAFETY: The row and aligned eight-element chunk are inside the initialized prefix.
                unsafe { ops::copy_16(address, self.pointer.add(offset)) };
            } else {
                ops::store_zero_16(address);
            }
            chunk += 128;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Output {
    pub(super) bf16: *mut u16,
    pub(super) raw: *mut f32,
    pub(super) rows: u32,
    pub(super) head: u32,
}

impl Output {
    /// # Safety
    /// `row < rows`, `channel` is even and below 256; output extents are disjoint,
    /// four-byte aligned, writable and live. A null raw pointer omits that plane.
    #[inline(always)]
    pub(super) unsafe fn store(self, at: (u32, u32), pair: [f32; 2]) {
        let index = ((at.0 * 24 + self.head) * WIDTH + at.1) as usize;
        // SAFETY: The caller gives this lane exclusive ownership of the aligned pair.
        unsafe { self.bf16.add(index).cast::<u32>().write(ops::pack_bf16x2(pair[0], pair[1])) };
        if !self.raw.is_null() {
            // SAFETY: Non-null raw covers the same exclusive pair in its separate FP32 plane.
            unsafe { self.raw.add(index).cast::<[f32; 2]>().write(pair) };
        }
    }
}
