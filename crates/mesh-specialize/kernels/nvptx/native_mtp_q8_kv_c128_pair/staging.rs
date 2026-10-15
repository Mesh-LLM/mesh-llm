use super::{Tile, instructions as ptx};
use core::arch::asm;

#[inline(always)]
pub(super) fn base() -> u32 {
    let address: u32;
    // SAFETY: Static aligned CTA storage covers two 16x64 code tiles and 128x64 BF16 inputs.
    unsafe {
        asm!("{{ .shared .align 16 .b8 q8_kv_c128_pair[18432];",
            "mov.u32 {address}, q8_kv_c128_pair; }}",
            address = out(reg32) address, options(nostack));
    }
    address
}

#[inline(always)]
pub(super) fn swizzle(row: u32, column: u32) -> u32 {
    (((column >> 3) ^ (row & 7)) << 3) | (column & 7)
}

#[inline(always)]
unsafe fn copy(destination: u32, source: *const u8, live: bool) {
    let bytes = if live { 16_u32 } else { 0_u32 };
    // SAFETY: Live sources cover aligned 16-byte ranges; masked copies use a valid dummy
    // base and source-size zero. Every destination is a unique aligned shared range.
    unsafe {
        asm!("{{ .reg .b64 global; cvta.to.global.u64 global, {source};",
            "cp.async.ca.shared.global [{destination}], [global], 16, {bytes}; }}",
            destination = in(reg32) destination, source = in(reg64) source,
            bytes = in(reg32) bytes, options(nostack));
    }
}

#[inline(always)]
pub(super) unsafe fn issue(tile: &Tile<'_>, iteration: u32) {
    let mut item = tile.thread;
    while item < 128 {
        let projection = item / 64;
        let row = (item % 64) / 4;
        let chunk = item & 3;
        let parent0 = if projection == 0 { 6_144 } else { 13_312 };
        let offset = u64::from(parent0 + tile.row0 + row) * 5_120
            + u64::from(iteration * 64 + chunk * 16);
        let destination = tile.shared + projection * 1_024 + row * 64
            + (chunk ^ (row & 3)) * 16;
        // SAFETY: The full parent has every selected 16-byte K/V row chunk.
        let source = unsafe { tile.operands.codes.add(offset as usize) };
        // SAFETY: Static row swizzling preserves unique aligned chunks within 2048 code bytes.
        unsafe { copy(destination, source, true) };
        item += 256;
    }
    let mut item = tile.thread;
    while item < 1_024 {
        let token = item / 8;
        let column = (item & 7) * 8;
        let global_token = u64::from(tile.token0) + u64::from(token);
        let live = global_token < u64::from(tile.operands.tokens);
        let source = if live {
            let offset = global_token * 5_120 + u64::from(iteration * 64 + column);
            // SAFETY: Only live token rows form a pointer; each chunk contains eight BF16 words.
            unsafe { tile.operands.input.add(offset as usize).cast() }
        } else { tile.operands.input.cast() };
        let destination = tile.shared + 2_048
            + (token * 64 + swizzle(token, column)) * 2;
        // SAFETY: Masked copies initialize all tail words without reading past the input.
        unsafe { copy(destination, source, live) };
        item += 256;
    }
    ptx::commit();
}
