use super::*;
use core::arch::{asm, global_asm};

// Dynamic shared window: the launch must pass SHARED_BYTES (73728) as dynamic
// shared and raise the function's max-dynamic-shared attribute to the same size.
global_asm!(".extern .shared .align 16 .b8 attention_verify_qcache_shared[];");

#[inline(always)]
pub(super) fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Reads the shared-window address of the launch-sized dynamic allocation
    // (unchanged 49152-byte KV window plus 24576-byte Q per CTA).
    unsafe {
        asm!("mov.u32 {base}, attention_verify_qcache_shared;",
            base=out(reg32)base, options(nomem, nostack));
    }
    base
}

#[inline(always)]
pub(super) fn load_shared_v4(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller bounds/aligned the 16-byte chunk in barrier-published shared storage.
    unsafe {
        asm!("ld.shared.v4.b32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a=out(reg32)a, b=out(reg32)b, c=out(reg32)c, d=out(reg32)d,
            address=in(reg32)address, options(nostack));
    }
    [a, b, c, d]
}

#[inline(always)]
pub(super) fn shuffle_xor(value: f32, mask: u32) -> f32 {
    let other: f32;
    // SAFETY: All 32 lanes execute each call with full warp participation.
    unsafe {
        asm!("shfl.sync.bfly.b32 {other}, {value}, {mask}, 31, -1;",
            other=out(reg32)other, value=in(reg32)value, mask=in(reg32)mask, options(nomem, nostack));
    }
    other
}

#[inline(always)]
pub(super) fn shuffle_index(value: f32, lane: u32) -> f32 {
    let other: f32;
    // SAFETY: All 32 lanes execute with the same warp-uniform source lane.
    unsafe {
        asm!("shfl.sync.idx.b32 {other}, {value}, {lane}, 31, -1;",
            other=out(reg32)other, value=in(reg32)value, lane=in(reg32)lane, options(nomem, nostack));
    }
    other
}

#[inline(always)]
pub(super) fn warp_max(mut value: f32) -> f32 {
    let mut mask = 16;
    while mask != 0 {
        value = ops::max(value, shuffle_xor(value, mask));
        mask >>= 1;
    }
    value
}

#[inline(always)]
pub(super) fn unpack(words: [u32; 4]) -> [f32; 8] {
    [
        f32::from_bits(words[0] << 16),
        f32::from_bits(words[0] & 0xffff_0000),
        f32::from_bits(words[1] << 16),
        f32::from_bits(words[1] & 0xffff_0000),
        f32::from_bits(words[2] << 16),
        f32::from_bits(words[2] & 0xffff_0000),
        f32::from_bits(words[3] << 16),
        f32::from_bits(words[3] & 0xffff_0000),
    ]
}

/// Stage only live Q [rows,6,256] for this KV-head CTA, raw 16-byte copies.
/// # Safety
/// Admission bounds rows/head; input.q is aligned initialized compact Q. Destination
/// is Q_OFFSET in this CTA's 73728-byte window. Caller commits, waits, then barriers.
#[inline(always)]
pub(super) unsafe fn stage_queries(input: Inputs, base: u32, head: usize, thread: usize) {
    let mut chunk = thread;
    while chunk < input.rows * 6 * 32 {
        let row = chunk / (6 * 32);
        let local = chunk % (6 * 32);
        let index = (row * 24 + head * 6 + local / 32) * WIDTH + local % 32 * 8;
        // SAFETY: Distinct thread-owned chunk; row<rows, head<4 and eight values in-row.
        unsafe {
            ops::copy_16(base + Q_OFFSET + chunk as u32 * 16, input.q.add(index));
        }
        chunk += THREADS;
    }
}

/// Unchanged v2 K/V tile mapping and tail zero-fill.
/// # Safety
/// Source is aligned K/V [capacity,4,256], initialized below total<=capacity.
/// Destination is one 16384-byte KV tile; head<4, thread<192.
#[inline(always)]
pub(super) unsafe fn stage_tile(
    source: *const u16,
    total: usize,
    destination: u32,
    start: usize,
    head: usize,
    thread: usize,
    swizzled: bool,
) {
    let mut chunk = thread;
    while chunk < KEYS * WIDTH / 8 {
        let row = chunk / (WIDTH / 8);
        let column = chunk % (WIDTH / 8);
        let physical = if swizzled { column ^ (row & 7) } else { column };
        let address = destination + row as u32 * ROW_BYTES + physical as u32 * 16;
        let position = start + row;
        if position < total {
            // SAFETY: Reads only initialized capacity and a complete aligned in-row chunk.
            unsafe {
                ops::copy_16(
                    address,
                    source.add((position * 4 + head) * WIDTH + column * 8),
                );
            }
        } else {
            ops::store_zero_16(address);
        }
        chunk += THREADS;
    }
}

#[inline(always)]
pub(super) unsafe fn clear_inactive(input: Inputs, head: usize, split: usize, thread: usize) {
    let mut index = thread;
    while index < input.rows * 6 * STRIDE {
        let row = index / (6 * STRIDE);
        let qhead = head * 6 + (index / STRIDE) % 6;
        let item = index % STRIDE;
        let output = ((row * 24 + qhead) * input.slots + split) * STRIDE + item;
        let value = if item == 0 { f32::NEG_INFINITY } else { 0.0 };
        // SAFETY: Each lane owns distinct in-bounds workspace fields, including all metadata.
        unsafe {
            input.partial.add(output).write(value);
        }
        index += THREADS;
    }
}
