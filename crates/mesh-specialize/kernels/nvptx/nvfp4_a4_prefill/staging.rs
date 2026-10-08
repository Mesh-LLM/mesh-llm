// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' nvfp4_a4_mma.cuh at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: cooperative Rust cp.async staging, unswizzled global
// scale planes, guarded M tails, and one dynamic shared window. The stage layout
// is parameterized by the CTA token tile (256 tokens, or the 128-token variant).
use core::arch::{asm, global_asm};

global_asm!(".extern .shared .align 16 .b8 nvfp4_a4_shared[];");

// Stage layout for a `tokens`-row activation tile and 128 weight rows, K128 deep:
// A codes (tokens * 64 B), W codes (8192 B), A scales (tokens * 8 B), W scales (1024 B).
/// Byte offset of the weight codes inside a stage.
pub(crate) const fn weight_code_offset(tokens: u32) -> u32 {
    tokens * 64
}

/// Byte offset of the activation scales inside a stage.
pub(crate) const fn activation_scale_offset(tokens: u32) -> u32 {
    tokens * 64 + 8192
}

/// Byte offset of the weight scales inside a stage.
pub(crate) const fn weight_scale_offset(tokens: u32) -> u32 {
    tokens * 72 + 8192
}

/// Bytes of one pipeline stage (27,648 for 256 tokens, 18,432 for 128).
pub(crate) const fn stage_bytes(tokens: u32) -> u32 {
    tokens * 72 + 9216
}

pub(crate) const STAGE_BYTES: u32 = stage_bytes(256);

#[derive(Clone, Copy)]
pub(crate) struct Inputs {
    pub a: *const u8,
    pub w: *const u8,
    pub sa: *const u8,
    pub sw: *const u8,
    pub m: u32,
    pub k: u32,
    pub row: u32,
    pub column: u32,
}

#[inline(always)]
pub(crate) fn coordinates() -> (u32, u32, u32, u32) {
    let (thread, x, y, base): (u32, u32, u32, u32);
    // SAFETY: Special registers and a launch-sized dynamic shared window.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {x}, %ctaid.x;",
            "mov.u32 {y}, %ctaid.y;", "mov.u32 {base}, nvfp4_a4_shared;",
            thread = out(reg32) thread, x = out(reg32) x, y = out(reg32) y,
            base = out(reg32) base, options(nostack));
    }
    (thread, x, y, base)
}

#[inline(always)]
pub(crate) fn barrier() {
    // SAFETY: All 256 threads reach each barrier, including M-tail threads.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(crate) fn commit() {
    // SAFETY: Copies own distinct destinations; empty groups are legal at drain.
    unsafe { asm!("cp.async.commit_group;", options(nostack)) };
}

#[inline(always)]
pub(crate) fn wait() {
    // SAFETY: Exactly three committed groups precede each wait. Complete oldest.
    unsafe { asm!("cp.async.wait_group 2;", options(nostack)) };
    barrier();
}

#[inline(always)]
pub(crate) fn drain() {
    // SAFETY: Finish the remaining empty tail groups before kernel return.
    unsafe { asm!("cp.async.wait_group 0;", options(nostack)) };
}

#[inline(always)]
pub(crate) unsafe fn copy<const BYTES: u32>(destination: u32, source: *const u8, valid: bool) {
    let size = if valid { BYTES } else { 0 };
    // SAFETY: Caller supplies aligned full source chunks and distinct shared
    // destinations. Invalid rows pass the live allocation base with source size 0.
    unsafe {
        asm!("cvta.to.global.u64 {global}, {source};",
            "cp.async.ca.shared.global [{destination}], [{global}], {bytes}, {size};",
            global = out(reg64) _, source = in(reg64) source as u64,
            destination = in(reg32) destination, bytes = const BYTES,
            size = in(reg32) size, options(nostack));
    }
}

/// Publish one stage of a `tokens`-row activation tile (256 or 128). Caller proves
/// slot retirement and tile < K/128; `tokens` is a multiple of 64 and at most 256.
#[inline(always)]
pub(crate) unsafe fn issue(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
    // `tokens * 4` A chunks, then 512 W chunks (1536 total for 256 tokens).
    let activation_chunks = tokens * 4;
    let mut task = thread;
    while task < activation_chunks + 512 {
        let activation = task < activation_chunks;
        let local = if activation { task } else { task - activation_chunks };
        let row = local / 4;
        let segment = local % 4;
        let global_row = if activation { p.row + row } else { p.column + row };
        let valid = !activation || global_row < p.m;
        let source_base = if activation { p.a } else { p.w };
        let source = if valid {
            // SAFETY: Admitted full N/K tiles and the M guard bound this 16B chunk.
            unsafe { source_base.add((global_row * (p.k / 2) + tile * 64 + segment * 16) as usize) }
        } else { source_base };
        let destination = base + if activation { 0 } else { weight_code_offset(tokens) }
            + row * 64 + (segment ^ (row & 3)) * 16;
        // SAFETY: XOR permutes each row's four aligned, uniquely owned chunks.
        unsafe { copy::<16>(destination, source, valid) };
        task += 256;
    }
    // Eight consecutive K16 scales per row, with no persistent scale repack.
    let mut task = thread;
    while task < tokens + 128 {
        let activation = task < tokens;
        let row = if activation { task } else { task - tokens };
        let global_row = if activation { p.row + row } else { p.column + row };
        let valid = !activation || global_row < p.m;
        let source_base = if activation { p.sa } else { p.sw };
        let source = if valid {
            // SAFETY: Admitted row stride and tile provide an aligned eight-byte span.
            unsafe { source_base.add((global_row * (p.k / 16) + tile * 8) as usize) }
        } else { source_base };
        let destination = base
            + if activation { activation_scale_offset(tokens) } else { weight_scale_offset(tokens) }
            + row * 8;
        // SAFETY: Each producer owns one disjoint aligned scale word pair.
        unsafe { copy::<8>(destination, source, valid) };
        task += 256;
    }
    commit();
}
