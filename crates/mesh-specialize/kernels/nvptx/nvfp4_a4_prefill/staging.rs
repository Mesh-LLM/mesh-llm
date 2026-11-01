// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' nvfp4_a4_mma.cuh at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: cooperative Rust cp.async staging, row-major activation
// scale planes, weight scales read in NInfer's native M128x4 swizzled layout (two
// 4-byte cp.async copies per row per K128 tile), guarded M tails, and one dynamic
// shared window. The stage layout is parameterized by the CTA token tile (256
// tokens, or the 128-token variant).
use core::arch::{asm, global_asm};

use crate::nvfp4_linear::swizzled_scale_offset;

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

/// Offset, inside a weight-scale region in NInfer's M128x4 quartile order, of the K64-index `half`
/// (K64 half of a K128 stage, or K64 index 0..4 of an r128 K256 stage) scale word
/// of CTA-local weight row `column` (0..128): NInfer's M128x4 quartile layout.
pub(crate) const fn weight_scale_quartile_offset(column: u32, half: u32) -> u32 {
    (half * 32 + column % 32) * 16 + (column / 32) * 4
}

/// Bytes of one pipeline stage (27,648 for 256 tokens, 18,432 for 128).
pub(crate) const fn stage_bytes(tokens: u32) -> u32 {
    tokens * 72 + 9216
}

pub(crate) const STAGE_BYTES: u32 = stage_bytes(256);

/// r128 (NInfer `nvfp4_a4_mma` K256) stage: `tokens` A rows and 128 W rows of 128 code bytes,
/// then `tokens` x 4 activation-scale words, then 4 K64 x 32 x 16 bytes of quartile W scales.
pub(crate) const fn r128_weight_code_offset(tokens: u32) -> u32 {
    tokens * 128
}

/// Byte offset of the r128 activation scales (`a_scale4[token][k64]`).
pub(crate) const fn r128_activation_scale_offset(tokens: u32) -> u32 {
    tokens * 128 + 16_384
}

/// Byte offset of the r128 weight scales (M128x4 quartile order per K64).
pub(crate) const fn r128_weight_scale_offset(tokens: u32) -> u32 {
    tokens * 144 + 16_384
}

/// Bytes of one r128 stage (23,040 for 32 tokens, NInfer `kStagingBytes / kStages`).
pub(crate) const fn r128_stage_bytes(tokens: u32) -> u32 {
    tokens * 144 + 18_432
}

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
    wait_by::<2>();
}

/// Complete all but the newest `PENDING` cp.async groups, then publish CTA-wide. With
/// `STAGES` stages in flight the caller passes `STAGES - 1` to complete the oldest.
#[inline(always)]
pub(crate) fn wait_by<const PENDING: u32>() {
    // SAFETY: Exactly `PENDING + 1` committed groups precede each wait. Complete oldest.
    unsafe { asm!("cp.async.wait_group {pending};", pending = const PENDING, options(nostack)) };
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

/// `copy::<16>` through `cp.async.cg` (L2 only, no L1 allocation): NInfer's default `Cache::cg` for
/// the streamed 16-byte code chunks (`pipeline.cuh:32-36`, `Nvfp4A4MmaSchedule<.., WeightCache =
/// Cache::cg, ActivationCache = Cache::cg>`). Same bytes and zero fill as `copy::<16>`.
///
/// # Safety
/// As `copy::<16>`.
#[inline(always)]
pub(crate) unsafe fn copy_cg16(destination: u32, source: *const u8, valid: bool) {
    let size = if valid { 16 } else { 0 };
    // SAFETY: Forwarded `copy` contract.
    unsafe {
        asm!("cvta.to.global.u64 {global}, {source};",
            "cp.async.cg.shared.global [{destination}], [{global}], 16, {size};",
            global = out(reg64) _, source = in(reg64) source as u64,
            destination = in(reg32) destination, size = in(reg32) size, options(nostack));
    }
}

/// Stage the eight K16 weight scales of `row` for K128 tile `tile` from NInfer's
/// M128x4 swizzled plane as two 4-byte copies (groups `tile*8..+4`, `tile*8+4..+8`)
/// into the row-major eight-byte shared slot at `destination`.
///
/// # Safety
/// `scales` is four-byte aligned and covers the swizzled span of `row` rounded up
/// to 128 rows by `k / 16` groups; `k` is a multiple of 128 and `tile < k / 128`.
/// `destination` is an owned, eight-byte aligned shared slot.
#[inline(always)]
pub(crate) unsafe fn copy_weight_scales(destination: u32, scales: *const u8, row: u32, k: u32, tile: u32) {
    let first = swizzled_scale_offset(row as usize, tile as usize * 8, k as usize);
    let second = swizzled_scale_offset(row as usize, tile as usize * 8 + 4, k as usize);
    // SAFETY: Each four-group half is four contiguous, four-byte-aligned swizzled
    // bytes inside the span; the two shared words are disjoint and owned.
    unsafe {
        copy::<4>(destination, scales.add(first), true);
        copy::<4>(destination + 4, scales.add(second), true);
    }
}

/// Publish one stage of a `tokens`-row activation tile (256 or 128). Caller proves
/// slot retirement and tile < K/128; `tokens` is a multiple of 64 and at most 256.
#[inline(always)]
pub(crate) unsafe fn issue(p: Inputs, tokens: u32, args: [u32; 3]) {
    // SAFETY: Forwarded contract.
    unsafe { issue_with::<false, 1>(p, tokens, args) }
}

/// `issue` with code rows in NInfer's 64B swizzle (`(row >> 1) & 3`), for the `ldmatrix`
/// readers (`nvfp4_a4_prefill::code_address_sw64`), in K-stages of `K_TILES` consecutive
/// K128 tiles: `args[0]` is the stage index, and stage `s` holds K128 tiles
/// `s * K_TILES ..`, each in its own `stage_bytes(tokens)` sub-stage, under one commit group.
///
/// # Safety
/// As `issue`, for all `K_TILES` K128 tiles of the stage, with a window of
/// `K_TILES * stage_bytes(tokens)` bytes at `args[2]`.
#[inline(always)]
pub(crate) unsafe fn issue_sw64_tiles<const K_TILES: u32>(p: Inputs, tokens: u32, args: [u32; 3]) {
    // SAFETY: Forwarded contract.
    unsafe { issue_with::<true, K_TILES>(p, tokens, args) }
}

/// Shared body of `issue` and `issue_sw64_tiles`: `K_TILES` K128 sub-tiles
/// per stage (consecutive `stage_bytes(tokens)` windows), then one commit group.
///
/// # Safety
/// As `issue_sw64_tiles`.
#[inline(always)]
unsafe fn issue_with<const SW64: bool, const K_TILES: u32>(
    p: Inputs, tokens: u32, [stage, thread, base]: [u32; 3],
) {
    for sub in 0..K_TILES {
        // SAFETY: Forwarded contract; sub-stage `sub` holds K128 tile `stage * K_TILES + sub`.
        unsafe {
            stage_k128::<SW64>(p, tokens, [stage * K_TILES + sub, thread, base + sub * stage_bytes(tokens)]);
        }
    }
    commit();
}

/// Copy K128 tile `tile` into the `stage_bytes(tokens)` window at `base`; no commit.
///
/// # Safety
/// As `issue`, for one K128 tile.
#[inline(always)]
unsafe fn stage_k128<const SW64: bool>(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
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
            + row * 64 + (segment ^ if SW64 { (row >> 1) & 3 } else { row & 3 }) * 16;
        // SAFETY: XOR permutes each row's four aligned, uniquely owned chunks.
        unsafe { copy::<16>(destination, source, valid) };
        task += 256;
    }
    // Eight consecutive K16 scales per row. Activation scales are row-major (one
    // 8-byte copy); weight scales are M128x4 swizzled (two 4-byte copies), landing
    // in the same row-major eight-byte shared slot.
    let mut task = thread;
    // SW64 (ldm linear-add) stages weight scales as NInfer does: per K64 half, 32 sixteen-byte
    // copies of the persistent M128x4 tile, keeping its quartile order (64 tasks per K128
    // instead of 128 rows x two 4-byte copies); readers use `weight_scale_quartile_offset`.
    let weight_tasks = if SW64 { 64 } else { 128 };
    while task < tokens + weight_tasks {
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
        } else if SW64 {
            // `row` is the task index 0..64: K64 half `row / 32`, row-mod-32 `row % 32`.
            let half = row / 32;
            let source = ((p.column / 128) * (p.k / 64) + tile * 2 + half) * 512 + (row % 32) * 16;
            let destination = base + weight_scale_offset(tokens) + row * 16;
            // SAFETY: `p.column` is a multiple of 128 inside admitted N, so the 16 bytes are
            // the four quartiles of one row-mod-32 in this K64 block; each task owns its slot.
            unsafe { copy::<16>(destination, p.sw.add(source as usize), true) };
        } else {
            let destination = base + weight_scale_offset(tokens) + row * 8;
            // SAFETY: Admitted full N/K tiles bound both swizzled words; each
            // producer owns one disjoint aligned shared scale slot.
            unsafe { copy_weight_scales(destination, p.sw, p.column + row, p.k, tile) };
        }
        task += 256;
    }
}

/// Publish K256 tile `tile` into the r128 stage at `base` (NInfer `nvfp4_a4_mma.cuh`
/// `stage_nvfp4_a4_activation` / `stage_nvfp4_a4_weight` for `Nvfp4A4MmaSchedule<_, 128, 256, ..>`):
/// 128-byte code rows with chunk XOR `row & 7`, one 16-byte activation-scale copy per row and
/// 16-byte quartile weight-scale copies, then one commit group.
///
/// # Safety
/// As `issue`, for one K256 tile (`tile < k / 256`), with `sa` and its row stride 16-byte aligned
/// and an `r128_stage_bytes(tokens)` window at `base`.
#[inline(always)]
pub(crate) unsafe fn issue_r128(p: Inputs, tokens: u32, [tile, thread, base]: [u32; 3]) {
    // 256 threads, eight chunks per row: each thread keeps one chunk column and visits rows
    // `first + 32 * i`, so the segment, the chunk XOR (`row & 7 == first & 7`) and the byte column
    // within the K tile are loop invariants instead of per-task divisions.
    let segment = thread % 8;
    let first = thread / 8;
    let swizzle = (segment ^ (first & 7)) * 16;
    let column = (tile * 128 + segment * 16) as usize;
    let row_bytes = (p.k / 2) as usize;
    let mut row = first;
    while row < tokens {
        let global_row = p.row + row;
        let valid = global_row < p.m;
        // Rows past M read (size 0) the last valid row's chunk: an in-bounds address with no
        // select between two pointers.
        // SAFETY: `min(global_row, m - 1)` is a valid row and the admitted full K tile bounds
        // this 16B chunk.
        let source = unsafe { p.a.add(global_row.min(p.m - 1) as usize * row_bytes + column) };
        // SAFETY: The XOR permutes each row's eight aligned, uniquely owned chunks.
        unsafe { copy_cg16(base + row * 128 + swizzle, source, valid) };
        row += 32;
    }
    let weights = base + r128_weight_code_offset(tokens);
    // SAFETY: Admitted full N/K tiles bound the first chunk of this thread's column.
    let mut source = unsafe { p.w.add((p.column + first) as usize * row_bytes + column) };
    let mut row = first;
    while row < 128 {
        // SAFETY: Admitted full N/K tiles bound this 16B chunk; weight rows own disjoint chunks.
        unsafe { copy_cg16(weights + row * 128 + swizzle, source, true) };
        // SAFETY: The next visited row (or one past the last) stays inside the admitted N tile.
        source = unsafe { source.add(32 * row_bytes) };
        row += 32;
    }
    if thread < tokens {
        let global_row = p.row + thread;
        let valid = global_row < p.m;
        // SAFETY: A 16-byte-aligned row stride (k % 256 == 0) and tile give an aligned span of
        // the clamped (valid) row; rows past M copy size 0.
        let source = unsafe { p.sa.add((global_row.min(p.m - 1) * (p.k / 16) + tile * 16) as usize) };
        // SAFETY: Each producer owns one disjoint aligned 16-byte slot.
        unsafe { copy::<16>(base + r128_activation_scale_offset(tokens) + thread * 16, source, valid) };
    }
    if thread < 128 {
        // Weight scales: task `thread` of (K64 index, row-mod-32), one per thread.
        let (k64, row_mod32) = (thread / 32, thread % 32);
        let source = ((p.column / 128) * (p.k / 64) + tile * 4 + k64) * 512 + row_mod32 * 16;
        let destination = base + r128_weight_scale_offset(tokens) + thread * 16;
        // SAFETY: `p.column` is a multiple of 128 inside admitted N: the 16 bytes are the four
        // quartiles of one row-mod-32 in this K64 block; each task owns its slot.
        unsafe { copy::<16>(destination, p.sw.add(source as usize), true) };
    }
    commit();
}
