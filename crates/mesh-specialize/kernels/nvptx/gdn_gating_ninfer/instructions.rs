// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/common/{mma,memory}.cuh at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d, as used by
// src/ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_gemm_mma.cuh.
// Modification notice: Rust inline-PTX wrappers over 32-bit shared addresses for the
// BF16 m16n8k16 MMA, x2/x4 `ldmatrix`, zero-filling 16-byte `cp.async.cg`, and the
// byte form of `bf16_gdn_swizzle`; one static 40,960-byte shared window.
use super::PARTIAL_SHARED_BYTES;
use core::arch::asm;

/// Launch coordinates of one `gdn_gating_ninfer_partial` thread.
pub(super) struct Coordinates {
    pub thread: u32,
    /// `blockIdx.x`: 128-token tile.
    pub token_tile: u32,
    /// `blockIdx.y`: 16-head tile.
    pub head_tile: u32,
    /// `blockIdx.z`: K split.
    pub split: u32,
    /// Shared address of the CTA tile window.
    pub shared: u32,
}

/// Declares the named static CTA window once and reads the launch coordinates.
macro_rules! window {
    ($name:literal) => {{
        let (thread, token_tile, head_tile, split, shared): (u32, u32, u32, u32, u32);
        // SAFETY: Declares exactly one aligned static CTA scratch buffer (each entry calls
        // this once) and reads special registers without memory effects.
        unsafe {
            asm!(
                concat!(".shared .align 16 .b8 ", $name, "[{bytes}];"),
                concat!("mov.u32 {shared}, ", $name, ";"),
                "mov.u32 {thread}, %tid.x;", "mov.u32 {token_tile}, %ctaid.x;",
                "mov.u32 {head_tile}, %ctaid.y;", "mov.u32 {split}, %ctaid.z;",
                bytes = const PARTIAL_SHARED_BYTES, shared = out(reg32) shared,
                thread = out(reg32) thread, token_tile = out(reg32) token_tile,
                head_tile = out(reg32) head_tile, split = out(reg32) split,
                options(nostack),
            );
        }
        Coordinates { thread, token_tile, head_tile, split, shared }
    }};
}

/// Coordinates and tile window of the split-8 entry (distinct PTX symbol per entry).
#[inline(always)]
pub(super) fn coordinates_split8() -> Coordinates {
    window!("gdn_gating_ninfer_tile_w8")
}

/// Coordinates and tile window of the split-4 entry.
#[inline(always)]
pub(super) fn coordinates_split4() -> Coordinates {
    window!("gdn_gating_ninfer_tile_w16")
}

/// `__syncthreads()`.
#[inline(always)]
pub(super) fn barrier() {
    // SAFETY: Callers reach every barrier with all 256 CTA threads, in the same order.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

#[inline(always)]
pub(super) fn commit() {
    // SAFETY: Every thread commits exactly one (possibly empty) group per stage.
    unsafe { asm!("cp.async.commit_group;", options(nostack)) };
}

/// `cp_wait<kBf16GdnStages - 1>()`: completes all but the newest committed group.
#[inline(always)]
pub(super) fn wait_one() {
    // SAFETY: The two-stage K loop is uniform across the CTA.
    unsafe { asm!("cp.async.wait_group 1;", options(nostack)) };
}

/// Byte form of `bf16_gdn_swizzle(row, col)` for `col < 64` BF16 elements
/// (`gemm_swz64`): `byte` is the offset inside a 128-byte tile row.
#[inline(always)]
pub(super) const fn swizzle(row: u32, byte: u32) -> u32 {
    ((byte / 16) ^ (row & 7)) * 16 + (byte & 15)
}

/// NInfer `cp_async_zfill<16, Cache::cg>`; `bytes` is 16, or 0 to zero-fill.
///
/// # Safety
/// `destination` is a unique 16-byte-aligned shared address; `source` is a 16-byte-aligned
/// address inside a live global allocation, readable for 16 bytes when `bytes == 16`.
#[inline(always)]
pub(super) unsafe fn cp_async_16(destination: u32, source: *const u8, bytes: u32) {
    // SAFETY: Caller guarantees the distinct shared destination and aligned live source.
    unsafe {
        asm!(
            "cvta.to.global.u64 {global}, {source};",
            "cp.async.cg.shared.global [{destination}], [{global}], 16, {bytes};",
            global = out(reg64) _, source = in(reg64) source as u64,
            destination = in(reg32) destination, bytes = in(reg32) bytes,
            options(nostack),
        );
    }
}

/// NInfer `ldmatrix_x2` (B fragment of one n8 slab).
#[inline(always)]
pub(super) fn ldmatrix_x2(address: u32) -> [u32; 2] {
    let (r0, r1): (u32, u32);
    // SAFETY: All 32 lanes execute x2; lanes 0..16 address aligned 16-byte shared rows.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{r0}, {r1}}}, [{address}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1, address = in(reg32) address,
            options(nostack));
    }
    [r0, r1]
}

/// NInfer `ldmatrix_x4` (A fragment of one m16k16 tile).
#[inline(always)]
pub(super) fn ldmatrix_x4(address: u32) -> [u32; 4] {
    let (r0, r1, r2, r3): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes address aligned 16-byte shared rows of four 8x8 matrices.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{address}];",
            r0 = out(reg32) r0, r1 = out(reg32) r1, r2 = out(reg32) r2, r3 = out(reg32) r3,
            address = in(reg32) address, options(nostack));
    }
    [r0, r1, r2, r3]
}

/// NInfer `mma_bf16`: m16n8k16 row.col, FP32 accumulate.
#[inline(always)]
pub(super) fn mma_bf16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let [mut d0, mut d1, mut d2, mut d3] = c;
    // SAFETY: The whole warp executes the standard BF16 m16n8k16 mapping.
    unsafe {
        asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{d0}, {d1}, {d2}, {d3}}}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {{{d0}, {d1}, {d2}, {d3}}};",
            d0 = inout(reg32) d0, d1 = inout(reg32) d1,
            d2 = inout(reg32) d2, d3 = inout(reg32) d3,
            a0 = in(reg32) a[0], a1 = in(reg32) a[1],
            a2 = in(reg32) a[2], a3 = in(reg32) a[3],
            b0 = in(reg32) b[0], b1 = in(reg32) b[1], options(nomem, nostack));
    }
    [d0, d1, d2, d3]
}
