// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (+ linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4_tma.cu, common/mbarrier.cuh)
// Modification notice: Rust inline PTX for NInfer's mbarrier helpers and its
// cp.async.bulk.tensor load. The TMA form is `.shared::cluster` (NInfer uses
// `.shared::cta`), tensor maps are addressed through a generic global pointer
// rather than a `__grid_constant__` parameter, mbarrier waits poll `try_wait` and
// retry in Rust without the suspend-time hint, and a `bar.warp.sync` precedes each
// empty arrival. The dynamic shared symbol is 16-byte aligned; the kernel rounds
// its base up to 1024 bytes for 64B swizzle and requests that slack.
use core::arch::{asm, global_asm};

global_asm!(".extern .shared .align 16 .b8 nvfp4_a4_tma_shared[];");

/// `[tid.x, ctaid.x, ctaid.y, nctaid.x, nctaid.y]`.
#[inline(always)]
pub(super) fn coordinates() -> [u32; 5] {
    let (thread, x, y, grid_x, grid_y): (u32, u32, u32, u32, u32);
    // SAFETY: Special-register reads with no memory or stack effects.
    unsafe {
        asm!("mov.u32 {thread}, %tid.x;", "mov.u32 {x}, %ctaid.x;",
            "mov.u32 {y}, %ctaid.y;", "mov.u32 {gx}, %nctaid.x;",
            "mov.u32 {gy}, %nctaid.y;",
            thread = out(reg32) thread, x = out(reg32) x, y = out(reg32) y,
            gx = out(reg32) grid_x, gy = out(reg32) grid_y,
            options(nomem, nostack));
    }
    [thread, x, y, grid_x, grid_y]
}

/// Start of the launch-sized dynamic shared window (shared-window address).
#[inline(always)]
pub(super) fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Address-of an extern dynamic shared array; the launch supplies it.
    unsafe {
        asm!("mov.u32 {base}, nvfp4_a4_tma_shared;", base = out(reg32) base,
            options(nomem, nostack));
    }
    base
}

#[inline(always)]
pub(super) fn init_barrier(address: u32, arrivals: u32) {
    // SAFETY: Callers pass an 8-byte-aligned mbarrier slot inside the dynamic
    // window, initialized once by one thread before the CTA-wide barrier.
    unsafe {
        asm!("mbarrier.init.shared::cta.b64 [{address}], {arrivals};",
            address = in(reg32) address, arrivals = in(reg32) arrivals,
            options(nostack));
    }
}

#[inline(always)]
pub(super) fn fence_barrier_init() {
    // SAFETY: Publishes mbarrier initialization to the async proxy; no operands.
    unsafe { asm!("fence.mbarrier_init.release.cluster;", options(nostack)) };
}

#[inline(always)]
pub(super) fn sync_all() {
    // SAFETY: Reached by every thread of the CTA, including the producer warp.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

/// Barrier 1 across the eight consumer warps only (producer warp never joins).
#[inline(always)]
pub(super) fn sync_consumers() {
    // SAFETY: Reached by exactly the 256 consumer threads, uniformly.
    unsafe { asm!("bar.sync 1, {threads};", threads = const 256u32, options(nostack)) };
}

#[inline(always)]
pub(super) fn sync_warp() {
    // SAFETY: Called with the full warp converged.
    unsafe { asm!("bar.warp.sync 0xffffffff;", options(nostack)) };
}

/// Spin until the mbarrier phase with `parity` has completed.
#[inline(always)]
pub(super) fn wait_barrier(address: u32, parity: u32) {
    loop {
        let done: u32;
        // SAFETY: `address` is an initialized mbarrier in the dynamic window; the
        // braced block scopes its predicate, and the retry loop is plain Rust.
        unsafe {
            asm!("{{",
                ".reg .pred ready;",
                "mbarrier.try_wait.parity.shared::cta.b64 ready, [{address}], {parity};",
                "selp.u32 {done}, 1, 0, ready;",
                "}}",
                address = in(reg32) address, parity = in(reg32) parity,
                done = out(reg32) done, options(nostack));
        }
        if done != 0 {
            return;
        }
    }
}

#[inline(always)]
pub(super) fn arrive(address: u32) {
    // SAFETY: `address` is an initialized mbarrier; the arrival count was sized
    // for the arrivals each phase receives.
    unsafe {
        asm!("mbarrier.arrive.shared::cta.b64 _, [{address}];",
            address = in(reg32) address, options(nostack));
    }
}

#[inline(always)]
pub(super) fn expect_tx(address: u32, bytes: u32) {
    // SAFETY: `address` is an initialized full-barrier; `bytes` equals the sum of
    // the TMA boxes issued against it in this phase.
    unsafe {
        asm!("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{address}], {bytes};",
            address = in(reg32) address, bytes = in(reg32) bytes, options(nostack));
    }
}

/// Issue one 2-D tiled TMA load that completes on `barrier`.
///
/// # Safety
/// `map` points to a 64-byte-aligned, fully encoded 128-byte `CUtensorMap` in
/// global memory that stays live until completion; `shared[0]` is a 128-byte
/// aligned (1024-byte for swizzled maps) destination inside the dynamic window
/// that has no readers, `shared[1]` an initialized mbarrier, and
/// `coordinates` are `[column, row]` of the box origin.
#[inline(always)]
pub(super) unsafe fn load_tile(shared: [u32; 2], map: *const u8, coordinates: [i32; 2]) {
    // SAFETY: Forwarded from the function contract.
    unsafe {
        asm!("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes \
              [{destination}], [{map}, {{{column}, {row}}}], [{barrier}];",
            destination = in(reg32) shared[0], barrier = in(reg32) shared[1],
            map = in(reg64) map as u64, column = in(reg32) coordinates[0],
            row = in(reg32) coordinates[1], options(nostack));
    }
}

/// Read one aligned 32-bit word from the waited, CTA-published current stage.
#[inline(always)]
pub(super) fn word(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Aligned word inside a stage whose full barrier has completed.
    unsafe {
        asm!("ld.shared.b32 {value}, [{address}];",
            value = out(reg32) value, address = in(reg32) address, options(nostack));
    }
    value
}
