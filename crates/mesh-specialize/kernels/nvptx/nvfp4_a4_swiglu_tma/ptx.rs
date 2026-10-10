// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (+ linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4_tma.cu, common/mbarrier.cuh)
// Modification notice: Rust inline PTX for NInfer's mbarrier helpers and its
// cp.async.bulk.tensor load. The TMA form is `.shared::cluster` (NInfer uses
// `.shared::cta`), tensor maps are addressed through a generic global pointer
// rather than a `__grid_constant__` parameter, mbarrier waits poll `try_wait` and
// retry in Rust without the suspend-time hint, and a `bar.warp.sync` precedes each
// empty arrival. The dynamic shared symbol is 16-byte aligned; the kernel rounds
// its base up to 1024 bytes for 64B swizzle and requests that slack. The `_ws`
// entries add NInfer's `setmaxnreg.dec/inc` (40 / 232) and `ldmatrix` x4/x2 operand
// loads; the producer is one warp of a 288-thread block, placed at `PRODUCER_WARP`
// (NInfer: a 128-thread producer warpgroup in a 384-thread block).
use core::arch::{asm, global_asm};

/// Warp that issues every TMA load in the `_ws` entries. It is the last warp (8) so the
/// eight consumer warps are exactly warpgroups 0 and 1: `setmaxnreg.sync.aligned` must be
/// executed by all warps of a warpgroup with one value, and a producer in warp 0 would
/// share warpgroup 0 with consumer warps 1..3. Consumer thread ids then equal `tid.x`.
pub(crate) const PRODUCER_WARP: u32 = 8;
/// Registers per producer thread after `setmaxnreg.dec` (NInfer: 40).
const PRODUCER_REGISTERS: u32 = 40;
/// Registers per consumer thread after `setmaxnreg.inc` (NInfer: 232).
const CONSUMER_REGISTERS: u32 = 232;
/// Emit `setmaxnreg` in the `_ws` entries. A 288-thread block ends in a one-warp partial
/// warpgroup (warps 8..), and PTX requires `setmaxnreg.sync.aligned` from every warp of
/// a warpgroup: unproven on hardware. `false` measures the producer warp and `ldmatrix`
/// alone (the entry allocation must still be capped at 224 registers by the host).
pub(crate) const SETMAXNREG: bool = true;
const _: () = assert!(32 * PRODUCER_REGISTERS + 256 * CONSUMER_REGISTERS <= 65_536);
const _: () = assert!(PRODUCER_REGISTERS % 8 == 0 && CONSUMER_REGISTERS % 8 == 0);

global_asm!(".extern .shared .align 16 .b8 nvfp4_a4_tma_shared[];");

/// `[tid.x, ctaid.x, ctaid.y, nctaid.x, nctaid.y]`.
#[inline(always)]
pub(crate) fn coordinates() -> [u32; 5] {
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
pub(crate) fn shared_base() -> u32 {
    let base: u32;
    // SAFETY: Address-of an extern dynamic shared array; the launch supplies it.
    unsafe {
        asm!("mov.u32 {base}, nvfp4_a4_tma_shared;", base = out(reg32) base,
            options(nomem, nostack));
    }
    base
}

#[inline(always)]
pub(crate) fn init_barrier(address: u32, arrivals: u32) {
    // SAFETY: Callers pass an 8-byte-aligned mbarrier slot inside the dynamic
    // window, initialized once by one thread before the CTA-wide barrier.
    unsafe {
        asm!("mbarrier.init.shared::cta.b64 [{address}], {arrivals};",
            address = in(reg32) address, arrivals = in(reg32) arrivals,
            options(nostack));
    }
}

#[inline(always)]
pub(crate) fn fence_barrier_init() {
    // SAFETY: Publishes mbarrier initialization to the async proxy; no operands.
    unsafe { asm!("fence.mbarrier_init.release.cluster;", options(nostack)) };
}

#[inline(always)]
pub(crate) fn sync_all() {
    // SAFETY: Reached by every thread of the CTA, including the producer warp.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

/// Barrier 1 across the eight consumer warps only (producer warp never joins).
#[inline(always)]
pub(crate) fn sync_consumers() {
    // SAFETY: Reached by exactly the 256 consumer threads, uniformly.
    unsafe { asm!("bar.sync 1, {threads};", threads = const 256u32, options(nostack)) };
}

#[inline(always)]
pub(crate) fn sync_warp() {
    // SAFETY: Called with the full warp converged.
    unsafe { asm!("bar.warp.sync 0xffffffff;", options(nostack)) };
}

/// Spin until the mbarrier phase with `parity` has completed.
#[inline(always)]
pub(crate) fn wait_barrier(address: u32, parity: u32) {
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
pub(crate) fn arrive(address: u32) {
    // SAFETY: `address` is an initialized mbarrier; the arrival count was sized
    // for the arrivals each phase receives.
    unsafe {
        asm!("mbarrier.arrive.shared::cta.b64 _, [{address}];",
            address = in(reg32) address, options(nostack));
    }
}

#[inline(always)]
pub(crate) fn expect_tx(address: u32, bytes: u32) {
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
pub(crate) unsafe fn load_tile(shared: [u32; 2], map: *const u8, coordinates: [i32; 2]) {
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
pub(crate) fn word(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Aligned word inside a stage whose full barrier has completed.
    unsafe {
        asm!("ld.shared.b32 {value}, [{address}];",
            value = out(reg32) value, address = in(reg32) address, options(nostack));
    }
    value
}

/// True for the 32 producer threads of a 288-thread `_ws` block; every other thread
/// (`tid.x < 256`) is a consumer and its `tid.x` is its consumer index.
#[inline(always)]
pub(crate) fn is_producer(thread: u32) -> bool {
    thread / 32 == PRODUCER_WARP
}

/// Producer warp gives back registers down to 40 per thread.
///
/// # Safety
/// All 32 lanes of the producer warp execute it converged, and every warp of the same
/// warpgroup executes the same `setmaxnreg.dec` value; the kernel's entry allocation
/// must be 216..=224 registers (see the entry contract).
#[inline(always)]
pub(crate) unsafe fn release_registers() {
    if SETMAXNREG {
        // SAFETY: Forwarded from the function contract; no memory operands.
        unsafe {
            asm!("setmaxnreg.dec.sync.aligned.u32 {registers};",
                registers = const PRODUCER_REGISTERS, options(nostack));
        }
    }
}

/// Consumer warps request registers up to 232 per thread; blocks until the pool of
/// registers released by the producer warp covers the request.
///
/// # Safety
/// All eight consumer warps (warpgroups 0 and 1, complete) execute it converged with
/// the same value, after the CTA barrier, and the entry allocation is 216..=224.
#[inline(always)]
pub(crate) unsafe fn acquire_registers() {
    if SETMAXNREG {
        // SAFETY: Forwarded from the function contract; no memory operands.
        unsafe {
            asm!("setmaxnreg.inc.sync.aligned.u32 {registers};",
                registers = const CONSUMER_REGISTERS, options(nostack));
        }
    }
}

/// Four 8x8 b16 matrices; matrix `i` rows come from the addresses of lanes `8i..8i+8`,
/// and lane `l` receives word `l % 4` of row `l / 4` of matrix `i` in result `i`.
/// Callers run it converged on all 32 lanes, each passing a 16-byte-aligned row of 16
/// bytes inside a waited, CTA-published stage.
#[inline(always)]
pub(crate) fn ldmatrix_x4(address: u32) -> [u32; 4] {
    let (d0, d1, d2, d3): (u32, u32, u32, u32);
    // SAFETY: Aligned in-stage row address per lane; the consumer loop calls this
    // with the whole warp converged (`.sync.aligned`).
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{d0}, {d1}, {d2}, {d3}}}, [{address}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
            address = in(reg32) address, options(nostack));
    }
    [d0, d1, d2, d3]
}

/// Two 8x8 b16 matrices from the addresses of lanes 0..16 (lanes 16..32 pass valid
/// addresses too; the hardware ignores them). Same calling rules as `ldmatrix_x4`.
#[inline(always)]
pub(crate) fn ldmatrix_x2(address: u32) -> [u32; 2] {
    let (d0, d1): (u32, u32);
    // SAFETY: Aligned in-stage row address per lane; called with the warp converged.
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{d0}, {d1}}}, [{address}];",
            d0 = out(reg32) d0, d1 = out(reg32) d1,
            address = in(reg32) address, options(nostack));
    }
    [d0, d1]
}
