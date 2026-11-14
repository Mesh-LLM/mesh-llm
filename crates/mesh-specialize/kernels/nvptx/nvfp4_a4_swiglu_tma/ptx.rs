// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (+ linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4_tma.cu, common/mbarrier.cuh)
// Modification notice: Rust inline PTX for NInfer's mbarrier helpers and its
// cp.async.bulk.tensor load. The TMA destination is `.shared::cta`, as in NInfer;
// tensor maps are addressed through a generic global pointer
// rather than a `__grid_constant__` parameter, mbarrier waits poll `try_wait` and
// retry in Rust without the suspend-time hint, and a `bar.warp.sync` precedes each
// empty arrival. The dynamic shared symbol is 16-byte aligned; the kernel rounds
// its base up to 1024 bytes for 64B swizzle and requests that slack. The `_ws`
// entries add NInfer's `setmaxnreg.dec/inc` (40 / 232) and `ldmatrix` x4/x2 operand
// loads; the producer is warpgroup 2 of a 384-thread block, as in NInfer.
use core::arch::{asm, global_asm};

/// Warpgroup that holds the producers in the `_ws` entries (thread 256 issues the TMA
/// loads). Consumers are warpgroups 0 and 1, so their thread ids equal `tid.x`.
pub(crate) const PRODUCER_WARPGROUP: u32 = 2;
/// Registers per producer thread after `setmaxnreg.dec` (NInfer: 40).
const PRODUCER_REGISTERS: u32 = 40;
/// Registers per consumer thread after `setmaxnreg.inc` (NInfer: 232).
const CONSUMER_REGISTERS: u32 = 232;
/// Emit `setmaxnreg` in the `_ws` entries (`false` measures the producer warpgroup and
/// `ldmatrix` alone at the 168-register entry cap).
pub(crate) const SETMAXNREG: bool = true;
const _: () = assert!(128 * PRODUCER_REGISTERS + 256 * CONSUMER_REGISTERS <= 65_536);
const _: () = assert!(PRODUCER_REGISTERS % 8 == 0 && CONSUMER_REGISTERS % 8 == 0);

// 1,024-byte alignment makes the TMA entries' `(base + 1023) & !1023` rounding a no-op,
// so `fp8_a8_prefill_tma_mxf8_s2` can request shared without the alignment slack.
global_asm!(".extern .shared .align 1024 .b8 nvfp4_a4_tma_shared[];");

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

/// `wait_barrier` with `mbarrier.try_wait`'s suspend-time hint (PTX ISA 7.8, sm_90+): a thread
/// whose phase is incomplete may sleep for up to `ticks` ns, or until the phase completes,
/// instead of re-polling. Completion semantics are those of `wait_barrier`.
#[inline(always)]
pub(crate) fn wait_barrier_suspend(address: u32, parity: u32, ticks: u32) {
    loop {
        let done: u32;
        // SAFETY: As `wait_barrier`; `ticks` is a plain 32-bit time hint.
        unsafe {
            asm!("{{",
                ".reg .pred ready;",
                "mbarrier.try_wait.parity.shared::cta.b64 ready, [{address}], {parity}, {ticks};",
                "selp.u32 {done}, 1, 0, ready;",
                "}}",
                address = in(reg32) address, parity = in(reg32) parity,
                ticks = in(reg32) ticks, done = out(reg32) done, options(nostack));
        }
        if done != 0 {
            return;
        }
    }
}

/// NInfer `cta_mbarrier_wait` suspend-time hint (`kSuspendTicks`, 10,000,000 ns).
pub(crate) const SUSPEND_TICKS: u32 = 0x0098_9680;

/// `wait_barrier` (`HINT == false`) or `wait_barrier_suspend` at `SUSPEND_TICKS`; both return
/// only after the same phase completes, so the choice cannot change any value read after it.
#[inline(always)]
pub(crate) fn wait<const HINT: bool>(address: u32, parity: u32) {
    if HINT {
        wait_barrier_suspend(address, parity, SUSPEND_TICKS);
    } else {
        wait_barrier(address, parity);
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
        asm!("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes \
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

/// True for the 128 producer threads of a 384-thread `_ws` block; every other thread
/// (`tid.x < 256`) is a consumer and its `tid.x` is its consumer index.
#[inline(always)]
pub(crate) fn is_producer(thread: u32) -> bool {
    thread / 128 == PRODUCER_WARPGROUP
}

/// Producer warp gives back registers down to 40 per thread.
///
/// # Safety
/// All four producer warps execute it converged with the same value; the entry allocation
/// is 168 registers (see the entry contract).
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
/// registers released by the producer warpgroup covers the request.
///
/// # Safety
/// All eight consumer warps (warpgroups 0 and 1, complete) execute it converged with
/// the same value, after the CTA barrier, and the entry allocation is 168.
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
