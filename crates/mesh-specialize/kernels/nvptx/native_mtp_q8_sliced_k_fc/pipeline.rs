// SPDX-License-Identifier: Apache-2.0
// Two-slot schedule for the existing C8 staging, consume and reduction owners.
use super::{Operands, Tile, consume, ptx, reduce_store, staging};
use core::arch::asm;

const SLOT_BYTES: u32 = 16896;

#[inline(always)]
fn base() -> u32 {
    let base: u32;
    // SAFETY: CTA-local storage; both SLOT_BYTES-strided slots are 16-byte aligned.
    unsafe {
        asm!(
            "{{ .shared .align 16 .b8 fc_pipeline_tile[{bytes}];",
            "mov.u32 {base}, fc_pipeline_tile; }}",
            bytes = const SLOT_BYTES * 2,
            base = out(reg32) base, options(nostack),
        );
    }
    base
}

#[inline(always)]
pub(super) unsafe fn contract(operands: Operands) {
    let (thread, block) = ptx::coordinates();
    let first = ptx::window() * 5;
    // CTA-uniform, before any shared access or barrier.
    if first >= operands.tokens {
        return;
    }
    let operands = Operands {
        codes: operands.codes,
        scales: operands.scales,
        // SAFETY: Caller provides exactly tokens rows and first < tokens.
        input: unsafe { operands.input.add((first * 10240) as usize) },
        // SAFETY: Same live-row bound for the caller's disjoint writable output.
        output: unsafe { operands.output.add((first * 5120) as usize) },
        tokens: (operands.tokens - first).min(5),
    };
    let slot0 = base();
    let mut tile = Tile {
        operands: &operands,
        shared: slot0,
        row0: block * 16,
        thread,
    };
    let mut acc = [0.0; 4];
    // SAFETY: The caller supplies complete aligned planes; slot 0 has no readers.
    // issue commits each thread's copies, including RuntimeActive input masking.
    unsafe { staging::issue::<true>(&tile, 0) };
    ptx::wait();
    ptx::barrier();
    for iteration in 0..20 {
        let next = Tile {
            operands: &operands,
            shared: slot0 + ((iteration + 1) & 1) * SLOT_BYTES,
            row0: tile.row0,
            thread,
        };
        if iteration + 1 < 20 {
            // SAFETY: next is disjoint from the ready slot. On reuse, the previous
            // iteration's CTA barrier proves all warps finished reading next.
            // Exactly one new committed group per thread can be outstanding.
            unsafe { staging::issue::<true>(&next, iteration + 1) };
        }
        acc = consume::<true>(&tile, iteration, acc);
        if iteration + 1 < 20 {
            // Wait for this thread's copies, then publish every thread's next tile
            // and finish every warp's current-slot reads before any later reuse.
            ptx::wait();
            ptx::barrier();
            tile.shared = next.shared;
        }
    }
    // Iteration 19 issued no copies; iteration 18 drained its copy group before
    // advancing. reduce_store's initial CTA barrier ends all consumption before
    // slot 0 becomes reduction scratch, even though the last tile used slot 1.
    tile.shared = slot0;
    reduce_store(&tile, acc);
}
