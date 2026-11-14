// SPDX-License-Identifier: Apache-2.0
// Derived from the Rust NInfer d44ab584 TMA port in nvfp4_a4_linear_add_tma.rs.
// Modification: eleven consumer warps partition the same 256x128 output tile into
// 32 stripes of 16x64. Warps 0..10 own three token-adjacent stripes of one 64-column
// half (warps 0..4 columns 0..63, warps 5..9 columns 64..127, tokens 48*(w%5)..+48);
// warp 10 owns tokens 240..255 of both halves. Warp 11 produces. No setmaxnreg or
// cross-warp reductions.
use super::{empty, epilogue, full, produce, tile_at, Maps, Work, SHARED_BYTES, STAGES};
use crate::nvfp4_a4_prefill::{Acc, ZERO};
use crate::nvfp4_a4_swiglu_tma::{
    fragment::{accumulate_loaded, Lanes, Origin},
    ptx,
};
use core::arch::asm;

const CONSUMERS: u32 = 352;
const CONSUMER_WARPS: u32 = CONSUMERS / 32;
const THREADS: u32 = CONSUMERS + 32;
type StripeAcc = [[Acc; 8]; 3];
// Register evidence (ptxas 13.4, sm_120a): the first layout (stripes 3w..3w+2, mixed
// column halves, two Lanes) needed 190 registers unconstrained and spilled 36 B at the
// 168 cap. Column-uniform ownership needs one Lanes and one weight fragment per column
// for all three stripes. The tail warp keeps two Lanes but only 64 accumulators.
// Producer maps are not live in consumer code. Both roles use the SAME static
// allocation (setmaxnreg needs whole warpgroups; warp 11 shares one with consumers).
// Cap 168: 12 warps / 4 SM sub-partitions = 3 warps each, 3*32*168 = 16,128
// of 16,384 registers; CTA 384*168 = 64,512 of 65,536. A fourth warp on a
// sub-partition would lower the cap to 128, so adding a twelfth consumer is worse.
// The host rejects any local storage; parent ptxas/SASS must confirm zero spills.
const _: () = assert!(THREADS == 384 && 3 * 32 * 168 <= 16_384);
const _: () = assert!(THREADS * 168 <= 65_536 && SHARED_BYTES == 87_104);

/// First token row and column half of consumer `thread`'s stripes: warps 0..4 and
/// 5..9 cover tokens 0..239 of columns 0..63 and 64..127 in 48-row blocks; warp 10
/// covers tokens 240..255 starting at column 0 (its second stripe is column 64).
#[inline(always)]
fn owner(thread: u32) -> (u32, u32) {
    let warp = thread / 32;
    if warp == CONSUMER_WARPS - 1 {
        (240, 0)
    } else {
        ((warp % 5) * 48, (warp / 5) * 64)
    }
}

/// Consumer-only epilogue barrier; producer warp 11 never joins barrier 1.
#[inline(always)]
fn sync_consumers() {
    // SAFETY: All 352 consumer threads reach both calls in the same order. Barrier
    // 0 is used only for CTA initialization, so its participants cannot mix here.
    unsafe { asm!("bar.sync 1, 352;", options(nostack)) };
}

// Column-outer loads: one B fragment per column feeds every stripe. Each
// accumulator still sees K128 tiles ascending, then K64 half 0 followed by half 1.
// Literal indices scalarize all accumulators. The tail warp's two stripes share a
// token row, so one activation fragment feeds both column halves.
macro_rules! half {
    ($acc:ident, $first:ident, $second:ident, $tile:ident, $half:literal, $tail:ident) => {{
        let a0 = $first.activation::<$half>($tile, 0);
        let (a1, a2) = if $tail {
            (a0, a0)
        } else {
            (
                $first.activation::<$half>($tile, 16),
                $first.activation::<$half>($tile, 32),
            )
        };
        macro_rules! column {
            ($c:literal) => {{
                let offset = [$c * 8, ($c % 4) * 128 + ($c / 4) * 4];
                let w = $first.weight::<$half>($tile, offset);
                $acc[0][$c] = accumulate_loaded(a0, w, $acc[0][$c]);
                if $tail {
                    let w = $second.weight::<$half>($tile, offset);
                    $acc[1][$c] = accumulate_loaded(a1, w, $acc[1][$c]);
                } else {
                    $acc[1][$c] = accumulate_loaded(a1, w, $acc[1][$c]);
                    $acc[2][$c] = accumulate_loaded(a2, w, $acc[2][$c]);
                }
            }};
        }
        column!(0);
        column!(1);
        column!(2);
        column!(3);
        column!(4);
        column!(5);
        column!(6);
        column!(7);
    }};
}

/// Same Lanes word mapping as `_ldm`, with warp-owned stripe origins.
///
/// # Safety
/// Called by complete consumer warps after initialization. TAIL iff warp == 10.
/// Entry contracts cover all stages. The caller rejoins all consumers before epilogue.
#[inline(always)]
unsafe fn consume<const TAIL: bool>(work: Work, thread: u32) -> StripeAcc {
    let lane = thread & 31;
    let (token, column) = owner(thread);
    let first = Lanes::new(
        lane,
        Origin {
            token_row: token,
            weight_row: column,
            scale_block: column / 32,
        },
    );
    // Only the tail warp reads `second` (the 64..127 half of its token rows).
    let second = Lanes::new(
        lane,
        Origin {
            token_row: token,
            weight_row: 64,
            scale_block: 2,
        },
    );
    let mut acc = [[ZERO; 8]; 3];
    for k_tile in 0..work.k / 128 {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
        ptx::sync_warp();
        let tile = tile_at(work.base, k_tile);
        half!(acc, first, second, tile, 0, TAIL);
        half!(acc, first, second, tile, 1, TAIL);
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
    }
    acc
}

/// Stage the stripes through the unchanged residual-add epilogue.
///
/// # Safety
/// All 352 consumers call this after their final MMA; each owns its listed stripes.
/// The entry contract covers output and residual, including exact aliasing.
#[inline(always)]
unsafe fn finish(output: epilogue::Epilogue, thread: u32, acc: StripeAcc) {
    let lane = thread & 31;
    let (token0, column0) = owner(thread);
    // The epilogue aliases the code stages. No writer may start until every warp
    // has finished its final MMA read, including the shorter final consumer warp.
    sync_consumers();
    macro_rules! stripe {
        ($r:literal, $token:expr, $column:expr) => {{
            let token = $token + lane / 4;
            let column = $column + (lane & 3) * 2;
            macro_rules! store {
                ($c:literal) => {
                    // SAFETY: Each stripe owns a disjoint 16x64 rectangle. No stripe 32.
                    unsafe { output.stage([token, column + $c * 8], acc[$r][$c]) };
                };
            }
            store!(0);
            store!(1);
            store!(2);
            store!(3);
            store!(4);
            store!(5);
            store!(6);
            store!(7);
        }};
    }
    stripe!(0, token0, column0);
    if thread < 320 {
        stripe!(1, token0 + 16, column0);
        stripe!(2, token0 + 32, column0);
    } else {
        stripe!(1, token0, 64);
    }
    // All residual reads precede any output write, preserving residual == out.
    sync_consumers();
    if thread < 256 {
        // SAFETY: Existing finish uses stride 256, so only threads 0..256 copy
        // the complete staged tile. All 352 consumers published it above.
        unsafe { output.finish::<256>(thread) };
    }
}

/// Dedicated-producer down projection; EXACT arithmetic relative to `_tma_ldm`.
///
/// # Safety
/// SM120a, block [384,1,1], grid [n/128,ceil(m/256),1], 87,104 dynamic shared
/// bytes with the function limit raised. The loader adds `.maxnreg 168`; the
/// selected function must have zero local bytes. Maps, dimensions, factor,
/// allocation lifetimes and residual/out aliasing follow the parent `_tma` entry.
/// Per-output K order, block-scaled `mma_nvfp4`, mul.rn, add.rn and BF16 RNE match
/// `_ldm`. No split-K, extra rounding or changed quantization is introduced.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma_ws2(
    _a: *const u8,
    _w: *const u8,
    _sa: *const u8,
    _sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
    map_a: *const u8,
    map_sa: *const u8,
    map_w: *const u8,
    map_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 384 || tile_n * 128 >= n || tile_m * 256 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 256,
        column: tile_n * 128,
        k,
    };
    if thread == CONSUMERS {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), CONSUMER_WARPS);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    if thread >= CONSUMERS {
        if thread == CONSUMERS {
            let maps = Maps {
                a: map_a,
                sa: map_sa,
                w: map_w,
                sw: map_sw,
            };
            // SAFETY: One producer after init; each empty phase retires eleven
            // consumer warps before reuse, including paired scale-slot readers.
            unsafe { produce::<false>(maps, work) };
        }
        return;
    }
    let output = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [work.row, work.column],
    };
    // SAFETY: Both branches are warp-uniform. Warp 10 owns only the last two
    // stripes; all others own three. There are no named barriers in either branch.
    let acc = unsafe {
        if thread < 320 {
            consume::<false>(work, thread)
        } else {
            consume::<true>(work, thread)
        }
    };
    // SAFETY: All consumer warps rejoin at the same epilogue barrier sites.
    unsafe { finish(output, thread, acc) };
}
