// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' BF16 GDN gating projection at
// d44ab584 (Neroued/ninfer): src/ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.cu
// (`bf16_gdn_gating_proj_small_t_partial_kernel<8, 512, 4>`,
// `bf16_gdn_gating_proj_small_t_split10_launch`) and bf16_gdn_gating_proj_plan.cpp
// (27B route: 2..=8 columns -> SmallTSplit10).
// Modification notice: Rust NVPTX inline-PTX port of the partial kernel only. The FP32
// partials use NInfer's `[split][token][96]` workspace layout, so the reduction is this
// repository's `gdn_gating_ninfer_finish` with `splits = 10` (fixed split order, then the
// local `gate_values` epilogue) instead of NInfer's small-T reduce kernel.
//
// Per GDN layer, rows 1..=8 (tuned for NInfer's 2..=8 route):
//
// 1. `gdn_gating_small_t_partial`, grid `[24, 10, ceil(rows / 8)]`, block 128 (4 warps, one
//    logical row each), static shared 8 KiB.
// 2. `gdn_gating_ninfer_finish` with `splits = 10`.
use super::fp8_a16_decode::{fma_rn, warp_reduce_sum};
use core::arch::asm;

/// `kN`: GDN heads.
const HEADS: u32 = 48;
/// `kK`: hidden width.
const HIDDEN: usize = 5120;
/// `kLogicalRows`: A rows then B rows.
const LOGICAL_ROWS: u32 = 2 * HEADS;
/// `kSmallTMax`: tokens per CTA.
const TOKEN_TILE: u32 = 8;
/// `kSmallTKSlice`: K elements per split.
const K_SLICE: usize = 512;
/// `kSmallTSplits`.
pub const SPLITS: u32 = (HIDDEN / K_SLICE) as u32;
/// `kSmallTRowsPerBlock`: one warp per logical row.
const ROWS_PER_BLOCK: u32 = 4;
/// `kSmallTThreads`.
const THREADS: u32 = 32 * ROWS_PER_BLOCK;
/// 16-byte vectors per token column of the K slice.
const VECTORS: u32 = (K_SLICE / 8) as u32;
/// Static shared bytes: `x_sh[8][512]` BF16.
const SHARED_BYTES: u32 = TOKEN_TILE * K_SLICE as u32 * 2;

const _: () = {
    assert!(SPLITS == 10 && HIDDEN % K_SLICE == 0);
    assert!(LOGICAL_ROWS % ROWS_PER_BLOCK == 0);
    assert!(SHARED_BYTES == 8192);
};

/// `bf16x2_bits_to_float2`: low half is `.x`, high half is `.y`.
#[inline(always)]
fn widen(bits: u32) -> (f32, f32) {
    (f32::from_bits(bits << 16), f32::from_bits(bits & 0xffff_0000))
}

/// `acc = fmaf(w, x, acc)` over the 8 BF16 pairs of one 16-byte vector, in NInfer's order.
#[inline(always)]
fn dot8(weights: [u32; 4], inputs: [u32; 4], mut accumulator: f32) -> f32 {
    let mut word = 0;
    while word < 4 {
        let (w0, w1) = widen(weights[word]);
        let (x0, x1) = widen(inputs[word]);
        accumulator = fma_rn(w0, x0, accumulator);
        accumulator = fma_rn(w1, x1, accumulator);
        word += 1;
    }
    accumulator
}

/// Shared address of the CTA input tile and the launch coordinates
/// `(thread, logical row block, split, token tile)`.
#[inline(always)]
fn window() -> (u32, [u32; 4]) {
    let (shared, thread, row_block, split, token_tile): (u32, u32, u32, u32, u32);
    // SAFETY: Declares exactly one aligned static CTA buffer (the single entry calls this
    // once) and reads special registers without memory effects.
    unsafe {
        asm!(
            ".shared .align 16 .b8 gdn_gating_small_t_x[{bytes}];",
            "mov.u32 {shared}, gdn_gating_small_t_x;",
            "mov.u32 {thread}, %tid.x;", "mov.u32 {row_block}, %ctaid.x;",
            "mov.u32 {split}, %ctaid.y;", "mov.u32 {token_tile}, %ctaid.z;",
            bytes = const SHARED_BYTES, shared = out(reg32) shared,
            thread = out(reg32) thread, row_block = out(reg32) row_block,
            split = out(reg32) split, token_tile = out(reg32) token_tile,
            options(nostack),
        );
    }
    (shared, [thread, row_block, split, token_tile])
}

/// 16-byte global load.
///
/// # Safety
/// `source` is 16-byte aligned and readable for 16 bytes.
#[inline(always)]
unsafe fn load_global(source: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller guarantees an aligned readable 16-byte global vector.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{source}];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
            source = in(reg64) source, options(readonly, nostack),
        );
    }
    [a, b, c, d]
}

/// 16-byte shared store.
///
/// # Safety
/// `address` is a 16-byte-aligned offset inside the CTA input tile.
#[inline(always)]
unsafe fn store_shared(address: u32, value: [u32; 4]) {
    // SAFETY: Caller guarantees an aligned in-bounds shared address.
    unsafe {
        asm!(
            "st.shared.v4.u32 [{address}], {{{a}, {b}, {c}, {d}}};",
            address = in(reg32) address,
            a = in(reg32) value[0], b = in(reg32) value[1],
            c = in(reg32) value[2], d = in(reg32) value[3],
            options(nostack),
        );
    }
}

/// 16-byte shared load.
///
/// # Safety
/// `address` is a 16-byte-aligned offset inside the CTA input tile written before the
/// preceding barrier.
#[inline(always)]
unsafe fn load_shared(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller guarantees an aligned in-bounds initialized shared address.
    unsafe {
        asm!(
            "ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
            address = in(reg32) address, options(readonly, nostack),
        );
    }
    [a, b, c, d]
}

/// `__syncthreads()`.
#[inline(always)]
fn barrier() {
    // SAFETY: Every thread of the CTA reaches this barrier exactly once.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
}

/// Small-T K-split partial sums of both gating projections (NInfer `<8, 512, 4>`).
///
/// CTA `(r, s, z)` stages tokens `8z..` of K slice `s` (512 BF16) in shared memory; warp
/// `w` owns logical row `4r + w` (A rows 0..48, then B rows 48..96). Each lane walks
/// vectors `lane` and `lane + 32` of the slice, accumulating `fmaf(w, x, acc)` per token in
/// element order, then the warp sums lanes with `shfl.down` offsets 16..1 and lane 0
/// stores `workspace[(s * rows + token) * 96 + row]`.
///
/// # Safety
/// Launch `grid = [24, 10, ceil(rows / 8)]`, `block = [128, 1, 1]`, no dynamic shared
/// memory, `rows >= 1`. `x` is `rows * 5120` readable BF16 values; `a_weight` and
/// `b_weight` are each `48 * 5120` readable BF16 values (row-major `[head][hidden]`); all
/// three are 16-byte aligned and unmodified during the launch. `workspace` is a 4-byte-
/// aligned writable region of `10 * rows * 96` f32 disjoint from the inputs; every element
/// is written exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_gating_small_t_partial(
    x: *const u16,
    a_weight: *const u16,
    b_weight: *const u16,
    workspace: *mut f32,
    rows: u32,
) {
    let (shared, [thread, row_block, split, token_tile]) = window();
    let token0 = token_tile * TOKEN_TILE;
    if token0 >= rows {
        return;
    }
    let columns = (rows - token0).min(TOKEN_TILE);
    let k0 = split as usize * K_SLICE;
    let mut item = thread;
    while item < columns * VECTORS {
        let (column, vector) = (item / VECTORS, item % VECTORS);
        let element = (token0 + column) as usize * HIDDEN + k0 + vector as usize * 8;
        // SAFETY: `token0 + column < rows` and `k0 + 8 * vector + 8 <= 5120`: an aligned
        // in-bounds vector of `x`; the shared offset is below 8 KiB and 16-byte aligned.
        unsafe { store_shared(shared + item * 16, load_global(x.add(element))) };
        item += THREADS;
    }
    barrier();
    let (warp, lane) = (thread / 32, thread % 32);
    let logical_row = row_block * ROWS_PER_BLOCK + warp;
    if logical_row >= LOGICAL_ROWS {
        return;
    }
    let (matrix, row) = if logical_row >= HEADS {
        (b_weight, logical_row - HEADS)
    } else {
        (a_weight, logical_row)
    };
    let weights = row as usize * HIDDEN + k0;
    let mut accumulators = [0.0_f32; TOKEN_TILE as usize];
    let mut vector = lane;
    while vector < VECTORS {
        // SAFETY: `row < 48` and the vector lies inside K slice `split` of that row.
        let w = unsafe { load_global(matrix.add(weights + vector as usize * 8)) };
        let mut token = 0;
        while token < TOKEN_TILE {
            if token < columns {
                // SAFETY: Column `token` of the tile was staged before the barrier.
                let input = unsafe { load_shared(shared + (token * VECTORS + vector) * 16) };
                accumulators[token as usize] = dot8(w, input, accumulators[token as usize]);
            }
            token += 1;
        }
        vector += 32;
    }
    let mut token = 0;
    while token < TOKEN_TILE {
        // Warp-uniform: `columns` is CTA-uniform, so every lane joins each shuffle.
        if token < columns {
            let sum = warp_reduce_sum(accumulators[token as usize]);
            if lane == 0 {
                let index = ((split * rows + token0 + token) * LOGICAL_ROWS + logical_row) as usize;
                // SAFETY: `split < 10`, `token0 + token < rows`, `logical_row < 96`.
                unsafe { workspace.add(index).write(sum) };
            }
        }
        token += 1;
    }
}
