// SPDX-License-Identifier: Apache-2.0
// Rust port of NInfer 2c94555b8a74, ops/normalization/rmsnorm/kernel/cta.cuh.
// MeshLLM adaptation: optional input gather and BF16 residual/copy plane.
use super::embedding_norm::{load_partial, reduction_barrier, store_partial};
use super::norm_v2::{high, low};
use super::prefill_small_ops::{add, coordinates, div, mul, rsqrt, unroll};
use core::arch::{asm, global_asm};

global_asm!(".shared .align 4 .b8 ninfer_prefill_norm_shared[36];");

#[inline(always)]
pub(super) fn bfloat_pair(lo: f32, hi: f32) -> u32 {
    let pair: u32;
    // SAFETY: Register-only RNE conversion.
    unsafe {
        asm!("cvt.rn.bf16x2.f32 {p}, {h}, {l};", p = out(reg32) pair,
            h = in(reg32) hi, l = in(reg32) lo, options(nomem, nostack))
    };
    pair
}

#[inline(always)]
fn descending_sum(mut value: f32, offsets: &[u32], control: u32) -> f32 {
    for &offset in offsets {
        let other: f32;
        // SAFETY: All lanes in each participating warp enter with a full mask.
        unsafe {
            asm!("shfl.sync.down.b32 {o}, {x}, {s}, {c}, -1;",
                o = out(reg32) other, x = in(reg32) value, s = in(reg32) offset,
                c = in(reg32) control, options(nomem, nostack))
        };
        value = add(value, other);
    }
    value
}

/// # Safety
/// Grid X is the row count, block X is 256, and width is 5120. Each plane has
/// aligned BF16 pairs and lives through completion; `weight` covers one row.
/// A non-null `ids` indexes valid source rows; otherwise input covers the grid.
/// `branch` and `sum` may be null; all other planes are disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ninfer_prefill_rmsnorm(
    input: *const u32,
    ids: *const u32,
    branch: *const u32,
    weight: *const u32,
    sum: *mut u32,
    normalized: *mut u32,
) {
    let (row, thread) = coordinates();
    let base = row as usize * 2560;
    let source = if ids.is_null() {
        base
    } else {
        // SAFETY: The entry contract guarantees one valid source index per row.
        unsafe { ids.add(row as usize).read() as usize * 2560 }
    };
    let mut values = [0_u32; 10];
    let mut weights = [0_u32; 10];
    let mut squares = 0.0;
    unroll!(item in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] {
        let i = thread as usize + item * 256;
        // SAFETY: The lane owns this aligned pair in the input, output, and weight extents.
        let (x, w) = unsafe {
            let mut x = input.add(source + i).read();
            if !branch.is_null() {
                let b = branch.add(base + i).read();
                x = bfloat_pair(add(low(x), low(b)), add(high(x), high(b)));
            }
            if !sum.is_null() {
                sum.add(base + i).write(x);
            }
            (x, weight.add(i).read())
        };
        values[item] = x;
        weights[item] = w;
        let a = low(x);
        let b = high(x);
        let pair: f32;
        // SAFETY: This is the pin's register-only contraction: fma(lo, lo, hi*hi).
        unsafe {
            asm!("fma.rn.f32 {p}, {a}, {a}, {b};",
                p = out(reg32) pair, a = in(reg32) a, b = in(reg32) mul(b, b),
                options(nomem, nostack))
        };
        squares = add(squares, pair);
    });
    let shared: u32;
    // SAFETY: The module declares nine aligned CTA-private words.
    unsafe {
        asm!("mov.u32 {b}, ninfer_prefill_norm_shared;", b = out(reg32) shared, options(nostack))
    };
    let lane = thread & 31;
    let warp_sum = descending_sum(squares, &[16, 8, 4, 2, 1], 31);
    if lane == 0 {
        store_partial(shared, thread / 32, warp_sum);
    }
    reduction_barrier();
    if thread < 32 {
        let partial = if lane < 8 {
            load_partial(shared, lane)
        } else {
            0.0
        };
        let total = descending_sum(partial, &[4, 2, 1], 6175);
        if lane == 0 {
            store_partial(shared, 8, rsqrt(add(div(total, 5120.0), 1.0e-6)));
        }
    }
    reduction_barrier();
    let inv = load_partial(shared, 8);
    unroll!(item in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] {
        let x = values[item];
        let w = weights[item];
        let lo = mul(mul(low(x), inv), add(low(w), 1.0));
        let hi = mul(mul(high(x), inv), add(high(w), 1.0));
        // SAFETY: This lane writes one aligned, disjoint output pair in its row.
        unsafe { normalized.add(base + thread as usize + item * 256).write(bfloat_pair(lo, hi)) };
    });
}
