// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' src/ops/linear_attention/gated_delta_net/recurrence/
// chunked/prepare.cu (`prepare_kernel<true>`, the `Normalize` branch) at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d.
// Modification notice: Rust NVPTX port that reads BF16 Q/K straight from the causal-conv
// output row and normalizes them in registers, so `gdn_qk_norm` and its FP32 Q/K
// intermediates are not needed. The squared-sum reduction reproduces `gdn_qk_norm`'s
// 256-thread shared-memory halving tree bit for bit with 16-lane butterfly shuffles, and
// the scale/rounding sequence (`sqrt.rn`, `div.rn`, `mul.rn`) is the same.
use super::prepare::{prepare_with, Rows, Tile};
use super::STATE_DIM;
use core::arch::asm;

const EPSILON: f32 = 1.0e-6_f32;

/// # Safety
/// `pointer` addresses eight readable BF16 values at a 16-byte boundary.
#[inline(always)]
unsafe fn ld_global_v4_u32(pointer: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller guarantees the readable aligned vector.
    unsafe {
        asm!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{pointer}];",
            a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
            pointer = in(reg64) pointer as u64, options(nostack, readonly));
    }
    [a, b, c, d]
}

#[inline(always)]
fn mul_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!("mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result, left = in(reg32) left, right = in(reg32) right,
            options(pure, nomem, nostack));
    }
    result
}

#[inline(always)]
fn add_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!("add.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result, left = in(reg32) left, right = in(reg32) right,
            options(pure, nomem, nostack));
    }
    result
}

#[inline(always)]
fn div_rn(numerator: f32, denominator: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!("div.rn.f32 {result}, {numerator}, {denominator};",
            result = out(reg32) result, numerator = in(reg32) numerator,
            denominator = in(reg32) denominator, options(pure, nomem, nostack));
    }
    result
}

#[inline(always)]
fn sqrt_rn(value: f32) -> f32 {
    let result: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!("sqrt.rn.f32 {result}, {value};",
            result = out(reg32) result, value = in(reg32) value,
            options(pure, nomem, nostack));
    }
    result
}

/// `__shfl_xor_sync(0xffffffff, value, delta)` with `delta < 16`: stays inside the
/// aligned 16-lane group that owns one tile row.
#[inline(always)]
fn shfl_xor(value: f32, delta: u32) -> f32 {
    let result: f32;
    // SAFETY: Every lane of the warp reaches this shuffle with the full mask.
    unsafe {
        asm!("shfl.sync.bfly.b32 {result}, {value}, {delta}, 31, -1;",
            result = out(reg32) result, value = in(reg32) value, delta = in(reg32) delta,
            options(nomem, nostack));
    }
    result
}

/// Broadcast lane 0 of the aligned 16-lane group (`c = ((32 - 16) << 8) | 0x1f`).
#[inline(always)]
fn shfl_group_leader(value: f32) -> f32 {
    let result: f32;
    // SAFETY: Every lane of the warp reaches this shuffle with the full mask.
    unsafe {
        asm!("shfl.sync.idx.b32 {result}, {value}, 0, 0x101f, -1;",
            result = out(reg32) result, value = in(reg32) value,
            options(nomem, nostack));
    }
    result
}

/// Eight BF16 values in four packed words, element 0 in the low half of word 0.
#[inline(always)]
fn unpack(words: [u32; 4]) -> [f32; 8] {
    let [w0, w1, w2, w3] = words;
    let (low, high) = (|w: u32| f32::from_bits(w << 16), |w: u32| f32::from_bits(w & 0xffff_0000));
    [low(w0), high(w0), low(w1), high(w1), low(w2), high(w2), low(w3), high(w3)]
}

/// `sum of squares` over the 128 columns of one row, as `gdn_qk_norm`'s tree.
///
/// Thread `j` of the row's 16 threads holds columns `8j..8j+8`. The control halves a
/// 256-wide array (strides 128 [adds zeros], 64, 32, 16, 8, 4, 2, 1); strides 64..8
/// pair threads `j` and `j + 8/4/2/1`, which the butterfly reproduces (addition is
/// commutative), and strides 4..1 stay inside the thread that ends with column group 0.
#[inline(always)]
fn row_square_sum(values: [f32; 8]) -> f32 {
    let squares = values.map(|x| mul_rn(x, x));
    let fold = |p: [f32; 8], delta: u32| p.map(|x| add_rn(x, shfl_xor(x, delta)));
    let [d0, d1, d2, d3, d4, d5, d6, d7] = fold(fold(fold(fold(squares, 8), 4), 2), 1);
    let (e0, e1, e2, e3) = (add_rn(d0, d4), add_rn(d1, d5), add_rn(d2, d6), add_rn(d3, d7));
    shfl_group_leader(add_rn(add_rn(e0, e2), add_rn(e1, e3)))
}

/// `1 / sqrt(sum + epsilon)` with the control's `sqrt.rn` then `div.rn`.
#[inline(always)]
fn inverse_norm(sum: f32) -> f32 {
    div_rn(1.0_f32, sqrt_rn(add_rn(sum, EPSILON)))
}

/// `prepare` with the Q/K L2 normalization of `gdn_qk_norm` fused in.
///
/// `qkv` is the BF16 causal-conv output `[tokens][(2 * qk_heads + value_heads) * 128]`
/// (Q heads, K heads, V heads); only Q and K are read. Q is scaled by `1/sqrt(128)`
/// after normalization. Other inputs and both workspaces are as for
/// `gdn_chunk_ninfer_prepare`, whose output this entry reproduces bit for bit when fed
/// the FP32 Q/K that `gdn_qk_norm` writes for the same `qkv`.
///
/// # Safety
/// As `gdn_chunk_ninfer_prepare`, with `qkv` 16-byte aligned and covering
/// `tokens * (2 * qk_heads + value_heads) * 128` BF16 values. Launch grid
/// `[value_heads * ceil(tokens / 16), 1, 1]`, block `[256, 1, 1]`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk_ninfer_prepare_fused(
    qkv: *const u16,
    g: *const f32,
    beta: *const u16,
    qk_workspace: *mut u8,
    control_workspace: *mut u8,
    tokens: u32,
    qk_heads: u32,
    value_heads: u32,
) {
    let row_elements = u64::from(2 * qk_heads + value_heads) * u64::from(STATE_DIM);
    let key_offset = u64::from(qk_heads) * u64::from(STATE_DIM);
    let load = |r: Rows| -> Tile {
        let (q_words, k_words) = if r.row < r.length {
            let base = u64::from(r.start + r.row) * row_elements
                + u64::from(r.qh) * u64::from(STATE_DIM)
                + u64::from(r.col);
            // SAFETY: Row is inside the token extent; Q and K groups are 16-byte aligned.
            unsafe {
                (
                    ld_global_v4_u32(qkv.add(base as usize)),
                    ld_global_v4_u32(qkv.add((base + key_offset) as usize)),
                )
            }
        } else {
            ([0; 4], [0; 4])
        };
        let (q, k) = (unpack(q_words), unpack(k_words));
        let (q_inverse, k_inverse) =
            (inverse_norm(row_square_sum(q)), inverse_norm(row_square_sum(k)));
        let width_root = sqrt_rn(128.0_f32);
        let [q0, q1, q2, q3, q4, q5, q6, q7] =
            q.map(|x| div_rn(mul_rn(x, q_inverse), width_root));
        let [k0, k1, k2, k3, k4, k5, k6, k7] = k.map(|x| mul_rn(x, k_inverse));
        ([q0, q1, q2, q3], [q4, q5, q6, q7], [k0, k1, k2, k3], [k4, k5, k6, k7])
    };
    // SAFETY: The entry contract is the body contract.
    unsafe {
        prepare_with(load, g, beta, [qk_workspace, control_workspace], [tokens, qk_heads, value_heads]);
    }
}
