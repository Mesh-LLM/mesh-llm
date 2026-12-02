// SPDX-License-Identifier: Apache-2.0
// Rust port of NInfer 2c94555b8a74, ops/common/quant/nvfp4.cuh and
// ops/linear/kernels/nvfp4/nvfp4_a4_quantize.cuh, with MeshLLM's row-major planes.
use super::fp8_quantize::fp32_abs_max;
use super::norm_v2::{high, low};
use super::nvfp4_quantize_ninfer::{decode_e4m3fn, e2m1x8_magnitudes, encode_e4m3fn, load_v4};
use super::prefill_small_ops::{coordinates, div, mul, unroll};
use core::arch::asm;

/// # Safety
/// Launch 256 threads per CTA and ceil(groups / 256) CTAs, one lane per group.
/// Input covers `groups * 16` finite BF16 values and is 16-byte aligned.
/// Codes cover `groups * 8` bytes and are eight-byte aligned. Scales and the
/// optional FP32 effective plane cover `groups` elements. All live planes are
/// disjoint and valid through completion. Divisor is positive and finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ninfer_prefill_nvfp4(
    input: *const u16,
    codes: *mut u8,
    scales: *mut u8,
    effective: *mut f32,
    groups: u32,
    divisor: f32,
) {
    let (block, lane) = coordinates();
    let task = block * 256 + lane;
    if task >= groups {
        return;
    }
    let group = task as usize;
    // SAFETY: Both vector loads are aligned and within the lane's input group.
    let (first, second) = unsafe {
        (
            load_v4(input.add(group * 16)),
            load_v4(input.add(group * 16 + 8)),
        )
    };
    let [a, b, c, d] = first;
    let [e, f, g, h] = second;
    let words = [a, b, c, d, e, f, g, h];
    let mut pairs = [[0.0_f32; 2]; 8];
    let mut max_abs = 0.0;
    unroll!(i in [0, 1, 2, 3, 4, 5, 6, 7] {
        let pair = [low(words[i]), high(words[i])];
        pairs[i] = pair;
        max_abs = fp32_abs_max(fp32_abs_max(max_abs, pair[0].abs()), pair[1].abs());
    });
    let scale = encode_e4m3fn(div(mul(divisor, max_abs), 6.0));
    let decoded = decode_e4m3fn(scale);
    let [lo, hi] = if scale == 0 {
        [0, 0]
    } else {
        let quant = |value| div(mul(value, divisor), decoded);
        let pack = |[[x0, y0], [x1, y1], [x2, y2], [x3, y3]]: [[f32; 2]; 4]| {
            e2m1x8_magnitudes([
                quant(x0),
                quant(y0),
                quant(x1),
                quant(y1),
                quant(x2),
                quant(y2),
                quant(x3),
                quant(y3),
            ])
        };
        let [a, b, c, d, e, f, g, h] = pairs;
        [pack([a, b, c, d]), pack([e, f, g, h])]
    };
    // SAFETY: The lane owns an aligned, disjoint 8-byte code span and two scale slots.
    unsafe {
        asm!("st.global.v2.u32 [{p}], {{{lo}, {hi}}};", p = in(reg64) codes.add(group * 8),
            lo = in(reg32) lo, hi = in(reg32) hi, options(nostack));
        scales.add(group).write(scale);
        if !effective.is_null() {
            effective.add(group).write(div(decoded, divisor));
        }
    }
}
