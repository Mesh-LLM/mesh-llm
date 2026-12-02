// SPDX-License-Identifier: Apache-2.0
// Rust port of NInfer 2c94555b8a74, ops/linear/kernels/fp8/fp8_a8.cu.
use super::embedding_norm::{load_partial, reduction_barrier, store_partial};
use super::fp8_quantize::fp32_abs_max;
use super::norm_v2::{high, low};
use super::prefill_small_ops::{coordinates, div, mul, shuffle, unroll};
use core::arch::{asm, global_asm};

global_asm!(".shared .align 4 .b8 ninfer_prefill_fp8_shared[36];");

#[inline(always)]
fn warp_max(mut x: f32) -> f32 {
    unroll!(offset in [16, 8, 4, 2, 1] {
        x = fp32_abs_max(x, shuffle(x, offset as u32));
    });
    x
}

macro_rules! entry {
    ($name:ident, $pairs:literal) => {
        /// # Safety
        /// Launch one 256-thread CTA per row. The BF16 input and FP8 output both
        /// cover each fixed-width row; scales cover grid X. All planes are
        /// aligned, disjoint and live through completion.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            input: *const u32,
            codes: *mut u16,
            scales: *mut f32,
            _width: u32,
        ) {
            // SAFETY: The entry supplies the fixed geometry and plane extents.
            unsafe { quantize::<$pairs>(input, codes, scales) };
        }
    };
}

entry!(ninfer_prefill_fp8_5120, 10);
entry!(ninfer_prefill_fp8_6144, 12);
entry!(ninfer_prefill_fp8_17408, 34);

#[inline(always)]
unsafe fn quantize<const PAIRS: usize>(input: *const u32, codes: *mut u16, scales: *mut f32) {
    let (row, thread) = coordinates();
    let base = row as usize * PAIRS * 256 + thread as usize;
    let mut values = [[0.0_f32; 2]; PAIRS];
    let mut maximum = 0.0_f32;
    macro_rules! for_pair {
        ($item:ident, $body:block) => {
            unroll!($item in [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
            ] { if $item < PAIRS $body });
        };
    }
    for_pair!(item, {
        // SAFETY: Each lane owns one aligned pair per item.
        let bits = unsafe { input.add(base + item * 256).read() };
        let pair = [low(bits), high(bits)];
        values[item] = pair;
        maximum = fp32_abs_max(fp32_abs_max(maximum, pair[0].abs()), pair[1].abs());
    });
    let shared: u32;
    // SAFETY: The module declares nine aligned CTA-private words.
    unsafe {
        asm!("mov.u32 {b}, ninfer_prefill_fp8_shared;", b = out(reg32) shared, options(nostack))
    };
    let lane = thread & 31;
    let maximum = warp_max(maximum);
    if lane == 0 {
        store_partial(shared, thread / 32, maximum);
    }
    reduction_barrier();
    if thread < 32 {
        let maximum = warp_max(if lane < 8 {
            load_partial(shared, lane)
        } else {
            0.0
        });
        if lane == 0 {
            store_partial(
                shared,
                8,
                if maximum > 0.0 {
                    div(maximum, 448.0)
                } else {
                    0.0
                },
            );
        }
    }
    reduction_barrier();
    let scale = load_partial(shared, 8);
    let inverse = if scale > 0.0 {
        let inverse: f32;
        // SAFETY: Register-only rounded reciprocal of the published positive scale.
        unsafe {
            asm!("rcp.rn.f32 {i}, {s};", i = out(reg32) inverse, s = in(reg32) scale,
                options(nomem, nostack))
        };
        inverse
    } else {
        0.0
    };
    for_pair!(item, {
        let [lo, hi] = values[item];
        let encoded: u16;
        // SAFETY: Register-only conversion, with the low byte in the second operand.
        unsafe {
            asm!("cvt.rn.satfinite.e4m3x2.f32 {o}, {h}, {l};",
                o = out(reg16) encoded, h = in(reg32) mul(hi, inverse),
                l = in(reg32) mul(lo, inverse), options(nomem, nostack));
            codes.add(base + item * 256).write(encoded);
        }
    });
    if thread == 0 {
        // SAFETY: CTA zero lane exclusively owns this row's scale.
        unsafe { scales.add(row as usize).write(scale) };
    }
}
