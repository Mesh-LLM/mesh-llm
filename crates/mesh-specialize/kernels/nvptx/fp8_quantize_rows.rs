//! One CTA per activation row; retain packed BF16 inputs across the maximum reduction.
use super::fp8_quantize::{encode_e4m3fn_rne, fp32_abs_max};
use super::prefill_small_ops::{bf16, coordinates, div, shuffle, unroll};
use core::arch::{asm, global_asm};

global_asm!(".shared .align 4 .b8 prefill_small_fp8_maxima[32];");

#[inline(always)]
fn scratch() -> u32 {
    let base: u32;
    // SAFETY: The sole module-scope declaration supplies eight warp maxima.
    unsafe {
        asm!("mov.u32 {b}, prefill_small_fp8_maxima;", b = out(reg32) base, options(nostack))
    };
    base
}

/// # Safety
/// Same allocations/ABI as fp8_quantize_bf16, width 5120, 6144, or 17408.
/// Launch rows CTAs of 256 threads; input is four-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_quantize_bf16_rows(
    input: *const u32,
    codes: *mut u16,
    scales: *mut f32,
    width: u32,
) {
    // SAFETY: The host admits only these row widths to the packed register path.
    unsafe {
        match width {
            5120 => quantize::<10>(input, codes, scales),
            6144 => quantize::<12>(input, codes, scales),
            17408 => quantize::<34>(input, codes, scales),
            _ => {}
        }
    }
}

#[inline(always)]
unsafe fn quantize<const PAIRS: usize>(input: *const u32, codes: *mut u16, scales: *mut f32) {
    let (row, thread) = coordinates();
    let pairs = PAIRS as u32 * 256;
    let base = row as usize * pairs as usize;
    // Every index below is an unrolled constant (items above PAIRS fold away), so
    // `values` is register-resident instead of a runtime-indexed local array.
    let mut values = [0_u32; PAIRS];
    let mut maximum = 0.0_f32;
    unroll!(item in [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    ] {
        if item < PAIRS {
            // SAFETY: Each lane loads one aligned BF16 pair within its row.
            let bits = unsafe { *input.add(base + thread as usize + item * 256) };
            values[item] = bits;
            maximum = fp32_abs_max(maximum, bf16(bits as u16).abs());
            maximum = fp32_abs_max(maximum, bf16((bits >> 16) as u16).abs());
        }
    });
    let mut offset = 16;
    while offset > 0 {
        maximum = fp32_abs_max(maximum, shuffle(maximum, offset));
        offset /= 2;
    }
    let shared = scratch();
    if thread & 31 == 0 {
        let address = shared + (thread / 32) * 4;
        // SAFETY: Eight warp leaders write separate shared words.
        unsafe {
            asm!("st.shared.f32 [{a}], {v};", a = in(reg32) address, v = in(reg32) maximum, options(nostack))
        };
    }
    // SAFETY: Every CTA thread reaches the barrier before reading warp maxima.
    unsafe { asm!("bar.sync 0;", options(nostack)) };
    maximum = 0.0;
    let mut warp = 0;
    while warp < 8 {
        let value: f32;
        let address = shared + warp * 4;
        // SAFETY: All eight shared words were initialized before the barrier.
        unsafe {
            asm!("ld.shared.f32 {v}, [{a}];", v = out(reg32) value, a = in(reg32) address, options(nostack))
        };
        maximum = fp32_abs_max(maximum, value);
        warp += 1;
    }
    let raw = div(maximum, 448.0);
    let scale = if raw == 0.0 { 1.0 } else { raw };
    if thread == 0 {
        // SAFETY: One scale per CTA row.
        unsafe { scales.add(row as usize).write(scale) };
    }
    let encode = |b: u16| {
        let scaled = div(bf16(b), scale);
        ((b & 0x8000) >> 8) as u8 | encode_e4m3fn_rne(scaled.abs())
    };
    unroll!(item in [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
    ] {
        if item < PAIRS {
            let bits = values[item];
            let pair =
                u16::from(encode(bits as u16)) | (u16::from(encode((bits >> 16) as u16)) << 8);
            // SAFETY: The lane owns this output code pair, disjoint from other lanes.
            unsafe { codes.add(base + thread as usize + item * 256).write(pair) };
        }
    });
}
