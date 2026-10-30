// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' NVFP4 activation quantizer at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/linear/nvfp4/nvfp4_a4_quantize.cuh and nvfp4_codec.cuh.
// Modification notice: Rust NVPTX port keeping NInfer's one-thread-per-16-value
// group mapping, vector loads and hardware E4M3 scale conversion, while
// reproducing this crate's `nvfp4_quantize_bf16` arithmetic: scale
// `(amax / 6) * global_scale`, zero scale replaced by 0.125, values divided by
// `decoded / global_scale`, E2M1 nearest-even with the input sign, and the
// per-group effective-scale output.

use core::arch::asm;

const GROUP_VALUES: usize = 16;

#[inline(always)]
fn thread_index() -> usize {
    let block: u32;
    let size: u32;
    let thread: u32;
    // SAFETY: Reads the calling thread's launch coordinates without memory effects.
    unsafe {
        asm!(
            "mov.u32 {block}, %ctaid.x;",
            "mov.u32 {size}, %ntid.x;",
            "mov.u32 {thread}, %tid.x;",
            block = out(reg32) block,
            size = out(reg32) size,
            thread = out(reg32) thread,
            options(nomem, nostack),
        )
    };
    block as usize * size as usize + thread as usize
}

#[inline(always)]
fn load_v4(address: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: The caller guarantees a readable, 16-byte-aligned 16-byte span.
    unsafe {
        asm!(
            "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{address}];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            address = in(reg64) address,
            options(readonly, nostack),
        )
    };
    [a, b, c, d]
}

#[inline(always)]
fn divide_rn(numerator: f32, denominator: f32) -> f32 {
    let quotient: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!(
            "div.rn.f32 {quotient}, {numerator}, {denominator};",
            quotient = out(reg32) quotient,
            numerator = in(reg32) numerator,
            denominator = in(reg32) denominator,
            options(nomem, nostack),
        )
    };
    quotient
}

#[inline(always)]
fn multiply_rn(left: f32, right: f32) -> f32 {
    let product: f32;
    // SAFETY: Scalar FP32 operation without memory or stack effects.
    unsafe {
        asm!(
            "mul.rn.f32 {product}, {left}, {right};",
            product = out(reg32) product,
            left = in(reg32) left,
            right = in(reg32) right,
            options(nomem, nostack),
        )
    };
    product
}

/// Nearest-even, saturating-finite E4M3FN code of a nonnegative finite value.
#[inline(always)]
fn encode_e4m3fn(value: f32) -> u8 {
    let pair: u32;
    // SAFETY: Register-only conversion; the low byte holds the second operand.
    unsafe {
        asm!(
            "{{",
            ".reg .b16 packed;",
            "cvt.rn.satfinite.e4m3x2.f32 packed, {zero}, {value};",
            "cvt.u32.u16 {pair}, packed;",
            "}}",
            pair = out(reg32) pair,
            zero = in(reg32) 0.0_f32,
            value = in(reg32) value,
            options(nomem, nostack),
        )
    };
    (pair & 0xff) as u8
}

#[inline(always)]
fn decode_e4m3fn(code: u8) -> f32 {
    let exponent = (code >> 3) as u32;
    let mantissa = (code & 7) as u32;
    if exponent == 0 {
        mantissa as f32 * (1.0_f32 / 512.0_f32)
    } else {
        f32::from_bits(((exponent + 120) << 23) | (mantissa << 20))
    }
}

/// E2M1 magnitude code with nearest-even ties for values clamped to `[0, 6]`.
#[inline(always)]
fn encode_e2m1_magnitude(magnitude: f32) -> u32 {
    u32::from(magnitude > 0.25)
        + u32::from(magnitude >= 0.75)
        + u32::from(magnitude > 1.25)
        + u32::from(magnitude >= 1.75)
        + u32::from(magnitude > 2.5)
        + u32::from(magnitude >= 3.5)
        + u32::from(magnitude > 5.0)
}

#[inline(always)]
fn encode_value(bits: u32, effective: f32) -> u32 {
    let value = f32::from_bits(bits << 16);
    let scaled = divide_rn(value, effective);
    let magnitude = f32::from_bits(scaled.to_bits() & 0x7fff_ffff);
    let bounded = if magnitude > 6.0 { 6.0 } else { magnitude };
    ((bits >> 12) & 0x8) | encode_e2m1_magnitude(bounded)
}

/// Quantize row-major BF16 activations into packed signed NVFP4 E2M1 groups,
/// one thread per 16-value group, bit-identical to `nvfp4_quantize_bf16`.
///
/// # Safety
/// Launch `grid = [ceil(rows * width / 16 / 256), 1, 1]` and
/// `block = [256, 1, 1]`. `rows` must be 1..=2048 and `width` a multiple of 16
/// in 16..=32768; `global_scale` must be finite and positive. `input` must be
/// 16-byte aligned and cover `rows * width` readable BF16 values; `packed` must
/// be 8-byte aligned and cover `rows * width / 2` writable bytes; `scales` and
/// `effective` must cover `rows * width / 16` writable `u8` and `f32` elements.
/// Buffers must be disjoint and live until completion; input values must be finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_quantize_ninfer(
    input: *const u16,
    packed: *mut u8,
    scales: *mut u8,
    effective: *mut f32,
    rows: u32,
    width: u32,
    global_scale: f32,
) {
    let group = thread_index();
    if group >= rows as usize * width as usize / GROUP_VALUES {
        return;
    }
    // SAFETY: The group lies inside the 16-byte-aligned input extent.
    let first = load_v4(unsafe { input.add(group * GROUP_VALUES) });
    // SAFETY: Same group, second 16-byte half.
    let second = load_v4(unsafe { input.add(group * GROUP_VALUES + 8) });
    let (codes, scale_code, effective_scale) = quantize_group(first, second, global_scale);
    // SAFETY: This thread owns the aligned output group and its scale slots.
    unsafe {
        packed.cast::<u64>().add(group).write(codes);
        scales.add(group).write(scale_code);
        effective.add(group).write(effective_scale);
    }
}

/// Existing quantizer arithmetic shared with the fused norm row epilogue.
#[inline(always)]
pub(super) fn quantize_group(
    [w0, w1, w2, w3]: [u32; 4],
    [w4, w5, w6, w7]: [u32; 4],
    global_scale: f32,
) -> (u64, u8, f32) {
    let magnitude = |word: u32| ((word << 16) & 0x7fff_0000).max(word & 0x7fff_0000);
    let amax_bits = magnitude(w0)
        .max(magnitude(w1))
        .max(magnitude(w2))
        .max(magnitude(w3))
        .max(magnitude(w4))
        .max(magnitude(w5))
        .max(magnitude(w6))
        .max(magnitude(w7));
    let amax = f32::from_bits(amax_bits);

    let encoded = encode_e4m3fn(multiply_rn(divide_rn(amax, 6.0), global_scale));
    let scale_code = if encoded == 0 { 0x20 } else { encoded };
    let effective_scale = divide_rn(decode_e4m3fn(scale_code), global_scale);

    // Straight-line per word keeps the eight words in registers (no local frame).
    let byte = |word: u32| {
        u64::from(
            encode_value(word & 0xffff, effective_scale)
                | (encode_value(word >> 16, effective_scale) << 4),
        )
    };
    let codes = byte(w0)
        | (byte(w1) << 8)
        | (byte(w2) << 16)
        | (byte(w3) << 24)
        | (byte(w4) << 32)
        | (byte(w5) << 40)
        | (byte(w6) << 48)
        | (byte(w7) << 56);
    (codes, scale_code, effective_scale)
}
