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

mod e2m1;
pub(super) mod tiled_scales;
use e2m1::{encode_e2m1_magnitude, sign_byte};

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
pub(super) fn load_v4(address: *const u16) -> [u32; 4] {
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
pub(super) fn encode_e4m3fn(value: f32) -> u8 {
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
pub(super) fn decode_e4m3fn(code: u8) -> f32 {
    let exponent = (code >> 3) as u32;
    let mantissa = (code & 7) as u32;
    if exponent == 0 {
        mantissa as f32 * (1.0_f32 / 512.0_f32)
    } else {
        f32::from_bits(((exponent + 120) << 23) | (mantissa << 20))
    }
}

/// `|value / effective|` (`div.rn`) clamped to the E2M1 maximum 6: finite, nonnegative.
#[inline(always)]
fn bounded_magnitude(bits: u32, effective: f32) -> f32 {
    let value = f32::from_bits(bits << 16);
    let scaled = divide_rn(value, effective);
    let magnitude = f32::from_bits(scaled.to_bits() & 0x7fff_ffff);
    if magnitude > 6.0 { 6.0 } else { magnitude }
}

#[inline(always)]
fn encode_value(bits: u32, effective: f32) -> u32 {
    ((bits >> 12) & 0x8) | encode_e2m1_magnitude(bounded_magnitude(bits, effective))
}

/// Hardware E2M1 codes of eight magnitudes in `[0, 6]`, ordered (low, high) per BF16
/// word: byte `i` is word `i`, its low value in the low nibble. `cvt` stores operand
/// `a` in the upper nibble, so the high value is `a`. On this domain `.rn` is the
/// software encoder's nearest-even (see `prefill-fused-quant-packed-20261107.md`).
#[inline(always)]
pub(super) fn e2m1x8_magnitudes(m: [f32; 8]) -> u32 {
    let codes: u32;
    // SAFETY: Register-only conversions; the scoped `.b8` registers do not escape.
    unsafe {
        asm!(
            "{{",
            ".reg .b8 c0, c1, c2, c3;",
            "cvt.rn.satfinite.e2m1x2.f32 c0, {h0}, {l0};",
            "cvt.rn.satfinite.e2m1x2.f32 c1, {h1}, {l1};",
            "cvt.rn.satfinite.e2m1x2.f32 c2, {h2}, {l2};",
            "cvt.rn.satfinite.e2m1x2.f32 c3, {h3}, {l3};",
            "mov.b32 {codes}, {{c0, c1, c2, c3}};",
            "}}",
            codes = out(reg32) codes,
            l0 = in(reg32) m[0],
            h0 = in(reg32) m[1],
            l1 = in(reg32) m[2],
            h1 = in(reg32) m[3],
            l2 = in(reg32) m[4],
            h2 = in(reg32) m[5],
            l3 = in(reg32) m[6],
            h3 = in(reg32) m[7],
            options(nomem, nostack),
        )
    };
    codes
}

/// Four packed code bytes of four BF16 words, equal to `byte(word)` in `quantize_group`.
#[inline(always)]
fn encode_words_packed(words: [u32; 4], effective: f32) -> u32 {
    let low = |word: u32| bounded_magnitude(word & 0xffff, effective);
    let high = |word: u32| bounded_magnitude(word >> 16, effective);
    let magnitudes = e2m1x8_magnitudes([
        low(words[0]),
        high(words[0]),
        low(words[1]),
        high(words[1]),
        low(words[2]),
        high(words[2]),
        low(words[3]),
        high(words[3]),
    ]);
    magnitudes
        | sign_byte(words[0])
        | (sign_byte(words[1]) << 8)
        | (sign_byte(words[2]) << 16)
        | (sign_byte(words[3]) << 24)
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

/// `nvfp4_quantize_ninfer` with the hardware E2M1 encoder (`quantize_group_packed`,
/// the same code, scale and effective bytes) and an optional effective plane (E-1).
///
/// # Safety
/// Same as `nvfp4_quantize_ninfer`, except that `effective` may be null, in which case
/// no effective scale is stored. A non-null `effective` covers `rows * width / 16` f32.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_quantize_ninfer_packed(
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
    let (codes, scale_code, effective_scale) = quantize_group_packed(first, second, global_scale);
    // SAFETY: This thread owns the aligned output group and its scale slots.
    unsafe {
        packed.cast::<u64>().add(group).write(codes);
        scales.add(group).write(scale_code);
        if !effective.is_null() {
            effective.add(group).write(effective_scale);
        }
    }
}

/// Group scale code (zero replaced by 0x20) and effective scale of eight BF16 words.
#[inline(always)]
fn group_scale(
    [w0, w1, w2, w3]: [u32; 4],
    [w4, w5, w6, w7]: [u32; 4],
    global_scale: f32,
) -> (u8, f32) {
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
    (
        scale_code,
        divide_rn(decode_e4m3fn(scale_code), global_scale),
    )
}

/// `quantize_group` with the E2M1 codes from paired hardware conversions
/// (`prefill_fused_quant_packed`, `nvfp4_quantize_ninfer_packed`). Same scale,
/// effective scale and code bytes.
#[inline(always)]
pub(super) fn quantize_group_packed(
    first: [u32; 4],
    second: [u32; 4],
    global_scale: f32,
) -> (u64, u8, f32) {
    let (scale_code, effective_scale) = group_scale(first, second, global_scale);
    let codes = u64::from(encode_words_packed(first, effective_scale))
        | (u64::from(encode_words_packed(second, effective_scale)) << 32);
    (codes, scale_code, effective_scale)
}

/// Existing quantizer arithmetic shared with the fused norm row epilogue.
#[inline(always)]
pub(super) fn quantize_group(
    [w0, w1, w2, w3]: [u32; 4],
    [w4, w5, w6, w7]: [u32; 4],
    global_scale: f32,
) -> (u64, u8, f32) {
    let (scale_code, effective_scale) =
        group_scale([w0, w1, w2, w3], [w4, w5, w6, w7], global_scale);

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
