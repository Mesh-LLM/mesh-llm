//! CTA Hadamard and FP8 conversion primitives for grouped KV attention.
use super::{attention_prompt_ops as ops, attention_split_math as math, kv_fp8 as codec};
use core::arch::{asm, global_asm};

// One module-scope CTA workspace. Declaring it inside `scratch()`'s inline asm emitted a
// `.shared` definition at every inlined call site, which ptxas rejects as a duplicate.
global_asm!(".shared .align 16 .b8 kv_fp8_hadamard_scratch[1024];");

#[inline(always)]
pub(super) fn store(address: u32, value: u32) {
    math::store_word(address, value);
}

#[inline(always)]
pub(super) fn load(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Callers bound aligned addresses within their published CTA scratch.
    unsafe { asm!("ld.shared.b32 {v}, [{a}];", v=out(reg32)value, a=in(reg32)address, options(nostack)); }
    value
}

#[inline(always)]
pub(super) fn store_byte(address: u32, value: u8) {
    // SAFETY: Each caller owns one byte within its CTA's Q-code tile.
    unsafe { asm!("st.shared.u8 [{a}], {v};", a=in(reg32)address, v=in(reg32)u32::from(value), options(nostack)); }
}

/// Each of 128 threads owns channels t and t+128. All threads call uniformly.
#[inline(always)]
pub(super) fn transform(values: &mut [f32; 2], thread: usize, scratch: u32) {
    let mut stride = 1;
    while stride < 256 {
        for i in 0..2 {
            store(scratch + ((thread + i * 128) * 4) as u32, values[i].to_bits());
        }
        ops::barrier();
        for i in 0..2 {
            let channel = thread + i * 128;
            let other = f32::from_bits(load(scratch + ((channel ^ stride) * 4) as u32));
            values[i] = if channel & stride == 0 { values[i] + other } else { other - values[i] };
        }
        ops::barrier();
        stride *= 2;
    }
    values[0] *= 1.0 / 16.0;
    values[1] *= 1.0 / 16.0;
}

#[inline(always)]
pub(super) fn maximum(values: [f32; 2], thread: usize, scratch: u32) -> f32 {
    store(scratch + thread as u32 * 4, values[0].abs().max(values[1].abs()).to_bits());
    ops::barrier();
    let mut stride = 64;
    while stride > 0 {
        if thread < stride {
            let a = load(scratch + thread as u32 * 4);
            let b = load(scratch + (thread + stride) as u32 * 4);
            store(scratch + thread as u32 * 4, a.max(b));
        }
        ops::barrier();
        stride /= 2;
    }
    f32::from_bits(load(scratch))
}

#[inline(always)]
pub(super) fn quantize(value: f32) -> u8 {
    let bits: u16;
    // SAFETY: Register conversion saturates finite values; upper byte encodes value.
    unsafe { asm!("cvt.rn.satfinite.e4m3x2.f32 {v}, {x}, 0.0;", v=out(reg16)bits, x=in(reg32)value, options(nomem, nostack)); }
    (bits >> 8) as u8
}

#[inline(always)]
fn half(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Register-only round-to-nearest binary16 conversion.
    unsafe { asm!("cvt.rn.f16.f32 {v}, {x};", v=out(reg16)bits, x=in(reg32)value, options(nomem, nostack)); }
    bits
}

#[inline(always)]
pub(super) fn dequant_pair(codes: u16, scale: f32) -> u32 {
    let pair: u32;
    // SAFETY: Cached finite E4M3 pairs convert exactly into FP16 registers.
    unsafe { asm!("cvt.rn.f16x2.e4m3x2 {v}, {x};", v=out(reg32)pair, x=in(reg16)codes, options(nomem, nostack)); }
    ops::pack_f16x2(codec::f16_to_fp32(pair as u16) * scale, codec::f16_to_fp32((pair >> 16) as u16) * scale)
}

#[inline(always)]
fn scratch() -> u32 {
    let base: u32;
    // SAFETY: A CTA-private 1024-byte transform workspace, reused after barriers.
    unsafe { asm!("mov.u32 {b}, kv_fp8_hadamard_scratch;", b=out(reg32)base, options(pure, nomem, nostack)); }
    base
}

/// Encode a BF16 row through H/16 without BF16 rounding of the rotated values.
/// # Safety
/// Uniform 128-thread CTA; source and code rows contain 256 elements, scale/status
/// contain one element. Allocations are disjoint, aligned, and live until completion.
#[inline(always)]
pub(super) unsafe fn encode_row(input: *const u16, codes: *mut u8, scales: *mut u16, status: *mut u32, thread: usize) {
    let mut values = [0.0; 2];
    for i in 0..2 {
        // SAFETY: Each thread reads two channels within the supplied row.
        values[i] = unsafe { f32::from_bits(u32::from(input.add(thread + i * 128).read()) << 16) };
    }
    let base = scratch();
    transform(&mut values, thread, base);
    // SAFETY: The caller supplies a complete exclusively owned destination row.
    unsafe { encode_values(values, codes, scales, status, thread); }
}

/// Encode two values per thread without rotating, preserving the ordinary V basis.
/// # Safety
/// Same destination extent and uniform CTA contract as encode_row.
#[inline(always)]
pub(super) unsafe fn encode_values(values: [f32; 2], codes: *mut u8, scales: *mut u16, status: *mut u32, thread: usize) {
    let base = scratch();
    let maximum = maximum(values, thread, base);
    let mut bits = if maximum == 0.0 { 0x3c00 } else { half(math::divide(maximum, 448.0)).max(1) };
    if codec::f16_to_fp32(bits) * 448.0 < maximum { bits += 1; }
    let valid = maximum.is_finite() && bits < 0x7c00;
    let scale = if valid { codec::f16_to_fp32(bits) } else { 1.0 };
    if thread == 0 {
        // SAFETY: Thread zero exclusively owns the row metadata.
        unsafe { scales.write(if valid { bits } else { 0x3c00 }); status.write(if valid { 0 } else { 2 }); }
    }
    for i in 0..2 {
        // SAFETY: Each channel has exactly one writer within the supplied code row.
        unsafe { codes.add(thread + i * 128).write(if valid { quantize(math::divide(values[i], scale)) } else { 0 }); }
    }
}

/// Scratch-path rotated K encoder.
/// # Safety
/// Grid [rows,1,1], block [128,1,1]; aligned disjoint input [rows,256] BF16,
/// codes [rows,256] u8, scales [rows] FP16 and status [rows] u32, rows<=262144.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn kv_fp8_encode_bf16_width256_hadamard(input: *const u16, codes: *mut u8, scales: *mut u16, status: *mut u32, rows: u32) {
    let (thread, row, _) = math::coordinates();
    if row >= rows { return; }
    // SAFETY: CTA row is bounded by the launch contract.
    unsafe { encode_row(input.add(row as usize * 256), codes.add(row as usize * 256), scales.add(row as usize), status.add(row as usize), thread as usize); }
}

/// Decode rotated K and apply H/16 again, restoring the original basis.
/// # Safety
/// Same allocation contract as the ordinary decoder, block [128,1,1].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn kv_fp8_decode_bf16_width256_hadamard(codes: *const u8, scales: *const u16, output: *mut u16, status: *mut u32, rows: u32) {
    let (thread, row, _) = math::coordinates();
    if row >= rows { return; }
    let mut values = [0.0; 2];
    // SAFETY: Each CTA owns one bounded cache row.
    let scale = unsafe { codec::f16_to_fp32(scales.add(row as usize).read()) };
    for i in 0..2 {
        // SAFETY: Two in-row channels per thread, initialized cache codes.
        values[i] = unsafe { codec::decode_e4m3fn(codes.add(row as usize * 256 + thread as usize + i * 128).read()) * scale };
    }
    transform(&mut values, thread as usize, scratch());
    for i in 0..2 {
        // SAFETY: Each thread writes its two unique output channels.
        unsafe { output.add(row as usize * 256 + thread as usize + i * 128).write(math::round_bf16(values[i])); }
    }
    if thread == 0 {
        // SAFETY: Thread zero owns this row's status.
        unsafe { status.add(row as usize).write(0); }
    }
}
