// SPDX-License-Identifier: Apache-2.0
//! SM120a FP8 prompt helpers. K and Q use normalized Sylvester H256.
use super::{attention_prompt_ops as ops, kv_fp8};
use core::arch::asm;

pub(super) const K: u32 = 32768;
pub(super) const VC: u32 = 49152;
pub(super) const V: u32 = 65536;
pub(super) const QS: u32 = 98304;
pub(super) const KS: u32 = 98816;
pub(super) const VS: u32 = 99072;

#[inline(always)]
pub(super) fn swizzle(row: u32, byte: u32) -> u32 {
    row * 256 + (((byte >> 4) ^ (row & 7)) << 4) + (byte & 15)
}

#[inline(always)]
pub(super) fn store(address: u32, value: u32) {
    // SAFETY: Caller supplies an aligned word in the launch-sized shared allocation.
    unsafe {
        asm!("st.shared.b32 [{a}], {v};", a=in(reg32) address, v=in(reg32) value, options(nostack))
    };
}

#[inline(always)]
pub(super) fn load(address: u32) -> u32 {
    let value: u32;
    // SAFETY: Caller supplies an initialized aligned shared word.
    unsafe {
        asm!("ld.shared.b32 {v}, [{a}];", a=in(reg32) address, v=out(reg32) value, options(nostack))
    };
    value
}

#[inline(always)]
fn shuffle(value: f32, mask: u32) -> f32 {
    let result: f32;
    // SAFETY: Every lane in the warp executes with the full active mask.
    unsafe {
        asm!("shfl.sync.bfly.b32 {r}, {v}, {m}, 31, -1;", r=out(reg32) result, v=in(reg32) value, m=in(reg32) mask, options(nomem, nostack))
    };
    result
}

/// Eight contiguous dimensions per lane; local butterflies precede warp butterflies.
#[inline(always)]
pub(super) fn hadamard(mut x: [f32; 8], lane: u32) -> [f32; 8] {
    let mut stride = 1;
    while stride < 8 {
        let mut i = 0;
        while i < 8 {
            if i & stride == 0 {
                let (a, b) = (x[i], x[i + stride]);
                x[i] = a + b;
                x[i + stride] = a - b;
            }
            i += 1;
        }
        stride *= 2;
    }
    let mut mask = 1;
    while mask < 32 {
        for value in &mut x {
            let other = shuffle(*value, mask);
            *value = if lane & mask == 0 {
                *value + other
            } else {
                other - *value
            };
        }
        mask *= 2;
    }
    x.map(|v| v * 0.0625)
}

#[inline(always)]
pub(super) fn maximum(x: &[f32; 8]) -> f32 {
    let mut m = 0.0;
    for &v in x {
        m = ops::max(m, v.abs());
    }
    let mut mask = 16;
    while mask > 0 {
        m = ops::max(m, shuffle(m, mask));
        mask >>= 1;
    }
    m
}

#[inline(always)]
pub(super) fn quantize(a: f32, b: f32) -> u32 {
    let pair: u16;
    // SAFETY: SM89+ E4M3 saturating conversion, low byte corresponds to a.
    unsafe {
        asm!("cvt.rn.satfinite.e4m3x2.f32 {p}, {b}, {a};", p=out(reg16) pair, a=in(reg32) a, b=in(reg32) b, options(nomem, nostack))
    };
    pair as u32
}

#[inline(always)]
pub(super) fn dequantize(pair: u32, scale: f32) -> u32 {
    let (a, b): (f32, f32);
    // SAFETY: Codes are finite E4M3; both values are exact in FP16 before scaling.
    unsafe {
        asm!("{{ .reg .b16 c, l, h; .reg .b32 p; cvt.u16.u32 c, {c}; cvt.rn.f16x2.e4m3x2 p, c; mov.b32 {{l,h}}, p; cvt.f32.f16 {a}, l; cvt.f32.f16 {b}, h; }}", c=in(reg32) pair, a=out(reg32) a, b=out(reg32) b, options(nomem, nostack))
    };
    ops::pack_f16x2(a * scale, b * scale)
}

#[inline(always)]
pub(super) fn split_id() -> u32 {
    let id: u32;
    // SAFETY: Special register read only.
    unsafe { asm!("mov.u32 {id}, %ctaid.z;", id=out(reg32) id, options(nomem, nostack)) };
    id
}

/// Publish rotated Q codes and per-row FP32 scales without any prefix-sized scratch.
#[inline(always)]
pub(super) unsafe fn stage_q(q: *const u16, rows: u32, q0: u32, head: u32, tid: u32, shared: u32) {
    let (lane, warp) = (tid & 31, tid >> 5);
    let mut r = warp;
    while r < 128 {
        let mut x = [0.0; 8];
        if q0 + r < rows {
            for (i, v) in x.iter_mut().enumerate() {
                // SAFETY: Guarded compact Q row; lane owns eight contiguous elements.
                *v = f32::from_bits(
                    (unsafe { *q.add((((q0 + r) * 24 + head) * 256 + lane * 8) as usize + i) }
                        as u32)
                        << 16,
                );
            }
        }
        x = hadamard(x, lane);
        let max = maximum(&x);
        let scale = if max > 0.0 { max / 448.0 } else { 1.0 };
        if lane == 0 {
            store(shared + QS + r * 4, scale.to_bits());
        }
        for pair in 0..2 {
            let i = pair * 4;
            let packed = quantize(x[i] / scale, x[i + 1] / scale)
                | (quantize(x[i + 2] / scale, x[i + 3] / scale) << 16);
            store(shared + swizzle(r, lane * 8 + i as u32), packed);
        }
        r += 8;
    }
}

/// Stage raw K/V codes with cp.async. No K dequantization is performed.
#[inline(always)]
pub(super) unsafe fn stage_codes(
    codes: *const u8,
    scales: *const u16,
    dst: u32,
    sd: u32,
    k0: u32,
    end: u32,
    head: u32,
    tid: u32,
) {
    let mut chunk = tid;
    while chunk < 1024 {
        let (row, byte) = (chunk / 16, (chunk % 16) * 16);
        let address = dst + swizzle(row, byte);
        if k0 + row < end {
            // SAFETY: Valid token-major cache row and aligned 16-byte code chunk.
            unsafe {
                ops::copy_16(
                    address,
                    codes
                        .add((((k0 + row) * 4 + head) * 256 + byte) as usize)
                        .cast(),
                )
            };
        } else {
            ops::store_zero_16(address);
        }
        chunk += 256;
    }
    if tid < 64 {
        let scale = if k0 + tid < end {
            // SAFETY: Guard matches the initialized scale prefix.
            kv_fp8::f16_to_fp32(unsafe { *scales.add(((k0 + tid) * 4 + head) as usize) })
        } else {
            0.0
        };
        store(sd + tid * 4, scale.to_bits());
    }
}

/// Issue both code planes and their scales into the released single tile buffer.
///
/// # Safety
/// The initialized cache prefix covers `end` rows. All CTA readers of the old
/// K/KS and VC/VS must finish before this call; wait and barrier before consuming.
#[inline(always)]
pub(super) unsafe fn stage_kv(
    codes: [*const u8; 2],
    scales: [*const u16; 2],
    shared: u32,
    k0: u32,
    end: u32,
    head: u32,
    tid: u32,
) {
    // SAFETY: Caller bounds the live prefix and releases both code/scale planes.
    unsafe {
        stage_codes(
            codes[0],
            scales[0],
            shared + K,
            shared + KS,
            k0,
            end,
            head,
            tid,
        );
        stage_codes(
            codes[1],
            scales[1],
            shared + VC,
            shared + VS,
            k0,
            end,
            head,
            tid,
        );
    }
    ops::commit();
}

#[inline(always)]
pub(super) fn convert_v(shared: u32, tid: u32) {
    let mut pair = tid;
    while pair < 64 * 128 {
        let (r, d) = (pair / 128, (pair % 128) * 2);
        let packed = load(shared + VC + swizzle(r, d & !3));
        let code = packed >> ((d & 2) * 8);
        let scale = f32::from_bits(load(shared + VS + r * 4));
        store(
            shared + V + ops::swizzle(r, d & !7) + (d & 7) * 2,
            dequantize(code, scale),
        );
        pair += 256;
    }
}
