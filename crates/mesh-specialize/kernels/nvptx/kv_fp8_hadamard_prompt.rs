// SPDX-License-Identifier: Apache-2.0
//! Lane-local rotated K encoder. Input is the just-appended BF16 scratch, not prefix.
use super::{attention_prompt_fp8_mma_ops as fp, attention_prompt_ops as ops, kv_fp8};
use core::arch::asm;

#[inline(always)]
fn scale_bits(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Finite nonnegative scale conversion, clamped below by caller.
    unsafe {
        asm!("cvt.rn.f16.f32 {b}, {v};", b=out(reg16) bits, v=in(reg32) value, options(nomem,nostack))
    };
    bits
}

/// Encode normalized H256(K) as E4M3 with represented FP16 scale.
///
/// # Safety
/// Grid [rows,1,1], block [32,1,1]. Input rows*256 BF16, codes rows*256 bytes,
/// scales rows FP16, status rows u32. All disjoint and live until completion.
/// This entry changes only K; V uses the existing unrotated encoder.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_kv_append_fp8_hadamard_prompt(
    input: *const u16,
    codes: *mut u8,
    scales: *mut u16,
    status: *mut u32,
    rows: u32,
) {
    let (row, _, lane) = ops::coordinates();
    if row >= rows || lane >= 32 {
        return;
    }
    let mut x = [0.0; 8];
    let mut invalid = 0_u32;
    for (i, v) in x.iter_mut().enumerate() {
        // SAFETY: Guarded row, each lane owns eight dimensions.
        *v = f32::from_bits(
            (unsafe { *input.add(row as usize * 256 + lane as usize * 8 + i) } as u32) << 16,
        );
        if !v.is_finite() {
            invalid = 1;
            *v = 0.0;
        }
    }
    let flags: u32;
    // SAFETY: All 32 lanes participate; reduction propagates nonfinite status.
    unsafe {
        asm!("redux.sync.or.b32 {f}, {v}, -1;", f=out(reg32) flags, v=in(reg32) invalid, options(nomem,nostack))
    };
    x = fp::hadamard(x, lane);
    let maximum = fp::maximum(&x);
    let mut bits = if maximum > 0.0 {
        scale_bits(maximum / 448.0).max(1)
    } else {
        0x3c00
    };
    if kv_fp8::f16_to_fp32(bits) * 448.0 < maximum {
        bits += 1;
    }
    let flags = flags | if bits >= 0x7c00 { 2 } else { 0 };
    if flags != 0 {
        bits = 0x3c00;
    }
    let scale = kv_fp8::f16_to_fp32(bits);
    for pair in 0..4 {
        let i = pair * 2;
        let code = if flags == 0 {
            fp::quantize(x[i] / scale, x[i + 1] / scale)
        } else {
            0
        };
        // SAFETY: Unique two-byte pair inside the guarded output row.
        unsafe {
            codes
                .add(row as usize * 256 + lane as usize * 8 + i)
                .cast::<u16>()
                .write(code as u16);
        }
    }
    if lane == 0 {
        // SAFETY: One lane owns metadata for this row.
        unsafe {
            scales.add(row as usize).write(bits);
            status.add(row as usize).write(flags);
        }
    }
}
