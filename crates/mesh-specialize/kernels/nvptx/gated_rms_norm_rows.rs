use super::prefill_small_ops::{bf16, coordinates, rounded, rsqrt, shuffle};
use core::arch::asm;

#[inline(always)]
fn silu(x: f32) -> f32 {
    let out: f32;
    // SAFETY: Matches the control's explicit FP32 SiLU instructions.
    unsafe {
        asm!("{{ .reg .f32 t; mul.rn.f32 t, {x}, 0fBFB8AA3B; ex2.approx.f32 t, t; add.rn.f32 t, t, 0f3F800000; div.rn.f32 {o}, {x}, t; }}", x=in(reg32) x,o=out(reg32) out,options(nomem,nostack))
    };
    out
}

/// Eight independent 128-wide heads per CTA, unchanged four-value lane sum.
/// # Safety
/// Same ABI/alignment/extents as gdn_gated_rms_norm_ninfer.
/// Launch ceil(groups/8) CTAs of 256 threads.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_gated_rms_norm_ninfer_rows(
    x: *const u32,
    z: *const u32,
    weight: *const u32,
    output: *mut u32,
    groups: u32,
    epsilon: f32,
) {
    let (block, thread) = coordinates();
    let row = block * 8 + thread / 32;
    if row >= groups {
        return;
    }
    let lane = (thread & 31) as usize;
    let base = row as usize * 64;
    // SAFETY: Each lane owns two BF16 pairs within a live group.
    let (x0, x1) = unsafe { (*x.add(base + lane), *x.add(base + lane + 32)) };
    let (a, b, c, d) = (
        bf16(x0 as u16),
        bf16((x0 >> 16) as u16),
        bf16(x1 as u16),
        bf16((x1 >> 16) as u16),
    );
    let mut sum = a * a + b * b + c * c + d * d;
    let mut offset = 16;
    while offset > 0 {
        sum += shuffle(sum, offset);
        offset /= 2;
    }
    let inverse = rsqrt(sum * (1.0 / 128.0) + epsilon);
    let mut i = 0;
    while i < 2 {
        let pair = lane + i * 32;
        // SAFETY: Live row and shared weight cover both aligned pairs.
        let (w, g) = unsafe { (*weight.add(pair), *z.add(base + pair)) };
        let (lo, hi) = if i == 0 { (a, b) } else { (c, d) };
        let low = rounded(lo * inverse * bf16(w as u16) * silu(bf16(g as u16)));
        let high = rounded(hi * inverse * bf16((w >> 16) as u16) * silu(bf16((g >> 16) as u16)));
        // SAFETY: This lane owns the packed output pair.
        unsafe {
            output
                .add(base + pair)
                .write(u32::from(low) | (u32::from(high) << 16));
        }
        i += 1;
    }
}
