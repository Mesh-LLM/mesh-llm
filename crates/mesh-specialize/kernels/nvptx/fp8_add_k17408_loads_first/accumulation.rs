use core::arch::asm;

use super::super::fp8_a16_decode::{Accumulators, fma_rn};

#[inline(always)]
fn weights(bits: u32) -> (f32, f32) {
    let first: f32;
    let second: f32;
    // SAFETY: Register-only finite E4M3x2 conversion, available on SM89+.
    unsafe {
        asm!(
            "{{ .reg .b16 codes, low, high; .reg .b32 halves;",
            "cvt.u16.u32 codes, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, codes;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {first}, low;",
            "cvt.f32.f16 {second}, high; }}",
            bits = in(reg32) bits,
            first = out(reg32) first,
            second = out(reg32) second,
            options(pure, nomem, nostack),
        )
    };
    (first, second)
}

#[inline(always)]
fn pair(chains: (f32, f32), codes: u32, values: (f32, f32)) -> (f32, f32) {
    let decoded = weights(codes);
    (
        fma_rn(decoded.0, values.0, chains.0),
        fma_rn(decoded.1, values.1, chains.1),
    )
}

#[inline(always)]
fn row(acc: [f32; 4], codes: [u32; 2], values: &[(f32, f32); 4]) -> [f32; 4] {
    let first = pair((acc[0], acc[1]), codes[0], values[0]);
    let second = pair((acc[2], acc[3]), codes[0] >> 16, values[1]);
    let first = pair(first, codes[1], values[2]);
    let second = pair(second, codes[1] >> 16, values[3]);
    [first.0, first.1, second.0, second.1]
}

#[inline(always)]
pub(super) fn phase(codes: [[u32; 2]; 2], pairs: [u32; 4], acc: Accumulators) -> Accumulators {
    let values = pairs.map(|bits| {
        (
            f32::from_bits(bits << 16),
            f32::from_bits(bits & 0xffff_0000),
        )
    });
    [row(acc[0], codes[0], &values), row(acc[1], codes[1], &values)]
}
