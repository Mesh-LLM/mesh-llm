use core::arch::asm;

use super::loads::{Phase, Row};

pub(super) type Accumulators = [[f32; 4]; 2];

#[inline(always)]
pub(super) fn mul(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only RN multiplication. Ordered to follow phase loads.
    unsafe {
        asm!("mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result, left = in(reg32) left, right = in(reg32) right,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
fn add(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only RN addition.
    unsafe {
        asm!("add.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result, left = in(reg32) left, right = in(reg32) right,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
fn fma(weight: f32, value: f32, accumulator: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only RN fused multiply-add.
    unsafe {
        asm!("fma.rn.f32 {result}, {weight}, {value}, {accumulator};",
            result = out(reg32) result, weight = in(reg32) weight,
            value = in(reg32) value, accumulator = in(reg32) accumulator,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
fn scale(bits: u32) -> f32 {
    let value: f32;
    // SAFETY: Register-only exact finite E4M3 conversion, SM89+.
    unsafe {
        asm!("{{ .reg .b16 code, low, high; .reg .b32 halves;",
            "cvt.u16.u32 code, {bits};", "cvt.rn.f16x2.e4m3x2 halves, code;",
            "mov.b32 {{low, high}}, halves;", "cvt.f32.f16 {value}, low; }}",
            bits = in(reg32) bits, value = out(reg32) value,
            options(nomem, nostack));
    }
    value
}

#[inline(always)]
fn code_pair(bits: u32) -> (f32, f32) {
    let low: f32;
    let high: f32;
    // SAFETY: Register-only exact E2M1 conversion, SM100a/SM120a.
    unsafe {
        asm!("{{ .reg .b8 code, unused1, unused2, unused3; .reg .b32 halves; .reg .b16 low, high;",
            "mov.b32 {{code, unused1, unused2, unused3}}, {bits};",
            "cvt.rn.f16x2.e2m1x2 halves, code;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {low}, low;", "cvt.f32.f16 {high}, high; }}",
            bits = in(reg32) bits, low = out(reg32) low, high = out(reg32) high,
            options(nomem, nostack));
    }
    (low, high)
}

#[inline(always)]
fn row(mut chains: [f32; 4], codes: [u32; 2], operand: (f32, &[u32; 8])) -> [f32; 4] {
    macro_rules! pair {
        ($pair:literal, $chain:literal) => {{
            let code = code_pair(codes[$pair / 4] >> (($pair % 4) * 8));
            let bits = operand.1[$pair];
            let low = f32::from_bits(bits << 16);
            let high = f32::from_bits(bits & 0xffff_0000);
            chains[$chain] = fma(mul(code.0, operand.0), low, chains[$chain]);
            chains[$chain + 1] = fma(mul(code.1, operand.0), high, chains[$chain + 1]);
        }};
    }
    pair!(0, 0);
    pair!(1, 2);
    pair!(2, 0);
    pair!(3, 2);
    pair!(4, 0);
    pair!(5, 2);
    pair!(6, 0);
    pair!(7, 2);
    chains
}

#[inline(always)]
pub(super) fn compute(rows: [Row; 2], loads: &Phase, acc: Accumulators) -> Accumulators {
    let gate_coefficient = mul(scale(loads.scales[0]), rows[0].inverse);
    let up_coefficient = mul(scale(loads.scales[1]), rows[1].inverse);
    [
        row(acc[0], loads.codes[0], (gate_coefficient, &loads.pairs)),
        row(acc[1], loads.codes[1], (up_coefficient, &loads.pairs)),
    ]
}

#[inline(always)]
pub(super) fn total(chains: [f32; 4]) -> f32 {
    let mut sum = add(add(add(add(0.0, chains[0]), chains[1]), chains[2]), chains[3]);
    let mut offset = 16_u32;
    while offset > 0 {
        let partner: u32;
        // SAFETY: All 32 lanes reconverge and execute full-mask shuffles uniformly.
        unsafe {
            asm!("shfl.sync.down.b32 {partner}, {sum}, {offset}, 0x1f, 0xffffffff;",
                partner = out(reg32) partner, sum = in(reg32) sum.to_bits(),
                offset = in(reg32) offset, options(nomem, nostack));
        }
        sum = add(sum, f32::from_bits(partner));
        offset >>= 1;
    }
    sum
}

#[inline(always)]
pub(super) fn silu_ninfer(value: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only current FP32 SiLU sequence, including approximate exp2.
    unsafe {
        asm!("mul.rn.f32 {temp}, {value}, 0fBFB8AA3B;",
            "ex2.approx.f32 {temp}, {temp};", "add.rn.f32 {temp}, {temp}, 0f3F800000;",
            "div.rn.f32 {result}, {value}, {temp};",
            temp = out(reg32) _, value = in(reg32) value, result = out(reg32) result,
            options(nomem, nostack));
    }
    result
}

#[inline(always)]
pub(super) fn bf16(value: f32) -> u16 {
    let bits: u16;
    // SAFETY: Register-only BF16 RNE conversion.
    unsafe {
        asm!("cvt.rn.bf16.f32 {bits}, {value};",
            bits = out(reg16) bits, value = in(reg32) value, options(nomem, nostack));
    }
    bits
}
