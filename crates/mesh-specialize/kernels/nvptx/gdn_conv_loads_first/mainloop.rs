//! Private two-phase ordered loads; baseline four-chain arithmetic is unchanged.

use super::super::fp8_a16_decode::{Accumulators, WarpRows, fma_rn};
use core::arch::asm;

#[inline(always)]
unsafe fn codes(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: Caller provides an aligned readable 8-byte span. The pointer
    // register carries its device address; no integer-to-pointer reconstruction.
    unsafe {
        asm!(
            "ld.global.nc.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low,
            high = out(reg32) high,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [low, high]
}

#[inline(always)]
unsafe fn activations(pointer: *const u16) -> [u32; 4] {
    let (first, second, third, fourth): (u32, u32, u32, u32);
    // SAFETY: Caller provides a 16-byte aligned readable eight-element BF16 span.
    unsafe {
        asm!(
            "ld.global.v4.u32 {{{first}, {second}, {third}, {fourth}}}, [{pointer}];",
            first = out(reg32) first,
            second = out(reg32) second,
            third = out(reg32) third,
            fourth = out(reg32) fourth,
            pointer = in(reg64) pointer as u64,
            options(readonly, nostack),
        )
    };
    [first, second, third, fourth]
}

#[inline(always)]
fn decode_codes(bits: u32) -> (f32, f32) {
    let first: f32;
    let second: f32;
    // SAFETY: Register-only exact finite E4M3FN conversion on SM89+.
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
fn pair(chains: (f32, f32), bits: u32, values: (f32, f32)) -> (f32, f32) {
    let weights = decode_codes(bits);
    (fma_rn(weights.0, values.0, chains.0), fma_rn(weights.1, values.1, chains.1))
}

#[inline(always)]
fn row(acc: [f32; 4], codes: [u32; 2], values: &[(f32, f32); 4]) -> [f32; 4] {
    let (chain0, chain1) = pair((acc[0], acc[1]), codes[0], values[0]);
    let (chain2, chain3) = pair((acc[2], acc[3]), codes[0] >> 16, values[1]);
    let (chain0, chain1) = pair((chain0, chain1), codes[1], values[2]);
    let (chain2, chain3) = pair((chain2, chain3), codes[1] >> 16, values[3]);
    [chain0, chain1, chain2, chain3]
}

#[inline(always)]
fn accumulate(codes: [[u32; 2]; 2], pairs: [u32; 4], acc: Accumulators) -> Accumulators {
    let values = pairs.map(|bits| {
        (f32::from_bits(bits << 16), f32::from_bits(bits & 0xffff_0000))
    });
    [row(acc[0], codes[0], &values), row(acc[1], codes[1], &values)]
}

/// # Safety
/// Same pointer and K contract as `fp8_a16_decode::mainloop`.
#[inline(always)]
pub(super) unsafe fn run(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
    k: u32,
) -> Accumulators {
    // These conversions widen on NVPTX64.
    let width = k as usize;
    let lane_value = warp.lane * 8;
    // SAFETY: Clamped rows stay in the selected matrix and lane_value < 256.
    let (mut sources, mut input) = unsafe {
        (warp.rows.map(|row| weight.add(row.min(warp.n - 1) * width + lane_value)), input.add(lane_value))
    };
    let mut remaining = width / 256;
    let mut acc: Accumulators = [[0.0; 4]; 2];
    while remaining >= 2 {
        // SAFETY: Two complete phases remain. Both rows are independently clamped.
        unsafe {
            let row0_phase0 = codes(sources[0]);
            let row1_phase0 = codes(sources[1]);
            let row0_phase1 = codes(sources[0].add(256));
            let row1_phase1 = codes(sources[1].add(256));
            let pairs0 = activations(input);
            let pairs1 = activations(input.add(256));
            acc = accumulate([row0_phase0, row1_phase0], pairs0, acc);
            acc = accumulate([row0_phase1, row1_phase1], pairs1, acc);
        }
        // Final lane-relative pointers can pass one-past; they are not dereferenced.
        sources = sources.map(|pointer| pointer.wrapping_add(512));
        input = input.wrapping_add(512);
        remaining -= 2;
    }
    if remaining == 1 {
        // SAFETY: This last complete phase ends at K for every lane.
        unsafe {
            let row0 = codes(sources[0]);
            let row1 = codes(sources[1]);
            let pairs = activations(input);
            acc = accumulate([row0, row1], pairs, acc);
        }
    }
    acc
}
