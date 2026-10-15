use core::arch::asm;

use super::super::fp8_a16_decode::{Accumulators, WarpRows, fma_rn};

struct Phase {
    codes: [[u32; 2]; 2],
    pairs: [u32; 4],
}

#[inline(always)]
unsafe fn load_codes(pointer: *const u8) -> [u32; 2] {
    let low: u32;
    let high: u32;
    // SAFETY: Caller supplies an immutable, 8-byte aligned readable code pack.
    unsafe {
        asm!("ld.global.nc.L1::no_allocate.v2.u32 {{{low}, {high}}}, [{pointer}];",
            low = out(reg32) low, high = out(reg32) high,
            pointer = in(reg64) pointer, options(readonly, nostack));
    }
    [low, high]
}

#[inline(always)]
unsafe fn load_pairs(pointer: *const u16) -> [u32; 4] {
    let (first, second, third, fourth): (u32, u32, u32, u32);
    // SAFETY: Caller supplies an immutable, 16-byte aligned readable activation pack.
    unsafe {
        asm!("ld.global.nc.v4.u32 {{{first}, {second}, {third}, {fourth}}}, [{pointer}];",
            first = out(reg32) first, second = out(reg32) second,
            third = out(reg32) third, fourth = out(reg32) fourth,
            pointer = in(reg64) pointer, options(readonly, nostack));
    }
    [first, second, third, fourth]
}

#[inline(always)]
unsafe fn load_phase(sources: [*const u8; 2], input: *const u16, offset: usize) -> Phase {
    // SAFETY: Caller keeps each lane-relative eight-value pack inside its row and K.
    unsafe {
        Phase {
            codes: [load_codes(sources[0].add(offset)), load_codes(sources[1].add(offset))],
            pairs: load_pairs(input.add(offset)),
        }
    }
}

#[inline(always)]
fn decode_codes(bits: u32) -> (f32, f32) {
    let first: f32;
    let second: f32;
    // SAFETY: Register-only SM89+ E4M3x2 conversion, exact for finite E4M3FN.
    unsafe {
        asm!("{{ .reg .b16 codes, low, high; .reg .b32 halves;",
            "cvt.u16.u32 codes, {bits};",
            "cvt.rn.f16x2.e4m3x2 halves, codes;",
            "mov.b32 {{low, high}}, halves;",
            "cvt.f32.f16 {first}, low;",
            "cvt.f32.f16 {second}, high; }}",
            bits = in(reg32) bits, first = out(reg32) first, second = out(reg32) second,
            options(pure, nomem, nostack));
    }
    (first, second)
}

#[inline(always)]
fn accumulate_pair(chains: (f32, f32), codes: u32, bits: u32) -> (f32, f32) {
    let weights = decode_codes(codes);
    let values = (f32::from_bits(bits << 16), f32::from_bits(bits & 0xffff_0000));
    (fma_rn(weights.0, values.0, chains.0), fma_rn(weights.1, values.1, chains.1))
}

#[inline(always)]
fn accumulate_row(acc: [f32; 4], codes: [u32; 2], pairs: [u32; 4]) -> [f32; 4] {
    let (chain0, chain1) = accumulate_pair((acc[0], acc[1]), codes[0], pairs[0]);
    let (chain2, chain3) = accumulate_pair((acc[2], acc[3]), codes[0] >> 16, pairs[1]);
    let (chain0, chain1) = accumulate_pair((chain0, chain1), codes[1], pairs[2]);
    let (chain2, chain3) = accumulate_pair((chain2, chain3), codes[1] >> 16, pairs[3]);
    [chain0, chain1, chain2, chain3]
}

#[inline(always)]
fn accumulate(acc: Accumulators, phase: Phase) -> Accumulators {
    [accumulate_row(acc[0], phase.codes[0], phase.pairs),
        accumulate_row(acc[1], phase.codes[1], phase.pairs)]
}

/// Four-phase ordered-load batches with baseline per-chain FMA order.
///
/// # Safety
/// Same readable/aligned/immutable extents as the private entry. Warp coordinates
/// come from `warp_rows_at`, K is nonzero and divisible by 256.
#[inline(always)]
pub(super) unsafe fn run(
    input: *const u16,
    weight: *const u8,
    warp: &WarpRows,
    k: u32,
) -> Accumulators {
    let width = k as usize;
    let lane_value = warp.lane * 8;
    // SAFETY: Active warp has at least one row; clamping keeps both code packs in N.
    let (sources, activations) = unsafe {
        (warp.rows.map(|row| weight.add(row.min(warp.n - 1) * width + lane_value)),
            input.add(lane_value))
    };
    let mut offset = 0;
    let mut acc = [[0.0; 4]; 2];
    while offset + 1024 <= width {
        // SAFETY: Four whole phases remain; every pack ends at or before K.
        unsafe {
            let phase0 = load_phase(sources, activations, offset);
            let phase1 = load_phase(sources, activations, offset + 256);
            let phase2 = load_phase(sources, activations, offset + 512);
            let phase3 = load_phase(sources, activations, offset + 768);
            acc = accumulate(acc, phase0);
            acc = accumulate(acc, phase1);
            acc = accumulate(acc, phase2);
            acc = accumulate(acc, phase3);
        }
        offset += 1024;
    }
    if offset + 512 <= width {
        // SAFETY: Two whole phases remain; every pack ends at or before K.
        unsafe {
            let phase0 = load_phase(sources, activations, offset);
            let phase1 = load_phase(sources, activations, offset + 256);
            acc = accumulate(acc, phase0);
            acc = accumulate(acc, phase1);
        }
        offset += 512;
    }
    if offset < width {
        // SAFETY: K is divisible by 256; exactly one whole phase remains.
        acc = accumulate(acc, unsafe { load_phase(sources, activations, offset) });
    }
    acc
}
