// SPDX-License-Identifier: Apache-2.0
// Independent Rust expression of NInfer d44ab584 linear_add/nvfp4 small-T:
// four warps, two rows/warp, V16, one chain, token-packed, direct K16 scales.
// Unlike the sliced-K control this folds alpha into each coefficient and rounds
// only after adding the residual. Arithmetic class: CHANGED.
use super::ptx;
use crate::{
    fp8_a16_decode::{add_rn, bf16_rn, fma_rn, warp_reduce_pair},
    nvfp4_linear::swizzled_scale_offset,
};
use core::arch::asm;

/// Packed E2M1 row pair, decoded independently of the sliced-K weight staging.
#[inline(always)]
unsafe fn weights(codes: *const u8, scale: *const u8, alpha: f32) -> [(f32, f32); 8] {
    let low: u32;
    let high: u32;
    let sf: u32;
    // SAFETY: Caller supplies eight aligned code bytes and one live scale byte.
    unsafe {
        asm!("ld.global.nc.v2.u32 {{{lo}, {hi}}}, [{p}];",
        "ld.global.nc.u8 {sf}, [{s}];", lo=out(reg32) low, hi=out(reg32) high,
        sf=out(reg32) sf, p=in(reg64) codes, s=in(reg64) scale,
        options(readonly, nostack));
    }
    let coefficient = ptx::mul(decode_scale(sf), alpha);
    macro_rules! pair {
        ($p:literal) => {{
            let word = if $p < 4 { low } else { high };
            let byte = word >> (($p & 3) * 8);
            (
                ptx::mul(decode_code(byte & 15), coefficient),
                ptx::mul(decode_code((byte >> 4) & 15), coefficient),
            )
        }};
    }
    [
        pair!(0),
        pair!(1),
        pair!(2),
        pair!(3),
        pair!(4),
        pair!(5),
        pair!(6),
        pair!(7),
    ]
}

#[inline(always)]
fn decode_code(code: u32) -> f32 {
    let magnitude = match code & 7 {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    if code & 8 == 0 { magnitude } else { -magnitude }
}

#[inline(always)]
pub(super) fn decode_scale(bits: u32) -> f32 {
    let value: f32;
    // SAFETY: Register-only finite E4M3 conversion on SM120a.
    unsafe {
        asm!("{{ .reg .b16 c, lo, hi; .reg .b32 h;",
        "cvt.u16.u32 c, {bits}; cvt.rn.f16x2.e4m3x2 h, c;",
        "mov.b32 {{lo, hi}}, h; cvt.f32.f16 {v}, lo; }}",
        bits=in(reg32) bits, v=out(reg32) value, options(pure, nomem, nostack));
    }
    value
}

#[inline(always)]
pub(super) unsafe fn activation(pointer: *const u16) -> [u32; 8] {
    let mut words = [0; 8];
    // SAFETY: Caller supplies sixteen BF16 values at a 16-byte aligned address.
    unsafe {
        asm!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        "ld.global.v4.u32 {{{e}, {f}, {g}, {h}}}, [{p}+16];",
        a=out(reg32) words[0], b=out(reg32) words[1], c=out(reg32) words[2],
        d=out(reg32) words[3], e=out(reg32) words[4], f=out(reg32) words[5],
        g=out(reg32) words[6], h=out(reg32) words[7], p=in(reg64) pointer,
        options(readonly, nostack));
    }
    words
}

/// Fused verify down plus residual, exact-token instances T2..T5.
///
/// # Safety
/// Grid n/8, block 128, no shared bytes, SM120a. K=17408, n positive and divisible
/// by 8, T in 2..=5. Inputs span T*K BF16, n*K/2 E2M1 bytes, padded M128x4 K16
/// scales, and T*n BF16 residuals. Codes are 8-byte aligned, input 16-byte aligned.
/// Output spans T*n BF16, may alias residual exactly, otherwise pointers disjoint.
/// All allocations remain live and operands/results are finite, alpha positive.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_verify_down_add(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
    alpha: f32,
) {
    match tokens {
        // SAFETY: The entry contract supplies the selected exact row count.
        2 => unsafe { run::<2>([input, residual], [codes, scales], out, n, alpha) },
        3 => unsafe { run::<3>([input, residual], [codes, scales], out, n, alpha) },
        4 => unsafe { run::<4>([input, residual], [codes, scales], out, n, alpha) },
        5 => unsafe { run::<5>([input, residual], [codes, scales], out, n, alpha) },
        _ => {}
    }
}

#[inline(always)]
unsafe fn run<const T: usize>(
    [input, residual]: [*const u16; 2],
    [codes, scales]: [*const u8; 2],
    out: *mut u16,
    n: u32,
    alpha: f32,
) {
    let (thread, block) = ptx::coordinates();
    let lane = (thread & 31) as usize;
    let row = (block * 8 + (thread >> 5) * 2) as usize;
    let mut acc = [[0.0; 5]; 2];
    for phase in 0..34 {
        let col = phase * 512 + lane * 16;
        // SAFETY: K=17408, complete phases, row+1<n; swizzled scale plane padded.
        let weight = unsafe {
            [
                weights(
                    codes.add(row * 8704 + col / 2),
                    scales.add(swizzled_scale_offset(row, col / 16, 17408)),
                    alpha,
                ),
                weights(
                    codes.add((row + 1) * 8704 + col / 2),
                    scales.add(swizzled_scale_offset(row + 1, col / 16, 17408)),
                    alpha,
                ),
            ]
        };
        macro_rules! load {
            ($t:literal) => {
                if $t < T {
                    // SAFETY: Constant live token and complete aligned K16 span.
                    unsafe { activation(input.add($t * 17408 + col)) }
                } else {
                    [0; 8]
                }
            };
        }
        let x = [load!(0), load!(1), load!(2), load!(3), load!(4)];
        // Literal indices keep every token chain and operand in registers.
        macro_rules! consume {
            ($p:literal, $t:literal) => {
                if $t < T {
                    let a = f32::from_bits(x[$t][$p] << 16);
                    let b = f32::from_bits(x[$t][$p] & 0xffff_0000);
                    acc[0][$t] = fma_rn(weight[0][$p].0, a, acc[0][$t]);
                    acc[0][$t] = fma_rn(weight[0][$p].1, b, acc[0][$t]);
                    acc[1][$t] = fma_rn(weight[1][$p].0, a, acc[1][$t]);
                    acc[1][$t] = fma_rn(weight[1][$p].1, b, acc[1][$t]);
                }
            };
        }
        macro_rules! tokens {
            ($p:literal) => {
                consume!($p, 0);
                consume!($p, 1);
                consume!($p, 2);
                consume!($p, 3);
                consume!($p, 4);
            };
        }
        tokens!(0);
        tokens!(1);
        tokens!(2);
        tokens!(3);
        tokens!(4);
        tokens!(5);
        tokens!(6);
        tokens!(7);
    }
    macro_rules! finish {
        ($t:literal) => {
            if $t < T {
                let totals = warp_reduce_pair(add_rn(0.0, acc[0][$t]), add_rn(0.0, acc[1][$t]));
                if lane == 0 {
                    let index = $t * n as usize + row;
                    // SAFETY: Lane zero uniquely owns row/row+1; residual is read before
                    // the possibly aliased output write, within the entry extents.
                    unsafe {
                        let r0 = f32::from_bits(u32::from(*residual.add(index)) << 16);
                        let r1 = f32::from_bits(u32::from(*residual.add(index + 1)) << 16);
                        out.add(index).write(bf16_rn(add_rn(totals.0, r0)));
                        out.add(index + 1).write(bf16_rn(add_rn(totals.1, r1)));
                    }
                }
            }
        };
    }
    finish!(0);
    finish!(1);
    finish!(2);
    finish!(3);
    finish!(4);
}
