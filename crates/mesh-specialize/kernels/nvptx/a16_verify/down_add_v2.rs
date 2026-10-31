// SPDX-License-Identifier: Apache-2.0
// Independent Rust expression of NInfer 2c94555b `nvfp4_a16_simt_kernel`
// (ops/linear/kernels/nvfp4/nvfp4_a16_simt.cuh:174-192) for n5120_k17408 T2..T5
// (ops/linear/add/nvfp4/shapes/n5120_k17408.cu): CTA row placement of
// `nvfp4_a16_parent_row` (nvfp4_a16_gemv.cuh:213-221) and hardware E2M1x2 decode
// (`decode_nvfp4_e2m1x2`, common/quant/nvfp4.cuh:13). Every decoded value is exact, so the
// products and FP32 accumulation order equal `nvfp4_verify_down_add`: EXACT.
use super::{
    down_add::{activation, decode_scale},
    ptx,
};
use crate::fp8_a16_decode::{add_rn, bf16_rn, fma_rn, warp_reduce_pair};
use core::arch::asm;

const K: usize = 17408;
const CODE_BYTES_PER_ROW: usize = K / 2;
const SCALE_TILE_BYTES: usize = 512;
const SCALE_BYTES_PER_ROW_BLOCK: usize = K / 64 * SCALE_TILE_BYTES;
const SCALE_BYTES_PER_PHASE: usize = 8 * SCALE_TILE_BYTES;

/// CTA-order flat row to physical row (`Nvfp4IdentityRows`).
#[inline(always)]
fn physical_row(flat: usize) -> usize {
    (flat / 128) * 128 + ((flat & 127) >> 2) + (flat & 3) * 32
}

/// Row term of `swizzled_scale_offset(row, group, K)`; the group term is per lane/phase.
#[inline(always)]
fn scale_row_base(row: usize) -> usize {
    (row / 128) * SCALE_BYTES_PER_ROW_BLOCK + (row % 32) * 16 + ((row % 128) / 32) * 4
}

/// One packed code word as four low-nibble-first FP32 pairs.
#[inline(always)]
fn e2m1x8_to_f32(word: u32) -> [(f32, f32); 4] {
    let (x0, y0, x1, y1, x2, y2, x3, y3): (f32, f32, f32, f32, f32, f32, f32, f32);
    // SAFETY: Register-only conversions; SM120a provides the E2M1x2 to FP16x2 form.
    unsafe {
        asm!("{{ .reg .b8 q0, q1, q2, q3; .reg .b32 h0, h1, h2, h3;",
            ".reg .b16 l0, u0, l1, u1, l2, u2, l3, u3;",
            "mov.b32 {{q0, q1, q2, q3}}, {word};",
            "cvt.rn.f16x2.e2m1x2 h0, q0; cvt.rn.f16x2.e2m1x2 h1, q1;",
            "cvt.rn.f16x2.e2m1x2 h2, q2; cvt.rn.f16x2.e2m1x2 h3, q3;",
            "mov.b32 {{l0, u0}}, h0; mov.b32 {{l1, u1}}, h1;",
            "mov.b32 {{l2, u2}}, h2; mov.b32 {{l3, u3}}, h3;",
            "cvt.f32.f16 {x0}, l0; cvt.f32.f16 {y0}, u0;",
            "cvt.f32.f16 {x1}, l1; cvt.f32.f16 {y1}, u1;",
            "cvt.f32.f16 {x2}, l2; cvt.f32.f16 {y2}, u2;",
            "cvt.f32.f16 {x3}, l3; cvt.f32.f16 {y3}, u3; }}",
            word = in(reg32) word, x0 = out(reg32) x0, y0 = out(reg32) y0,
            x1 = out(reg32) x1, y1 = out(reg32) y1, x2 = out(reg32) x2,
            y2 = out(reg32) y2, x3 = out(reg32) x3, y3 = out(reg32) y3,
            options(pure, nomem, nostack))
    };
    [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]
}

/// Sixteen scaled weights of one row: K16 scale times alpha, then per-code product.
///
/// # Safety
/// `codes` is eight aligned readable bytes and `scale` one readable byte.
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
    let [a0, a1, a2, a3] = e2m1x8_to_f32(low);
    let [b0, b1, b2, b3] = e2m1x8_to_f32(high);
    [a0, a1, a2, a3, b0, b1, b2, b3].map(|(x, y)| (ptx::mul(x, coefficient), ptx::mul(y, coefficient)))
}

/// Fused verify down plus residual with NInfer's CTA row placement, T2..T5.
///
/// # Safety
/// Contract of `nvfp4_verify_down_add` (grid n/8, block 128, no shared bytes, SM120a,
/// K=17408, T in 2..=5, aligned operands, finite values, positive alpha) with `n`
/// additionally a positive multiple of 128. Output may alias the residual exactly.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_verify_down_add_v2(
    input: *const u16,
    codes: *const u8,
    scales: *const u8,
    residual: *const u16,
    out: *mut u16,
    n: u32,
    tokens: u32,
    alpha: f32,
) {
    crate::grid_dependency::wait();
    match tokens {
        // SAFETY: The entry contract supplies the selected exact row count.
        2 => unsafe { run::<2>([input, residual], [codes, scales], out, n, alpha) },
        3 => unsafe { run::<3>([input, residual], [codes, scales], out, n, alpha) },
        4 => unsafe { run::<4>([input, residual], [codes, scales], out, n, alpha) },
        5 => unsafe { run::<5>([input, residual], [codes, scales], out, n, alpha) },
        _ => {}
    }
    crate::grid_dependency::launch_dependents();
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
    let flat = (block * 8 + (thread >> 5) * 2) as usize;
    let rows = [physical_row(flat), physical_row(flat + 1)];
    let lane_scale = (lane >> 2) * SCALE_TILE_BYTES + (lane & 3);
    let mut acc = [[0.0; 5]; 2];
    for phase in 0..34 {
        let col = phase * 512 + lane * 16;
        let scale_phase = lane_scale + phase * SCALE_BYTES_PER_PHASE;
        // SAFETY: Complete phases; physical rows < n because n % 128 == 0; the swizzled
        // scale offset equals `swizzled_scale_offset(row, col / 16, K)`.
        let weight = unsafe {
            [
                weights(
                    codes.add(rows[0] * CODE_BYTES_PER_ROW + col / 2),
                    scales.add(scale_row_base(rows[0]) + scale_phase),
                    alpha,
                ),
                weights(
                    codes.add(rows[1] * CODE_BYTES_PER_ROW + col / 2),
                    scales.add(scale_row_base(rows[1]) + scale_phase),
                    alpha,
                ),
            ]
        };
        macro_rules! load {
            ($t:literal) => {
                if $t < T {
                    // SAFETY: Constant live token and complete aligned K16 span.
                    unsafe { activation(input.add($t * K + col)) }
                } else {
                    [0; 8]
                }
            };
        }
        let x = [load!(0), load!(1), load!(2), load!(3), load!(4)];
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
                    let base = $t * n as usize;
                    // SAFETY: Lane zero uniquely owns both physical rows; each residual is
                    // read before its possibly aliased output write, within the extents.
                    unsafe {
                        let r0 = f32::from_bits(u32::from(*residual.add(base + rows[0])) << 16);
                        let r1 = f32::from_bits(u32::from(*residual.add(base + rows[1])) << 16);
                        out.add(base + rows[0]).write(bf16_rn(add_rn(totals.0, r0)));
                        out.add(base + rows[1]).write(bf16_rn(add_rn(totals.1, r1)));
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
