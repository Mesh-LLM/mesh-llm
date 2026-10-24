// SPDX-License-Identifier: Apache-2.0
//! Packed V expansion and full/fringe softmax for the v3 prompt producer.
use super::{
    attention_prompt_fp8_mma_ops as fp, attention_prompt_ops as ops,
    attention_prompt_pipelined::{RowState, TileRows, unroll},
};
use core::arch::asm;

/// Expand E4M3 pairs with one FP16x2 multiply instead of scalar FP32 round trips.
#[inline(always)]
fn expand(pair: u32, scale: u32) -> u32 {
    let result: u32;
    // SAFETY: Finite E4M3 pairs and duplicated FP16 scales. SM120 supports both instructions.
    unsafe {
        asm!(
            "{{ .reg .b16 c; .reg .b32 h; cvt.u16.u32 c, {p}; cvt.rn.f16x2.e4m3x2 h, c; mul.rn.f16x2 {r}, h, {s}; }}",
            p=in(reg32) pair, s=in(reg32) scale, r=out(reg32) result,
            options(nomem, nostack),
        );
    }
    result
}

/// Each thread expands eight channels at a time in its disjoint shared chunk.
#[inline(always)]
pub(super) fn convert_v(shared: u32, tid: u32) {
    let mut chunk = tid;
    while chunk < 64 * 32 {
        let (row, d) = (chunk / 32, (chunk % 32) * 8);
        let packed = fp::load(shared + 98_944 + (row & !1) * 2);
        let half = (packed >> ((row & 1) * 16)) & 0xffff;
        let scale = half | (half << 16);
        let src = shared + fp::VC + fp::swizzle(row, d);
        let (lo, hi): (u32, u32);
        // SAFETY: The published code tile contains this aligned eight-byte span.
        unsafe {
            asm!("ld.shared.v2.b32 {{{lo}, {hi}}}, [{src}];",
                lo=out(reg32) lo, hi=out(reg32) hi, src=in(reg32) src, options(nostack));
        }
        let a = expand(lo, scale);
        let b = expand(lo >> 16, scale);
        let c = expand(hi, scale);
        let e = expand(hi >> 16, scale);
        let dst = shared + fp::V + ops::swizzle(row, d);
        // SAFETY: Unique aligned sixteen-byte chunk in the 99072-byte allocation.
        // The producer's following barrier publishes it to all PV readers.
        unsafe {
            asm!("st.shared.v4.b32 [{dst}], {{{a}, {b}, {c}, {e}}};",
                dst=in(reg32) dst, a=in(reg32) a, b=in(reg32) b,
                c=in(reg32) c, e=in(reg32) e, options(nostack));
        }
        chunk += 256;
    }
}

/// Full tiles omit masks; fringe tiles explicitly zero every invalid probability.
/// Row maxima retain the finite empty sentinel required by the existing merge.
#[inline(always)]
pub(super) fn softmax<const FULL: bool>(
    score: &mut [[f32; 4]; 8],
    tile: TileRows,
    state: &mut RowState,
    acc: &mut [[f32; 4]; 32],
    scale: f32,
) {
    let mut maximum = [state.m0, state.m1];
    unroll!(N in [0,1,2,3,4,5,6,7] {
        unroll!(H in [0,1] {
            unroll!(P in [0,1] {
                if !FULL {
                    let row = if H == 0 { tile.qrow0 } else { tile.qrow1 };
                    let bound = if H == 0 { tile.qabs0 } else { tile.qabs1 };
                    let key = tile.k0 + N as u32 * 8 + tile.lid * 2 + P as u32;
                    if row >= tile.rows || key > bound { score[N][H*2+P] = f32::NEG_INFINITY; }
                }
                maximum[H] = ops::max(maximum[H], score[N][H*2+P]);
            });
        });
    });
    maximum = maximum.map(ops::quad_max);
    let scaled = maximum.map(|m| m * scale);
    let previous = [state.m0, state.m1];
    let alpha = [0,1].map(|h| {
        if previous[h] > -1.0e30 { ops::exp2(ops::fma(previous[h], scale, -scaled[h])) } else { 0.0 }
    });
    state.m0 = maximum[0];
    state.m1 = maximum[1];
    // Release alpha before PV; rescale once per 64-key tile, as in v1/v2.
    unroll!(N in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31] {
        acc[N][0] *= alpha[0]; acc[N][1] *= alpha[0];
        acc[N][2] *= alpha[1]; acc[N][3] *= alpha[1];
    });
    let mut sum = [0.0; 2];
    unroll!(N in [0,1,2,3,4,5,6,7] {
        unroll!(H in [0,1] {
            let p = [0,1].map(|pair| {
                let s = score[N][H*2+pair];
                if FULL || s > f32::NEG_INFINITY { ops::exp2(ops::fma(s, scale, -scaled[H])) } else { 0.0 }
            });
            sum[H] += p[0] + p[1];
            // Compact only into already consumed slots; no shared P tile.
            score[N/2][N%2*2+H] = f32::from_bits(ops::pack_f16x2(p[0], p[1]));
        });
    });
    state.l0 = ops::fma(state.l0, alpha[0], sum[0]);
    state.l1 = ops::fma(state.l1, alpha[1], sum[1]);
}
