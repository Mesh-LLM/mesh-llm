// SPDX-License-Identifier: Apache-2.0
//! Scheduling-only FP8 prompt helpers. Preserve v1 quantization and FP16 V rounding.
use super::{
    attention_prompt_fp8_mma_ops as fp, attention_prompt_ops as ops,
    attention_prompt_pipelined::unroll, fp8_a8_prefill::instructions::mma_mxf8, kv_fp8,
};
use core::arch::asm;

const KS: u32 = 98_816;
const VS: u32 = 98_944;

#[inline(always)]
fn store_half(address: u32, value: u16) {
    // SAFETY: Each tid<64 owns an aligned half in the 99072-byte shared arena.
    unsafe {
        asm!("st.shared.b16 [{a}], {v};", a=in(reg32) address, v=in(reg16) value, options(nostack));
    }
}

#[inline(always)]
fn scale_pair(shared: u32, offset: u32, row: u32) -> [f32; 2] {
    let pair = fp::load(shared + offset + (row & !1) * 2);
    [
        kv_fp8::f16_to_fp32(pair as u16),
        kv_fp8::f16_to_fp32((pair >> 16) as u16),
    ]
}

/// Code arenas retain the v1 offsets; only K/V scales use their native FP16 size.
/// # Safety
/// All old K/VC/scale readers have finished. Prefix end is initialized, <=capacity.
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
    unroll!(I in [0,1,2,3] {
        let chunk = tid + I as u32 * 256;
        let (row, byte) = (chunk / 16, (chunk % 16) * 16);
        let offset = fp::swizzle(row, byte);
        if k0 + row < end {
            let at = (((k0 + row) * 4 + head) * 256 + byte) as usize;
            // SAFETY: Guarded live row and aligned 16-byte chunk in both code planes.
            unsafe {
                ops::copy_16(shared + fp::K + offset, codes[0].add(at).cast());
                ops::copy_16(shared + fp::VC + offset, codes[1].add(at).cast());
            }
        } else {
            ops::store_zero_16(shared + fp::K + offset);
            ops::store_zero_16(shared + fp::VC + offset);
        }
    });
    if tid < 64 {
        let pair = if k0 + tid < end {
            let at = ((k0 + tid) * 4 + head) as usize;
            // SAFETY: Same live-prefix guard as the code stage.
            unsafe { [*scales[0].add(at), *scales[1].add(at)] }
        } else {
            [0; 2]
        };
        store_half(shared + KS + tid * 2, pair[0]);
        store_half(shared + VS + tid * 2, pair[1]);
    }
    ops::commit();
}

/// Expand eight adjacent channels per iteration, loading their V scale once.
#[inline(always)]
pub(super) fn convert_v(shared: u32, tid: u32) {
    let mut chunk = tid;
    while chunk < 64 * 32 {
        let (row, d) = (chunk / 32, (chunk % 32) * 8);
        let packed_scale = fp::load(shared + VS + (row & !1) * 2);
        let scale = kv_fp8::f16_to_fp32((packed_scale >> ((row & 1) * 16)) as u16);
        let lo = fp::load(shared + fp::VC + fp::swizzle(row, d));
        let hi = fp::load(shared + fp::VC + fp::swizzle(row, d + 4));
        let dst = shared + fp::V + ops::swizzle(row, d);
        fp::store(dst, fp::dequantize(lo, scale));
        fp::store(dst + 4, fp::dequantize(lo >> 16, scale));
        fp::store(dst + 8, fp::dequantize(hi, scale));
        fp::store(dst + 12, fp::dequantize(hi >> 16, scale));
        chunk += 256;
    }
}

/// FP8 Q/K lane bases for four low contraction offsets; rows are 256 bytes.
pub(super) struct QkBases {
    q: [u32; 4],
    k: [u32; 4],
}

impl QkBases {
    #[inline(always)]
    pub(super) fn new(shared: u32, lane: u32, warp: u32) -> Self {
        let qr = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        let kr = (lane & 7) + (lane >> 4) * 8;
        let qb = (lane >> 4) * 16;
        let kb = ((lane >> 3) & 1) * 16;
        Self {
            q: [0, 1, 2, 3]
                .map(|lo| shared + qr * 256 + (((lo * 32) | qb) ^ ((qr & 7) << 4))),
            k: [0, 1, 2, 3]
                .map(|lo| shared + fp::K + kr * 256 + (((lo * 32) | kb) ^ ((kr & 7) << 4))),
        }
    }
}

/// Same x4 fragment order, with a compile-time byte offset in the address operand.
#[inline(always)]
fn load_qk_x4<const OFF: u32>(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: All lanes execute together. QkBases plus OFF is the original aligned
    // Q/K swizzle address in the published tile; S<8 and paired N<=6 are unrolled.
    unsafe {
        asm!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{address} + {off}];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            address = in(reg32) address,
            off = const OFF,
            options(nostack),
        );
    }
    [a, b, c, d]
}

/// One A fragment and four paired B loads per contraction step. The alternate
/// bank is loaded before consuming the current bank; MMA accumulation order is v1.
#[inline(always)]
pub(super) fn scores(shared: u32, lane: u32, bases: &QkBases, qs: [f32; 2]) -> [[f32; 4]; 8] {
    let mut a = [[0; 4]; 2];
    let mut b = [[[0; 2]; 8]; 2];
    let mut score = [[0.0; 4]; 8];
    a[0] = load_qk_x4::<0>(bases.q[0]);
    unroll!(N in [0,2,4,6] {
        let pair = load_qk_x4::<{ N as u32 * 2048 }>(bases.k[0]);
        b[0][N] = [pair[0], pair[1]];
        b[0][N+1] = [pair[2], pair[3]];
    });
    unroll!(S in [0,1,2,3,4,5,6,7] {
        if S + 1 < 8 {
            a[(S&1)^1] = load_qk_x4::<{ ((S + 1) >> 2) as u32 * 128 }>(bases.q[(S+1)&3]);
            unroll!(N in [0,2,4,6] {
                let pair = load_qk_x4::<{ ((S + 1) >> 2) as u32 * 128 + N as u32 * 2048 }>(bases.k[(S+1)&3]);
                b[(S&1)^1][N] = [pair[0], pair[1]];
                b[(S&1)^1][N+1] = [pair[2], pair[3]];
            });
        }
        unroll!(N in [0,1,2,3,4,5,6,7] {
            score[N] = mma_mxf8(a[S&1], b[S&1][N], score[N]);
        });
    });
    unroll!(N in [0,1,2,3,4,5,6,7] {
        let ks = scale_pair(shared, KS, N as u32 * 8 + 2 * (lane & 3));
        score[N][0] *= qs[0] * ks[0]; score[N][1] *= qs[0] * ks[1];
        score[N][2] *= qs[1] * ks[0]; score[N][3] *= qs[1] * ks[1];
    });
    score
}

#[inline(always)]
pub(super) fn shuffle(value: f32, lane: u32) -> f32 {
    let result: f32;
    // SAFETY: A complete warp owns a row; all lanes execute each broadcast.
    unsafe {
        asm!("shfl.sync.idx.b32 {r}, {v}, {l}, 31, -1;", r=out(reg32) result, v=in(reg32) value, l=in(reg32) lane, options(nomem, nostack));
    }
    result
}

#[inline(always)]
pub(super) fn warp_max(mut value: f32) -> f32 {
    unroll!(D in [16,8,4,2,1] {
        let other: f32;
        // SAFETY: Complete active warp; butterfly reduction accesses participating lanes.
        unsafe { asm!("shfl.sync.bfly.b32 {r}, {v}, {d}, 31, -1;", r=out(reg32) other, v=in(reg32) value, d=const D, options(nomem, nostack)); }
        value = ops::max(value, other);
    });
    value
}
