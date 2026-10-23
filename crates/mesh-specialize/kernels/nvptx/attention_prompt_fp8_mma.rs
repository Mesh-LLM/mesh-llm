// SPDX-License-Identifier: Apache-2.0
//! 128x64 prompt attention: direct rotated E4M3 QK and FP16 PV.
use super::{
    attention_prompt_fp8_mma_ops as fp, attention_prompt_ops as ops,
    attention_prompt_pipelined::{self as prompt, LaneBases, RowState, TileRows, unroll},
    fp8_a8_prefill::instructions::mma_mxf8,
};

#[inline(always)]
fn scores(shared: u32, lane: u32, warp: u32) -> [[f32; 4]; 8] {
    let mut score = [[0.0; 4]; 8];
    unroll!(S in [0,1,2,3,4,5,6,7] {
        let matrix = lane >> 3;
        let row = warp*16+(lane&7)+(matrix&1)*8;
        let address = shared+fp::swizzle(row, S as u32*32+(matrix>>1)*16);
        let a = ops::load_matrix_x4(address);
        unroll!(N in [0,1,2,3,4,5,6,7] {
            let row = N as u32*8+(lane&7);
            // x4 duplicates the x2 matrices in its high half; low two registers are B.
            let address = shared+fp::K+fp::swizzle(row, S as u32*32+((lane>>3)&1)*16);
            let b = ops::load_matrix_x4(address);
            score[N] = mma_mxf8(a, [b[0],b[1]], score[N]);
        });
    });
    let r = warp * 16 + (lane >> 2);
    let qs = [r, r + 8].map(|r| f32::from_bits(fp::load(shared + fp::QS + r * 4)));
    unroll!(N in [0,1,2,3,4,5,6,7] {
        let key = N as u32*8+2*(lane&3);
        let ks = [key,key+1].map(|k| f32::from_bits(fp::load(shared+fp::KS+k*4)));
        score[N][0] *= qs[0]*ks[0]; score[N][1] *= qs[0]*ks[1];
        score[N][2] *= qs[1]*ks[0]; score[N][3] *= qs[1]*ks[1];
    });
    score
}

/// Empty partitions and completely masked query rows must preserve zero partials.
#[inline(always)]
pub(super) fn softmax(
    score: &mut [[f32; 4]; 8],
    t: TileRows,
    state: &mut RowState,
    acc: &mut [[f32; 4]; 32],
    scale: f32,
) {
    let mut maximum = [state.m0, state.m1];
    unroll!(N in [0,1,2,3,4,5,6,7] {
        unroll!(H in [0,1] {
            let row=if H==0 {t.qrow0} else {t.qrow1};
            let bound=if H==0 {t.qabs0} else {t.qabs1};
            for pair in 0..2 {
                let key=t.k0+N as u32*8+t.lid*2+pair as u32;
                if row>=t.rows || key>bound {score[N][H*2+pair]=f32::NEG_INFINITY;}
                maximum[H]=ops::max(maximum[H],score[N][H*2+pair]);
            }
        });
    });
    maximum = maximum.map(ops::quad_max);
    let previous = [state.m0, state.m1];
    let alpha = [0, 1].map(|h| {
        if previous[h] > -1.0e30 {
            ops::exp2((previous[h] - maximum[h]) * scale)
        } else {
            0.0
        }
    });
    // Rescale before packing P so alpha and the old row state die before PV.
    state.m0 = maximum[0];
    state.m1 = maximum[1];
    state.l0 *= alpha[0];
    state.l1 *= alpha[1];
    unroll!(N in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31] {
        acc[N][0]*=alpha[0];acc[N][1]*=alpha[0];acc[N][2]*=alpha[1];acc[N][3]*=alpha[1];
    });
    let mut sum = [0.0; 2];
    unroll!(N in [0,1,2,3,4,5,6,7] {
        unroll!(H in [0,1] {
            let probability=[0,1].map(|pair| {
                let s=score[N][H*2+pair];
                if s>f32::NEG_INFINITY {ops::exp2((s-maximum[H])*scale)} else {0.0}
            });
            sum[H]+=probability[0]+probability[1];
            // Compact into consumed score slots. Destination never reaches an
            // unread pair; only the first four rows remain live after this loop.
            score[N/2][N%2*2+H]=f32::from_bits(ops::pack_f16x2(probability[0],probability[1]));
        });
    });
    state.l0 += sum[0];
    state.l1 += sum[1];
}

/// Consume the compacted score storage as FP16 PV fragments, one K step at a time.
#[inline(always)]
pub(super) fn accumulate_values(bases: &LaneBases, score: &[[f32; 4]; 8], acc: &mut [[f32; 4]; 32]) {
    let mut vf = [prompt::ldmatrix_x4_trans::<0>(bases.v[0]), [0; 4]];
    unroll!(K in [0,1,2,3] {
        let p = score[K].map(f32::to_bits);
        unroll!(N in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15] {
            if K*16+N+1 < 64 {
                const NEXT: usize = K*16+N+1;
                const LO: usize = (NEXT%16)&3;
                const OFF: u32 = (NEXT/16) as u32*8192+((NEXT%16)>>2) as u32*128;
                vf[(N&1)^1] = prompt::ldmatrix_x4_trans::<OFF>(bases.v[LO]);
            }
            ops::mma_f16(&mut acc[N*2], p, vf[N&1][0], vf[N&1][1]);
            ops::mma_f16(&mut acc[N*2+1], p, vf[N&1][2], vf[N&1][3]);
        });
    });
}

#[inline(always)]
pub(super) unsafe fn partials(
    work: *mut f32,
    rows: u32,
    head: u32,
    split: u32,
    qrow: u32,
    lid: u32,
    state: &RowState,
    acc: &[[f32; 4]; 32],
) {
    let sums = [ops::quad_sum(state.l0), ops::quad_sum(state.l1)];
    for half in 0..2 {
        let row = qrow + half as u32 * 8;
        if row < rows {
            let base = (((split * rows + row) * 24 + head) * 258) as usize;
            if lid == 0 {
                // SAFETY: One quad owns each row's unique partition metadata.
                unsafe {
                    work.add(base + 256)
                        .write(if half == 0 { state.m0 } else { state.m1 });
                    work.add(base + 257).write(sums[half]);
                }
            }
            unroll!(N in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31] {
                let d = N*8+lid as usize*2;
                // SAFETY: Unique row/head/split/channel pair inside rows*24*258*splits.
                unsafe { work.add(base+d).write(acc[N][half*2]); work.add(base+d+1).write(acc[N][half*2+1]); }
            });
        }
    }
}

/// K_ROTATED CONTRACT: every initialized K row is E4M3(normalized H256(K))/scale.
/// V is unrotated. Q is BF16 and is rotated/quantized once per CTA.
///
/// # Safety
/// SM120a; grid [ceil(rows/128),24,splits], block [256,1,1], dynamic shared 99328.
/// rows=9..2048, past+rows<=capacity<=262144, splits=1..8. Cache codes cover
/// capacity*4*256 bytes, scales capacity*4 FP16. Q covers rows*24*256 BF16.
/// work covers splits*rows*24*258 FP32. All are aligned disjoint live allocations.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_fp8_mma_k_rotated(
    q: *const u16,
    k: *const u8,
    v: *const u8,
    ks: *const u16,
    vs: *const u16,
    work: *mut f32,
    rows: u32,
    past: u32,
    capacity: u32,
    splits: u32,
    scale: f32,
) {
    if !prompt::valid_launch(rows, past, capacity, scale) || rows <= 8 || !(1..=8).contains(&splits)
    {
        return;
    }
    let (block, head, tid) = ops::coordinates();
    let split = fp::split_id();
    let q0 = block * 128;
    if q0 >= rows || head >= 24 || split >= splits {
        return;
    }
    let shared = ops::shared_base();
    let (lane, warp) = (tid & 31, tid >> 5);
    // SAFETY: Q extent and uniform CTA entry are established above.
    unsafe { fp::stage_q(q, rows, q0, head, tid, shared) };
    ops::barrier();
    let qrow = q0 + warp * 16 + (lane >> 2);
    let end = past + rows.min(q0 + 128);
    let tiles = end.div_ceil(64);
    let per = tiles.div_ceil(splits);
    let mut kb = split * per;
    let stop = tiles.min(kb + per);
    let mut state = RowState {
        m0: -1.0e30,
        m1: -1.0e30,
        l0: 0.0,
        l1: 0.0,
    };
    let mut acc = [[0.0; 4]; 32];
    let bases = LaneBases::new(shared, lane, warp * 16);
    if kb < stop {
        // SAFETY: stage_codes guards each code and scale read by end<=capacity.
        unsafe {
            fp::stage_kv([k, v], [ks, vs], shared, kb * 64, end, head / 6, tid);
        }
    }
    ops::wait_all();
    ops::barrier();
    while kb < stop {
        // Convert before QK: no score fragments are live during V expansion.
        fp::convert_v(shared, tid);
        let mut score = scores(shared, lane, warp);
        // All K/KS and VC/VS readers finish before the single code buffer is
        // overwritten. Converted V has its own disjoint arena through PV.
        ops::barrier();
        if kb + 1 < stop {
            // SAFETY: Uniform next-tile bound; the barrier released codes/scales.
            unsafe {
                fp::stage_kv([k, v], [ks, vs], shared, (kb + 1) * 64, end, head / 6, tid);
            }
        }
        let tile = TileRows {
            rows,
            qrow0: qrow,
            qrow1: qrow + 8,
            qabs0: past + qrow,
            qabs1: past + qrow + 8,
            k0: kb * 64,
            lid: lane & 3,
        };
        softmax(
            &mut score,
            tile,
            &mut state,
            &mut acc,
            scale * prompt::LOG2E,
        );
        accumulate_values(&bases, &score, &mut acc);
        if kb + 1 < stop {
            ops::wait_all();
        }
        // Publish the next codes/scales and finish every warp's current PV
        // before any warp converts the next V tile into the shared FP16 arena.
        ops::barrier();
        kb += 1;
    }
    // SAFETY: The unique CTA partition owns these output rows.
    unsafe { partials(work, rows, head, split, qrow, lane & 3, &state, &acc) };
}

/// Merge FP32 unnormalized partials using their online-softmax max and sum.
///
/// # Safety
/// Grid [rows,24,1], block [256,1,1]. Work has splits*rows*24*258 initialized
/// FP32 values; output has rows*24*256 BF16, raw likewise FP32 or null.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_fp8_mma_merge(
    work: *const f32,
    output: *mut u16,
    raw: *mut f32,
    rows: u32,
    splits: u32,
    scale: f32,
) {
    let (row, head, d) = ops::coordinates();
    if row >= rows || head >= 24 || d >= 256 || !(1..=8).contains(&splits) {
        return;
    }
    let base = ((row * 24 + head) * 258) as usize;
    let stride = (rows * 24 * 258) as usize;
    let mut maximum = -1.0e30_f32;
    for split in 0..splits {
        // SAFETY: Partition metadata is inside the initialized work extent.
        maximum = ops::max(maximum, unsafe {
            *work.add(base + split as usize * stride + 256)
        });
    }
    let (mut sum, mut value) = (0.0, 0.0);
    for split in 0..splits {
        let at = base + split as usize * stride;
        // SAFETY: Full partition output and metadata are initialized by the producer.
        unsafe {
            let weight = ops::exp2((*work.add(at + 256) - maximum) * scale * prompt::LOG2E);
            sum += *work.add(at + 257) * weight;
            value += *work.add(at + d as usize) * weight;
        }
    }
    let result = if sum > 0.0 { value / sum } else { 0.0 };
    let at = ((row * 24 + head) * 256 + d) as usize;
    // SAFETY: This lane exclusively owns one output channel.
    unsafe {
        output.add(at).write(super::kv_fp8::fp32_to_bf16_rn(result));
        if !raw.is_null() {
            raw.add(at).write(result);
        }
    }
}
