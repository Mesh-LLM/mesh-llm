// SPDX-License-Identifier: Apache-2.0
//! V3 packed V expansion, full-tile softmax, and proportional key partitions.
use super::{
    attention_prompt_fp8_mma as v1, attention_prompt_fp8_mma_ops as fp,
    attention_prompt_fp8_mma_v2_ops as v2, attention_prompt_fp8_mma_v3_ops as v3,
    attention_prompt_ops as ops,
    attention_prompt_pipelined::{self as prompt, LaneBases, RowState, TileRows, unroll},
};

/// K_ROTATED: v1 Q conversion, packed FP16 V, FMA softmax, unchanged PV layout.
/// # Safety
/// SM120a, grid [ceil(rows/128),24,splits], block [256,1,1], shared 99072 bytes.
/// rows=9..2048, past+rows<=capacity<=262144, splits=1..8. Q is rows*24*256 BF16;
/// K/V are capacity*4*256 E4M3 with capacity*4 FP16 scales. Initialized prefix
/// includes past+rows. K is normalized H256 rotated, V is not. Work is
/// splits*rows*24*258 FP32. Allocations are aligned, disjoint, live through launch.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_fp8_mma_v3_k_rotated(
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
    // SAFETY: Uniform CTA entry, Q extent follows the launch contract.
    unsafe { fp::stage_q(q, rows, q0, head, tid, shared) };
    ops::barrier();
    let local = warp * 16 + (lane >> 2);
    // Retain both row scales instead of reloading them for each key tile.
    let qs = [local, local + 8].map(|r| f32::from_bits(fp::load(shared + fp::QS + r * 4)));
    let qrow = q0 + local;
    let end = past + rows.min(q0 + 128);
    let tiles = (past + rows).div_ceil(64);
    let mut kb = split * tiles / splits;
    let stop = ((split + 1) * tiles / splits).min(end.div_ceil(64));
    let mut state = RowState {
        m0: -1.0e30,
        m1: -1.0e30,
        l0: 0.0,
        l1: 0.0,
    };
    let mut acc = [[0.0; 4]; 32];
    let bases = LaneBases::new(shared, lane, warp * 16);
    let qk_bases = v2::QkBases::new(shared, lane, warp);
    if kb < stop {
        // SAFETY: Stage guards every read by the initialized prefix end.
        unsafe { v2::stage_kv([k, v], [ks, vs], shared, kb * 64, end, head / 6, tid) };
    }
    ops::wait_all();
    ops::barrier();
    while kb < stop {
        v3::convert_v(shared, tid);
        let mut score = v2::scores(shared, lane, &qk_bases, qs);
        // Release K/VC/scales and publish converted V before prefetch and PV.
        ops::barrier();
        if kb + 1 < stop {
            // SAFETY: Uniform bound; all old code and scale readers have finished.
            unsafe { v2::stage_kv([k, v], [ks, vs], shared, (kb + 1) * 64, end, head / 6, tid) };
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
        // Uniform CTA predicate; full tiles need neither row nor causal masks.
        if q0 + 128 <= rows && (kb + 1) * 64 <= past + q0 + 1 {
            v3::softmax::<true>(&mut score, tile, &mut state, &mut acc, scale * prompt::LOG2E);
        } else {
            v3::softmax::<false>(&mut score, tile, &mut state, &mut acc, scale * prompt::LOG2E);
        }
        v1::accumulate_values(&bases, &score, &mut acc);
        if kb + 1 < stop {
            ops::wait_all();
        }
        // All PV readers finish before the next converted-V overwrite.
        ops::barrier();
        kb += 1;
    }
    // SAFETY: Unique CTA partition owns these bounded output rows.
    unsafe { v1::partials(work, rows, head, split, qrow, lane & 3, &state, &acc) };
}

/// Eight complete rows per CTA, one warp per row, eight channels per lane.
/// Each partition's max/sum is read once per row, then weights are broadcast.
/// Serial split summation deliberately preserves v1's FP32 arithmetic order.
/// # Safety
/// Grid [ceil(rows*24/8),1,1], block [256,1,1], no shared memory.
/// Work has splits*rows*24*258 initialized FP32 values; output has rows*24*256
/// BF16, raw the same count of FP32 or null. Allocations are aligned and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_fp8_mma_v3_merge(
    work: *const f32,
    output: *mut u16,
    raw: *mut f32,
    rows: u32,
    splits: u32,
    scale: f32,
) {
    let (block, _, tid) = ops::coordinates();
    let row = block * 8 + (tid >> 5);
    let lane = tid & 31;
    // Uniform within each warp, with no CTA barriers below.
    if row >= rows * 24 || !(1..=8).contains(&splits) {
        return;
    }
    let base = (row * 258) as usize;
    let stride = (rows * 24 * 258) as usize;
    let (maximum, sum) = if lane < splits {
        let at = base + lane as usize * stride;
        // SAFETY: Lane names one initialized split of this valid row/head.
        unsafe { (*work.add(at + 256), *work.add(at + 257)) }
    } else {
        (-1.0e30, 0.0)
    };
    let global_max = v2::warp_max(maximum);
    let weight = ops::exp2((maximum - global_max) * scale * prompt::LOG2E);
    let weighted_sum = sum * weight;
    let mut denominator = 0.0;
    let mut values = [0.0; 8];
    for split in 0..splits {
        let w = v2::shuffle(weight, split);
        denominator += v2::shuffle(weighted_sum, split);
        let at = base + split as usize * stride + lane as usize;
        unroll!(I in [0,1,2,3,4,5,6,7] {
            // SAFETY: Lane and I cover each of 256 channels exactly once per row.
            values[I] += unsafe { *work.add(at+I*32) } * w;
        });
    }
    unroll!(I in [0,1,2,3,4,5,6,7] {
        let result = if denominator > 0.0 { values[I]/denominator } else { 0.0 };
        let at = (row*256+lane) as usize + I*32;
        // SAFETY: This warp/lane owns these bounded output channels exclusively.
        unsafe {
            output.add(at).write(super::kv_fp8::fp32_to_bf16_rn(result));
            if !raw.is_null() { raw.add(at).write(result); }
        }
    });
}
