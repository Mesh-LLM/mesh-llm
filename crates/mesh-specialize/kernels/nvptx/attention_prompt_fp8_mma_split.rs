// SPDX-License-Identifier: Apache-2.0
//! The vio producer with its uniform full/fringe predicate hoisted out of the key loop into two
//! loops, as NInfer `causal/mxfp8_tiled_mma.cuh:440-444` does. Tile order, per-tile operations,
//! barriers, rounding and accumulation order are vio's; only where the predicate is evaluated
//! changes. Outputs are bit-identical to `attention_prompt_fp8_mma_v3_k_rotated_vio`.
use super::{
    attention_prompt_fp8_mma as v1, attention_prompt_fp8_mma_ops as fp,
    attention_prompt_fp8_mma_split_bounds as bounds, attention_prompt_fp8_mma_v2_ops as v2,
    attention_prompt_fp8_mma_v3_ops as v3, attention_prompt_fp8_mma_vio as vio,
    attention_prompt_ops as ops,
    attention_prompt_pipelined::{self as prompt, LaneBases, RowState, TileRows},
};

/// Loop-invariant operands of one CTA partition.
struct Partition {
    codes: [*const u8; 2],
    scales: [*const u16; 2],
    shared: u32,
    tid: u32,
    end: u32,
    stop: u32,
    head: u32,
    rows: u32,
    past: u32,
    qrow: u32,
    qs: [f32; 2],
    scale: f32,
}

/// One iteration of vio's key loop with a compile-time softmax specialization.
/// # Safety
/// Uniform CTA call with `kb < stop`; tile `kb` was staged, waited and published.
#[inline(always)]
unsafe fn step<const FULL: bool>(
    p: &Partition,
    kb: u32,
    bases: &LaneBases,
    state: &mut RowState,
    acc: &mut [[f32; 4]; 32],
) {
    let (lane, warp) = (p.tid & 31, p.tid >> 5);
    v3::convert_v(p.shared, p.tid);
    let mut score = v2::scores(p.shared, lane, warp, p.qs);
    // Release K/VC/scales and publish converted V before prefetch and PV.
    ops::barrier();
    if kb + 1 < p.stop {
        let (k0, kv_head) = ((kb + 1) * 64, p.head / 6);
        // SAFETY: Uniform bound; all old code and scale readers have finished.
        unsafe { v2::stage_kv(p.codes, p.scales, p.shared, k0, p.end, kv_head, p.tid) };
    }
    let tile = TileRows {
        rows: p.rows,
        qrow0: p.qrow,
        qrow1: p.qrow + 8,
        qabs0: p.past + p.qrow,
        qabs1: p.past + p.qrow + 8,
        k0: kb * 64,
        lid: lane & 3,
    };
    v3::softmax::<FULL>(&mut score, tile, state, acc, p.scale * prompt::LOG2E);
    v1::accumulate_values(bases, &score, acc);
    if kb + 1 < p.stop {
        ops::wait_all();
    }
    // All PV readers finish before the next converted-V overwrite.
    ops::barrier();
}

/// `attention_prompt_fp8_mma_v3_k_rotated_vio` with full key tiles in a predicate-free loop
/// ahead of the fringe loop.
/// # Safety
/// The vio contract (grid [ceil(rows/128),24,splits], block [256,1,1], shared 99072 bytes,
/// rows 9..2048, splits 1..8), plus Q 16-byte and work 8-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_fp8_mma_v3_k_rotated_vio_split(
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
    // SAFETY: Uniform CTA entry, Q extent and alignment follow the launch contract.
    unsafe { vio::stage_q(q, rows, q0, head, tid, shared) };
    ops::barrier();
    let local = warp * 16 + (lane >> 2);
    let qrow = q0 + local;
    let end = past + rows.min(q0 + 128);
    let tiles = (past + rows).div_ceil(64);
    let mut kb = split * tiles / splits;
    let stop = ((split + 1) * tiles / splits).min(end.div_ceil(64));
    let partition = Partition {
        codes: [k, v],
        scales: [ks, vs],
        shared,
        tid,
        end,
        stop,
        head,
        rows,
        past,
        qrow,
        qs: [local, local + 8].map(|r| f32::from_bits(fp::load(shared + fp::QS + r * 4))),
        scale,
    };
    let mut state = RowState {
        m0: -1.0e30,
        m1: -1.0e30,
        l0: 0.0,
        l1: 0.0,
    };
    let mut acc = [[0.0; 4]; 32];
    let bases = LaneBases::new(shared, lane, warp * 16);
    if kb < stop {
        // SAFETY: Stage guards every read by the initialized prefix end.
        unsafe { v2::stage_kv([k, v], [ks, vs], shared, kb * 64, end, head / 6, tid) };
    }
    ops::wait_all();
    ops::barrier();
    // CTA-uniform; vio's per-tile predicate is monotone in kb, so [kb, full) are its full tiles.
    let full = bounds::full_end(rows, past, q0, kb, stop);
    while kb < full {
        // SAFETY: Uniform bound below stop; tile kb is published by the previous iteration.
        unsafe { step::<true>(&partition, kb, &bases, &mut state, &mut acc) };
        kb += 1;
    }
    while kb < stop {
        // SAFETY: As above; these tiles need row or causal masks.
        unsafe { step::<false>(&partition, kb, &bases, &mut state, &mut acc) };
        kb += 1;
    }
    // SAFETY: Unique CTA partition owns these bounded output rows.
    unsafe { vio::partials(work, rows, head, split, qrow, lane & 3, &state, &acc) };
}
