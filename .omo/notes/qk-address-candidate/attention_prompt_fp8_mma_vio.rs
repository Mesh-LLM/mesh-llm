// SPDX-License-Identifier: Apache-2.0
//! V3 with vector global I/O only: one 16-byte Q load per lane-row and 8-byte partial
//! pair stores (NInfer `causal_store_partial_pair`, causal/epilogue.cuh:8-10). Every value,
//! address, rounding step and arithmetic order is v3's; outputs are bit-identical.
use super::{
    attention_prompt_fp8_mma_ops as fp, attention_prompt_fp8_mma_v2_ops as v2,
    attention_prompt_fp8_mma_v3_ops as v3, attention_prompt_ops as ops,
    attention_prompt_pipelined::{self as prompt, LaneBases, RowState, TileRows, unroll},
};
use core::arch::asm;

/// # Safety
/// `pointer` addresses eight readable BF16 values at a 16-byte boundary.
#[inline(always)]
unsafe fn load8(pointer: *const u16) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: Caller guarantees the readable aligned vector.
    unsafe {
        asm!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];", a=out(reg32) a, b=out(reg32) b,
            c=out(reg32) c, d=out(reg32) d, p=in(reg64) pointer, options(nostack))
    };
    [a, b, c, d]
}

/// # Safety
/// `pointer` addresses two writable FP32 values at an 8-byte boundary.
#[inline(always)]
unsafe fn store2(pointer: *mut f32, lo: f32, hi: f32) {
    // SAFETY: Caller guarantees the writable aligned pair.
    unsafe {
        asm!("st.global.v2.f32 [{p}], {{{a}, {b}}};", p=in(reg64) pointer, a=in(reg32) lo,
            b=in(reg32) hi, options(nostack))
    };
}

/// `fp::stage_q` with one vector load; element 2j is the low half of word j (little endian).
/// # Safety
/// Q covers rows*24*256 BF16 and is 16-byte aligned; uniform CTA entry.
#[inline(always)]
unsafe fn stage_q(q: *const u16, rows: u32, q0: u32, head: u32, tid: u32, shared: u32) {
    let (lane, warp) = (tid & 31, tid >> 5);
    let mut r = warp;
    while r < 128 {
        let mut x = [0.0; 8];
        if q0 + r < rows {
            // SAFETY: Guarded compact Q row; lane*16 bytes within a 512-byte row is aligned.
            let w = unsafe { load8(q.add((((q0 + r) * 24 + head) * 256 + lane * 8) as usize)) };
            unroll!(J in [0,1,2,3] {
                x[2*J] = f32::from_bits(w[J] << 16);
                x[2*J+1] = f32::from_bits(w[J] & 0xffff_0000);
            });
        }
        x = fp::hadamard(x, lane);
        let max = fp::maximum(&x);
        let scale = if max > 0.0 { max / 448.0 } else { 1.0 };
        if lane == 0 {
            fp::store(shared + fp::QS + r * 4, scale.to_bits());
        }
        for pair in 0..2 {
            let i = pair * 4;
            let packed = fp::quantize(x[i] / scale, x[i + 1] / scale)
                | (fp::quantize(x[i + 2] / scale, x[i + 3] / scale) << 16);
            fp::store(shared + fp::swizzle(r, lane * 8 + i as u32), packed);
        }
        r += 8;
    }
}

/// `v1::partials` with paired stores. base and d are even, so each pair is 8-byte aligned.
/// # Safety
/// Unique CTA partition; work covers splits*rows*24*258 FP32 at an 8-byte boundary.
#[inline(always)]
unsafe fn partials(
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
    // Compile-time halves: a runtime `half` would index `acc` dynamically and spill it.
    unroll!(H in [0,1] {
        let row = qrow + H as u32 * 8;
        if row < rows {
            let base = (((split * rows + row) * 24 + head) * 258) as usize;
            if lid == 0 {
                let maximum = if H == 0 { state.m0 } else { state.m1 };
                // SAFETY: One quad owns this row's metadata pair at slots 256/257.
                unsafe { store2(work.add(base + 256), maximum, sums[H]) };
            }
            unroll!(N in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31] {
                let d = N*8+lid as usize*2;
                // SAFETY: Unique row/head/split/channel pair inside the work extent.
                unsafe { store2(work.add(base+d), acc[N][H*2], acc[N][H*2+1]) };
            });
        }
    });
}

/// `attention_prompt_fp8_mma_v3_k_rotated` with vector Q loads and paired partial stores.
/// # Safety
/// The v3 contract (grid [ceil(rows/128),24,splits], block [256,1,1], shared 99072 bytes,
/// rows 9..2048, splits 1..8), plus Q 16-byte and work 8-byte aligned.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_fp8_mma_v3_k_rotated_vio(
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
    unsafe { stage_q(q, rows, q0, head, tid, shared) };
    ops::barrier();
    let local = warp * 16 + (lane >> 2);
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
        super::attention_prompt_fp8_mma::accumulate_values(&bases, &score, &mut acc);
        if kb + 1 < stop {
            ops::wait_all();
        }
        // All PV readers finish before the next converted-V overwrite.
        ops::barrier();
        kb += 1;
    }
    // SAFETY: Unique CTA partition owns these bounded output rows.
    unsafe { partials(work, rows, head, split, qrow, lane & 3, &state, &acc) };
}
