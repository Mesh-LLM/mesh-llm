// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' BF16-cache causal prompt attention at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/softmax_attention/dense/causal_cache/prompt_bf16.cuh
// (`causal_attention_prompt_bf16_kernel`, `causal_prompt_stage_kv`) and the
// launcher in prompt.cu (`causal_attention_prompt_attention_launch_for`,
// CausalD256H24Kv4 geometry).
// Modification notice: Rust NVPTX port with the same 64x64 tile, 128-thread
// four-warp schedule, swizzled single-buffered Q/K/V shared tiles, cp.async K/V
// overlap, BF16 m16n8k16 QK, exp2-folded online softmax with deferred row-sum
// reduction, FP16 P x V MMA and reciprocal-normalized epilogue. Changes: reads
// this crate's contiguous token-major `[capacity, 4, 256]` BF16 K/V state instead
// of NInfer's paged per-head cache; NInfer stores V as FP16 at append time, here
// each staged BF16 V chunk is rounded to FP16 in shared memory after it lands
// (the same RN conversion, moved from append to stage); `past` is a by-value
// argument instead of `positions[0]`; Q/K/V append is not fused (the existing
// `attention_kv_append` runs first); padded-width zero rows are not written
// because the grid covers exactly `rows`; the FP32 pre-rounding output is also
// stored for the existing raw attention slot.
use super::attention_prompt_ops as ops;

const D: u32 = 256;
const BR: u32 = 64;
const BC: u32 = 64;
const THREADS: u32 = 128;
const Q_HEADS: u32 = 24;
const KV_HEADS: u32 = 4;
const GROUP: u32 = Q_HEADS / KV_HEADS;
const CHUNKS_PER_ROW: u32 = D / 8;
const TILE_BYTES: u32 = 64 * ops::ROW_BYTES;
const MAX_ROWS: u32 = 2048;
const MAX_CAPACITY: u32 = 262_144;
const LOG2E: f32 = core::f32::consts::LOG2_E;

// Expand `$body` once per literal with `$i` bound as a `usize` constant, so every
// fragment/accumulator index is a compile-time constant and stays in registers.
macro_rules! unroll {
    ($i:ident in [$($n:literal),* $(,)?] $body:block) => {{
        $( { #[allow(non_upper_case_globals)] const $i: usize = $n; $body } )*
    }};
}

#[derive(Clone, Copy)]
struct Bases {
    q: u32,
    k: u32,
    v: u32,
    q_as: u32,
    q_r: u32,
    k_as: u32,
    k_r: u32,
    v_as: u32,
    v_r: u32,
}

impl Bases {
    /// Per-lane precomputed swizzled ldmatrix bases, exactly as in the source kernel.
    #[inline(always)]
    fn new(shared: u32, lane: u32, warp_row0: u32) -> Self {
        let (q_s, k_s, v_s) = (shared, shared + TILE_BYTES, shared + 2 * TILE_BYTES);
        let a_mat = lane >> 3;
        let a_rin = lane & 7;
        let a_rowoff = a_rin + ((a_mat & 1) << 3);
        let b_rin = lane & 7;
        let b_koff = ((lane >> 3) & 1) << 3;
        Self {
            q: q_s + (warp_row0 + a_rowoff) * ops::ROW_BYTES,
            q_as: (a_mat >> 1) << 4,
            q_r: a_rin << 4,
            k: k_s + b_rin * ops::ROW_BYTES + ((lane >> 4) << 12),
            k_as: (b_koff >> 3) << 4,
            k_r: b_rin << 4,
            v: v_s + ((lane >> 3) & 1) * 4096 + b_rin * ops::ROW_BYTES,
            v_as: (lane >> 4) << 4,
            v_r: b_rin << 4,
        }
    }
}

/// `causal_prompt_stage_kv`: stage one [Bc, D] tile; keys past `max_abs` are zeroed.
///
/// # Safety
/// Keys `k0..=max_abs` are initialized rows of the `[capacity, 4, 256]` cache.
#[inline(always)]
unsafe fn stage_kv(dst: u32, cache: *const u16, kv_head: u32, k0: u32, max_abs: u32, tid: u32) {
    let full = k0 + BC - 1 <= max_abs;
    let mut chunk = tid;
    while chunk < BC * CHUNKS_PER_ROW {
        let key = chunk >> 5;
        let d = (chunk & 31) << 3;
        let address = dst + ops::swizzle(key, d);
        if full || k0 + key <= max_abs {
            let offset = ((k0 + key) * KV_HEADS + kv_head) as usize * D as usize + d as usize;
            // SAFETY: The caller bounds every visible key inside the cache extent.
            unsafe { ops::copy_16(address, cache.add(offset)) };
        } else {
            ops::store_zero_16(address);
        }
        chunk += THREADS;
    }
}

/// Round this thread's own staged V chunks from BF16 to FP16 (NInfer's V cache dtype).
#[inline(always)]
fn convert_v(dst: u32, tid: u32) {
    let mut chunk = tid;
    while chunk < BC * CHUNKS_PER_ROW {
        ops::convert_chunk_bf16_to_f16(dst + ops::swizzle(chunk >> 5, (chunk & 31) << 3));
        chunk += THREADS;
    }
}

/// Stage the resident [Br, D] Q tile; rows past `rows` are zeroed.
///
/// # Safety
/// `q` covers `rows * 24 * 256` BF16 values.
#[inline(always)]
unsafe fn stage_q(dst: u32, q: *const u16, q_head: u32, q0: u32, rows: u32, tid: u32) {
    let mut chunk = tid;
    while chunk < BR * CHUNKS_PER_ROW {
        let row = chunk >> 5;
        let d = (chunk & 31) << 3;
        let address = dst + ops::swizzle(row, d);
        if q0 + row < rows {
            let offset = ((q0 + row) * Q_HEADS + q_head) as usize * D as usize + d as usize;
            // SAFETY: The row is inside the caller-bounded compact Q extent.
            unsafe { ops::copy_16(address, q.add(offset)) };
        } else {
            ops::store_zero_16(address);
        }
        chunk += THREADS;
    }
}

/// S = Q K^T for this warp's 16 rows over 64 keys, software-pipelined ldmatrix/MMA.
#[inline(always)]
fn scores(b: Bases) -> [[f32; 4]; 8] {
    let mut score = [[0.0_f32; 4]; 8];
    let mut af = [[0_u32; 4]; 2];
    let mut bf = [[[0_u32; 2]; 8]; 2];
    af[0] = ops::load_matrix_x4(ops::swizzle_address(b.q, 0, b.q_as, b.q_r));
    unroll!(N2 in [0, 2, 4, 6] {
        let r = ops::load_matrix_x4(ops::swizzle_address(b.k + N2 as u32 * 4096, 0, b.k_as, b.k_r));
        bf[0][N2] = [r[0], r[1]];
        bf[0][N2 + 1] = [r[2], r[3]];
    });
    unroll!(K in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
        if K + 1 < 16 {
            let ck = ((K + 1) << 5) as u32;
            af[(K & 1) ^ 1] = ops::load_matrix_x4(ops::swizzle_address(b.q, ck, b.q_as, b.q_r));
            unroll!(N2 in [0, 2, 4, 6] {
                let r = ops::load_matrix_x4(
                    ops::swizzle_address(b.k + N2 as u32 * 4096, ck, b.k_as, b.k_r));
                bf[(K & 1) ^ 1][N2] = [r[0], r[1]];
                bf[(K & 1) ^ 1][N2 + 1] = [r[2], r[3]];
            });
        }
        unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
            ops::mma_bf16(&mut score[NT], af[K & 1], bf[K & 1][NT][0], bf[K & 1][NT][1]);
        });
    });
    score
}

#[derive(Clone, Copy)]
struct TileRows {
    rows: u32,
    qrow0: u32,
    qrow1: u32,
    qabs0: u32,
    qabs1: u32,
    k0: u32,
    lid: u32,
    full: bool,
}

struct RowState {
    m0: f32,
    m1: f32,
    l0: f32,
    l1: f32,
}

#[inline(always)]
fn masked(score: f32, valid: bool, key: u32, qabs: u32) -> f32 {
    if valid && key <= qabs { score } else { f32::NEG_INFINITY }
}

#[inline(always)]
fn probability(score: f32, scale_l2: f32, max_scaled: f32, full: bool) -> f32 {
    if full || score > f32::NEG_INFINITY {
        ops::exp2(ops::fma(score, scale_l2, -max_scaled))
    } else {
        0.0
    }
}

/// Mask, update the online max/sum, rescale O, and repack P into PV A-fragments.
#[inline(always)]
fn softmax_tile(
    score: &mut [[f32; 4]; 8],
    t: TileRows,
    s: &mut RowState,
    acc: &mut [[f32; 4]; 32],
    scale_l2: f32,
) -> [[u32; 4]; 4] {
    let (valid0, valid1) = (t.qrow0 < t.rows, t.qrow1 < t.rows);
    let mut bm0 = f32::NEG_INFINITY;
    let mut bm1 = f32::NEG_INFINITY;
    unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
        if !t.full {
            let key0 = t.k0 + NT as u32 * 8 + 2 * t.lid;
            let key1 = key0 + 1;
            score[NT][0] = masked(score[NT][0], valid0, key0, t.qabs0);
            score[NT][1] = masked(score[NT][1], valid0, key1, t.qabs0);
            score[NT][2] = masked(score[NT][2], valid1, key0, t.qabs1);
            score[NT][3] = masked(score[NT][3], valid1, key1, t.qabs1);
        }
        bm0 = ops::max(bm0, ops::max(score[NT][0], score[NT][1]));
        bm1 = ops::max(bm1, ops::max(score[NT][2], score[NT][3]));
    });
    let bm0 = ops::quad_max(bm0);
    let bm1 = ops::quad_max(bm1);
    let nm0 = ops::max(s.m0, bm0);
    let nm1 = ops::max(s.m1, bm1);
    let nm0_scaled = nm0 * scale_l2;
    let nm1_scaled = nm1 * scale_l2;
    let alpha0 = ops::exp2(ops::fma(s.m0, scale_l2, -nm0_scaled));
    let alpha1 = ops::exp2(ops::fma(s.m1, scale_l2, -nm1_scaled));
    let mut bl0 = 0.0_f32;
    let mut bl1 = 0.0_f32;
    let mut p = [[0_u32; 4]; 4];
    unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
        let p00 = probability(score[NT][0], scale_l2, nm0_scaled, t.full);
        let p01 = probability(score[NT][1], scale_l2, nm0_scaled, t.full);
        let p10 = probability(score[NT][2], scale_l2, nm1_scaled, t.full);
        let p11 = probability(score[NT][3], scale_l2, nm1_scaled, t.full);
        bl0 += p00 + p01;
        bl1 += p10 + p11;
        p[NT >> 1][(NT & 1) * 2] = ops::pack_f16x2(p00, p01);
        p[NT >> 1][(NT & 1) * 2 + 1] = ops::pack_f16x2(p10, p11);
    });
    s.l0 = ops::fma(s.l0, alpha0, bl0);
    s.l1 = ops::fma(s.l1, alpha1, bl1);
    s.m0 = nm0;
    s.m1 = nm1;
    unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] {
        acc[N][0] *= alpha0;
        acc[N][1] *= alpha0;
        acc[N][2] *= alpha1;
        acc[N][3] *= alpha1;
    });
    p
}

/// O += P V over the 64 keys; transposed V loads pipelined against MMA pairs.
#[inline(always)]
fn accumulate_values(b: Bases, p: &[[u32; 4]; 4], acc: &mut [[f32; 4]; 32]) {
    let mut vf = [[0_u32; 4]; 2];
    vf[0] = ops::load_matrix_x4_trans(ops::swizzle_address(b.v, 0, b.v_as, b.v_r));
    unroll!(K in [0, 1, 2, 3] {
        unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            if K * 16 + N + 1 < 64 {
                let k2 = ((K * 16 + N + 1) / 16) as u32;
                let ckv = ((((K * 16 + N + 1) % 16) * 2) << 4) as u32;
                vf[(N & 1) ^ 1] = ops::load_matrix_x4_trans(
                    ops::swizzle_address(b.v + k2 * 8192, ckv, b.v_as, b.v_r));
            }
            ops::mma_f16(&mut acc[N * 2], p[K], vf[N & 1][0], vf[N & 1][1]);
            ops::mma_f16(&mut acc[N * 2 + 1], p[K], vf[N & 1][2], vf[N & 1][3]);
        });
    });
}

#[derive(Clone, Copy)]
struct Output {
    bf16: *mut u16,
    raw: *mut f32,
    rows: u32,
    q_head: u32,
}

/// Store two adjacent channels of one row as BF16 RNE and FP32.
///
/// # Safety
/// `row < rows`; `bf16` (and `raw` unless null) cover `rows * 24 * 256` aligned elements.
#[inline(always)]
unsafe fn store_pair(out: Output, row: u32, d: u32, lo: f32, hi: f32) {
    let index = ((row * Q_HEADS + out.q_head) * D + d) as usize;
    // SAFETY: This CTA/lane exclusively owns the even-aligned channel pair.
    unsafe {
        out.bf16.add(index).cast::<u32>().write(ops::pack_bf16x2(lo, hi));
        // A null `raw` means no reader needs the FP32 plane.
        if !out.raw.is_null() {
            out.raw.add(index).cast::<[f32; 2]>().write([lo, hi]);
        }
    }
}

/// Deferred row-sum reduction and reciprocal normalization.
///
/// # Safety
/// Same output contract as `store_pair`.
#[inline(always)]
unsafe fn epilogue(out: Output, s: &RowState, acc: &[[f32; 4]; 32], qrow0: u32, lid: u32) {
    let l0 = ops::quad_sum(s.l0);
    let l1 = ops::quad_sum(s.l1);
    let inv0 = if l0 > 0.0 { ops::reciprocal(l0) } else { 0.0 };
    let inv1 = if l1 > 0.0 { ops::reciprocal(l1) } else { 0.0 };
    let qrow1 = qrow0 + 8;
    unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] {
        let d0 = N as u32 * 8 + 2 * lid;
        // SAFETY: Rows are checked against the launch row count.
        unsafe {
            if qrow0 < out.rows {
                store_pair(out, qrow0, d0, acc[N][0] * inv0, acc[N][1] * inv0);
            }
            if qrow1 < out.rows {
                store_pair(out, qrow1, d0, acc[N][2] * inv1, acc[N][3] * inv1);
            }
        }
    });
}

#[inline(always)]
fn valid_launch(rows: u32, past: u32, capacity: u32, scale: f32) -> bool {
    (1..=MAX_ROWS).contains(&rows)
        && (1..=MAX_CAPACITY).contains(&capacity)
        && past <= capacity
        && rows <= capacity - past
        && scale > 0.0
        && scale <= f32::MAX
}

/// Causal grouped-query prompt attention over BF16 K/V state (FlashAttention-2
/// forward, NInfer prompt schedule). One CTA owns 64 query rows of one query head.
///
/// Q, BF16 output and FP32 `raw` use compact `[rows, 24, 256]` layout; K/V use
/// token-major `[capacity, 4, 256]`. Query head h reads KV head h / 6. Row r
/// attends to cache keys `0..=past + r` (bottom-right causal alignment). Arithmetic:
/// BF16 QK MMA with FP32 accumulation, exp2 online softmax with folded scale, FP32
/// probabilities rounded to FP16, V rounded BF16->FP16, FP16 PV MMA with FP32
/// accumulation, reciprocal normalization, BF16 RNE output of the FP32 `raw` value.
///
/// # Safety
/// SM80+ (SM120 qualified target). Grid `[ceil(rows / 64), 24, 1]`, block
/// `[128, 1, 1]`, dynamic shared memory exactly 98,304 bytes (the host must raise
/// the function's maximum dynamic shared size first). `rows` in 1..=2048,
/// `capacity` in 1..=262144, `past + rows <= capacity`, positive finite `scale`.
/// Q covers `rows * 6144` BF16 values; K/V each cover `capacity * 1024` BF16 values
/// whose prefix `[0, past + rows)` is initialized and finite; V must be within FP16
/// range. Output covers `rows * 6144` writable BF16 values and `raw` as many FP32
/// values. All pointers are 16-byte aligned device allocations, writes disjoint from
/// reads, live through completion. Every thread of a CTA reaches every barrier.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_bf16(
    q: *const u16,
    cache_k: *const u16,
    cache_v: *const u16,
    output: *mut u16,
    raw: *mut f32,
    rows: u32,
    past: u32,
    capacity: u32,
    scale: f32,
) {
    if !valid_launch(rows, past, capacity, scale) {
        return;
    }
    let (block, q_head, tid) = ops::coordinates();
    let q0 = block * BR;
    // Uniform per CTA, before any barrier.
    if q_head >= Q_HEADS || q0 >= rows {
        return;
    }
    let kv_head = q_head / GROUP;
    let (lane, warp) = (tid & 31, tid >> 5);
    let (gid, lid) = (lane >> 2, lane & 3);
    let warp_row0 = warp * 16;
    let shared = ops::shared_base();
    let b = Bases::new(shared, lane, warp_row0);
    let (k_s, v_s) = (shared + TILE_BYTES, shared + 2 * TILE_BYTES);

    // SAFETY: Launch contract bounds Q rows and the visible cache prefix.
    unsafe { stage_q(shared, q, q_head, q0, rows, tid) };
    let mut acc = [[0.0_f32; 4]; 32];
    let mut state = RowState {
        m0: f32::NEG_INFINITY,
        m1: f32::NEG_INFINITY,
        l0: 0.0,
        l1: 0.0,
    };
    let tile_rows = if rows - q0 < BR { rows - q0 } else { BR };
    let max_query_abs = past + q0 + tile_rows - 1;
    let n_block_max = max_query_abs / BC + 1;
    let scale_l2 = scale * LOG2E;

    ops::commit();
    // SAFETY: Key 0 <= max_query_abs < past + rows <= capacity.
    unsafe { stage_kv(k_s, cache_k, kv_head, 0, max_query_abs, tid) };
    ops::commit();

    let qrow0 = q0 + warp_row0 + gid;
    let qrow1 = qrow0 + 8;
    let mut kb = 0;
    while kb < n_block_max {
        let k0 = kb * BC;
        ops::wait_all(); // K(kb) landed (also Q and previous PV complete after barrier).
        ops::barrier();
        // SAFETY: Same visible-prefix bound; masked keys are zero-filled.
        unsafe { stage_kv(v_s, cache_v, kv_head, k0, max_query_abs, tid) };
        ops::commit();

        let mut score = scores(b);
        let tile = TileRows {
            rows,
            qrow0,
            qrow1,
            qabs0: if qrow0 < rows { past + qrow0 } else { 0 },
            qabs1: if qrow1 < rows { past + qrow1 } else { 0 },
            k0,
            lid,
            full: q0 + BR <= rows && k0 + BC - 1 <= past + q0,
        };
        let p = softmax_tile(&mut score, tile, &mut state, &mut acc, scale_l2);

        ops::wait_all(); // V(kb) landed; this thread's chunks are visible to it.
        convert_v(v_s, tid);
        ops::barrier(); // QK done reading k_s; converted V published.
        if kb + 1 < n_block_max {
            // SAFETY: Same bound for the next key tile.
            unsafe { stage_kv(k_s, cache_k, kv_head, (kb + 1) * BC, max_query_abs, tid) };
            ops::commit();
        }
        accumulate_values(b, &p, &mut acc);
        kb += 1;
    }
    let out = Output {
        bf16: output,
        raw,
        rows,
        q_head,
    };
    // SAFETY: Launch contract covers both output extents; rows are bounds-checked.
    unsafe { epilogue(out, &state, &acc, qrow0, lid) };
}
