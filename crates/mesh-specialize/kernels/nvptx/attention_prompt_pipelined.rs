// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer contributors' BF16-cache causal prompt attention at
// e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/softmax_attention/dense/causal_cache/prompt_bf16.cuh
// (`causal_attention_prompt_bf16_kernel`, `causal_prompt_stage_kv`), and from the
// Tiled64 schedule of NInfer d44ab584 `tiled_mma.cuh` (per-block wait/prefetch order,
// full-tile specialization, precomputed per-lane ldmatrix bases with immediates).
// Modification notice: Rust NVPTX port. Arithmetic is the sibling
// `attention_prompt.rs` kernel unchanged (same 64x64 tile, 128 threads, BF16
// m16n8k16 QK, exp2-folded online softmax, V rounded BF16->FP16 in shared, FP16 PxV,
// reciprocal epilogue). Only the schedule differs: (1) K(kb+1) is prefetched into
// the freed K buffer right after the V convert barrier, so it overlaps softmax and
// PV instead of PV only; (2) key blocks wholly below the causal diagonal run a
// `FULL = true` instantiation with no masking; (3) ldmatrix addresses are four
// precomputed swizzled lane bases per operand plus asm immediates; (4) the first
// transposed V fragment is loaded before softmax. Same K/V layout, `past`
// argument, FP32 raw-plane skip and launch contract as `attention_prompt_bf16`.
use super::attention_prompt_ops as ops;
use core::arch::asm;

pub(super) const D: u32 = 256;
pub(super) const BR: u32 = 64;
pub(super) const BC: u32 = 64;
const THREADS: u32 = 128;
pub(super) const Q_HEADS: u32 = 24;
pub(super) const KV_HEADS: u32 = 4;
pub(super) const GROUP: u32 = Q_HEADS / KV_HEADS;
const CHUNKS_PER_ROW: u32 = D / 8;
pub(super) const TILE_BYTES: u32 = 64 * ops::ROW_BYTES;
const MAX_ROWS: u32 = 2048;
const MAX_CAPACITY: u32 = 262_144;
pub(super) const LOG2E: f32 = core::f32::consts::LOG2_E;

// Expand `$body` once per literal with `$i` bound as a `usize` constant, so every
// fragment/accumulator index is a compile-time constant and stays in registers.
macro_rules! unroll {
    ($i:ident in [$($n:literal),* $(,)?] $body:block) => {{
        $( { #[allow(non_upper_case_globals)] const $i: usize = $n; $body } )*
    }};
}
pub(super) use unroll;

/// `ldmatrix.x4` with a compile-time byte offset folded into the address operand.
#[inline(always)]
fn ldmatrix_x4<const OFF: u32>(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes pass aligned swizzled row addresses; `address + OFF` stays
    // inside the published 32 KiB Q or K tile.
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
        )
    };
    [a, b, c, d]
}

/// `ldmatrix.x4.trans` with a compile-time byte offset (V B fragments).
#[inline(always)]
pub(super) fn ldmatrix_x4_trans<const OFF: u32>(address: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    // SAFETY: All 32 lanes pass aligned swizzled row addresses; `address + OFF` stays
    // inside the published, FP16-converted 32 KiB V tile.
    unsafe {
        asm!(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{a}, {b}, {c}, {d}}}, [{address} + {off}];",
            a = out(reg32) a,
            b = out(reg32) b,
            c = out(reg32) c,
            d = out(reg32) d,
            address = in(reg32) address,
            off = const OFF,
            options(nostack),
        )
    };
    [a, b, c, d]
}

/// Per-lane swizzled ldmatrix bases. A k-step byte offset `ck = hi * 128 + lo * 32`
/// swizzles as `base + ((lo * 32 | chunk) ^ row) + hi * 128` (`row` only touches bits
/// 4..6), so four lane bases per operand cover all 16 steps and `hi * 128` plus the
/// tile-row offset become immediates.
#[derive(Clone, Copy)]
pub(super) struct LaneBases {
    pub(super) q: [u32; 4],
    pub(super) k: [u32; 4],
    pub(super) v: [u32; 4],
}

impl LaneBases {
    #[inline(always)]
    pub(super) fn new(shared: u32, lane: u32, warp_row0: u32) -> Self {
        let (q_s, k_s, v_s) = (shared, shared + TILE_BYTES, shared + 2 * TILE_BYTES);
        let a_mat = lane >> 3;
        let rin = lane & 7;
        let q = q_s + (warp_row0 + rin + ((a_mat & 1) << 3)) * ops::ROW_BYTES;
        let q_as = (a_mat >> 1) << 4;
        let k = k_s + rin * ops::ROW_BYTES + ((lane >> 4) << 12);
        let k_as = ((lane >> 3) & 1) << 4;
        let v = v_s + ((lane >> 3) & 1) * 4096 + rin * ops::ROW_BYTES;
        let v_as = (lane >> 4) << 4;
        // Row XOR term shared by all three operands (`rin << 4`).
        let r = rin << 4;
        let at = |base: u32, lo: u32, chunk: u32| ops::swizzle_address(base, lo << 5, chunk, r);
        Self {
            q: [0, 1, 2, 3].map(|lo| at(q, lo, q_as)),
            k: [0, 1, 2, 3].map(|lo| at(k, lo, k_as)),
            v: [0, 1, 2, 3].map(|lo| at(v, lo, v_as)),
        }
    }
}

/// Source of one K or V operand: stages [Bc, D] tiles; keys past `max_abs` are zeroed.
#[derive(Clone, Copy)]
struct Staging {
    cache: *const u16,
    kv_head: u32,
    max_abs: u32,
    tid: u32,
}

impl Staging {
    /// `causal_prompt_stage_kv`.
    ///
    /// # Safety
    /// Keys `k0..=max_abs` are initialized rows of the `[capacity, 4, 256]` cache.
    #[inline(always)]
    unsafe fn stage(self, dst: u32, k0: u32) {
        let full = k0 + BC - 1 <= self.max_abs;
        let mut chunk = self.tid;
        while chunk < BC * CHUNKS_PER_ROW {
            let key = chunk >> 5;
            let d = (chunk & 31) << 3;
            let address = dst + ops::swizzle(key, d);
            if full || k0 + key <= self.max_abs {
                let row = ((k0 + key) * KV_HEADS + self.kv_head) as usize;
                // SAFETY: The caller bounds every visible key inside the cache extent.
                unsafe { ops::copy_16(address, self.cache.add(row * D as usize + d as usize)) };
            } else {
                ops::store_zero_16(address);
            }
            chunk += THREADS;
        }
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

/// The resident [Br, D] Q tile source; rows past `rows` are zeroed.
#[derive(Clone, Copy)]
struct QSource {
    q: *const u16,
    q_head: u32,
    q0: u32,
    rows: u32,
}

impl QSource {
    /// # Safety
    /// `q` covers `rows * 24 * 256` BF16 values.
    #[inline(always)]
    unsafe fn stage(self, dst: u32, tid: u32) {
        let mut chunk = tid;
        while chunk < BR * CHUNKS_PER_ROW {
            let row = chunk >> 5;
            let d = (chunk & 31) << 3;
            let address = dst + ops::swizzle(row, d);
            if self.q0 + row < self.rows {
                let at = ((self.q0 + row) * Q_HEADS + self.q_head) as usize * D as usize;
                // SAFETY: The row is inside the caller-bounded compact Q extent.
                unsafe { ops::copy_16(address, self.q.add(at + d as usize)) };
            } else {
                ops::store_zero_16(address);
            }
            chunk += THREADS;
        }
    }
}

/// S = Q K^T for this warp's 16 rows over 64 keys. Fragments for k-step s+1 are
/// loaded before the MMAs of step s; MMA order (k-step outer, key tile inner) matches
/// `attention_prompt.rs`.
#[inline(always)]
pub(super) fn scores(a: &LaneBases) -> [[f32; 4]; 8] {
    let mut score = [[0.0_f32; 4]; 8];
    let mut af = [[0_u32; 4]; 2];
    let mut bf = [[[0_u32; 2]; 8]; 2];
    af[0] = ldmatrix_x4::<0>(a.q[0]);
    unroll!(N2 in [0, 2, 4, 6] {
        let r = ldmatrix_x4::<{ N2 as u32 * 4096 }>(a.k[0]);
        bf[0][N2] = [r[0], r[1]];
        bf[0][N2 + 1] = [r[2], r[3]];
    });
    unroll!(K in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
        if K + 1 < 16 {
            const LO: usize = (K + 1) & 3;
            const HI: u32 = ((K + 1) >> 2) as u32 * 128;
            af[(K & 1) ^ 1] = ldmatrix_x4::<HI>(a.q[LO]);
            unroll!(N2 in [0, 2, 4, 6] {
                let r = ldmatrix_x4::<{ N2 as u32 * 4096 + HI }>(a.k[LO]);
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
pub(super) struct TileRows {
    pub(super) rows: u32,
    pub(super) qrow0: u32,
    pub(super) qrow1: u32,
    pub(super) qabs0: u32,
    pub(super) qabs1: u32,
    pub(super) k0: u32,
    pub(super) lid: u32,
}

#[derive(Clone, Copy)]
pub(super) struct RowState {
    pub(super) m0: f32,
    pub(super) m1: f32,
    pub(super) l0: f32,
    pub(super) l1: f32,
}

#[inline(always)]
fn masked(score: f32, valid: bool, key: u32, qabs: u32) -> f32 {
    if valid && key <= qabs {
        score
    } else {
        f32::NEG_INFINITY
    }
}

#[inline(always)]
fn probability<const FULL: bool>(score: f32, scale_l2: f32, max_scaled: f32) -> f32 {
    if FULL || score > f32::NEG_INFINITY {
        ops::exp2(ops::fma(score, scale_l2, -max_scaled))
    } else {
        0.0
    }
}

/// Mask (diagonal tiles only), update the online max/sum, rescale O, repack P.
/// `FULL` tiles have every row valid and every key at or below the first row's
/// causal limit, so the masked path would be an identity there.
#[inline(always)]
pub(super) fn softmax_tile<const FULL: bool>(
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
        if !FULL {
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
        let p00 = probability::<FULL>(score[NT][0], scale_l2, nm0_scaled);
        let p01 = probability::<FULL>(score[NT][1], scale_l2, nm0_scaled);
        let p10 = probability::<FULL>(score[NT][2], scale_l2, nm1_scaled);
        let p11 = probability::<FULL>(score[NT][3], scale_l2, nm1_scaled);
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

/// O += P V over the 64 keys. `first` is the step-0 fragment, already loaded by the
/// caller; transposed V loads stay one step ahead of the MMA pair that consumes them.
#[inline(always)]
pub(super) fn accumulate_values(
    a: &LaneBases,
    first: [u32; 4],
    p: &[[u32; 4]; 4],
    acc: &mut [[f32; 4]; 32],
) {
    let mut vf = [first, [0_u32; 4]];
    unroll!(K in [0, 1, 2, 3] {
        unroll!(N in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            if K * 16 + N + 1 < 64 {
                const NEXT: usize = K * 16 + N + 1;
                const LO: usize = (NEXT % 16) & 3;
                const OFF: u32 = (NEXT / 16) as u32 * 8192 + ((NEXT % 16) >> 2) as u32 * 128;
                vf[(N & 1) ^ 1] = ldmatrix_x4_trans::<OFF>(a.v[LO]);
            }
            ops::mma_f16(&mut acc[N * 2], p[K], vf[N & 1][0], vf[N & 1][1]);
            ops::mma_f16(&mut acc[N * 2 + 1], p[K], vf[N & 1][2], vf[N & 1][3]);
        });
    });
}

#[derive(Clone, Copy)]
pub(super) struct Output {
    pub(super) bf16: *mut u16,
    pub(super) raw: *mut f32,
    pub(super) rows: u32,
    pub(super) q_head: u32,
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
        out.bf16
            .add(index)
            .cast::<u32>()
            .write(ops::pack_bf16x2(lo, hi));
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
pub(super) unsafe fn epilogue(
    out: Output,
    s: &RowState,
    acc: &[[f32; 4]; 32],
    qrow0: u32,
    lid: u32,
) {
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
pub(super) fn valid_launch(rows: u32, past: u32, capacity: u32, scale: f32) -> bool {
    (1..=MAX_ROWS).contains(&rows)
        && (1..=MAX_CAPACITY).contains(&capacity)
        && past <= capacity
        && rows <= capacity - past
        && scale > 0.0
        && scale <= f32::MAX
}

/// Everything a key-block step reads and never changes.
#[derive(Clone, Copy)]
struct Cta {
    lanes: LaneBases,
    k_stage: Staging,
    v_stage: Staging,
    k_s: u32,
    v_s: u32,
    tile: TileRows,
    n_block_max: u32,
    scale_l2: f32,
}

/// Online-softmax state and the O accumulator, carried across key blocks.
pub(super) struct Running {
    pub(super) state: RowState,
    pub(super) acc: [[f32; 4]; 32],
}

/// One key block. `FULL` blocks lie wholly below every row's causal limit and skip masking.
///
/// Order: wait K(kb) + barrier; issue V(kb); QK; wait V; convert V; barrier (all
/// warps are past QK and V is published); prefetch K(kb+1) into the freed K tile;
/// softmax; PV. The prefetch therefore overlaps softmax and PV.
///
/// # Safety
/// `kb < n_block_max`; the Staging bounds and barrier uniformity contract of the kernel.
#[inline(always)]
unsafe fn block_step<const FULL: bool>(c: &Cta, kb: u32, run: &mut Running) {
    let k0 = kb * BC;
    ops::wait_all(); // K(kb) landed (also Q, and the previous PV is complete after the barrier).
    ops::barrier();
    // SAFETY: Visible-prefix bound from the launch contract; masked keys are zero-filled.
    unsafe { c.v_stage.stage(c.v_s, k0) };
    ops::commit();

    let mut score = scores(&c.lanes);

    ops::wait_all(); // V(kb) landed; this thread's chunks are visible to it.
    convert_v(c.v_s, c.v_stage.tid);
    ops::barrier(); // QK done reading k_s; converted V published.
    if kb + 1 < c.n_block_max {
        // SAFETY: Same bound for the next key tile; k_s is free after the barrier.
        unsafe { c.k_stage.stage(c.k_s, (kb + 1) * BC) };
        ops::commit();
    }
    let first_v = ldmatrix_x4_trans::<0>(c.lanes.v[0]);
    let tile = TileRows { k0, ..c.tile };
    let p = softmax_tile::<FULL>(&mut score, tile, &mut run.state, &mut run.acc, c.scale_l2);
    accumulate_values(&c.lanes, first_v, &p, &mut run.acc);
}

/// Software-pipelined variant of `attention_prompt_bf16`: identical arithmetic and
/// output bits, different load/wait schedule (see the file header and
/// `KNOWLEDGE/findings/prompt-attention-pipeline-20261012.md`).
///
/// # Safety
/// Same contract as `attention_prompt_bf16`: SM80+ (SM120 qualified target); grid
/// `[ceil(rows / 64), 24, 1]`, block `[128, 1, 1]`, dynamic shared memory exactly
/// 98,304 bytes (single-buffered K; the host must raise the function's maximum
/// dynamic shared size first). `rows` in 1..=2048, `capacity` in 1..=262144,
/// `past + rows <= capacity`, positive finite `scale`. Q covers `rows * 6144` BF16
/// values; K/V each cover `capacity * 1024` BF16 values whose prefix
/// `[0, past + rows)` is initialized and finite; V must be within FP16 range.
/// Output covers `rows * 6144` writable BF16 values and `raw` as many FP32 values or
/// is null. All pointers are 16-byte aligned device allocations, writes disjoint from
/// reads, live through completion. Every thread of a CTA reaches every barrier.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_bf16_pipelined(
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
    let tile_rows = if rows - q0 < BR { rows - q0 } else { BR };
    let max_query_abs = past + q0 + tile_rows - 1;
    let n_block_max = max_query_abs / BC + 1;
    // Key blocks 0..n_full end at or below `past + q0` (the first row's causal limit);
    // the same predicate as the sibling kernel's per-block `full`, hoisted. Each such
    // block index is below `n_block_max` because `past + q0 <= max_query_abs`.
    let n_full = if q0 + BR <= rows {
        (past + q0 + 1) / BC
    } else {
        0
    };

    let qrow0 = q0 + warp_row0 + gid;
    let qrow1 = qrow0 + 8;
    let cta = Cta {
        lanes: LaneBases::new(shared, lane, warp_row0),
        k_stage: Staging {
            cache: cache_k,
            kv_head,
            max_abs: max_query_abs,
            tid,
        },
        v_stage: Staging {
            cache: cache_v,
            kv_head,
            max_abs: max_query_abs,
            tid,
        },
        k_s: shared + TILE_BYTES,
        v_s: shared + 2 * TILE_BYTES,
        tile: TileRows {
            rows,
            qrow0,
            qrow1,
            qabs0: if qrow0 < rows { past + qrow0 } else { 0 },
            qabs1: if qrow1 < rows { past + qrow1 } else { 0 },
            k0: 0,
            lid,
        },
        n_block_max,
        scale_l2: scale * LOG2E,
    };

    // SAFETY: Launch contract bounds Q rows and the visible cache prefix.
    unsafe {
        QSource {
            q,
            q_head,
            q0,
            rows,
        }
        .stage(shared, tid)
    };
    ops::commit();
    // SAFETY: Key 0 <= max_query_abs < past + rows <= capacity.
    unsafe { cta.k_stage.stage(cta.k_s, 0) };
    ops::commit();

    let mut run = Running {
        state: RowState {
            m0: f32::NEG_INFINITY,
            m1: f32::NEG_INFINITY,
            l0: 0.0,
            l1: 0.0,
        },
        acc: [[0.0_f32; 4]; 32],
    };
    let mut kb = 0;
    while kb < n_full {
        // SAFETY: kb < n_full <= n_block_max; all threads iterate identically.
        unsafe { block_step::<true>(&cta, kb, &mut run) };
        kb += 1;
    }
    while kb < n_block_max {
        // SAFETY: kb < n_block_max; all threads iterate identically.
        unsafe { block_step::<false>(&cta, kb, &mut run) };
        kb += 1;
    }
    let out = Output {
        bf16: output,
        raw,
        rows,
        q_head,
    };
    // SAFETY: Launch contract covers both output extents; rows are bounds-checked.
    unsafe { epilogue(out, &run.state, &run.acc, qrow0, lid) };
}
