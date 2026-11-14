// SPDX-License-Identifier: Apache-2.0
// Derived from the Tiled64 schedule of NInfer d44ab584 `tiled_mma.cuh` (fully unrolled
// cp.async staging with the tile base computed once and full/tail paths split outside
// the copy sequence; first transposed V fragment loaded just before PV) and from the
// NInfer BF16-cache causal prompt attention at e31bc99b13f517c8aae70b997b7c4a49b4dcdc5d,
// src/ops/softmax_attention/dense/causal_cache/prompt_bf16.cuh.
// Modification notice: Rust NVPTX port. Arithmetic, tile (64x64, D=256), 128 threads,
// 98,304 B shared, masking, online softmax and epilogue are `attention_prompt_pipelined.rs`
// unchanged (its helpers are reused, not copied). Only the issue schedule differs:
// (1) K/V/Q staging is 16 compile-time copies per thread (chunk = tid + 128 * i) with the
// global tile base converted once, 32-bit local offsets and immediate `[reg + imm]`
// operands on both cp.async sides, and one uniform full/tail branch outside the copy
// sequence instead of a per-copy row guard; (2) the BF16->FP16 V pass is unrolled over the
// same 16 chunks; (3) the first transposed V fragment is loaded after softmax/rescale.
// Same K/V layout, `past` argument, FP32 raw-plane skip and launch contract.
use super::{
    attention_prompt_ops as ops,
    attention_prompt_pipelined::{
        BC, BR, D, GROUP, KV_HEADS, LOG2E, LaneBases, Output, Q_HEADS, RowState, Running,
        TILE_BYTES, TileRows, accumulate_values, epilogue, ldmatrix_x4_trans, scores, softmax_tile,
        unroll, valid_launch,
    },
};
use core::arch::asm;

/// Tile rows covered by one pass of the 128 threads (`THREADS / 32 lanes per row`).
const ROWS_PER_PASS: u32 = 4;
/// Shared bytes between consecutive copies of one thread (4 rows).
const SHARED_STEP: u32 = ROWS_PER_PASS * ops::ROW_BYTES;
/// Global bytes between consecutive K/V copies of one thread (4 token-major rows).
const KV_STEP: u32 = ROWS_PER_PASS * KV_HEADS * D * 2;
/// Global bytes between consecutive Q copies of one thread (4 compact Q rows).
const Q_STEP: u32 = ROWS_PER_PASS * Q_HEADS * D * 2;

macro_rules! sixteen {
    ($i:ident $body:block) => {
        unroll!($i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] $body)
    };
}

#[inline(always)]
fn pick<const I: usize>(even: u32, odd: u32) -> u32 {
    if I & 1 == 0 { even } else { odd }
}

/// Generic to global address conversion, done once per tile.
#[inline(always)]
fn to_global(pointer: *const u16) -> u64 {
    let global: u64;
    // SAFETY: Pure address-space conversion; nothing is dereferenced.
    unsafe {
        asm!(
            "cvta.to.global.u64 {global}, {pointer};",
            global = out(reg64) global,
            pointer = in(reg64) pointer as u64,
            options(nomem, nostack),
        )
    };
    global
}

/// `cp.async.cg` of 16 bytes with compile-time offsets folded into both addresses.
///
/// # Safety
/// `destination + DST` is a 16-byte-aligned shared address inside the dynamic
/// allocation; `source + SRC` addresses 16 readable, 16-byte-aligned global bytes.
#[inline(always)]
unsafe fn copy_16<const DST: u32, const SRC: u32>(destination: u32, source: u64) {
    // SAFETY: The caller proves both extents and alignments.
    unsafe {
        asm!(
            "cp.async.cg.shared.global [{destination} + {dst_off}], [{source} + {src_off}], 16;",
            destination = in(reg32) destination,
            source = in(reg64) source,
            dst_off = const DST,
            src_off = const SRC,
            options(nostack),
        )
    };
}

/// This thread's staging geometry. Chunk `tid + 128 * i` is tile row `warp + 4 * i`,
/// 16-byte column `lane`; the swizzle `(lane ^ (row & 7)) << 4` has `row & 7 = warp | 4 * (i & 1)`
/// (`warp < 4`), so two per-thread offsets plus `i * 2048` cover all 16 copies.
#[derive(Clone, Copy)]
struct Slots {
    even: u32,
    odd: u32,
    warp: u32,
    lane: u32,
}

impl Slots {
    #[inline(always)]
    fn new(tid: u32) -> Self {
        let (warp, lane) = (tid >> 5, tid & 31);
        let even = warp * ops::ROW_BYTES + ((lane ^ warp) << 4);
        Self {
            even,
            odd: even ^ 64,
            warp,
            lane,
        }
    }
}

/// Source of one K or V operand: stages [Bc, D] tiles; keys past `max_abs` are zeroed.
#[derive(Clone, Copy)]
struct Staging {
    cache: *const u16,
    kv_head: u32,
    max_abs: u32,
    slots: Slots,
}

impl Staging {
    /// `causal_prompt_stage_kv`.
    ///
    /// # Safety
    /// Keys `k0..=max_abs` are initialized rows of the `[capacity, 4, 256]` cache.
    #[inline(always)]
    unsafe fn stage(self, dst: u32, k0: u32) {
        let s = self.slots;
        let (even, odd) = (dst + s.even, dst + s.odd);
        let element = ((k0 + s.warp) * KV_HEADS + self.kv_head) * D + s.lane * 8;
        // Rows past the visible prefix are only converted, never dereferenced.
        let source = to_global(self.cache.wrapping_add(element as usize));
        if k0 + BC - 1 <= self.max_abs {
            sixteen!(I {
                // SAFETY: Every key of a full tile is visible; offsets stay in the tile.
                unsafe {
                    copy_16::<{ I as u32 * SHARED_STEP }, { I as u32 * KV_STEP }>(
                        pick::<I>(even, odd),
                        source,
                    )
                };
            });
        } else {
            sixteen!(I {
                let at = pick::<I>(even, odd);
                if k0 + s.warp + I as u32 * ROWS_PER_PASS <= self.max_abs {
                    // SAFETY: The key is at or below the visible bound.
                    unsafe {
                        copy_16::<{ I as u32 * SHARED_STEP }, { I as u32 * KV_STEP }>(at, source)
                    };
                } else {
                    ops::store_zero_16(at + I as u32 * SHARED_STEP);
                }
            });
        }
    }
}

/// Round this thread's own staged V chunks from BF16 to FP16 (NInfer's V cache dtype).
#[inline(always)]
fn convert_v(dst: u32, s: Slots) {
    let (even, odd) = (dst + s.even, dst + s.odd);
    sixteen!(I {
        ops::convert_chunk_bf16_to_f16(pick::<I>(even, odd) + I as u32 * SHARED_STEP);
    });
}

/// The resident [Br, D] Q tile source; rows past `rows` are zeroed.
#[derive(Clone, Copy)]
struct QStage {
    q: *const u16,
    q_head: u32,
    q0: u32,
    rows: u32,
    slots: Slots,
}

impl QStage {
    /// # Safety
    /// `q` covers `rows * 24 * 256` BF16 values.
    #[inline(always)]
    unsafe fn stage(self, dst: u32) {
        let s = self.slots;
        let (even, odd) = (dst + s.even, dst + s.odd);
        let element = ((self.q0 + s.warp) * Q_HEADS + self.q_head) * D + s.lane * 8;
        let source = to_global(self.q.wrapping_add(element as usize));
        if self.q0 + BR <= self.rows {
            sixteen!(I {
                // SAFETY: Every row of a full tile is inside the compact Q extent.
                unsafe {
                    copy_16::<{ I as u32 * SHARED_STEP }, { I as u32 * Q_STEP }>(
                        pick::<I>(even, odd),
                        source,
                    )
                };
            });
        } else {
            sixteen!(I {
                let at = pick::<I>(even, odd);
                if self.q0 + s.warp + I as u32 * ROWS_PER_PASS < self.rows {
                    // SAFETY: The row is inside the caller-bounded compact Q extent.
                    unsafe {
                        copy_16::<{ I as u32 * SHARED_STEP }, { I as u32 * Q_STEP }>(at, source)
                    };
                } else {
                    ops::store_zero_16(at + I as u32 * SHARED_STEP);
                }
            });
        }
    }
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

/// One key block. `FULL` blocks lie wholly below every row's causal limit and skip masking.
/// `CONVERT` is the BF16->FP16 V pass; `false` (A-0 falsifier only) reads V already in FP16.
///
/// Order: wait K(kb) + barrier; issue V(kb); QK; wait V; convert V; barrier; prefetch
/// K(kb+1); softmax; first V fragment; PV. Identical to the pipelined schedule except the
/// first transposed V fragment is loaded after softmax instead of before it.
///
/// # Safety
/// `kb < n_block_max`; the Staging bounds and barrier uniformity contract of the kernel.
#[inline(always)]
unsafe fn block_step<const FULL: bool, const CONVERT: bool>(c: &Cta, kb: u32, run: &mut Running) {
    let k0 = kb * BC;
    ops::wait_all(); // K(kb) landed (also Q, and the previous PV is complete after the barrier).
    ops::barrier();
    // SAFETY: Visible-prefix bound from the launch contract; masked keys are zero-filled.
    unsafe { c.v_stage.stage(c.v_s, k0) };
    ops::commit();

    let mut score = scores(&c.lanes);

    ops::wait_all(); // V(kb) landed; this thread's chunks are visible to it.
    if CONVERT {
        convert_v(c.v_s, c.v_stage.slots);
    }
    ops::barrier(); // QK done reading k_s; converted V published.
    if kb + 1 < c.n_block_max {
        // SAFETY: Same bound for the next key tile; k_s is free after the barrier.
        unsafe { c.k_stage.stage(c.k_s, (kb + 1) * BC) };
        ops::commit();
    }
    let tile = TileRows { k0, ..c.tile };
    let p = softmax_tile::<FULL>(&mut score, tile, &mut run.state, &mut run.acc, c.scale_l2);
    let first_v = ldmatrix_x4_trans::<0>(c.lanes.v[0]);
    accumulate_values(&c.lanes, first_v, &p, &mut run.acc);
}

/// Unrolled-staging variant of `attention_prompt_bf16_pipelined`: identical arithmetic and
/// output bits, different copy/address schedule (see the file header and
/// `KNOWLEDGE/findings/prompt-attention-tiled-20261015.md`).
///
/// # Safety
/// Same contract as `attention_prompt_bf16_pipelined`: SM80+ (SM120 qualified target); grid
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
pub unsafe extern "ptx-kernel" fn attention_prompt_bf16_tiled(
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
    // Key blocks 0..n_full end at or below `past + q0` (the first row's causal limit).
    let n_full = if q0 + BR <= rows {
        (past + q0 + 1) / BC
    } else {
        0
    };

    let slots = Slots::new(tid);
    let qrow0 = q0 + warp_row0 + gid;
    let qrow1 = qrow0 + 8;
    let cta = Cta {
        lanes: LaneBases::new(shared, lane, warp_row0),
        k_stage: Staging {
            cache: cache_k,
            kv_head,
            max_abs: max_query_abs,
            slots,
        },
        v_stage: Staging {
            cache: cache_v,
            kv_head,
            max_abs: max_query_abs,
            slots,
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
        QStage {
            q,
            q_head,
            q0,
            rows,
            slots,
        }
        .stage(shared)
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
        unsafe { block_step::<true, true>(&cta, kb, &mut run) };
        kb += 1;
    }
    while kb < n_block_max {
        // SAFETY: kb < n_block_max; all threads iterate identically.
        unsafe { block_step::<false, true>(&cta, kb, &mut run) };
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

/// A-0 falsifier (`prefill-wave2-20261114`), not a production entry: `attention_prompt_bf16_tiled`
/// with the per-key-block BF16->FP16 V pass removed, reading a V cache that is already FP16
/// (NInfer's layout). With `cache_v` the RNE FP16 image of the BF16 V the tiled entry reads,
/// every staged V word, MMA and output bit is the same; the time difference is the conversion
/// cost per key block. Not routed: A-3 (an FP16 V cache) changes decode/verify rounding. The
/// body is a copy of the tiled entry so the production entry's code generation is untouched.
///
/// # Safety
/// As `attention_prompt_bf16_tiled`, except `cache_v` holds finite FP16 words.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_bf16_tiled_vf16(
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
    // Key blocks 0..n_full end at or below `past + q0` (the first row's causal limit).
    let n_full = if q0 + BR <= rows {
        (past + q0 + 1) / BC
    } else {
        0
    };

    let slots = Slots::new(tid);
    let qrow0 = q0 + warp_row0 + gid;
    let qrow1 = qrow0 + 8;
    let cta = Cta {
        lanes: LaneBases::new(shared, lane, warp_row0),
        k_stage: Staging {
            cache: cache_k,
            kv_head,
            max_abs: max_query_abs,
            slots,
        },
        v_stage: Staging {
            cache: cache_v,
            kv_head,
            max_abs: max_query_abs,
            slots,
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
        QStage {
            q,
            q_head,
            q0,
            rows,
            slots,
        }
        .stage(shared)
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
        unsafe { block_step::<true, false>(&cta, kb, &mut run) };
        kb += 1;
    }
    while kb < n_block_max {
        // SAFETY: kb < n_block_max; all threads iterate identically.
        unsafe { block_step::<false, false>(&cta, kb, &mut run) };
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
