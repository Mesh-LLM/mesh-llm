// SPDX-License-Identifier: Apache-2.0
//! FP8 variant of attention_prompt_tiled.rs. See that file for NInfer attribution.
//! Staging follows attention_split_fp8_mma::stage_tile and the shared KV codec.
use super::{
    attention_prompt_ops as ops,
    attention_prompt_pipelined::{
        BC, BR, D, GROUP, KV_HEADS, LOG2E, LaneBases, Output, Q_HEADS, RowState, Running,
        TILE_BYTES, TileRows, accumulate_values, epilogue, ldmatrix_x4_trans, scores, softmax_tile,
        unroll, valid_launch,
    },
};
use super::{attention_split_math as math, kv_fp8 as codec};
use core::arch::asm;

/// Tile rows covered by one pass of the 128 threads (`THREADS / 32 lanes per row`).
const ROWS_PER_PASS: u32 = 4;
/// Shared bytes between consecutive copies of one thread (4 rows).
const SHARED_STEP: u32 = ROWS_PER_PASS * ops::ROW_BYTES;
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

/// FP8 code/scale operand decoded into exactly the scratch path's BF16 swizzle.
#[derive(Clone, Copy)]
struct Staging {
    cache: *const u8,
    scales: *const u16,
    kv_head: u32,
    max_abs: u32,
    slots: Slots,
}

impl Staging {
    /// # Safety
    /// Codes and scales cover initialized cache rows through max_abs. Each thread
    /// owns the same 16-byte chunks it later converts for V, including zero tails.
    #[inline(always)]
    unsafe fn stage(self, dst: u32, k0: u32) {
        let s = self.slots;
        sixteen!(I {
            let row = s.warp + I as u32 * ROWS_PER_PASS;
            let key = k0 + row;
            let at = dst + pick::<I>(s.even, s.odd) + I as u32 * SHARED_STEP;
            if key <= self.max_abs {
                let index = key * KV_HEADS + self.kv_head;
                // SAFETY: The visible key is initialized; the row scale is FP16.
                let scale = unsafe { codec::f16_to_fp32(self.scales.add(index as usize).read()) };
                unroll!(PAIR in [0, 1, 2, 3] {
                    let channel = s.lane * 8 + PAIR as u32 * 2;
                    // SAFETY: All pairs are aligned and within this initialized 256-code row.
                    let codes = unsafe { self.cache.add((index * D + channel) as usize).cast::<u16>().read() };
                    let decode = |code| codec::fp32_to_bf16_rn(
                        codec::fp32_mul_rn(codec::decode_e4m3fn(code), scale));
                    let packed = u32::from(decode(codes as u8))
                        | (u32::from(decode((codes >> 8) as u8)) << 16);
                    math::store_word(at + PAIR as u32 * 4, packed);
                });
            } else {
                ops::store_zero_16(at);
            }
        });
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
///
/// Order: wait K(kb) + barrier; issue V(kb); QK; wait V; convert V; barrier; prefetch
/// K(kb+1); softmax; first V fragment; PV. Identical to the pipelined schedule except the
/// first transposed V fragment is loaded after softmax instead of before it.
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
    convert_v(c.v_s, c.v_stage.slots);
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

/// Direct FP8-KV Tiled64 prompt attention. Only K/V staging differs from the
/// BF16 tiled control. QK, online softmax, FP16 V conversion, PV and epilogue
/// reuse the identical arithmetic helpers and sequence.
///
/// # Safety
/// SM120a; grid [ceil(rows/64),24,1], block [128,1,1], 98,304 dynamic shared bytes.
/// rows in 1..=2048, capacity in 1..=262144, past+rows <= capacity, finite positive
/// scale. Q is aligned BF16 [rows,24,256]; codes are [capacity,4,256], scales are
/// positive finite FP16 [capacity,4]. The initialized prefix includes the new
/// encoded rows. Codes are finite E4M3FN and decoded V fits FP16. Output BF16 and
/// optional raw FP32 cover [rows,24,256], disjoint from inputs and live through
/// completion. All CTA threads must reach every barrier.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prompt_tiled_fp8(
    q: *const u16,
    cache_k: *const u8,
    cache_v: *const u8,
    key_scale: *const u16,
    value_scale: *const u16,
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
            scales: key_scale,
            kv_head,
            max_abs: max_query_abs,
            slots,
        },
        v_stage: Staging {
            cache: cache_v,
            scales: value_scale,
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
