// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/fp8/fp8_a8_tma_mma.cuh
// (+ common/mbarrier.cuh, fp8_a8_mma_common.cuh) and from NInfer e31bc99b fp8_a8_mma.cuh via
// `fp8_a8_prefill`.
// Modification notice: Rust NVPTX port of `Fp8A8TmaMmaSchedule<BT,BR,128,WT,WR,S,*>` for the
// tiles 32x64 (1x2 warps, 3 stages), 64x64 (2x2, 3, block-scaled), 64x256 (2x4, 2), 96x256
// (3x4, 2), 192x128 (3x4, 2) and
// 128x256 (2x4 warps of 64x64, 2 stages: NInfer's "Bulk" 128x256x128 / 64x64 schedule, with
// the block-scaled `mma_mxf8` and a two-matrix pair entry). It is `fp8_a8_prefill_tma` made
// generic over the tile and the MMA form: the same ldmatrix fragment mapping, the same
// `mma.m16n8k32 e4m3` per K32 step with one accumulator chain per output (tile, step
// ascending over the full K), and the same scale / BF16 / FP32 epilogue (the FP32 plane is
// skipped when null, as in `fp8_a8_prefill/epilogue.rs`). Deviations from NInfer are those of
// `fp8_a8_prefill_tma` (no producer warp: thread 0 issues the TMA tiles after its own
// empty-barrier wait; `.shared::cta` TMA destination with maps reached through global
// pointers; token tails use TMA out-of-bounds zero fill; no split-K), plus: every thread of
// the block is a consumer, so the epilogue fence is the whole-block `bar.sync 0`, and the
// epilogue tile is sized per entry (`rows + 8` BF16 stride).
use crate::fp8_a8_prefill::instructions::{mma, mma_mxf8, swizzle};
use crate::nvfp4_a4_swiglu_tma::ptx;
use core::arch::asm;

#[path = "fp8_a8_swiglu_bulk.rs"]
mod swiglu_bulk;
#[path = "fp8_gemm_tail.rs"]
mod gemm_tail;
#[path = "fp8_gemm_tail_entries.rs"]
mod gemm_tail_entries;
#[path = "fp8_gemm_tail_producer.rs"]
mod gemm_tail_producer;

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    w: *const u8,
}

#[derive(Clone, Copy)]
struct Work {
    base: u32,
    token_begin: u32,
    row_begin: u32,
    k: u32,
}

/// Per-lane origin of a warp's sub-tile inside the CTA tile.
#[derive(Clone, Copy)]
struct Lane {
    lane: u32,
    token0: u32,
    row0: u32,
}

impl Lane {
    /// A fragment of the 16-token MMA tile `mt` (as `Layout::a` of `fp8_a8_prefill`).
    #[inline(always)]
    fn a(self, stage: u32, mt: u32, step: u32) -> [u32; 4] {
        let matrix = self.lane >> 3;
        let row = self.token0 + mt * 16 + (self.lane & 7) + ((matrix & 1) * 8);
        let address = stage + row * 128 + swizzle(row, step * 32 + (matrix >> 1) * 16);
        // SAFETY: All 32 lanes execute it converged; each address is a 16-byte swizzled row
        // segment of a stage whose full barrier this thread has waited on.
        unsafe { ptx::ldmatrix_x4(address) }
    }

    /// B fragment of the 8-row MMA tile `mr` (as `Layout::b` of `fp8_a8_prefill`).
    #[inline(always)]
    fn b(self, stage: u32, mr: u32, step: u32) -> [u32; 2] {
        let row = self.row0 + mr * 8 + (self.lane & 7);
        let address = stage + row * 128 + swizzle(row, step * 32 + ((self.lane >> 3) & 1) * 16);
        // SAFETY: Converged warp; all 32 addresses are valid swizzled row segments of a
        // waited stage (lanes 16..32 are ignored by hardware).
        unsafe { ptx::ldmatrix_x2(address) }
    }
}

#[inline(always)]
fn scale(acc: f32, activation: f32, weight: f32) -> f32 {
    let value: f32;
    // SAFETY: Explicit RN preserves (acc * row_scale) * weight_scale order.
    unsafe {
        asm!("mul.rn.f32 {value}, {acc}, {activation};", "mul.rn.f32 {value}, {value}, {weight};",
            value = out(reg32) value, acc = in(reg32) acc,
            activation = in(reg32) activation, weight = in(reg32) weight,
            options(nomem, nostack));
    }
    value
}

/// Epilogue state; the arithmetic and instructions equal `fp8_a8_prefill/epilogue.rs`.
struct Output {
    row_scales: *const f32,
    weight_scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    m: u32,
    n: u32,
    shared: u32,
    token_begin: u32,
    row_begin: u32,
    tile_tokens: u32,
    tile_rows: u32,
    threads: u32,
}

impl Output {
    /// # Safety
    /// `(token_local, column_local)` is a unique even-column pair inside the tile; the
    /// aliased BF16 epilogue tile is past every MMA read; the entry contract covers pointers.
    #[inline(always)]
    unsafe fn pair(&self, token_local: u32, column_local: u32, acc: [f32; 2]) {
        let [acc0, acc1] = acc;
        let token = self.token_begin + token_local;
        let column = self.row_begin + column_local;
        let (v0, v1) = if token < self.m {
            // SAFETY: Guarded token (< m) so the row scale is in bounds.
            let activation = unsafe { *self.row_scales.add(token as usize) };
            // SAFETY: Paired columns are inside a full-N tile (n % rows == 0).
            let w0 = unsafe { *self.weight_scales.add(column as usize) };
            // SAFETY: As above.
            let w1 = unsafe { *self.weight_scales.add((column + 1) as usize) };
            let v0 = scale(acc0, activation, f32::from_bits(u32::from(w0) << 16));
            let v1 = scale(acc1, activation, f32::from_bits(u32::from(w1) << 16));
            let index = u64::from(token) * u64::from(self.n) + u64::from(column);
            // A null plane means the host has no FP32 reader; BF16 output is unchanged.
            if !self.unrounded.is_null() {
                // SAFETY: Accumulator mapping gives each FP32 output one writer.
                unsafe {
                    self.unrounded.add(index as usize).write(v0);
                    self.unrounded.add((index + 1) as usize).write(v1);
                }
            }
            (v0, v1)
        } else {
            (0.0, 0.0)
        };
        let destination = self.shared + (token_local * (self.tile_rows + 8) + column_local) * 2;
        // SAFETY: Unique BF16 pair in the aliased shared epilogue tile after all MMA reads.
        unsafe {
            asm!(
                "{{ .reg .b16 h0, h1; .reg .b32 pair;",
                "cvt.rn.bf16.f32 h0, {v0};", "cvt.rn.bf16.f32 h1, {v1};",
                "mov.b32 pair, {{h0, h1}};", "st.shared.b32 [{destination}], pair; }}",
                v0 = in(reg32) v0, v1 = in(reg32) v1,
                destination = in(reg32) destination, options(nostack));
        }
    }

    /// Stages MMA tile (`mt`, `mr`) of this lane (as `Output::stage` of `fp8_a8_prefill`).
    ///
    /// # Safety
    /// As `pair`; each (`mt`, `mr`) is staged once per lane.
    #[inline(always)]
    unsafe fn fragment(&self, lane: Lane, mt: u32, mr: u32, acc: [f32; 4]) {
        let [acc0, acc1, acc2, acc3] = acc;
        let token = lane.token0 + mt * 16 + (lane.lane >> 2);
        let column = lane.row0 + mr * 8 + 2 * (lane.lane & 3);
        // SAFETY: Fragment offsets describe disjoint pairs inside the tile.
        unsafe {
            self.pair(token, column, [acc0, acc1]);
            self.pair(token + 8, column, [acc2, acc3]);
        }
    }

    /// # Safety
    /// All BF16 pairs are staged and a block barrier separates them from this call.
    #[inline(always)]
    unsafe fn finish(&self, thread: u32) {
        let vectors = self.tile_rows / 8;
        let mut task = thread;
        while task < self.tile_tokens * vectors {
            let token_local = task / vectors;
            let column_local = (task % vectors) * 8;
            let token = self.token_begin + token_local;
            if token < self.m {
                let source = self.shared + (token_local * (self.tile_rows + 8) + column_local) * 2;
                let index =
                    u64::from(token) * u64::from(self.n) + u64::from(self.row_begin + column_local);
                // SAFETY: Full 8-element vector, 16-byte aligned globally (entry contract)
                // and in shared (stride (rows + 8) * 2 is a multiple of 16).
                let destination = unsafe { self.out.add(index as usize) };
                // SAFETY: The block barrier precedes the reads; each task owns one vector.
                unsafe {
                    asm!(
                        "{{ .reg .b32 v0, v1, v2, v3;",
                        "ld.shared.v4.b32 {{v0, v1, v2, v3}}, [{source}];",
                        "st.global.v4.b32 [{destination}], {{v0, v1, v2, v3}}; }}",
                        source = in(reg32) source, destination = in(reg64) destination,
                        options(nostack));
                }
            }
            task += self.threads;
        }
    }
}

/// One tile shape. `mt` / `mr` list the 16-token / 8-row MMA tiles of a warp, `grid` their
/// product; literal indices keep the accumulators in registers. `mma` names the MMA form
/// (`mma`: `kind::f8f6f4`; `mma_mxf8`: block-scaled at unit scales); the optional `pair`
/// names a two-matrix entry sharing one activation.
macro_rules! tile {
    (
        $module:ident, $entry:ident, $tokens:literal, $rows:literal, $stages:literal,
        warps $wt:literal, $wr:literal, shared $shared:literal, mma $mma:ident,
        mt [$($t:literal),+], mr [$($r:literal),+], grid [$(($pt:literal, $pr:literal)),+]
        $(, pair $pair:ident)?
    ) => {
        pub mod $module {
            use super::*;

            const TOKENS: u32 = $tokens;
            const ROWS: u32 = $rows;
            const STAGES: u32 = $stages;
            const WARPS_ROWS: u32 = $wr;
            const WARPS: u32 = $wt * $wr;
            const THREADS: u32 = WARPS * 32;
            const WARP_TOKENS: u32 = TOKENS / $wt;
            const WARP_ROWS: u32 = ROWS / $wr;
            const MT: usize = [$($t),+].len();
            const MR: usize = [$($r),+].len();
            /// Activation box (`TOKENS` x 128 K bytes).
            const STAGE_A: u32 = TOKENS * 128;
            /// Activation box plus `ROWS` weight rows x 128 K bytes (the `expect_tx` bytes).
            const STAGE_BYTES: u32 = STAGE_A + ROWS * 128;
            const BARRIER_BASE: u32 = STAGES * STAGE_BYTES;

            /// Dynamic shared bytes: 1,024 of base-alignment slack, the stages and 2 * stages
            /// mbarriers (rounded to 64). The `TOKENS x (ROWS + 8)` BF16 epilogue tile
            /// aliases stage 0 after the last MMA read.
            pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
            const _: () = assert!(SHARED_BYTES == $shared && SHARED_BYTES <= 101_376);
            const _: () = assert!(TOKENS * (ROWS + 8) * 2 <= BARRIER_BASE && 2 * STAGES * 8 <= 64);
            const _: () = assert!(
                TOKENS % $wt == 0 && ROWS % $wr == 0 && WARP_TOKENS == 16 * MT as u32
                    && WARP_ROWS == 8 * MR as u32 && [$(($pt, $pr)),+].len() == MT * MR
            );

            pub(super) type Acc = [[[f32; 4]; MR]; MT];
            type Fragments = ([[u32; 4]; MT], [[u32; 2]; MR]);

            #[inline(always)]
            fn full(base: u32, stage: u32) -> u32 {
                base + BARRIER_BASE + 8 * stage
            }

            #[inline(always)]
            fn empty(base: u32, stage: u32) -> u32 {
                base + BARRIER_BASE + 8 * (STAGES + stage)
            }

            /// Issues K128 tile `k_tile`: one `TOKENS`-row activation box and one `ROWS`-row
            /// weight box.
            ///
            /// # Safety
            /// Thread 0 only, after barrier init, and (for `k_tile >= STAGES`) after the empty
            /// barrier of tile `k_tile - STAGES` completed; maps encoded per the entry contract.
            #[inline(always)]
            unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
                let barrier = full(work.base, k_tile % STAGES);
                // The full box bytes count toward the transaction even where OOB rows are zero.
                ptx::expect_tx(barrier, STAGE_BYTES);
                let stage = work.base + (k_tile % STAGES) * STAGE_BYTES;
                let k = (k_tile * 128) as i32;
                // SAFETY: The empty wait retired every reader of this stage; both destinations
                // are 1,024-aligned boxes inside it and `barrier` is its full barrier.
                unsafe {
                    ptx::load_tile([stage, barrier], maps.a, [k, work.token_begin as i32]);
                    ptx::load_tile([stage + STAGE_A, barrier], maps.w, [k, work.row_begin as i32]);
                }
            }

            #[inline(always)]
            pub(super) fn load(lane: Lane, stage: [u32; 2], step: u32) -> Fragments {
                ([$(lane.a(stage[0], $t, step)),+], [$(lane.b(stage[1], $r, step)),+])
            }

            #[inline(always)]
            pub(super) fn compute(acc: &mut Acc, fragments: &Fragments) {
                let (fa, fb) = fragments;
                $( acc[$pt][$pr] = $mma(fa[$pt], fb[$pr], acc[$pt][$pr]); )+
            }

            /// # Safety
            /// Called uniformly by all `THREADS` threads after barrier initialization; thread 0
            /// also issues the tiles. The entry contract covers `maps` and the output pointers.
            #[inline(always)]
            unsafe fn consume(maps: Maps, work: Work, output: &Output, thread: u32) {
                let warp = thread / 32;
                let lane = Lane {
                    lane: thread & 31,
                    token0: (warp / WARPS_ROWS) * WARP_TOKENS,
                    row0: (warp % WARPS_ROWS) * WARP_ROWS,
                };
                let tiles = work.k / 128;
                if thread == 0 {
                    for k_tile in 0..STAGES.min(tiles) {
                        // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
                        unsafe { issue(maps, work, k_tile) };
                    }
                }
                ptx::sync_warp();
                let mut acc: Acc = [[[0.0_f32; 4]; MR]; MT];
                for k_tile in 0..tiles {
                    let index = k_tile % STAGES;
                    ptx::wait_barrier(full(work.base, index), (k_tile / STAGES) & 1);
                    let activation = work.base + index * STAGE_BYTES;
                    let stage = [activation, activation + STAGE_A];
                    // Ping-pong fragments: load the next K32 before computing the current K32.
                    let f0 = load(lane, stage, 0);
                    let f1 = load(lane, stage, 1);
                    compute(&mut acc, &f0);
                    let f2 = load(lane, stage, 2);
                    compute(&mut acc, &f1);
                    let f3 = load(lane, stage, 3);
                    compute(&mut acc, &f2);
                    compute(&mut acc, &f3);
                    // Release only after every lane of this warp has finished its shared reads.
                    ptx::sync_warp();
                    if lane.lane == 0 {
                        ptx::arrive(empty(work.base, index));
                    }
                    // Thread 0 refills the stage once all warps released it; the warp sync
                    // reconverges warp 0.
                    if thread == 0 && k_tile + STAGES < tiles {
                        ptx::wait_barrier(empty(work.base, index), (k_tile / STAGES) & 1);
                        // SAFETY: The empty wait retired every reader of tile `k_tile`.
                        unsafe { issue(maps, work, k_tile + STAGES) };
                    }
                    ptx::sync_warp();
                }
                // The epilogue tile aliases the stages: every warp finishes reading first. All
                // issued TMA loads were waited on by every thread, so none is still in flight.
                // Every thread of the block is a consumer, so the whole-block barrier applies.
                ptx::sync_all();
                // SAFETY: Each lane owns distinct fragments; M tails are guarded in `pair`.
                unsafe { $( output.fragment(lane, $pt, $pr, acc[$pt][$pr]); )+ }
                ptx::sync_all();
                // SAFETY: All BF16 pairs are staged; vector stores guard the token extent.
                unsafe { output.finish(thread) };
            }

            /// Tile `block` (TokenFast raster) of one matrix: barrier init, pipeline, epilogue.
            ///
            /// # Safety
            /// Called uniformly by all `THREADS` threads of the block with block-uniform
            /// operands that meet the entry contract; `block < ceil(m/TOKENS) * n/ROWS`.
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn run(
                thread: u32,
                block: u32,
                row_scales: *const f32,
                weight_scales: *const u16,
                out: *mut u16,
                unrounded: *mut f32,
                [m, n, k]: [u32; 3],
                maps: Maps,
            ) {
                let token_tiles = m.div_ceil(TOKENS);
                // TokenFast raster, as in `fp8_a8_prefill_tma`.
                let token_begin = (block % token_tiles) * TOKENS;
                let row_begin = (block / token_tiles) * ROWS;
                let base = (ptx::shared_base() + 1023) & !1023;
                if thread == 0 {
                    for stage in 0..STAGES {
                        ptx::init_barrier(full(base, stage), 1);
                        ptx::init_barrier(empty(base, stage), WARPS);
                    }
                    ptx::fence_barrier_init();
                }
                ptx::sync_all();
                let output = Output {
                    row_scales,
                    weight_scales,
                    out,
                    unrounded,
                    m,
                    n,
                    shared: base,
                    token_begin,
                    row_begin,
                    tile_tokens: TOKENS,
                    tile_rows: ROWS,
                    threads: THREADS,
                };
                let work = Work { base, token_begin, row_begin, k };
                // SAFETY: Uniform call by all `THREADS` threads; the caller's contract covers
                // maps and outputs.
                unsafe { consume(maps, work, &output, thread) };
            }

            #[doc = concat!(
                "TMA form of `fp8_a8_prefill_ninfer` for a ", stringify!($tokens), " token x ",
                stringify!($rows), " row CTA tile, K tile 128, ", stringify!($stages),
                " stages, MMA `", stringify!($mma), "`: outputs are bit-identical per (token, ",
                "row) to the 64x128 entry with the same MMA (`mma`: `fp8_a8_prefill_tma`, ",
                "`mma_mxf8`: `fp8_a8_prefill_tma_mxf8`)."
            )]
            ///
            /// # Safety
            /// SM120a. Grid `[n/ROWS * ceil(m/TOKENS),1,1]` (TokenFast raster: token tile
            /// fastest), block `[WARPS*32,1,1]`, dynamic shared `SHARED_BYTES` with the
            /// function's limit raised, no static shared. Returns (CTA-uniform) when `m == 0`,
            /// `n % ROWS != 0`, `k % 128 != 0`, `k == 0`, or the block is outside the grid; the
            /// host owns shape admission. Otherwise `row_scales` covers m FP32, `weight_scales`
            /// n BF16, `out` m*n BF16 (16-byte aligned) and `unrounded` m*n FP32 or null (skips
            /// FP32 stores), all finite, disjoint and live until completion. `_a` and `_w` are
            /// kept for ABI parity and unused. Maps are 64-byte-aligned, encoded 128-byte
            /// `CUtensorMap`s in global memory (u8, rank 2, dims `[columns, rows]`, element
            /// strides 1, zero OOB fill, swizzle 128B, L2 promotion none): `map_a` is `[k, m]`
            /// with row stride k bytes and box `[128, TOKENS]`; `map_w` is `[k, n]` with row
            /// stride k bytes and box `[128, ROWS]`. Device address arithmetic must fit usize.
            /// The block-scaled form needs `kind::mxf8f6f4` (SM120a).
            #[unsafe(no_mangle)]
            pub unsafe extern "ptx-kernel" fn $entry(
                _a: *const u8,
                _w: *const u8,
                row_scales: *const f32,
                weight_scales: *const u16,
                out: *mut u16,
                unrounded: *mut f32,
                m: u32,
                n: u32,
                k: u32,
                map_a: *const u8,
                map_w: *const u8,
            ) {
                if m == 0 || n % ROWS != 0 || k % 128 != 0 || k == 0 {
                    return;
                }
                let [thread, block, ..] = ptx::coordinates();
                if block >= m.div_ceil(TOKENS) * (n / ROWS) {
                    return;
                }
                let maps = Maps { a: map_a, w: map_w };
                // SAFETY: Uniform call by all `THREADS` threads with an in-grid block; the
                // entry contract covers maps and outputs.
                unsafe {
                    run(thread, block, row_scales, weight_scales, out, unrounded, [m, n, k], maps)
                };
            }

            $(
                #[doc = concat!(
                    "Two `", stringify!($entry), "` projections that share one activation in ",
                    "one launch (as `fp8_a8_prefill_tma_mxf8_pair` for the 64x128 tile). Blocks ",
                    "below `ceil(m/TOKENS) * n0/ROWS` run matrix 0 with the unchanged raster; the ",
                    "rest run matrix 1 with a rebased block index, so each output is ",
                    "bit-identical to the single-matrix entry."
                )]
                ///
                /// # Safety
                /// Grid `[ceil(m/TOKENS) * (n0 + n1)/ROWS,1,1]`, block `[WARPS*32,1,1]`, dynamic
                /// shared `SHARED_BYTES`. Each `(weight_scales, out, unrounded, n, map_w)` set
                /// meets the single entry's contract with the shared `row_scales`, `m`, `k` and
                /// `map_a`; the two outputs are disjoint.
                #[unsafe(no_mangle)]
                #[allow(clippy::too_many_arguments)]
                pub unsafe extern "ptx-kernel" fn $pair(
                    row_scales: *const f32,
                    m: u32,
                    k: u32,
                    map_a: *const u8,
                    weight_scales0: *const u16,
                    out0: *mut u16,
                    unrounded0: *mut f32,
                    n0: u32,
                    map_w0: *const u8,
                    weight_scales1: *const u16,
                    out1: *mut u16,
                    unrounded1: *mut f32,
                    n1: u32,
                    map_w1: *const u8,
                ) {
                    if m == 0 || n0 % ROWS != 0 || n1 % ROWS != 0 || k % 128 != 0 || k == 0 {
                        return;
                    }
                    let [thread, global_block, ..] = ptx::coordinates();
                    let token_tiles = m.div_ceil(TOKENS);
                    let split = token_tiles * (n0 / ROWS);
                    let (block, weight_scales, out, unrounded, n, map_w) = if global_block < split {
                        (global_block, weight_scales0, out0, unrounded0, n0, map_w0)
                    } else {
                        (global_block - split, weight_scales1, out1, unrounded1, n1, map_w1)
                    };
                    if block >= token_tiles * (n / ROWS) {
                        return;
                    }
                    let maps = Maps { a: map_a, w: map_w };
                    // SAFETY: Block-uniform selection; all `THREADS` threads call with one
                    // matrix's operands and an in-range block, which the contract covers.
                    unsafe {
                        let shape = [m, n, k];
                        run(thread, block, row_scales, weight_scales, out, unrounded, shape, maps)
                    };
                }
            )?
        }
    };
}

// 32 tokens x 64 rows, 1x2 warps of 32x32, 64 threads, 3 stages.
tile!(
    t32r64, fp8_a8_prefill_tma_t32r64, 32, 64, 3, warps 1, 2, shared 37_952, mma mma,
    mt [0, 1], mr [0, 1, 2, 3],
    grid [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
);

// 64 tokens x 64 rows, 2x2 warps of 32x32 (the `fp8_a8_prefill_tma_mxf8` warp tile), 128 threads,
// 3 stages, block-scaled MMA: NInfer 2c94555b `Fp8A8T64R64K128` (`fp8_instances.cuh:22`), which
// its N=5120 K=6144 projection runs at 65..=128 tokens
// (`projection/fp8/shapes/n5120_k6144.cu:36-37`; NInfer's instance is cp.async, this one TMA).
// Opt-in `MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64`.
tile!(
    t64r64, fp8_a8_prefill_tma_mxf8_t64r64, 64, 64, 3, warps 2, 2, shared 50_240, mma mma_mxf8,
    mt [0, 1], mr [0, 1, 2, 3],
    grid [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)]
);

// 64 tokens x 256 rows, 2x4 warps of 32x64, 256 threads, 2 stages.
tile!(
    t64r256, fp8_a8_prefill_tma_t64r256, 64, 256, 2, warps 2, 4, shared 83_008, mma mma,
    mt [0, 1], mr [0, 1, 2, 3, 4, 5, 6, 7],
    grid [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)
    ]
);

// 96 tokens x 256 rows, 3x4 warps of 32x64, 384 threads, 2 stages.
tile!(
    t96r256, fp8_a8_prefill_tma_t96r256, 96, 256, 2, warps 3, 4, shared 91_200, mma mma,
    mt [0, 1], mr [0, 1, 2, 3, 4, 5, 6, 7],
    grid [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)
    ]
);

// 192 tokens x 128 rows, 3x4 warps of 64x32, 384 threads, 2 stages.
tile!(
    t192r128, fp8_a8_prefill_tma_t192r128, 192, 128, 2, warps 3, 4, shared 83_008, mma mma,
    mt [0, 1, 2, 3], mr [0, 1, 2, 3],
    grid [
        (0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3),
        (2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)
    ]
);

// 128 tokens x 256 rows, 2x4 warps of 64x64, 256 threads, 2 stages of 49,152 bytes, block-scaled
// MMA (NInfer d44ab584's "Bulk" 128x256x128 schedule). Opt-in
// `MESH_SPECIALIZE_FP8_PREFILL_LARGE=t128r256` for chunks at or above
// `MESH_SPECIALIZE_FP8_PREFILL_LARGE_ROWS`. Per thread: 128 FP32 accumulators plus at most two
// K32 fragment sets (2 x (4 x 4 + 8 x 2) = 64 registers) in flight.
tile!(
    t128r256, fp8_a8_prefill_tma_mxf8_t128r256, 128, 256, 2, warps 2, 4, shared 99_392,
    mma mma_mxf8,
    mt [0, 1, 2, 3], mr [0, 1, 2, 3, 4, 5, 6, 7],
    grid [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
        (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7),
        (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7)
    ],
    pair fp8_a8_prefill_tma_mxf8_t128r256_pair
);
