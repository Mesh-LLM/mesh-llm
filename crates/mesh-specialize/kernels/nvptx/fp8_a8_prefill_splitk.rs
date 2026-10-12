// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/fp8/fp8_a8_tma_mma.cuh
// (`Fp8A8TmaSplitKSchedule`, `fp8_a8_tma_mma_kernel<..., SplitK>`, `fp8_a8_tma_split_k_reduce`;
// + common/mbarrier.cuh) and from NInfer e31bc99b fp8_a8_mma.cuh via `fp8_a8_prefill`.
// Modification notice: Rust NVPTX split-K port of `Fp8A8TmaMmaSchedule<128,128,128,2,4,3,1>`
// built from the `fp8_a8_prefill_tma` helpers. Deviations from NInfer: every CTA of the
// grid is a K-slice CTA (NInfer splits only the tail wave and runs the rest unsplit), the
// slice is `tiles*split/splits .. tiles*(split+1)/splits` K128 tiles (NInfer slices the
// same way inside a tail tile), partial sums are stored as a dense `[split][m][n]` FP32
// workspace instead of NInfer's per-CTA `[BT][BR]` blocks, and the reduce kernel runs
// one thread per four columns and also writes the FP32 unrounded output of
// `fp8_a8_prefill_tma`. As in `fp8_a8_prefill_tma` there is no producer warp (thread 0
// issues after its own empty-barrier wait), the TMA destination is `.shared::cta`, maps are
// reached through global pointers and token tails use TMA out-of-bounds zero fill. The
// split changes the FP32 summation order, so results are not bit-identical to the
// unsplit kernels; the K order inside a slice is the unsplit order.
use crate::fp8_a8_prefill::instructions::{Fragments, Layout, mma};
use crate::nvfp4_a4_swiglu_tma::ptx;

const STAGES: u32 = 3;
/// 128 tokens x 128 K bytes.
const STAGE_A: u32 = 128 * 128;
/// Activation box plus 128 weight rows x 128 K bytes.
const STAGE_BYTES: u32 = STAGE_A + 128 * 128;
const BARRIER_BASE: u32 = STAGES * STAGE_BYTES;

/// Dynamic shared bytes: 1,024 of base-alignment slack, three 32,768-byte stages
/// (98,304) and six 8-byte mbarriers rounded to 64. Partial sums go straight from
/// registers to the global workspace, so there is no epilogue tile.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(
    SHARED_BYTES == 99_392
        && SHARED_BYTES <= 99 * 1024
        && STAGE_A % 1024 == 0
        && STAGE_BYTES % 1024 == 0
        && 8 * 2 * STAGES <= 64
);

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    w: *const u8,
}

/// One CTA's tile origin and its slice `k_begin .. k_begin + count` of K128 tiles.
#[derive(Clone, Copy)]
struct Work {
    base: u32,
    token_begin: u32,
    row_begin: u32,
    k_begin: u32,
    count: u32,
}

#[inline(always)]
fn full(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * stage
}

#[inline(always)]
fn empty(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * (STAGES + stage)
}

/// Issues slice-local K128 tile `k_tile`: one 128-token activation box and one 128-row
/// weight box, at absolute K tile `k_begin + k_tile`.
///
/// # Safety
/// Thread 0 only, after barrier init, and (for `k_tile >= STAGES`) after the empty
/// barrier of tile `k_tile - STAGES` completed; maps encoded per the entry contract.
#[inline(always)]
unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
    let barrier = full(work.base, k_tile % STAGES);
    // The full box bytes count toward the transaction even where OOB rows are zero filled.
    ptx::expect_tx(barrier, STAGE_BYTES);
    let stage = work.base + (k_tile % STAGES) * STAGE_BYTES;
    let k = ((work.k_begin + k_tile) * 128) as i32;
    // SAFETY: The empty wait retired every reader of this stage; both destinations are
    // 1,024-aligned boxes inside it and `barrier` is its initialized full barrier.
    unsafe {
        ptx::load_tile([stage, barrier], maps.a, [k, work.token_begin as i32]);
        ptx::load_tile([stage + STAGE_A, barrier], maps.w, [k, work.row_begin as i32]);
    }
}

/// Fragments of one K32 step for a 64-token x 32-row warp tile.
struct Step {
    f: Fragments,
    a2: [u32; 4],
    a3: [u32; 4],
}

/// `Layout::load` covers token sub-tiles 0 and 1; sub-tiles 2 and 3 come from `Layout::a`.
#[inline(always)]
fn load_step(layout: &Layout, activation: u32, weight: u32, step: u32) -> Step {
    Step {
        f: layout.load(activation, weight, step),
        a2: layout.a::<2>(activation, step),
        a3: layout.a::<3>(activation, step),
    }
}

/// Eight warps (2 along tokens x 4 along weight rows), each 64 tokens x 32 rows, over
/// this CTA's K slice. Accumulator `t * 4 + r` is token sub-tile `t` (16 tokens) by
/// weight sub-tile `r` (8 rows). The per-output K order is tile, K32 step.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps`.
#[inline(always)]
unsafe fn mainloop(maps: Maps, work: Work, thread: u32) -> [[f32; 4]; 16] {
    let lane = thread & 31;
    let warp = thread / 32;
    // `Layout` multiplies `warp_token` by 32, so 2 * (warp / 4) places the 64-token warps.
    let layout = Layout { lane, warp_token: (warp / 4) * 2, warp_row: warp % 4 };
    if thread == 0 {
        for k_tile in 0..STAGES.min(work.count) {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { issue(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    let mut acc = [[0.0_f32; 4]; 16];
    for k_tile in 0..work.count {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
        let activation = work.base + stage * STAGE_BYTES;
        let weight = activation + STAGE_A;
        let s0 = load_step(&layout, activation, weight, 0);
        // Literal accumulator indices survive Rust codegen without indexed local depots.
        macro_rules! compute {
            ($s:ident) => {{
                acc[0] = mma($s.f.a0, $s.f.b0, acc[0]);
                acc[1] = mma($s.f.a0, $s.f.b1, acc[1]);
                acc[2] = mma($s.f.a0, $s.f.b2, acc[2]);
                acc[3] = mma($s.f.a0, $s.f.b3, acc[3]);
                acc[4] = mma($s.f.a1, $s.f.b0, acc[4]);
                acc[5] = mma($s.f.a1, $s.f.b1, acc[5]);
                acc[6] = mma($s.f.a1, $s.f.b2, acc[6]);
                acc[7] = mma($s.f.a1, $s.f.b3, acc[7]);
                acc[8] = mma($s.a2, $s.f.b0, acc[8]);
                acc[9] = mma($s.a2, $s.f.b1, acc[9]);
                acc[10] = mma($s.a2, $s.f.b2, acc[10]);
                acc[11] = mma($s.a2, $s.f.b3, acc[11]);
                acc[12] = mma($s.a3, $s.f.b0, acc[12]);
                acc[13] = mma($s.a3, $s.f.b1, acc[13]);
                acc[14] = mma($s.a3, $s.f.b2, acc[14]);
                acc[15] = mma($s.a3, $s.f.b3, acc[15]);
            }};
        }
        // Ping-pong fragments: load the next K32 before computing the current K32.
        let s1 = load_step(&layout, activation, weight, 1);
        compute!(s0);
        let s2 = load_step(&layout, activation, weight, 2);
        compute!(s1);
        let s3 = load_step(&layout, activation, weight, 3);
        compute!(s2);
        compute!(s3);
        // Release only after every lane of this warp has finished its shared reads.
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
        // Thread 0 refills the stage once all eight warps released it; the warp sync
        // reconverges warp 0.
        if thread == 0 && k_tile + STAGES < work.count {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    acc
}

/// Destination of one CTA's raw FP32 accumulators in the `[split][m][n]` workspace.
struct Sink {
    workspace: *mut f32,
    /// Element offset of this CTA's split slice: `split * m * n`.
    slice: u64,
    m: u32,
    n: u32,
    token_begin: u32,
    row_begin: u32,
    lane: u32,
    warp_token: u32,
    warp_row: u32,
}

impl Sink {
    /// # Safety
    /// `token < m`, `column + 1 < n`, and the entry contract's workspace extent.
    #[inline(always)]
    unsafe fn write(&self, token: u32, column: u32, pair: [f32; 2]) {
        let index = self.slice + u64::from(token) * u64::from(self.n) + u64::from(column);
        // SAFETY: The index lies inside the caller-sized workspace and each (split, token,
        // column) pair has one writer; `[f32; 2]` needs only 4-byte alignment.
        unsafe { self.workspace.add(index as usize).cast::<[f32; 2]>().write(pair) };
    }

    /// # Safety
    /// Entry contract: every guarded coordinate maps inside the workspace.
    #[inline(always)]
    unsafe fn store<const TOKEN: u32, const ROW: u32>(&self, acc: [f32; 4]) {
        let [acc0, acc1, acc2, acc3] = acc;
        let token = self.token_begin + self.warp_token * 64 + TOKEN * 16 + (self.lane >> 2);
        let column = self.row_begin + self.warp_row * 32 + ROW * 8 + 2 * (self.lane & 3);
        if token < self.m {
            // SAFETY: Guarded token; the column pair is inside a full N128 tile.
            unsafe { self.write(token, column, [acc0, acc1]) };
        }
        if token + 8 < self.m {
            // SAFETY: Guarded token; the column pair is inside a full N128 tile.
            unsafe { self.write(token + 8, column, [acc2, acc3]) };
        }
    }

    /// # Safety
    /// Entry contract; called by every consumer thread with its own accumulators.
    #[inline(always)]
    unsafe fn store_all(&self, acc: [[f32; 4]; 16]) {
        macro_rules! store {
            ($index:literal, $token:literal, $row:literal) => {
                // SAFETY: Each lane owns distinct accumulator coordinates; M tails are guarded.
                unsafe { self.store::<$token, $row>(acc[$index]) };
            };
        }
        store!(0, 0, 0);
        store!(1, 0, 1);
        store!(2, 0, 2);
        store!(3, 0, 3);
        store!(4, 1, 0);
        store!(5, 1, 1);
        store!(6, 1, 2);
        store!(7, 1, 3);
        store!(8, 2, 0);
        store!(9, 2, 1);
        store!(10, 2, 2);
        store!(11, 2, 3);
        store!(12, 3, 0);
        store!(13, 3, 1);
        store!(14, 3, 2);
        store!(15, 3, 3);
    }
}

/// Split-K partial of `fp8_a8_prefill_tma` with a 128 x 128 tile: accumulates one
/// contiguous slice of K128 tiles, `tiles*split/splits .. tiles*(split+1)/splits`, and
/// stores the raw FP32 sums to `workspace[split][token][column]`.
///
/// # Safety
/// SM120a. Grid `[n/128 * ceil(m/128), splits, 1]` (TokenFast raster: token tile
/// fastest; `ctaid.y` is the split), block `[256,1,1]`, dynamic shared 99,392 bytes
/// (`SHARED_BYTES`) with the function's limit raised, no static shared. Returns
/// (CTA-uniform) when `m == 0`, `n % 128 != 0`, `k % 128 != 0`, `k == 0`, `splits == 0`, or
/// the block is outside the grid; the host owns shape admission. A split whose slice is
/// empty (`splits > k / 128`) stores zeros. Otherwise `workspace` is 16-byte aligned and
/// covers `splits * m * n` FP32 (4 * splits * m * n bytes), written fully for rows
/// `< m` and live until the reduce completes. `_row_scales`, `_weight_scales`, `_out`,
/// `_unrounded`, `_a` and `_w` are kept for ABI parity with `fp8_a8_prefill_tma` and
/// unused. Maps are 64-byte-aligned, encoded 128-byte `CUtensorMap`s in global memory (u8,
/// rank 2, dims `[columns, rows]`, element strides 1, zero OOB fill, swizzle 128B, L2
/// promotion none): `map_a` is `[k, m]` with row stride k bytes and box `[128, 128]`;
/// `map_w` is `[k, n]` with row stride k bytes and box `[128, 128]`. K bytes must fit
/// i32; device address arithmetic must fit usize.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_splitk_partial(
    _a: *const u8,
    _w: *const u8,
    _row_scales: *const f32,
    _weight_scales: *const u16,
    _out: *mut u16,
    _unrounded: *mut f32,
    m: u32,
    n: u32,
    k: u32,
    map_a: *const u8,
    map_w: *const u8,
    workspace: *mut f32,
    splits: u32,
) {
    if m == 0 || n % 128 != 0 || k % 128 != 0 || k == 0 || splits == 0 {
        return;
    }
    let [thread, block, split, ..] = ptx::coordinates();
    let token_tiles = m.div_ceil(128);
    if block >= token_tiles * (n / 128) || split >= splits {
        return;
    }
    // TokenFast raster, as in `fp8_a8_prefill_tma`.
    let token_begin = (block % token_tiles) * 128;
    let row_begin = (block / token_tiles) * 128;
    let tiles = u64::from(k / 128);
    let first = tiles * u64::from(split) / u64::from(splits);
    let last = tiles * (u64::from(split) + 1) / u64::from(splits);
    let base = (ptx::shared_base() + 1023) & !1023;
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let (lane, warp) = (thread & 31, thread / 32);
    let sink = Sink {
        workspace,
        slice: u64::from(split) * u64::from(m) * u64::from(n),
        m,
        n,
        token_begin,
        row_begin,
        lane,
        warp_token: warp / 4,
        warp_row: warp % 4,
    };
    let maps = Maps { a: map_a, w: map_w };
    let work = Work {
        base,
        token_begin,
        row_begin,
        k_begin: first as u32,
        count: (last - first) as u32,
    };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps.
    let acc = unsafe { mainloop(maps, work, thread) };
    // SAFETY: Every TMA load was waited on by every thread; the contract covers the
    // workspace extent and M tails are guarded per row.
    unsafe { sink.store_all(acc) };
}

/// # Safety
/// `pointer` addresses four readable FP32 values.
#[inline(always)]
unsafe fn read4(pointer: *const f32) -> [f32; 4] {
    // SAFETY: Forwarded from the function contract; `[f32; 4]` needs 4-byte alignment.
    unsafe { pointer.cast::<[f32; 4]>().read() }
}

/// BF16 bits of a finite FP32 value, round-to-nearest-even (`cvt.rn.bf16.f32`).
#[inline(always)]
fn bf16_bits(value: f32) -> u64 {
    let bits = value.to_bits();
    u64::from(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16)
}

/// Reduces `fp8_a8_prefill_splitk_partial` slices in split order 0, 1, ..., `splits - 1`
/// and applies the `fp8_a8_prefill_tma` epilogue: `(sum * row_scale) * weight_scale`,
/// stored as FP32 `unrounded` and BF16 `out`. One thread owns four adjacent columns.
///
/// # Safety
/// SM120a. Grid `[ceil(m * n / 1024),1,1]`, block `[256,1,1]`, no shared memory. Returns
/// (CTA-uniform) when `m == 0`, `n % 128 != 0`, `splits == 0`, or the block is outside the
/// grid. Otherwise `workspace` holds `splits * m * n` FP32 written by the partial kernel
/// (stream-ordered before this launch), `row_scales` covers m FP32, `weight_scales` n
/// BF16, `out` m*n BF16 (8-byte aligned) and `unrounded` m*n FP32, all finite, disjoint
/// and live until completion. Device address arithmetic must fit usize.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_prefill_splitk_reduce(
    workspace: *const f32,
    row_scales: *const f32,
    weight_scales: *const u16,
    out: *mut u16,
    unrounded: *mut f32,
    m: u32,
    n: u32,
    splits: u32,
) {
    if m == 0 || n % 128 != 0 || splits == 0 {
        return;
    }
    let [thread, block, ..] = ptx::coordinates();
    let group = u64::from(block) * 256 + u64::from(thread);
    let groups_per_token = u64::from(n / 4);
    if group >= u64::from(m) * groups_per_token {
        return;
    }
    // Row-major [m][n]: four columns per group make the element index `4 * group`.
    let index = group * 4;
    let token = group / groups_per_token;
    let column = (group % groups_per_token) * 4;
    let stride = u64::from(m) * u64::from(n);
    // SAFETY: Split 0 holds the same index; the contract sizes the workspace.
    let mut sum = unsafe { read4(workspace.add(index as usize)) };
    for split in 1..u64::from(splits) {
        // SAFETY: Slice `split < splits` of the workspace at the same in-slice index.
        let part = unsafe { read4(workspace.add((split * stride + index) as usize)) };
        for (total, partial) in sum.iter_mut().zip(part) {
            *total += partial;
        }
    }
    // SAFETY: `token < m` by the group bound.
    let activation = unsafe { *row_scales.add(token as usize) };
    let mut value = [0.0_f32; 4];
    for (offset, (slot, total)) in value.iter_mut().zip(sum).enumerate() {
        // SAFETY: Four adjacent columns lie inside a full N128 tile, so `column + 3 < n`.
        let weight = unsafe { *weight_scales.add(column as usize + offset) };
        *slot = (total * activation) * f32::from_bits(u32::from(weight) << 16);
    }
    // SAFETY: One writer per four-column group; `[f32; 4]` needs 4-byte alignment.
    unsafe { unrounded.add(index as usize).cast::<[f32; 4]>().write(value) };
    let low = bf16_bits(value[0]) | (bf16_bits(value[1]) << 16);
    let high = bf16_bits(value[2]) | (bf16_bits(value[3]) << 16);
    // SAFETY: One writer per group; `index * 2` bytes is 8-byte aligned for a 16-byte
    // aligned `out`, as the entry contract requires.
    unsafe { out.add(index as usize).cast::<u64>().write(low | (high << 32)) };
}
