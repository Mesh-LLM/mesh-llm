// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (+ linear_add/nvfp4 TMA route, common/mbarrier.cuh)
// Modification notice: Rust NVPTX port of `Nvfp4A4TmaMmaSchedule<256, 3, 1>` for the
// residual-add projection, sharing the mbarrier/TMA asm and operand fragments of
// `nvfp4_a4_swiglu_tma`. Deviations match that kernel: no producer warp (thread 0
// issues tiles), row-major E4M3 K16 activation scale planes loaded by 16-byte boxes
// covering two K128 tiles, weight scales read in NInfer's native M128x4 swizzled
// layout (512-byte tiles loaded verbatim by a `[256, 8]` box), `ld.shared.b32` operands in the lane mapping of `nvfp4_a4_prefill`, and
// the residual epilogue of `nvfp4_a4_linear_add` (one BF16 rounding).
// Modification notice (`nvfp4_a4_linear_add_prefill_tma_ws`): adds a 384-thread entry
// with a dedicated producer warp (warp 8; lane 0 issues all TMA loads and waits on the
// empty barriers, the eight consumer warps only wait full / arrive empty), NInfer's
// `setmaxnreg.dec 40` / `inc 232`, and `ldmatrix` x4 / x2 code-operand loads. The `_tma`
// entry is unchanged. Deviation: the producer is warp 8, not warp 0, so each
// `setmaxnreg` value is uniform per warpgroup (consumers are warpgroups 0 and 1).
use crate::nvfp4_a4_prefill::ZERO;
use crate::nvfp4_a4_swiglu_tma::fragment::{
    accumulate, accumulate_loaded, activation, activation_ldmatrix, weight_ldmatrix, Lanes, Origin,
    Tile, Who, WEIGHT_REGION_BYTES,
};
use crate::nvfp4_a4_swiglu_tma::ptx;
#[path = "nvfp4_a4_linear_add/epilogue.rs"]
mod epilogue;
#[path = "nvfp4_a4_linear_add_tma_ws2.rs"]
mod ws2;

const STAGES: u32 = 3;
const STAGE_A: u32 = 256 * 64;
const STAGE_B: u32 = 128 * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = 256 * 16;
const SLOT_BYTES: u32 = SCALE_A + WEIGHT_REGION_BYTES;
const BARRIER_BASE: u32 = SCALE_BASE + 2 * SLOT_BYTES;

/// Dynamic shared bytes: same layout as `nvfp4_a4_swiglu_tma` (87,104). The 256 x 136
/// BF16 epilogue tile (69,632) aliases the stages after the last MMA read.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 87_104 && 256 * 136 * 2 <= SCALE_BASE);

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    sa: *const u8,
    w: *const u8,
    sw: *const u8,
}

#[derive(Clone, Copy)]
struct Work {
    base: u32,
    row: u32,
    column: u32,
    k: u32,
}

#[inline(always)]
fn full(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * stage
}

#[inline(always)]
fn empty(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * (STAGES + stage)
}

#[inline(always)]
fn tile_at(base: u32, k_tile: u32) -> Tile {
    let a = base + (k_tile % STAGES) * STAGE_BYTES;
    let slot = base + SCALE_BASE + ((k_tile / 2) % 2) * SLOT_BYTES;
    Tile {
        a,
        b: a + STAGE_A,
        sa: slot + (k_tile & 1) * 8,
        sb: slot + SCALE_A + (k_tile & 1) * 1024,
        region_shift: 7,
        row_bias: 0,
    }
}

/// Issues K128 tile `k_tile`: A and W code boxes, plus both scale boxes on even tiles.
///
/// # Safety
/// Thread 0 only, after barrier init, and (for `k_tile >= STAGES`) after the empty
/// barrier of tile `k_tile - STAGES` completed; maps encoded per the entry contract.
#[inline(always)]
unsafe fn issue<const TILED_SCALES: bool>(maps: Maps, work: Work, k_tile: u32) {
    let [row, column] = [work.row as i32, work.column as i32];
    let barrier = full(work.base, k_tile % STAGES);
    let scales = k_tile & 1 == 0;
    ptx::expect_tx(
        barrier,
        if scales {
            STAGE_BYTES + SLOT_BYTES
        } else {
            STAGE_BYTES
        },
    );
    let tile = tile_at(work.base, k_tile);
    let k = (k_tile * 64) as i32;
    // SAFETY: The empty wait retired every reader of this stage; destinations are
    // 1,024-aligned boxes inside the stage, `barrier` is its initialized full barrier.
    unsafe {
        ptx::load_tile([tile.a, barrier], maps.a, [k, row]);
        ptx::load_tile([tile.b, barrier], maps.w, [k, column]);
    }
    if scales {
        let scale_coord = if TILED_SCALES {
            // Each contiguous 4 KiB tile is sixteen 256-byte tensor-map rows.
            [0, (((work.row / 256) * (work.k / 256) + k_tile / 2) * 16) as i32]
        } else {
            [((k_tile / 2) * 16) as i32, row]
        };
        // Four consecutive 512-byte M128x4 tiles (groups `16*(k_tile/2)..+16`) of the
        // 128-row block at `column`, as 8 rows of 256 bytes in the
        // `[256, 2 * (n/128) * (k/64)]` map.
        let scale_row = ((work.column / 128) * (work.k / 32) + (k_tile / 2) * 8) as i32;
        // SAFETY: The slot's previous pair of K tiles retired before this stage was
        // released (two slots, three stages); destinations are 128-byte aligned.
        unsafe {
            ptx::load_tile([tile.sa, barrier], maps.sa, scale_coord);
            ptx::load_tile([tile.sb, barrier], maps.sw, [0, scale_row]);
        }
    }
}

// Literal indices keep the accumulators in registers, as in `nvfp4_a4_swiglu_tma`.
macro_rules! columns {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
        $action!($($args),*, 4);
        $action!($($args),*, 5);
        $action!($($args),*, 6);
        $action!($($args),*, 7);
    };
}
// Weight row `warp_n * 64 + c * 8 + lane / 4`: the cooperative kernel's column map.
macro_rules! update {
    ($acc:ident, $tile:ident, $who:ident, $half:ident, $a:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate(
            $tile,
            $a,
            [$who.warp_n * 64 + $c * 8 + $who.lane / 4, $who.lane, $half],
            $acc[$r][$c],
        );
    };
}
macro_rules! row {
    ($acc:ident, $tile:ident, $who:ident, $half:ident, $r:literal) => {
        let a = activation($tile, [$who.token + $r * 16, $who.lane, $half]);
        columns!(update, $acc, $tile, $who, $half, a, $r);
    };
}
macro_rules! stage {
    ($acc:ident, $epilogue:ident, $who:ident, $column:ident, $r:literal, $c:literal) => {
        // SAFETY: The consumer barrier ended every MMA read; each lane owns four elements.
        unsafe { $epilogue.stage([$who.token + $r * 16, $column + $c * 8], $acc[$r][$c]) };
    };
}

/// Eight warps: four along tokens times two along columns, each 64 tokens x 64
/// columns. Per-element K order is tile, half, as `nvfp4_a4_linear_add`.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps`, `residual` and `out`.
#[inline(always)]
unsafe fn consume(maps: Maps, work: Work, epilogue: epilogue::Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who {
        lane,
        warp_n: warp % 2,
        token: (warp / 2) * 64 + lane / 4,
    };
    let mut acc = [[ZERO; 8]; 4];
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { issue::<false>(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
        let tile = tile_at(work.base, k_tile);
        for half in 0..2 {
            row!(acc, tile, who, half, 0);
            row!(acc, tile, who, half, 1);
            row!(acc, tile, who, half, 2);
            row!(acc, tile, who, half, 3);
        }
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
        // Thread 0 refills the stage once all eight warps released it (no register
        // room for a producer warp); the warp sync reconverges warp 0.
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue::<false>(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    // The epilogue tile aliases the stages: all warps finish reading first.
    ptx::sync_consumers();
    let column = who.warp_n * 64 + (lane & 3) * 2;
    columns!(stage, acc, epilogue, who, column, 0);
    columns!(stage, acc, epilogue, who, column, 1);
    columns!(stage, acc, epilogue, who, column, 2);
    columns!(stage, acc, epilogue, who, column, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<256>(thread) };
}

macro_rules! weight_at {
    ($tile:ident, $who:ident, $half:ident, $c:literal) => {
        weight_ldmatrix($tile, [$who.warp_n * 64 + $c * 8, $who.lane, $half])
    };
}
// All eight weight fragments of one K64 half: one `ldmatrix.x2` each.
macro_rules! weights {
    ($tile:ident, $who:ident, $half:ident) => {
        [
            weight_at!($tile, $who, $half, 0),
            weight_at!($tile, $who, $half, 1),
            weight_at!($tile, $who, $half, 2),
            weight_at!($tile, $who, $half, 3),
            weight_at!($tile, $who, $half, 4),
            weight_at!($tile, $who, $half, 5),
            weight_at!($tile, $who, $half, 6),
            weight_at!($tile, $who, $half, 7),
        ]
    };
}
macro_rules! update_loaded {
    ($acc:ident, $w:ident, $a:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate_loaded($a, $w[$c], $acc[$r][$c]);
    };
}
macro_rules! row_loaded {
    ($acc:ident, $tile:ident, $who:ident, $half:ident, $w:ident, $r:literal) => {
        let a = activation_ldmatrix(
            $tile,
            [$who.token - $who.lane / 4 + $r * 16, $who.lane, $half],
        );
        columns!(update_loaded, $acc, $w, a, $r);
    };
}

/// Producer loop shared by `_ws` (thread 256) and `_ws2` (thread 352).
///
/// # Safety
/// Called by exactly one thread after the CTA barrier that published the mbarrier
/// initialization; `maps` and `work` satisfy `issue`'s contract.
#[inline(always)]
unsafe fn produce<const HINT: bool>(maps: Maps, work: Work) {
    for k_tile in 0..work.k / 128 {
        if k_tile >= STAGES {
            // Phase `k_tile / STAGES - 1` of this stage's empty barrier: all
            // consumer warps released tile `k_tile - STAGES`, and (arriving in tile
            // order) every older tile sharing its scale slot.
            ptx::wait::<HINT>(empty(work.base, k_tile % STAGES), (k_tile / STAGES + 1) & 1);
        }
        // SAFETY: The empty wait retired every reader of this stage.
        unsafe { issue::<false>(maps, work, k_tile) };
    }
}

/// Consumer loop of the `_ws` entry: waits full, reads with `ldmatrix`, arrives empty.
/// Same tile/half order, MMA operands and epilogue as `consume`.
///
/// # Safety
/// Called uniformly by the 256 consumer threads (`tid.x < 256`) after the CTA barrier;
/// the entry contract covers `residual` and `out`.
#[inline(always)]
unsafe fn consume_ws<const HINT: bool>(
    work: Work,
    epilogue: epilogue::Epilogue,
    thread: u32,
) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who {
        lane,
        warp_n: warp % 2,
        token: (warp / 2) * 64 + lane / 4,
    };
    let mut acc = [[ZERO; 8]; 4];
    for k_tile in 0..work.k / 128 {
        let stage = k_tile % STAGES;
        ptx::wait::<HINT>(full(work.base, stage), (k_tile / STAGES) & 1);
        ptx::sync_warp();
        let tile = tile_at(work.base, k_tile);
        for half in 0..2 {
            let w = weights!(tile, who, half);
            row_loaded!(acc, tile, who, half, w, 0);
            row_loaded!(acc, tile, who, half, w, 1);
            row_loaded!(acc, tile, who, half, w, 2);
            row_loaded!(acc, tile, who, half, w, 3);
        }
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
    }
    ptx::sync_consumers();
    let column = who.warp_n * 64 + (lane & 3) * 2;
    columns!(stage, acc, epilogue, who, column, 0);
    columns!(stage, acc, epilogue, who, column, 1);
    columns!(stage, acc, epilogue, who, column, 2);
    columns!(stage, acc, epilogue, who, column, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<256>(thread) };
}

/// TMA form of `nvfp4_a4_linear_add_prefill` (NInfer d44ab584
/// `Nvfp4A4TmaMmaSchedule<256,3,1>`): identical arithmetic and output,
/// `out[t * n + c] = bf16_rne(acc(t, c) * f + residual[t * n + c])`.
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/256), 1]` (re-rastered token tile fastest), block
/// `[256,1,1]`, dynamic shared 87,104 bytes (`SHARED_BYTES`) with the function's limit
/// raised. Returns (CTA-uniform) when `m == 0`, `n % 128 != 0`, `k % 256 != 0` or
/// `k < 384`. Otherwise `residual` and `out` cover m*n BF16, 16-byte aligned (they may
/// alias exactly: a CTA reads its residual tile before the barrier preceding its stores). The
/// first four pointers are kept for ABI parity and unused. Maps are 64-byte-aligned,
/// encoded 128-byte `CUtensorMap`s in global memory (u8, rank 2, dims `[columns,
/// rows]`, zero OOB fill, element strides 1): `map_a` `[k/2, m]` box `[64, 256]`
/// swizzle 64B; `map_w` `[k/2, n]` box `[64, 128]` swizzle 64B; `map_sa` `[k/16, m]`
/// box `[16, 256]` unswizzled; `map_sw` is NInfer's M128x4 swizzled weight-scale plane
/// (`n` a multiple of 128) viewed as `[256, 2 * (n/128) * (k/64)]` bytes, stride 256,
/// box `[256, 8]` (four 512-byte tiles, 2,048 bytes), swizzle none.
/// All allocations live until completion. Factor is positive finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma(
    _a: *const u8,
    _w: *const u8,
    _sa: *const u8,
    _sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
    map_a: *const u8,
    map_sa: *const u8,
    map_w: *const u8,
    map_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 384 || tile_n * 128 >= n || tile_m * 256 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 256,
        column: tile_n * 128,
        k,
    };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps {
        a: map_a,
        sa: map_sa,
        w: map_w,
        sw: map_sw,
    };
    let epilogue = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [work.row, work.column],
    };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps and outputs.
    unsafe { consume(maps, work, epilogue, thread) };
}

// `_ldm` operand loads (see `nvfp4_a4_swiglu_tma`): offsets from `Lanes`, weight fragment
// `$c` at tile row `8 * $c` of the warp's 64 columns; its scale word sits in 32-row block
// `$c / 4` (one 128-row region), row `($c % 4) * 8` inside it.
macro_rules! lane_weight {
    ($lanes:ident, $tile:ident, $half:literal, $c:literal) => {
        $lanes.weight::<$half>($tile, [$c * 8, ($c % 4) * 128 + ($c / 4) * 4])
    };
}
macro_rules! lane_row {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $w:ident, $r:literal) => {
        let a = $lanes.activation::<$half>($tile, $r * 16);
        columns!(update_loaded, $acc, $w, a, $r);
    };
}
macro_rules! ldm_half {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal) => {
        let w = [
            lane_weight!($lanes, $tile, $half, 0),
            lane_weight!($lanes, $tile, $half, 1),
            lane_weight!($lanes, $tile, $half, 2),
            lane_weight!($lanes, $tile, $half, 3),
            lane_weight!($lanes, $tile, $half, 4),
            lane_weight!($lanes, $tile, $half, 5),
            lane_weight!($lanes, $tile, $half, 6),
            lane_weight!($lanes, $tile, $half, 7),
        ];
        lane_row!($acc, $lanes, $tile, $half, w, 0);
        lane_row!($acc, $lanes, $tile, $half, w, 1);
        lane_row!($acc, $lanes, $tile, $half, w, 2);
        lane_row!($acc, $lanes, $tile, $half, w, 3);
    };
}

/// `consume` with `ldmatrix` operands and hoisted lane offsets; thread 0 still issues the
/// tiles, the block stays 256 threads and the entry has no register cap.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps`, `residual` and `out`.
#[inline(always)]
unsafe fn consume_ldm<const TILED_SCALES: bool>(
    maps: Maps,
    work: Work,
    epilogue: epilogue::Epilogue,
    thread: u32,
) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who {
        lane,
        warp_n: warp % 2,
        token: (warp / 2) * 64 + lane / 4,
    };
    let origin = Origin {
        token_row: (warp / 2) * 64,
        weight_row: who.warp_n * 64,
        scale_block: who.warp_n * 2,
    };
    let lanes = Lanes::new(lane, origin);
    let mut acc = [[ZERO; 8]; 4];
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier.
            unsafe { issue::<TILED_SCALES>(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
        // `ldmatrix.sync.aligned` needs the warp converged after the per-lane spin.
        ptx::sync_warp();
        let tile = tile_at(work.base, k_tile);
        ldm_half!(acc, lanes, tile, 0);
        ldm_half!(acc, lanes, tile, 1);
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue::<TILED_SCALES>(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    ptx::sync_consumers();
    let column = who.warp_n * 64 + (lane & 3) * 2;
    columns!(stage, acc, epilogue, who, column, 0);
    columns!(stage, acc, epilogue, who, column, 1);
    columns!(stage, acc, epilogue, who, column, 2);
    columns!(stage, acc, epilogue, who, column, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<256>(thread) };
}

macro_rules! ldm_entry {
    ($name:ident, $tiled:literal) => {
/// `nvfp4_a4_linear_add_prefill_tma` with hoisted-offset `ldmatrix` operand loads: same
/// operands, K order, MMAs and epilogue, hence bit-identical output.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_tma` (256-thread block, `SHARED_BYTES` = 87,104 with the
/// limit raised, same aliasing rule). The tiled entry takes a `[256, 16]` activation
/// scale map with padded token rows; all other maps are unchanged.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn $name(
    _a: *const u8,
    _w: *const u8,
    _sa: *const u8,
    _sw: *const u8,
    residual: *const u16,
    out: *mut u16,
    m: u32,
    n: u32,
    k: u32,
    global_factor: f32,
    map_a: *const u8,
    map_sa: *const u8,
    map_w: *const u8,
    map_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 384 || tile_n * 128 >= n || tile_m * 256 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 256,
        column: tile_n * 128,
        k,
    };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps {
        a: map_a,
        sa: map_sa,
        w: map_w,
        sw: map_sw,
    };
    let epilogue = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [work.row, work.column],
    };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps and outputs.
    unsafe { consume_ldm::<$tiled>(maps, work, epilogue, thread) };
}
    };
}

ldm_entry!(nvfp4_a4_linear_add_prefill_tma_ldm, false);
ldm_entry!(nvfp4_a4_linear_add_prefill_tma_ldm_tiled_scales, true);

/// Producer-warp form of `nvfp4_a4_linear_add_prefill_tma`: same operands, K order,
/// MMAs and epilogue, so the output is bit-identical.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_tma` (same arguments, grid, maps, residual/out
/// aliasing rule, dynamic shared `SHARED_BYTES` = 87,104 bytes with the limit raised),
/// except: block `[384,1,1]` (warps 0..8 consume, warpgroup 2 produces, thread 256 issues
/// every TMA load), and the entry is capped at 168 registers (`.maxnreg 168`; verified
/// through the register-count attribute before launch). The producers then run at 40
/// registers and the consumers at 232 (`128 * 40 + 256 * 232 = 64,512`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma_ws(
    _a: *const u8, _w: *const u8, _sa: *const u8, _sw: *const u8,
    residual: *const u16, out: *mut u16, m: u32, n: u32, k: u32, global_factor: f32,
    map_a: *const u8, map_sa: *const u8, map_w: *const u8, map_sw: *const u8,
) {
    // SAFETY: Forwarded entry contract.
    unsafe { linear_add_ws::<false>(residual, out, [m, n, k],
        global_factor, [map_a, map_sa, map_w, map_sw]) };
}

/// C-2 (`prefill-wave2-20261114`): `nvfp4_a4_linear_add_prefill_tma_ws` with every mbarrier
/// wait carrying NInfer's suspend-time hint (`ptx::SUSPEND_TICKS`). Waits complete on the
/// same phases, so operands, MMA order, epilogue and output bits equal `_ws`.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_tma_ws` (same ABI, grid, block 384, shared, `.maxnreg 168`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma_ws_hint(
    _a: *const u8, _w: *const u8, _sa: *const u8, _sw: *const u8,
    residual: *const u16, out: *mut u16, m: u32, n: u32, k: u32, global_factor: f32,
    map_a: *const u8, map_sa: *const u8, map_w: *const u8, map_sw: *const u8,
) {
    // SAFETY: Forwarded entry contract.
    unsafe { linear_add_ws::<true>(residual, out, [m, n, k],
        global_factor, [map_a, map_sa, map_w, map_sw]) };
}

/// Body of both `_ws` linear-add entries; `HINT` selects the waits only.
///
/// # Safety
/// The `nvfp4_a4_linear_add_prefill_tma_ws` contract.
#[inline(always)]
unsafe fn linear_add_ws<const HINT: bool>(
    residual: *const u16, out: *mut u16, [m, n, k]: [u32; 3], global_factor: f32,
    [map_a, map_sa, map_w, map_sw]: [*const u8; 4],
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 384 || tile_n * 128 >= n || tile_m * 256 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work {
        base,
        row: tile_m * 256,
        column: tile_n * 128,
        k,
    };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    if ptx::is_producer(thread) {
        // SAFETY: All four producer warps (warpgroup 2) are converged here; the entry
        // allocation is 168 >= 40 registers.
        unsafe { ptx::release_registers() };
        if thread == 256 {
            let maps = Maps {
                a: map_a,
                sa: map_sa,
                w: map_w,
                sw: map_sw,
            };
            // SAFETY: One thread after the init barrier; the contract covers the maps.
            unsafe { produce::<HINT>(maps, work) };
        }
        return;
    }
    // SAFETY: All eight consumer warps (warpgroups 0 and 1) are converged after the
    // CTA barrier; the allocation is 168 <= 232 registers.
    unsafe { ptx::acquire_registers() };
    let epilogue = epilogue::Epilogue {
        shared: base,
        factor: global_factor,
        residual,
        out,
        shape: [m, n],
        origin: [work.row, work.column],
    };
    // SAFETY: Uniform call by the 256 consumer threads; the contract covers outputs.
    unsafe { consume_ws::<HINT>(work, epilogue, thread) };
}
