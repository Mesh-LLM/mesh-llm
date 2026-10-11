// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (Nvfp4A4TmaMmaSchedule<128, 4, 1>; + linear_add/nvfp4 TMA route, common/mbarrier.cuh)
// Modification notice: Rust NVPTX port of `Nvfp4A4TmaMmaSchedule<128, 4, 1>` (128-token
// CTA tile, four stages) for the residual-add projection, the mid-range sibling of
// `nvfp4_a4_linear_add_tma` (256 tokens, three stages). It shares the mbarrier/TMA asm
// and operand fragments of `nvfp4_a4_swiglu_tma` and the residual epilogue of
// `nvfp4_a4_linear_add`. Deviations match those kernels: no producer warp (thread 0
// issues tiles), row-major E4M3 K16 activation scale planes loaded by 16-byte boxes
// covering two K128 tiles, weight scales read in NInfer's native M128x4 swizzled layout
// (512-byte tiles loaded verbatim by a `[256, 8]` box), `ld.shared.b32` operands in the
// lane mapping of `nvfp4_a4_prefill`, and one BF16 rounding after the residual add.
// The scale slots are four (not two) because with four stages the refill of tile
// `k + 4` runs before tile `k + 1` is released.
use crate::nvfp4_a4_prefill::ZERO;
use crate::nvfp4_a4_swiglu_tma::fragment::{
    accumulate, accumulate_loaded, activation, Lanes, Origin, Tile, Who, WEIGHT_REGION_BYTES,
};
use crate::nvfp4_a4_swiglu_tma::ptx;
#[path = "nvfp4_a4_linear_add/epilogue.rs"]
mod epilogue;

const STAGES: u32 = 4;
const STAGE_A: u32 = 128 * 64;
const STAGE_B: u32 = 128 * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = 128 * 16;
/// One slot spans two K128 tiles: 16 activation-scale bytes per token, then four
/// swizzled 512-byte weight-scale tiles.
const SLOT_BYTES: u32 = SCALE_A + WEIGHT_REGION_BYTES;
const SLOTS: u32 = 4;
const BARRIER_BASE: u32 = SCALE_BASE + SLOTS * SLOT_BYTES;

/// Dynamic shared bytes: 1,024 alignment slack, four 16,384-byte stages (65,536), four
/// 4,096-byte scale slots (16,384) and 64 bytes of mbarriers (83,008). The 128 x 136
/// BF16 epilogue tile (34,816) aliases the stages after the last MMA read.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 83_008 && SHARED_BYTES <= 99 * 1024);
const _: () = assert!(128 * 136 * 2 <= SCALE_BASE && STAGE_BYTES % 1024 == 0 && STAGE_A % 1024 == 0);
const _: () = assert!(16 * STAGES <= 64 && BARRIER_BASE % 8 == 0);

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    sa: *const u8,
    w: *const u8,
    sw: *const u8,
}

#[derive(Clone, Copy)]
struct Work {
    /// 1,024-aligned shared base.
    base: u32,
    /// First token and first column of this CTA.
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
    let slot = base + SCALE_BASE + ((k_tile / 2) % SLOTS) * SLOT_BYTES;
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
unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
    let [row, column] = [work.row as i32, work.column as i32];
    let barrier = full(work.base, k_tile % STAGES);
    let scales = k_tile & 1 == 0;
    ptx::expect_tx(barrier, if scales { STAGE_BYTES + SLOT_BYTES } else { STAGE_BYTES });
    let tile = tile_at(work.base, k_tile);
    let k = (k_tile * 64) as i32;
    // SAFETY: The empty wait retired every reader of this stage; destinations are
    // 1,024-aligned boxes inside the stage, `barrier` is its initialized full barrier.
    unsafe {
        ptx::load_tile([tile.a, barrier], maps.a, [k, row]);
        ptx::load_tile([tile.b, barrier], maps.w, [k, column]);
    }
    if scales {
        let group = ((k_tile / 2) * 16) as i32;
        // Four consecutive 512-byte M128x4 tiles (groups `16*(k_tile/2)..+16`) of the
        // 128-row block at `column`, as 8 rows of 256 bytes in the
        // `[256, 2 * (n/128) * (k/64)]` map.
        let scale_row = ((work.column / 128) * (work.k / 32) + (k_tile / 2) * 8) as i32;
        // SAFETY: This slot last served pair `k_tile / 2 - 4`, whose tiles were released
        // by all warps before tile `k_tile - 4` (hence this stage) was; destinations are
        // 128-byte aligned inside the slot.
        unsafe {
            ptx::load_tile([tile.sa, barrier], maps.sa, [group, row]);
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
        $acc[$r][$c] = accumulate($tile, $a,
            [$who.warp_n * 64 + $c * 8 + $who.lane / 4, $who.lane, $half], $acc[$r][$c]);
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

/// Eight warps in a 4 (tokens) x 2 (columns) grid, each 32 tokens x 64 columns
/// (2 fragment rows of 16 tokens x 8 fragment columns of 8 weight rows); together they
/// cover the 128 x 128 CTA tile. Warp `w` owns tokens `32 * (w / 2) .. + 32` and
/// columns `64 * (w % 2) .. + 64`, so it keeps the 256-token kernel's column map and
/// weight-scale addressing unchanged and only halves the token rows per warp (accumulators
/// `[2][8]` instead of `[4][8]`: 64 instead of 128 f32 registers per lane). Every output
/// element is still produced by a single lane's accumulator chain that visits K tiles in
/// order and K64 halves in order, with the same fragment words and scales as the
/// 256-token kernel, so each token's result is bit-identical to it and to
/// `nvfp4_a4_linear_add_prefill`.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps`, `residual` and `out`.
#[inline(always)]
unsafe fn consume(maps: Maps, work: Work, epilogue: epilogue::Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who { lane, warp_n: warp % 2, token: (warp / 2) * 32 + lane / 4 };
    let mut acc = [[ZERO; 8]; 2];
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES {
            // SAFETY: Fresh stages have no readers; thread 0 after the init barrier;
            // the entry guard gives `tiles >= STAGES`.
            unsafe { issue(maps, work, k_tile) };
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
            unsafe { issue(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    // The epilogue tile aliases the stages: all warps finish reading first.
    ptx::sync_consumers();
    let column = who.warp_n * 64 + (lane & 3) * 2;
    columns!(stage, acc, epilogue, who, column, 0);
    columns!(stage, acc, epilogue, who, column, 1);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<128>(thread) };
}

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
            lane_weight!($lanes, $tile, $half, 0), lane_weight!($lanes, $tile, $half, 1),
            lane_weight!($lanes, $tile, $half, 2), lane_weight!($lanes, $tile, $half, 3),
            lane_weight!($lanes, $tile, $half, 4), lane_weight!($lanes, $tile, $half, 5),
            lane_weight!($lanes, $tile, $half, 6), lane_weight!($lanes, $tile, $half, 7),
        ];
        lane_row!($acc, $lanes, $tile, $half, w, 0);
        lane_row!($acc, $lanes, $tile, $half, w, 1);
    };
}
macro_rules! update_loaded {
    ($acc:ident, $w:ident, $a:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate_loaded($a, $w[$c], $acc[$r][$c]);
    };
}

/// `consume` with `ldmatrix` operands and hoisted lane offsets (each weight fragment is
/// loaded once per K64 half and used for both token rows); same K order and operands.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps`, `residual` and `out`.
#[inline(always)]
unsafe fn consume_ldm(maps: Maps, work: Work, epilogue: epilogue::Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who { lane, warp_n: warp % 2, token: (warp / 2) * 32 + lane / 4 };
    let origin = Origin { token_row: (warp / 2) * 32, weight_row: who.warp_n * 64,
        scale_block: who.warp_n * 2 };
    let lanes = Lanes::new(lane, origin);
    let mut acc = [[ZERO; 8]; 2];
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES {
            // SAFETY: Fresh stages have no readers; the entry guard gives `tiles >= STAGES`.
            unsafe { issue(maps, work, k_tile) };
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
            unsafe { issue(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    ptx::sync_consumers();
    let column = who.warp_n * 64 + (lane & 3) * 2;
    columns!(stage, acc, epilogue, who, column, 0);
    columns!(stage, acc, epilogue, who, column, 1);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<128>(thread) };
}

/// `nvfp4_a4_linear_add_prefill_tma128` with hoisted-offset `ldmatrix` operand loads
/// (default 512-row down projection): same operands, K order, MMAs and epilogue.
///
/// # Safety
/// As `nvfp4_a4_linear_add_prefill_tma128` (256-thread block, 83,008 dynamic shared bytes
/// with the limit raised, same maps and residual/out aliasing rule).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma128_ldm(
    _a: *const u8, _w: *const u8, _sa: *const u8, _sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
    map_a: *const u8, map_sa: *const u8, map_w: *const u8, map_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 512
        || tile_n * 128 >= n || tile_m * 128 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work { base, row: tile_m * 128, column: tile_n * 128, k };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps { a: map_a, sa: map_sa, w: map_w, sw: map_sw };
    let epilogue = epilogue::Epilogue { shared: base, factor: global_factor, residual, out,
        shape: [m, n], origin: [work.row, work.column] };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps and outputs.
    unsafe { consume_ldm(maps, work, epilogue, thread) };
}

/// 128-token TMA form of `nvfp4_a4_linear_add_prefill` (NInfer d44ab584
/// `Nvfp4A4TmaMmaSchedule<128,4,1>`): identical arithmetic and output,
/// `out[t * n + c] = bf16_rne(acc(t, c) * f + residual[t * n + c])`.
///
/// # Safety
/// SM120a. Grid `[n/128, ceil(m/128), 1]` (re-rastered token tile fastest), block
/// `[256,1,1]`, dynamic shared 83,008 bytes (`SHARED_BYTES`) with the function's limit
/// raised. Returns (CTA-uniform) when `m == 0`, `n % 128 != 0`, `k % 256 != 0` or
/// `k < 512` (the four-stage prologue needs `k / 128 >= 4`; for `k % 256 == 0` this is
/// the 256-token kernel's `k < 384` set). Otherwise `residual` and `out` cover m*n
/// BF16, 16-byte aligned (they may alias exactly: a CTA reads its residual tile before
/// the barrier preceding its stores). The first four pointers are kept for ABI parity
/// and unused. Maps are 64-byte-aligned, encoded 128-byte `CUtensorMap`s in global
/// memory (u8, rank 2, dims `[columns, rows]`, zero OOB fill, element strides 1):
/// `map_a` `[k/2, m]` box `[64, 128]` swizzle 64B; `map_w` `[k/2, n]` box `[64, 128]`
/// swizzle 64B; `map_sa` `[k/16, m]` box `[16, 128]` unswizzled; `map_sw` is NInfer's
/// M128x4 swizzled weight-scale plane (`n` a multiple of 128) viewed as
/// `[256, 2 * (n/128) * (k/64)]` bytes, stride 256, box `[256, 8]` (four 512-byte
/// tiles, 2,048 bytes), swizzle none. All allocations live until completion. Factor is
/// positive finite.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_linear_add_prefill_tma128(
    _a: *const u8, _w: *const u8, _sa: *const u8, _sw: *const u8,
    residual: *const u16, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
    map_a: *const u8, map_sa: *const u8, map_w: *const u8, map_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    // Token tile fastest across the linear CTA order (NInfer `nvfp4_tma_raster_blocks`).
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 128 != 0 || k % 256 != 0 || k < 512
        || tile_n * 128 >= n || tile_m * 128 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work { base, row: tile_m * 128, column: tile_n * 128, k };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps { a: map_a, sa: map_sa, w: map_w, sw: map_sw };
    let epilogue = epilogue::Epilogue { shared: base, factor: global_factor, residual, out,
        shape: [m, n], origin: [work.row, work.column] };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps and outputs.
    unsafe { consume(maps, work, epilogue, thread) };
}
