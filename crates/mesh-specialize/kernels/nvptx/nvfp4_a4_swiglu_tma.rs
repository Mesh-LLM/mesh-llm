// SPDX-License-Identifier: Apache-2.0
// Derived from NInfer d44ab584, src/ops/linear/nvfp4/nvfp4_a4_tma.cuh
// (+ linear_swiglu/nvfp4/nvfp4_linear_swiglu_a4_tma.cu, common/mbarrier.cuh)
// Modification notice: Rust NVPTX port of `Nvfp4A4TmaMmaSchedule<256, 3, 1>` with the
// paired SwiGLU rows (K=5120 and 17408 rows in NInfer; here K is a runtime multiple of
// 256). Deviations: (1) one producer warp (NInfer: four producer warps plus
// `setmaxnreg`), eight consumer warps; (2) gate and up weights are separate row-major
// tensors loaded by two 64-row code boxes, not one fused matrix; (3) activation scales
// are our row-major E4M3 K16 planes `[rows, K/16]`, fetched by 16-byte-wide TMA boxes
// covering two K128 tiles, while weight scales are NInfer's native M128x4 swizzled
// planes whose 512-byte tiles are fetched verbatim (four tiles per `[256, 8]` box) and
// indexed in shared memory (NInfer: `ldmatrix`/vector scale reads); (4) operand fragments use `ld.shared.b32` in the lane mapping of
// `nvfp4_a4_prefill`, not `ldmatrix`, so every MMA operand is identical to the
// cooperative kernel; (5) NInfer's `alpha` multiply and `silu(x) * up` run in the
// existing `nvfp4_a4_swiglu` epilogue (factor on both branches, one BF16 rounding);
// (6) tensor maps are 128-byte global-memory structs passed by pointer, loaded with
// `.shared::cta`, with `bar.warp.sync` before each empty-barrier arrival; (7)
// shared base is rounded up to 1024 bytes for the 64B swizzle.
// Modification notice (`nvfp4_a4_swiglu_prefill_tma_ws`): adds a 384-thread entry with a
// dedicated producer warp (warp 8, lane 0 issues all TMA loads and waits on the empty
// barriers; eight consumer warps only wait full / arrive empty), NInfer's
// `setmaxnreg.dec 40` / `inc 232`, and `ldmatrix` x4 / x2 code-operand loads. The
// `_tma` entry above is unchanged. Deviation: the producer is warp 8, not warp 0, so
// each `setmaxnreg` value is uniform per warpgroup (consumers are warpgroups 0 and 1).
use crate::nvfp4_a4_prefill::ZERO;
// Modification notice (`_ldm` entries): 256-thread kernels that keep this file's
// self-issuing thread 0 and drop `ld.shared.b32` operands for `ldmatrix` x4 / x2 with
// per-thread offsets hoisted once (`Lanes`) and each weight fragment reused across all four
// token rows. No `setmaxnreg`, no entry register cap: the target is fewer live address
// values than `consume` (which rebuilds swizzled addresses per MMA) without the 168-register
// cap that made `_ws` spill. `_ldm_split` loads the gate columns, runs their 16 MMAs per
// K64 half, then the up columns (12 fewer live fragment registers, activation fragments
// loaded twice).
use fragment::{
    accumulate, accumulate_loaded, activation, activation_ldmatrix, weight_ldmatrix, weight_row,
    Lanes, Origin, Tile, Who, WEIGHT_REGION_BYTES,
};
#[path = "nvfp4_a4_swiglu/epilogue.rs"]
mod epilogue;
#[path = "nvfp4_a4_swiglu_tma/fragment.rs"]
pub(crate) mod fragment;
#[path = "nvfp4_a4_swiglu_tma/ptx.rs"]
pub(crate) mod ptx;

const STAGES: u32 = 3;
const STAGE_A: u32 = 256 * 64;
const STAGE_B: u32 = 128 * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
/// Two scale slots spanning two K128 tiles each: 16 bytes per activation row, then
/// the gate and up weight-scale regions (four swizzled 512-byte tiles apiece).
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = 256 * 16;
const SLOT_BYTES: u32 = SCALE_A + 2 * WEIGHT_REGION_BYTES;
const BARRIER_BASE: u32 = SCALE_BASE + 2 * SLOT_BYTES;
/// Per-tile transaction bytes: A codes, gate and up codes (+ scales on even tiles).
const CODE_BYTES: u32 = STAGE_BYTES;
const SCALE_BYTES: u32 = SLOT_BYTES;

/// Dynamic shared bytes: 1,024 alignment slack, three 24,576-byte stages (73,728),
/// two 8,192-byte scale slots (4,096 activation scales, then the gate and up
/// weight-scale regions of four 512-byte M128x4 tiles each), and 64 bytes of
/// mbarriers. The 256 x 72 BF16 epilogue tile (36,864) aliases the first stages
/// after the last MMA read.
pub const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 91_200 && SHARED_BYTES <= 99 * 1024);
const _: () = assert!(256 * 72 * 2 <= SCALE_BASE && STAGE_BYTES % 1024 == 0 && STAGE_A % 1024 == 0);

#[derive(Clone, Copy)]
struct Maps {
    a: *const u8,
    sa: *const u8,
    /// `[gate, up]` code maps.
    w: [*const u8; 2],
    /// `[gate, up]` scale maps.
    sw: [*const u8; 2],
}

#[derive(Clone, Copy)]
struct Work {
    /// 1,024-aligned shared base.
    base: u32,
    /// First token and first channel of this CTA.
    row: u32,
    channel: u32,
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
fn tile_at(base: u32, k_tile: u32, channel: u32) -> Tile {
    let a = base + (k_tile % STAGES) * STAGE_BYTES;
    let slot = base + SCALE_BASE + ((k_tile / 2) % 2) * SLOT_BYTES;
    Tile {
        a,
        b: a + STAGE_A,
        sa: slot + (k_tile & 1) * 8,
        sb: slot + SCALE_A + (k_tile & 1) * 1024,
        region_shift: 6,
        row_bias: channel % 128,
    }
}

/// Issues K128 tile `k_tile`: three code boxes, plus three scale boxes on even tiles
/// (a scale box spans two K128 tiles).
///
/// # Safety
/// Called by one issuing thread only (consumer thread 0 in `consume`, producer lane 0
/// in `produce`), after barriers are initialized and published,
/// and (for `k_tile >= STAGES`) after the empty barrier of tile `k_tile - STAGES`
/// completed; the maps are live, encoded as in the entry contract; `work.k % 256 == 0`.
#[inline(always)]
unsafe fn issue<const TILED_SCALES: bool>(maps: Maps, work: Work, k_tile: u32) {
    let [row, channel] = [work.row as i32, work.channel as i32];
    {
        let stage = k_tile % STAGES;
        let barrier = full(work.base, stage);
        let scales = k_tile & 1 == 0;
        ptx::expect_tx(barrier, if scales { CODE_BYTES + SCALE_BYTES } else { CODE_BYTES });
        let tile = tile_at(work.base, k_tile, work.channel);
        let column = (k_tile * 64) as i32;
        // SAFETY: The empty wait retired every reader of this stage; destinations are
        // 1,024-aligned boxes inside the stage, `barrier` is its initialized full barrier.
        unsafe {
            ptx::load_tile([tile.a, barrier], maps.a, [column, row]);
            ptx::load_tile([tile.b, barrier], maps.w[0], [column, channel]);
            ptx::load_tile([tile.b + 4096, barrier], maps.w[1], [column, channel]);
        }
        if scales {
            let scale_coord = if TILED_SCALES {
                [0, (((work.row / 256) * (work.k / 256) + k_tile / 2) * 16) as i32]
            } else {
                [((k_tile / 2) * 16) as i32, row]
            };
            // Weight scales: four consecutive 512-byte M128x4 tiles (groups
            // `16*(k_tile/2)..+16`) of the 128-row block holding this CTA's 64 channels,
            // as 8 rows of 256 bytes in the `[256, 2 * (n/128) * (k/64)]` map.
            let scale_row = ((work.channel / 128) * (work.k / 32) + (k_tile / 2) * 8) as i32;
            // SAFETY: The slot's previous pair of K tiles retired before this stage
            // was released (two slots, three stages); destinations are 128-byte aligned.
            unsafe {
                ptx::load_tile([tile.sa, barrier], maps.sa, scale_coord);
                ptx::load_tile([tile.sb, barrier], maps.sw[0], [0, scale_row]);
                ptx::load_tile([tile.sb + WEIGHT_REGION_BYTES, barrier], maps.sw[1], [0, scale_row]);
            }
        }
    }
}

// Each expansion names literal indices, so LLVM need not materialize a local
// accumulator array. JIT register/spill qualification remains the parent's gate.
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
macro_rules! channels {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
    };
}
// Fragment c (0..4) is gate, fragment c + 4 the up rows of the same channels.
macro_rules! update {
    ($acc:ident, $tile:ident, $who:ident, $half:ident, $a:ident, $r:literal, $c:literal) => {
        $acc[$r][$c] = accumulate($tile, $a, [weight_row($who.warp_n, $who.lane, $c),
            $who.lane, $half], $acc[$r][$c]);
    };
}
macro_rules! row {
    ($acc:ident, $tile:ident, $who:ident, $half:ident, $r:literal) => {
        let a = activation($tile, [$who.token + $r * 16, $who.lane, $half]);
        columns!(update, $acc, $tile, $who, $half, a, $r);
    };
}
macro_rules! stage_pair {
    ($acc:ident, $epilogue:ident, $who:ident, $channel:ident, $r:literal, $c:literal) => {
        // SAFETY: The consumer barrier ended every MMA read; each lane owns four elements.
        unsafe {
            $epilogue.stage([$who.token + $r * 16, $channel + $c * 8],
                [$acc[$r][$c], $acc[$r][$c + 4]])
        };
    };
}

/// Eight consumer warps: four along tokens times two along channels, each 64 tokens x
/// (32 gate + 32 up) rows. Per-element K order is tile, half, as `nvfp4_a4_swiglu`.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps` and `epilogue.out`.
#[inline(always)]
unsafe fn consume(maps: Maps, work: Work, epilogue: epilogue::Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who { lane, warp_n: warp % 2, token: (warp / 2) * 64 + lane / 4 };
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
        let tile = tile_at(work.base, k_tile, work.channel);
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
        // The register file cannot hold a dedicated producer warp (255 registers per
        // thread), so thread 0 refills this stage once all eight warps released it;
        // the warp sync reconverges warp 0 before its next MMA.
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: The empty wait retired every reader of tile `k_tile`.
            unsafe { issue::<false>(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    // The epilogue tile aliases the stages: all consumers finish reading first.
    ptx::sync_consumers();
    let channel = who.warp_n * 32 + (lane & 3) * 2;
    channels!(stage_pair, acc, epilogue, who, channel, 0);
    channels!(stage_pair, acc, epilogue, who, channel, 1);
    channels!(stage_pair, acc, epilogue, who, channel, 2);
    channels!(stage_pair, acc, epilogue, who, channel, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<256>(thread) };
}

macro_rules! weight_at {
    ($tile:ident, $who:ident, $half:ident, $c:literal) => {
        weight_ldmatrix($tile, [weight_row($who.warp_n, 0, $c), $who.lane, $half])
    };
}
// All eight gate/up weight fragments of one K64 half: one `ldmatrix.x2` each.
macro_rules! weights {
    ($tile:ident, $who:ident, $half:ident) => {
        [
            weight_at!($tile, $who, $half, 0), weight_at!($tile, $who, $half, 1),
            weight_at!($tile, $who, $half, 2), weight_at!($tile, $who, $half, 3),
            weight_at!($tile, $who, $half, 4), weight_at!($tile, $who, $half, 5),
            weight_at!($tile, $who, $half, 6), weight_at!($tile, $who, $half, 7),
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
        let a = activation_ldmatrix($tile,
            [$who.token - $who.lane / 4 + $r * 16, $who.lane, $half]);
        columns!(update_loaded, $acc, $w, a, $r);
    };
}

/// Producer loop of the `_ws` entry: lane 0 of the producer warp.
///
/// # Safety
/// Called by exactly one thread (lane 0 of warp 8) after the CTA barrier that published
/// the mbarrier initialization; `maps` and `work` satisfy `issue`'s contract.
#[inline(always)]
unsafe fn produce<const HINT: bool>(maps: Maps, work: Work) {
    for k_tile in 0..work.k / 128 {
        if k_tile >= STAGES {
            // Phase `k_tile / STAGES - 1` of this stage's empty barrier: the eight
            // consumer warps released tile `k_tile - STAGES` (and thereby every older
            // tile of the shared scale slot, as warps arrive in tile order).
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
/// the entry contract covers `epilogue.out`.
#[inline(always)]
unsafe fn consume_ws<const HINT: bool>(
    work: Work,
    epilogue: epilogue::Epilogue,
    thread: u32,
) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who { lane, warp_n: warp % 2, token: (warp / 2) * 64 + lane / 4 };
    let mut acc = [[ZERO; 8]; 4];
    for k_tile in 0..work.k / 128 {
        let stage = k_tile % STAGES;
        ptx::wait::<HINT>(full(work.base, stage), (k_tile / STAGES) & 1);
        ptx::sync_warp();
        let tile = tile_at(work.base, k_tile, work.channel);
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
    let channel = who.warp_n * 32 + (lane & 3) * 2;
    channels!(stage_pair, acc, epilogue, who, channel, 0);
    channels!(stage_pair, acc, epilogue, who, channel, 1);
    channels!(stage_pair, acc, epilogue, who, channel, 2);
    channels!(stage_pair, acc, epilogue, who, channel, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<256>(thread) };
}

// `_ldm` operand loads: offsets come from `Lanes` (built once per CTA); the fragment index
// `$c` is a literal, so region, row and scale terms fold into immediates.
macro_rules! lane_weight {
    ($lanes:ident, $tile:ident, $half:literal, $c:expr) => {
        $lanes.weight::<$half>($tile,
            [($c / 4) * 64 + ($c % 4) * 8, ($c / 4) * 2048 + ($c % 4) * 128])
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
        lane_row!($acc, $lanes, $tile, $half, w, 2);
        lane_row!($acc, $lanes, $tile, $half, w, 3);
    };
}
// Split form: gate fragments (0..4) against all four token rows, then up fragments (4..8).
// `$w` holds four fragments; `$offset` maps its index to the accumulator column.
macro_rules! split_columns {
    ($action:ident, $($args:tt),*) => {
        $action!($($args),*, 0);
        $action!($($args),*, 1);
        $action!($($args),*, 2);
        $action!($($args),*, 3);
    };
}
macro_rules! update_offset {
    ($acc:ident, $w:ident, $a:ident, $offset:literal, $r:literal, $c:literal) => {
        $acc[$r][$c + $offset] = accumulate_loaded($a, $w[$c], $acc[$r][$c + $offset]);
    };
}
macro_rules! split_row {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $w:ident, [$offset:literal, $r:literal]) => {
        let a = $lanes.activation::<$half>($tile, $r * 16);
        split_columns!(update_offset, $acc, $w, a, $offset, $r);
    };
}
macro_rules! ldm_group {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $offset:literal) => {{
        let w = [
            lane_weight!($lanes, $tile, $half, $offset),
            lane_weight!($lanes, $tile, $half, $offset + 1),
            lane_weight!($lanes, $tile, $half, $offset + 2),
            lane_weight!($lanes, $tile, $half, $offset + 3),
        ];
        split_row!($acc, $lanes, $tile, $half, w, [$offset, 0]);
        split_row!($acc, $lanes, $tile, $half, w, [$offset, 1]);
        split_row!($acc, $lanes, $tile, $half, w, [$offset, 2]);
        split_row!($acc, $lanes, $tile, $half, w, [$offset, 3]);
    }};
}

/// `consume` with `ldmatrix` operands and hoisted lane offsets; thread 0 still issues the
/// tiles, so the block stays 256 threads with no register cap. `SPLIT` runs the gate and
/// up fragment groups one after the other (4 weight fragments live instead of 8). Every
/// accumulator still sees the same operands in the same (tile, half) order as `consume`.
///
/// # Safety
/// Called uniformly by all 256 threads after barrier initialization; thread 0 also
/// issues the tiles. The entry contract covers `maps` and `epilogue.out`.
#[inline(always)]
unsafe fn consume_ldm<const SPLIT: bool, const TILED_SCALES: bool>(
    maps: Maps, work: Work, epilogue: epilogue::Epilogue, thread: u32,
) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who { lane, warp_n: warp % 2, token: (warp / 2) * 64 + lane / 4 };
    let origin = Origin { token_row: (warp / 2) * 64, weight_row: who.warp_n * 32,
        scale_block: (work.channel % 128) / 32 + who.warp_n };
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
        let tile = tile_at(work.base, k_tile, work.channel);
        if SPLIT {
            ldm_group!(acc, lanes, tile, 0, 0);
            ldm_group!(acc, lanes, tile, 0, 4);
            ldm_group!(acc, lanes, tile, 1, 0);
            ldm_group!(acc, lanes, tile, 1, 4);
        } else {
            ldm_half!(acc, lanes, tile, 0);
            ldm_half!(acc, lanes, tile, 1);
        }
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
    let channel = who.warp_n * 32 + (lane & 3) * 2;
    channels!(stage_pair, acc, epilogue, who, channel, 0);
    channels!(stage_pair, acc, epilogue, who, channel, 1);
    channels!(stage_pair, acc, epilogue, who, channel, 2);
    channels!(stage_pair, acc, epilogue, who, channel, 3);
    ptx::sync_consumers();
    // SAFETY: The barrier publishes every staged pair; entry contract covers `out`.
    unsafe { epilogue.finish::<256>(thread) };
}

macro_rules! ldm_entry {
    ($(#[$doc:meta])* $name:ident, $split:literal, $tiled:literal) => {
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            _a: *const u8, _sa: *const u8, _gate_w: *const u8, _gate_sw: *const u8,
            _up_w: *const u8, _up_sw: *const u8, out: *mut u16,
            m: u32, n: u32, k: u32, global_factor: f32,
            map_a: *const u8, map_sa: *const u8, map_gate: *const u8, map_gate_sw: *const u8,
            map_up: *const u8, map_up_sw: *const u8,
        ) {
            let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
            let linear = block_y * grid_x + block_x;
            let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
            if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
                || tile_n * 64 >= n || tile_m * 256 >= m {
                return;
            }
            let base = (ptx::shared_base() + 1023) & !1023;
            let work = Work { base, row: tile_m * 256, channel: tile_n * 64, k };
            if thread == 0 {
                for stage in 0..STAGES {
                    ptx::init_barrier(full(base, stage), 1);
                    ptx::init_barrier(empty(base, stage), 8);
                }
                ptx::fence_barrier_init();
            }
            ptx::sync_all();
            let maps = Maps { a: map_a, sa: map_sa, w: [map_gate, map_up],
                sw: [map_gate_sw, map_up_sw] };
            let epilogue = epilogue::Epilogue { shared: base, factor: global_factor, out,
                shape: [m, n], origin: [work.row, work.channel] };
            // SAFETY: Uniform call by all 256 threads; the contract covers maps and `out`.
            unsafe { consume_ldm::<$split, $tiled>(maps, work, epilogue, thread) };
        }
    };
}

ldm_entry!(
    /// `nvfp4_a4_swiglu_prefill_tma` with hoisted-offset `ldmatrix` operand loads: same
    /// operands, K order, MMAs and epilogue, hence bit-identical output.
    ///
    /// # Safety
    /// As `nvfp4_a4_swiglu_prefill_tma` (256-thread block, `SHARED_BYTES` = 91,200 with the
    /// limit raised, same maps); there is no register cap.
    nvfp4_a4_swiglu_prefill_tma_ldm, false, false
);
ldm_entry!(
    /// `nvfp4_a4_swiglu_prefill_tma_ldm` with the gate and up fragment groups run one after
    /// the other: four live weight fragments instead of eight, activation fragments loaded
    /// twice per K64 half. Bit-identical output.
    ///
    /// # Safety
    /// As `nvfp4_a4_swiglu_prefill_tma_ldm`.
    nvfp4_a4_swiglu_prefill_tma_ldm_split, true, false
);
ldm_entry!(
    /// `nvfp4_a4_swiglu_prefill_tma_ldm` with a contiguous activation scale tile.
    ///
    /// # Safety
    /// Same contract, except the scale map is `[256, 16]` over padded token rows.
    nvfp4_a4_swiglu_prefill_tma_ldm_tiled_scales, false, true
);

/// Warp-specialized TMA form of `nvfp4_a4_swiglu_prefill` (NInfer d44ab584
/// `Nvfp4A4TmaMmaSchedule<256,3,1>`): identical arithmetic and output.
///
/// `out[t * n + c] = bf16_rne(silu(gate(t, c) * f) * (up(t, c) * f))`; a CTA's 64
/// channels use 64 gate and 64 up weight rows, warp `w` taking channels `32w..32w+32`.
///
/// # Safety
/// SM120a. Grid `[n/64, ceil(m/256), 1]` (CTAs are re-rastered with the token tile
/// fastest), block `[256,1,1]` (thread 0 also issues the tiles), dynamic shared
/// 87,104 bytes (`SHARED_BYTES`) with the function's dynamic shared limit raised
/// before launch. Returns without work (CTA-uniform) when `m == 0`, `n % 64 != 0`,
/// `k % 256 != 0` or `k < 384`. Otherwise `out` covers m*n BF16, 16-byte aligned.
/// The first six pointers are kept for ABI parity and unused: operands are read only
/// through the maps, each a 64-byte-aligned, fully encoded 128-byte `CUtensorMap` in
/// global memory, live until completion, with element u8, rank 2, dims `[columns,
/// rows]`, zero OOB fill, no interleave, element strides 1, and:
/// `map_a` codes `[k/2, m]` stride `k/2` box `[64, 256]` swizzle 64B;
/// `map_gate`/`map_up` codes `[k/2, n]` stride `k/2` box `[64, 64]` swizzle 64B;
/// `map_sa` scales `[k/16, m]` stride `k/16` box `[16, 256]` swizzle none;
/// `map_gate_sw`/`map_up_sw` NInfer's M128x4 swizzled scale planes (`n` rounded up to
/// 128 rows) viewed as `[256, 2 * ceil(n/128) * (k/64)]` bytes, stride 256, box
/// `[256, 8]` (four 512-byte tiles, 2,048 bytes) swizzle none; L2 promotion none for
/// all. (A 512-byte inner box would exceed the 256-element TMA box limit.) Map base addresses are 16-byte aligned. All
/// allocations are disjoint and live until completion. Factor is positive finite.
/// Numeric casts below widen u32 to NVPTX usize under these bounded extents.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_tma(
    _a: *const u8, _sa: *const u8, _gate_w: *const u8, _gate_sw: *const u8,
    _up_w: *const u8, _up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
    map_a: *const u8, map_sa: *const u8, map_gate: *const u8, map_gate_sw: *const u8,
    map_up: *const u8, map_up_sw: *const u8,
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    // Token tile fastest across the linear CTA order: CTAs sharing a weight tile
    // run together (NInfer `nvfp4_tma_raster_blocks`).
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    // Uniform across the CTA, so no thread skips a later barrier.
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
        || tile_n * 64 >= n || tile_m * 256 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work { base, row: tile_m * 256, channel: tile_n * 64, k };
    if thread == 0 {
        for stage in 0..STAGES {
            ptx::init_barrier(full(base, stage), 1);
            ptx::init_barrier(empty(base, stage), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps { a: map_a, sa: map_sa, w: [map_gate, map_up],
        sw: [map_gate_sw, map_up_sw] };
    let epilogue = epilogue::Epilogue { shared: base, factor: global_factor, out,
        shape: [m, n], origin: [work.row, work.channel] };
    // SAFETY: Uniform call by all 256 threads; the contract covers maps and `out`.
    unsafe { consume(maps, work, epilogue, thread) };
}

/// Producer-warp form of `nvfp4_a4_swiglu_prefill_tma`: same operands, K order,
/// MMAs and epilogue, so the output is bit-identical.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_tma` (same arguments, grid, maps, dynamic shared
/// `SHARED_BYTES` = 91,200 bytes with the limit raised), except: block `[384,1,1]` (warps
/// 0..8 consume, warpgroup 2 produces, thread 256 issues every TMA load), and the
/// entry is capped at 168 registers (`.maxnreg 168`, three warps per SM sub-partition;
/// verified through the register-count attribute before launch). The producers then run
/// at 40 registers and the consumers at 232 (`128 * 40 + 256 * 232 = 64,512`).
/// Early return is CTA-uniform.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_tma_ws(
    _a: *const u8, _sa: *const u8, _gate_w: *const u8, _gate_sw: *const u8,
    _up_w: *const u8, _up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
    map_a: *const u8, map_sa: *const u8, map_gate: *const u8, map_gate_sw: *const u8,
    map_up: *const u8, map_up_sw: *const u8,
) {
    // SAFETY: Forwarded entry contract.
    unsafe { swiglu_ws::<false>(out, [m, n, k], global_factor,
        [map_a, map_sa, map_gate, map_gate_sw, map_up, map_up_sw]) };
}

/// C-2 (`prefill-wave2-20261114`): `nvfp4_a4_swiglu_prefill_tma_ws` with every mbarrier wait
/// (consumer full, producer empty) carrying NInfer's suspend-time hint (`ptx::SUSPEND_TICKS`).
/// A wait returns only after the same phase completes, so operands, MMA order, epilogue and
/// output bits are those of `_ws`.
///
/// # Safety
/// As `nvfp4_a4_swiglu_prefill_tma_ws` (same ABI, grid, block 384, shared, `.maxnreg 168`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvfp4_a4_swiglu_prefill_tma_ws_hint(
    _a: *const u8, _sa: *const u8, _gate_w: *const u8, _gate_sw: *const u8,
    _up_w: *const u8, _up_sw: *const u8, out: *mut u16,
    m: u32, n: u32, k: u32, global_factor: f32,
    map_a: *const u8, map_sa: *const u8, map_gate: *const u8, map_gate_sw: *const u8,
    map_up: *const u8, map_up_sw: *const u8,
) {
    // SAFETY: Forwarded entry contract.
    unsafe { swiglu_ws::<true>(out, [m, n, k], global_factor,
        [map_a, map_sa, map_gate, map_gate_sw, map_up, map_up_sw]) };
}

/// Body of both `_ws` SwiGLU entries; `HINT` selects the waits only.
///
/// # Safety
/// The `nvfp4_a4_swiglu_prefill_tma_ws` contract.
#[inline(always)]
unsafe fn swiglu_ws<const HINT: bool>(
    out: *mut u16, [m, n, k]: [u32; 3], global_factor: f32,
    [map_a, map_sa, map_gate, map_gate_sw, map_up, map_up_sw]: [*const u8; 6],
) {
    let [thread, block_x, block_y, grid_x, grid_y] = ptx::coordinates();
    let linear = block_y * grid_x + block_x;
    let (tile_m, tile_n) = (linear % grid_y, linear / grid_y);
    if m == 0 || n % 64 != 0 || k % 256 != 0 || k < 384
        || tile_n * 64 >= n || tile_m * 256 >= m {
        return;
    }
    let base = (ptx::shared_base() + 1023) & !1023;
    let work = Work { base, row: tile_m * 256, channel: tile_n * 64, k };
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
            let maps = Maps { a: map_a, sa: map_sa, w: [map_gate, map_up],
                sw: [map_gate_sw, map_up_sw] };
            // SAFETY: One thread after the init barrier; the contract covers the maps.
            unsafe { produce::<HINT>(maps, work) };
        }
        return;
    }
    // SAFETY: All eight consumer warps (warpgroups 0 and 1) are converged after the
    // CTA barrier; the allocation is 168 <= 232 registers.
    unsafe { ptx::acquire_registers() };
    let epilogue = epilogue::Epilogue { shared: base, factor: global_factor, out,
        shape: [m, n], origin: [work.row, work.channel] };
    // SAFETY: Uniform call by the 256 consumer threads; the contract covers `out`.
    unsafe { consume_ws::<HINT>(work, epilogue, thread) };
}
