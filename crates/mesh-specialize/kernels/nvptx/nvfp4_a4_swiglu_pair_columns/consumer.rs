use super::{
    epilogue,
    fragment::{Lanes, Origin, Who, accumulate_loaded},
    pipeline::{Maps, STAGES, Work, empty, full, issue, tile_at},
    ptx,
};
use crate::nvfp4_a4_prefill::ZERO;

macro_rules! pair_row {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $gate:ident, $up:ident, $column:literal, $row:literal) => {{
        let activation = $lanes.activation::<$half>($tile, $row * 16);
        $acc[$row][$column] = accumulate_loaded(activation, $gate, $acc[$row][$column]);
        $acc[$row][$column + 4] = accumulate_loaded(activation, $up, $acc[$row][$column + 4]);
    }};
}

macro_rules! pair_columns {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $column:literal) => {{
        let gate = $lanes.weight::<$half>($tile, [$column * 8, $column * 128]);
        let up = $lanes.weight::<$half>($tile, [64 + $column * 8, 2048 + $column * 128]);
        pair_row!($acc, $lanes, $tile, $half, gate, up, $column, 0);
        pair_row!($acc, $lanes, $tile, $half, gate, up, $column, 1);
        pair_row!($acc, $lanes, $tile, $half, gate, up, $column, 2);
        pair_row!($acc, $lanes, $tile, $half, gate, up, $column, 3);
    }};
}

macro_rules! half {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal) => {
        pair_columns!($acc, $lanes, $tile, $half, 0);
        pair_columns!($acc, $lanes, $tile, $half, 1);
        pair_columns!($acc, $lanes, $tile, $half, 2);
        pair_columns!($acc, $lanes, $tile, $half, 3);
    };
}

macro_rules! stage_pair {
    ($acc:ident, $epilogue:ident, $who:ident, $channel:ident, $row:literal, $column:literal) => {
        // SAFETY: CTA retirement barrier precedes disjoint per-lane epilogue writes.
        unsafe {
            $epilogue.stage(
                [$who.token + $row * 16, $channel + $column * 8],
                [$acc[$row][$column], $acc[$row][$column + 4]],
            )
        };
    };
}

macro_rules! stage_row {
    ($acc:ident, $epilogue:ident, $who:ident, $channel:ident, $row:literal) => {
        stage_pair!($acc, $epilogue, $who, $channel, $row, 0);
        stage_pair!($acc, $epilogue, $who, $channel, $row, 1);
        stage_pair!($acc, $epilogue, $who, $channel, $row, 2);
        stage_pair!($acc, $epilogue, $who, $channel, $row, 3);
    };
}

/// # Safety
/// Uniform call by all 256 threads after initialization; entry owns maps/output.
#[inline(always)]
pub(super) unsafe fn consume(maps: Maps, work: Work, epilogue: epilogue::Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who {
        lane,
        warp_n: warp % 2,
        token: (warp / 2) * 64 + lane / 4,
    };
    let origin = Origin {
        token_row: (warp / 2) * 64,
        weight_row: who.warp_n * 32,
        scale_block: (work.channel % 128) / 32 + who.warp_n,
    };
    let lanes = Lanes::new(lane, origin);
    let mut acc = [[ZERO; 8]; 4];
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES {
            // SAFETY: Fresh stages have no readers; thread 0 after initialization barrier.
            unsafe { issue(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
        ptx::sync_warp();
        let tile = tile_at(work.base, k_tile, work.channel);
        half!(acc, lanes, tile, 0);
        half!(acc, lanes, tile, 1);
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: Empty wait retired all eight consumer warps' reads of this stage.
            unsafe { issue(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    ptx::sync_consumers();
    let channel = who.warp_n * 32 + (lane & 3) * 2;
    stage_row!(acc, epilogue, who, channel, 0);
    stage_row!(acc, epilogue, who, channel, 1);
    stage_row!(acc, epilogue, who, channel, 2);
    stage_row!(acc, epilogue, who, channel, 3);
    ptx::sync_consumers();
    // SAFETY: CTA barrier publishes every staged pair; entry covers output extent/alignment.
    unsafe { epilogue.finish::<256>(thread) };
}
