use super::{
    epilogue,
    pipeline::{Maps, STAGES, Work, empty, full, issue, tile_at},
};
use crate::nvfp4_a4_prefill::ZERO;
use crate::nvfp4_a4_swiglu_tma::{
    fragment::{Lanes, Origin, Who, accumulate_loaded},
    ptx,
};

macro_rules! pair_row {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $left:ident, $right:ident,
     $row:literal, $first:literal, $second:literal) => {{
        let activation = $lanes.activation::<$half>($tile, $row * 16);
        $acc[$row][$first] = accumulate_loaded(activation, $left, $acc[$row][$first]);
        $acc[$row][$second] = accumulate_loaded(activation, $right, $acc[$row][$second]);
    }};
}

macro_rules! pair {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal, $first:literal, $second:literal) => {{
        let left =
            $lanes.weight::<$half>($tile, [$first * 8, ($first % 4) * 128 + ($first / 4) * 4]);
        let right = $lanes.weight::<$half>(
            $tile,
            [$second * 8, ($second % 4) * 128 + ($second / 4) * 4],
        );
        pair_row!($acc, $lanes, $tile, $half, left, right, 0, $first, $second);
        pair_row!($acc, $lanes, $tile, $half, left, right, 1, $first, $second);
    }};
}

macro_rules! half {
    ($acc:ident, $lanes:ident, $tile:ident, $half:literal) => {
        pair!($acc, $lanes, $tile, $half, 0, 1);
        pair!($acc, $lanes, $tile, $half, 2, 3);
        pair!($acc, $lanes, $tile, $half, 4, 5);
        pair!($acc, $lanes, $tile, $half, 6, 7);
    };
}

macro_rules! stage_row {
    ($acc:ident, $epilogue:ident, $who:ident, $column:ident, $row:literal) => {
        stage_row!(@columns $acc, $epilogue, $who, $column, $row; 0, 1, 2, 3, 4, 5, 6, 7);
    };
    (@columns $acc:ident, $epilogue:ident, $who:ident, $column:ident, $row:literal; $($col:literal),*) => {
        $(
            // SAFETY: All MMA reads retired; each lane owns a distinct residual pair.
            unsafe { $epilogue.stage([$who.token + $row * 16, $column + $col * 8], $acc[$row][$col]) };
        )*
    };
}

/// Uniform 256-thread consumer; preserves tile/half order for every accumulator.
#[inline(always)]
pub(super) unsafe fn consume(maps: Maps, work: Work, epilogue: epilogue::Epilogue, thread: u32) {
    let lane = thread & 31;
    let warp = thread / 32;
    let who = Who {
        lane,
        warp_n: warp % 2,
        token: (warp / 2) * 32 + lane / 4,
    };
    let origin = Origin {
        token_row: (warp / 2) * 32,
        weight_row: who.warp_n * 64,
        scale_block: who.warp_n * 2,
    };
    let lanes = Lanes::new(lane, origin);
    let mut acc = [[ZERO; 8]; 2];
    let tiles = work.k / 128;
    if thread == 0 {
        for k_tile in 0..STAGES {
            // SAFETY: Fresh initialized stages have no readers; entry guard gives four tiles.
            unsafe { issue(maps, work, k_tile) };
        }
    }
    ptx::sync_warp();
    for k_tile in 0..tiles {
        let stage = k_tile % STAGES;
        ptx::wait_barrier(full(work.base, stage), (k_tile / STAGES) & 1);
        ptx::sync_warp();
        let tile = tile_at(work.base, k_tile);
        half!(acc, lanes, tile, 0);
        half!(acc, lanes, tile, 1);
        ptx::sync_warp();
        if lane == 0 {
            ptx::arrive(empty(work.base, stage));
        }
        if thread == 0 && k_tile + STAGES < tiles {
            ptx::wait_barrier(empty(work.base, stage), (k_tile / STAGES) & 1);
            // SAFETY: Eight warp arrivals retired every code reader of this stage.
            unsafe { issue(maps, work, k_tile + STAGES) };
        }
        ptx::sync_warp();
    }
    ptx::sync_consumers();
    let column = who.warp_n * 64 + (lane & 3) * 2;
    stage_row!(acc, epilogue, who, column, 0);
    stage_row!(acc, epilogue, who, column, 1);
    ptx::sync_consumers();
    // SAFETY: Every residual tile read precedes this CTA barrier, including exact in-place.
    unsafe { epilogue.finish::<128>(thread) };
}
