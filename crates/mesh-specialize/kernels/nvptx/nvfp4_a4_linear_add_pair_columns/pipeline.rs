use crate::nvfp4_a4_swiglu_tma::{
    fragment::{Tile, WEIGHT_REGION_BYTES},
    ptx,
};

pub(super) const STAGES: u32 = 4;
const STAGE_A: u32 = 128 * 64;
const STAGE_B: u32 = 128 * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = 128 * 16;
const SLOT_BYTES: u32 = SCALE_A + WEIGHT_REGION_BYTES;
const SLOTS: u32 = 4;
const BARRIER_BASE: u32 = SCALE_BASE + SLOTS * SLOT_BYTES;
pub(super) const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 83_008 && SHARED_BYTES <= 99 * 1024);
const _: () =
    assert!(128 * 136 * 2 <= SCALE_BASE && STAGE_BYTES % 1024 == 0 && STAGE_A % 1024 == 0);
const _: () = assert!(16 * STAGES <= 64 && BARRIER_BASE % 8 == 0);

#[derive(Clone, Copy)]
pub(super) struct Maps {
    pub a: *const u8,
    pub sa: *const u8,
    pub w: *const u8,
    pub sw: *const u8,
}

#[derive(Clone, Copy)]
pub(super) struct Work {
    pub base: u32,
    pub row: u32,
    pub column: u32,
    pub k: u32,
}

#[inline(always)]
pub(super) fn full(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * stage
}

#[inline(always)]
pub(super) fn empty(base: u32, stage: u32) -> u32 {
    base + BARRIER_BASE + 8 * (STAGES + stage)
}

#[inline(always)]
pub(super) fn tile_at(base: u32, k_tile: u32) -> Tile {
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

/// Thread 0 issues only fresh stages or stages whose empty barrier completed.
#[inline(always)]
pub(super) unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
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
    // SAFETY: The full barrier is initialized; the empty wait retired all code readers.
    unsafe { ptx::load_tile([tile.a, barrier], maps.a, [k, row]) };
    // SAFETY: Same retired stage, aligned weight box, and encoded map contract.
    unsafe { ptx::load_tile([tile.b, barrier], maps.w, [k, column]) };
    if scales {
        let group = ((k_tile / 2) * 16) as i32;
        let scale_row = ((work.column / 128) * (work.k / 32) + (k_tile / 2) * 8) as i32;
        // SAFETY: Four scale slots preserve the baseline retirement: the previous
        // slot pair finished before tile k_tile - 4 released its code stage.
        unsafe { ptx::load_tile([tile.sa, barrier], maps.sa, [group, row]) };
        // SAFETY: Same retired scale slot; native M128x4 box and map are unchanged.
        unsafe { ptx::load_tile([tile.sb, barrier], maps.sw, [0, scale_row]) };
    }
}
