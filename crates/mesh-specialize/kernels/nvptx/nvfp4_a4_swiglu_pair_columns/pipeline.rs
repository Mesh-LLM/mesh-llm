use super::{
    fragment::{Tile, WEIGHT_REGION_BYTES},
    ptx,
};

pub(super) const STAGES: u32 = 3;
const STAGE_A: u32 = 256 * 64;
const STAGE_B: u32 = 128 * 64;
const STAGE_BYTES: u32 = STAGE_A + STAGE_B;
const SCALE_BASE: u32 = STAGES * STAGE_BYTES;
const SCALE_A: u32 = 256 * 16;
const SLOT_BYTES: u32 = SCALE_A + 2 * WEIGHT_REGION_BYTES;
const BARRIER_BASE: u32 = SCALE_BASE + 2 * SLOT_BYTES;
const CODE_BYTES: u32 = STAGE_BYTES;
const SCALE_BYTES: u32 = SLOT_BYTES;
pub(super) const SHARED_BYTES: u32 = 1024 + BARRIER_BASE + 64;
const _: () = assert!(SHARED_BYTES == 91_200 && SHARED_BYTES <= 99 * 1024);
const _: () = assert!(256 * 72 * 2 <= SCALE_BASE && STAGE_BYTES % 1024 == 0 && STAGE_A % 1024 == 0);

#[derive(Clone, Copy)]
pub(super) struct Maps {
    pub a: *const u8,
    pub sa: *const u8,
    pub w: [*const u8; 2],
    pub sw: [*const u8; 2],
}

#[derive(Clone, Copy)]
pub(super) struct Work {
    pub base: u32,
    pub row: u32,
    pub channel: u32,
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
pub(super) fn tile_at(base: u32, k_tile: u32, channel: u32) -> Tile {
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

/// Copied default pipeline issue: one thread after initialization or stage retirement.
/// # Safety
/// Maps satisfy the entry contract; the stage and its scale slot have no readers.
#[inline(always)]
pub(super) unsafe fn issue(maps: Maps, work: Work, k_tile: u32) {
    // NVPTX TMA coordinates are i32; entry bounds require these u32 values to fit.
    let [row, channel] = [work.row as i32, work.channel as i32];
    let stage = k_tile % STAGES;
    let barrier = full(work.base, stage);
    let scales = k_tile & 1 == 0;
    ptx::expect_tx(
        barrier,
        if scales {
            CODE_BYTES + SCALE_BYTES
        } else {
            CODE_BYTES
        },
    );
    let tile = tile_at(work.base, k_tile, work.channel);
    let column = (k_tile * 64) as i32;
    // SAFETY: Empty wait or initial fill guarantees retired stage, aligned destinations and initialized barrier.
    unsafe {
        ptx::load_tile([tile.a, barrier], maps.a, [column, row]);
        ptx::load_tile([tile.b, barrier], maps.w[0], [column, channel]);
        ptx::load_tile([tile.b + 4096, barrier], maps.w[1], [column, channel]);
    }
    if scales {
        let group = ((k_tile / 2) * 16) as i32;
        let scale_row = ((work.channel / 128) * (work.k / 32) + (k_tile / 2) * 8) as i32;
        // SAFETY: Two scale slots and three code stages retire both prior slot readers before reuse.
        unsafe {
            ptx::load_tile([tile.sa, barrier], maps.sa, [group, row]);
            ptx::load_tile([tile.sb, barrier], maps.sw[0], [0, scale_row]);
            ptx::load_tile(
                [tile.sb + WEIGHT_REGION_BYTES, barrier],
                maps.sw[1],
                [0, scale_row],
            );
        }
    }
}
