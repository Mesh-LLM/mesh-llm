//! Rust final-wave split-K for the existing 128x256 mxf8 tile.
//! NInfer 2c94555b fp8_a8_tma_mma.cuh:40-49, 100-115, 178-204.
use super::{Lane, Maps, Output, t128r256};
use crate::nvfp4_a4_swiglu_tma::ptx;

const STAGE_BYTES: u32 = 49_152;
const BARRIER: u32 = 98_304;
const ELEMENTS: u64 = 128 * 256;

/// # Safety
/// Thread zero only after initialization or after every consumer released this stage.
#[inline(always)]
pub(super) unsafe fn issue(maps: Maps, location: [u32; 3], tiles: [u32; 2]) {
    let [base, token, row] = location;
    let [local, absolute] = tiles;
    let barrier = base + BARRIER + (local % 2) * 8;
    let stage = base + (local % 2) * STAGE_BYTES;
    ptx::expect_tx(barrier, STAGE_BYTES);
    // SAFETY: Both swizzled boxes fit the retired stage, maps cover full K128 tiles.
    unsafe {
        ptx::load_tile([stage, barrier], maps.a, [(absolute * 128) as i32, token as i32]);
        ptx::load_tile([stage + 16_384, barrier], maps.w, [(absolute * 128) as i32, row as i32]);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Matrix {
    pub scales: *const u16,
    pub out: *mut u16,
    pub raw: *mut f32,
    pub n: u32,
    pub map: *const u8,
}

#[derive(Clone, Copy)]
pub(super) struct Input {
    pub scales: *const f32,
    pub m: u32,
    pub k: u32,
    pub map: *const u8,
}

#[derive(Clone, Copy)]
pub(super) struct Plan {
    pub full: u32,
    pub tail: u32,
    pub partials: u32,
}

impl Plan {
    #[inline(always)]
    pub fn parts(self, tail: u32) -> u32 {
        self.partials / self.tail + u32::from(tail < self.partials % self.tail)
    }
    #[inline(always)]
    pub fn first(self, tail: u32) -> u32 {
        tail * (self.partials / self.tail) + tail.min(self.partials % self.tail)
    }
    #[inline(always)]
    pub fn tile(self, block: u32) -> (u32, u32, u32) {
        if block < self.full { return (block, 0, 1); }
        let partial = block - self.full;
        let base = self.partials / self.tail;
        let extra = self.partials % self.tail;
        let longer = extra * (base + 1);
        let tail = if partial < longer { partial / (base + 1) }
            else { extra + (partial - longer) / base };
        (self.full + tail, partial - self.first(tail), self.parts(tail))
    }
}

#[inline(always)]
pub(super) fn matrix(input: Input, matrices: [Matrix; 2], tile: u32) -> (Matrix, u32) {
    let split = input.m.div_ceil(128) * (matrices[0].n / 256);
    if tile < split { (matrices[0], tile) } else { (matrices[1], tile - split) }
}

/// # Safety
/// Entry ABI guarantees maps, output bounds, and partials * 32768 FP32 workspace.
#[inline(always)]
pub(super) unsafe fn run(input: Input, matrices: [Matrix; 2], sink: (*mut f32, Plan)) {
    let (workspace, plan) = sink;
    let [thread, block, ..] = ptx::coordinates();
    let (tile, part, parts) = plan.tile(block);
    let (matrix, tile) = matrix(input, matrices, tile);
    let token = tile % input.m.div_ceil(128) * 128;
    let row = tile / input.m.div_ceil(128) * 256;
    let first = input.k / 128 * part / parts;
    let last = input.k / 128 * (part + 1) / parts;
    let base = (ptx::shared_base() + 1023) & !1023;
    if thread == 0 {
        for s in 0..2 {
            ptx::init_barrier(base + BARRIER + s * 8, 1);
            ptx::init_barrier(base + BARRIER + 16 + s * 8, 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let maps = Maps { a: input.map, w: matrix.map };
    let count = last - first;
    let lane = Lane { lane: thread & 31, token0: (thread / 32 / 4) * 64, row0: (thread / 32 % 4) * 64 };
    let mut acc: t128r256::Acc = [[[0.0; 4]; 8]; 4];
    if thread == 0 {
        for kt in 0..2.min(count) {
            // SAFETY: Initialized stages have no readers.
            unsafe { issue(maps, [base, token, row], [kt, first + kt]) };
        }
    }
    ptx::sync_warp();
    for kt in 0..count {
        let s = kt % 2;
        ptx::wait_barrier(base + BARRIER + s * 8, (kt / 2) & 1);
        let address = base + s * STAGE_BYTES;
        let stage = [address, address + 16_384];
        let f0 = t128r256::load(lane, stage, 0);
        let f1 = t128r256::load(lane, stage, 1);
        t128r256::compute(&mut acc, &f0);
        let f2 = t128r256::load(lane, stage, 2);
        t128r256::compute(&mut acc, &f1);
        let f3 = t128r256::load(lane, stage, 3);
        t128r256::compute(&mut acc, &f2);
        t128r256::compute(&mut acc, &f3);
        ptx::sync_warp();
        if lane.lane == 0 { ptx::arrive(base + BARRIER + 16 + s * 8); }
        if thread == 0 && kt + 2 < count {
            ptx::wait_barrier(base + BARRIER + 16 + s * 8, (kt / 2) & 1);
            // SAFETY: Every warp released this stage before it is overwritten.
            unsafe { issue(maps, [base, token, row], [kt + 2, first + kt + 2]) };
        }
        ptx::sync_warp();
    }
    ptx::sync_all();
    let output = Output { row_scales: input.scales, weight_scales: matrix.scales,
        out: matrix.out, unrounded: matrix.raw, m: input.m, n: matrix.n,
        shared: base, token_begin: token, row_begin: row,
        tile_tokens: 128, tile_rows: 256, threads: 256 };
    macro_rules! store { ($t:literal, $r:literal) => {
        if block < plan.full {
            // SAFETY: Existing lane mapping; output guards token tails.
            unsafe { output.fragment(lane, $t, $r, acc[$t as usize][$r as usize]) };
        } else {
            let t = lane.token0 + $t * 16 + (lane.lane >> 2);
            let r = lane.row0 + $r * 8 + 2 * (lane.lane & 3);
            let index = u64::from(block - plan.full) * ELEMENTS + u64::from(t * 256 + r);
            let a = acc[$t as usize][$r as usize];
            // SAFETY: Unique fragment pairs inside a full per-CTA FP32 tile, including padded rows.
            unsafe {
                workspace.add(index as usize).cast::<[f32; 2]>().write([a[0], a[1]]);
                workspace.add((index + 8 * 256) as usize).cast::<[f32; 2]>().write([a[2], a[3]]);
            }
        }
    }; }
    macro_rules! row { ($t:literal) => { store!($t,0); store!($t,1); store!($t,2); store!($t,3);
        store!($t,4); store!($t,5); store!($t,6); store!($t,7); }; }
    row!(0); row!(1); row!(2); row!(3);
    if block < plan.full {
        ptx::sync_all();
        // SAFETY: Existing shared BF16 epilogue follows every fragment store.
        unsafe { output.finish(thread) };
    }
}

/// # Safety
/// Partials are stream-ordered after run; all output pointers meet Matrix's full extents.
#[inline(always)]
pub(super) unsafe fn reduce(input: Input, matrices: [Matrix; 2], sink: (*const f32, Plan)) {
    let (workspace, plan) = sink;
    let [thread, block, ..] = ptx::coordinates();
    let tail = block / 32;
    let index = (block % 32) * 1024 + thread * 4;
    let (matrix, tile) = matrix(input, matrices, plan.full + tail);
    let token = tile % input.m.div_ceil(128) * 128 + index / 256;
    let row = tile / input.m.div_ceil(128) * 256 + index % 256;
    if token >= input.m { return; }
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for part in 0..plan.parts(tail) {
        let offset = u64::from(plan.first(tail) + part) * ELEMENTS + u64::from(index);
        // SAFETY: Four aligned values inside this tail's initialized partial tile.
        let [v0, v1, v2, v3] = unsafe { workspace.add(offset as usize).cast::<[f32; 4]>().read() };
        s0 += v0; s1 += v1; s2 += v2; s3 += v3;
    }
    // SAFETY: token < m; row pair lies in full N256 tile.
    let activation = unsafe { *input.scales.add(token as usize) };
    let offset = u64::from(token) * u64::from(matrix.n) + u64::from(row);
    macro_rules! emit { ($i:literal, $sum:expr) => {{
        // SAFETY: Four columns remain inside the full tile.
        let weight = unsafe { *matrix.scales.add(row as usize + $i) };
        let value = super::scale($sum, activation, f32::from_bits(u32::from(weight) << 16));
        let bits = value.to_bits();
        let bf16 = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
        // SAFETY: Each reduce thread owns four distinct output values.
        unsafe {
            matrix.out.add(offset as usize + $i).write(bf16);
            if !matrix.raw.is_null() { matrix.raw.add(offset as usize + $i).write(value); }
        }
    }}; }
    emit!(0, s0); emit!(1, s1); emit!(2, s2); emit!(3, s3);
}
