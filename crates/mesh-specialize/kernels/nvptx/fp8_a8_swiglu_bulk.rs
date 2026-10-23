// SPDX-License-Identifier: Apache-2.0
//! 128-token, 256-weight-row SwiGLU using the projection Bulk fragment machinery.
use super::{Lane, t128r256::{compute, load, Acc}};
use crate::nvfp4_a4_swiglu_tma::ptx;
use core::arch::asm;
use crate::fp8_a8_swiglu::epilogue;

const STAGE: u32 = 49_152;
const BARRIERS: u32 = 2 * STAGE;

#[derive(Clone, Copy)]
struct Tile {
    base: u32,
    token: u32,
    channel: u32,
    maps: [*const u8; 3],
}
impl Tile {
    fn full(self, index: u32) -> u32 { self.base + BARRIERS + index * 8 }
    fn empty(self, index: u32) -> u32 { self.full(index) + 16 }
    /// # Safety
    /// Thread zero only, after initialization and the recycled stage's empty wait.
    #[inline(always)]
    unsafe fn issue(self, kt: u32) {
        let barrier = self.full(kt % 2);
        let stage = self.base + (kt % 2) * STAGE;
        ptx::expect_tx(barrier, STAGE);
        // SAFETY: Each destination is an aligned disjoint box in the retired stage.
        unsafe { ptx::load_tile([stage, barrier], self.maps[0], [(kt * 128) as i32, self.token as i32]) };
        for warp_row in 0..4 {
            let destination = stage + 16_384 + warp_row * 8192;
            let channel = (self.channel + warp_row * 32) as i32;
            // SAFETY: Separate [32,128] gate/up boxes create a warp's 64 weight rows.
            unsafe {
                ptx::load_tile([destination, barrier], self.maps[1], [(kt * 128) as i32, channel]);
                ptx::load_tile([destination + 4096, barrier], self.maps[2], [(kt * 128) as i32, channel]);
            }
        }
    }
    /// # Safety
    /// All 256 threads call after barrier initialization with valid tensor maps.
    #[inline(always)]
    unsafe fn accumulate(self, thread: u32, lane: Lane, k: u32) -> Acc {
        if thread == 0 {
            // SAFETY: Both stages are fresh and k contains at least two tiles.
            unsafe { self.issue(0); self.issue(1); }
        }
        ptx::sync_warp();
        let mut acc = [[[0.0; 4]; 8]; 4];
        for kt in 0..k / 128 {
            ptx::wait_barrier(self.full(kt % 2), (kt / 2) & 1);
            let a = self.base + (kt % 2) * STAGE;
            let f0 = load(lane, [a, a + 16_384], 0);
            let f1 = load(lane, [a, a + 16_384], 1);
            compute(&mut acc, &f0);
            let f2 = load(lane, [a, a + 16_384], 2);
            compute(&mut acc, &f1);
            let f3 = load(lane, [a, a + 16_384], 3);
            compute(&mut acc, &f2);
            compute(&mut acc, &f3);
            ptx::sync_warp();
            if lane.lane == 0 { ptx::arrive(self.empty(kt % 2)); }
            if thread == 0 && kt + 2 < k / 128 {
                ptx::wait_barrier(self.empty(kt % 2), (kt / 2) & 1);
                // SAFETY: Every consumer has released the recycled stage.
                unsafe { self.issue(kt + 2) };
            }
            ptx::sync_warp();
        }
        acc
    }
}

/// Fused Bulk SwiGLU with separate row-major gate/up weights gathered per warp.
/// # Safety
/// SM120a; block 256, grid ceil(m/128)*n/128, dynamic shared 99,392 bytes.
/// m=193..2048, n=17408, k=5120. ABI matches the older SwiGLU TMA entry, except
/// activation map box rows=128 and both weight map box rows=32. Inputs are finite,
/// disjoint, and cover their row-major extents; output covers m*n aligned BF16.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn fp8_a8_swiglu_prefill_tma_t128r256(
    _a: *const u8, _gate: *const u8, gs: *const u16,
    _up: *const u8, us: *const u16, scales: *const f32, out: *mut u16,
    m: u32, n: u32, k: u32, ma: *const u8, mg: *const u8, mu: *const u8,
) {
    if !(193..=2048).contains(&m) || n != 17408 || k != 5120 { return; }
    let [thread, block, ..] = ptx::coordinates();
    if block >= m.div_ceil(128) * (n / 128) { return; }
    let tile = Tile { base: (ptx::shared_base() + 1023) & !1023,
        token: block % m.div_ceil(128) * 128,
        channel: block / m.div_ceil(128) * 128, maps: [ma, mg, mu] };
    if thread == 0 {
        for index in 0..2 {
            ptx::init_barrier(tile.full(index), 1);
            ptx::init_barrier(tile.empty(index), 8);
        }
        ptx::fence_barrier_init();
    }
    ptx::sync_all();
    let lane = Lane { lane: thread & 31, token0: thread / 128 * 64, row0: (thread / 32 % 4) * 64 };
    // SAFETY: Uniform block call after barrier initialization with admitted dimensions.
    let acc = unsafe { tile.accumulate(thread, lane, k) };
    ptx::sync_all();
    macro_rules! store {
        ($mt:literal, $mr:literal, $half:literal, $pair:literal) => {{
            let column = lane.row0 / 2 + $mr * 8 + 2 * (lane.lane & 3);
            let token = tile.token + lane.token0 + $mt * 16 + (lane.lane >> 2) + $half * 8;
            if token < m {
                let channel = tile.channel + column + $pair;
                // SAFETY: Fragment mapping gives each in-bounds output exactly one writer.
                unsafe {
                    let weights = [f32::from_bits(u32::from(*gs.add(channel as usize)) << 16),
                        f32::from_bits(u32::from(*us.add(channel as usize)) << 16)];
                    let value = epilogue::swiglu(acc[$mt][$mr][$half * 2 + $pair],
                        acc[$mt][$mr + 4][$half * 2 + $pair], *scales.add(token as usize), weights);
                    let bits: u16;
                    asm!("cvt.rn.bf16.f32 {bits}, {value};", bits = out(reg16) bits, value = in(reg32) value, options(nomem, nostack));
                    out.add((u64::from(token) * u64::from(n) + u64::from(channel)) as usize).write(bits);
                }
            }
        }};
    }
    macro_rules! row {
        ($mt:literal, $mr:literal) => {
            store!($mt, $mr, 0, 0); store!($mt, $mr, 0, 1);
            store!($mt, $mr, 1, 0); store!($mt, $mr, 1, 1);
        };
    }
    macro_rules! token {
        ($mt:literal) => { row!($mt, 0); row!($mt, 1); row!($mt, 2); row!($mt, 3); };
    }
    token!(0); token!(1); token!(2); token!(3);
}
