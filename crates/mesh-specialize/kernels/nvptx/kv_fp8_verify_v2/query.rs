//! Warp-per-row Hadamard query quantization with no CTA barriers.
//!
//! One warp owns a packed query row: lane `l` holds channels `l + 32 r`, so the strides 1..16 of
//! the H256 butterfly are lane shuffles and 32/64/128 are register pairs. The butterfly order, the
//! 1/16 scale, the maximum, the divide and the FP8 conversion are those of the F1b CTA transform,
//! so the codes and scales are bit-identical to it. NInfer: grouped_mma.cuh:189-210.
use super::{unroll, GROUP, Inputs, WARPS, WIDTH, math, ops, rotation};
use core::arch::asm;

#[inline(always)]
fn xor(value: f32, offset: u32) -> f32 {
    let other: f32;
    // SAFETY: All 32 lanes of the warp execute every shuffle with a full mask.
    unsafe {
        asm!("shfl.sync.bfly.b32 {other}, {value}, {offset}, 31, -1;",
        other=out(reg32)other, value=in(reg32)value, offset=in(reg32)offset, options(nomem, nostack));
    }
    other
}

/// Butterfly across lanes at distance `offset` (channel stride 1..=16).
#[inline(always)]
pub(crate) fn lane_stage(v: &mut [f32; 8], offset: u32, lane: u32) {
    let upper = lane & offset != 0;
    unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] {
        let other = xor(v[R], offset);
        v[R] = if upper { other - v[R] } else { v[R] + other };
    });
}

/// Butterfly between registers `r` and `r | B` (channel stride 32 * B).
#[inline(always)]
pub(crate) fn register_stage<const B: usize>(v: &mut [f32; 8]) {
    unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] { if R & B == 0 {
        let (a, b) = (v[R], v[R | B]);
        v[R] = a + b;
        v[R | B] = a - b;
    } });
}

#[inline(always)]
pub(crate) fn warp_max(mut value: f32) -> f32 {
    let mut offset = 16;
    while offset != 0 {
        value = ops::max(value, xor(value, offset));
        offset >>= 1;
    }
    value
}

/// Quantize every packed row of this KV head; rows are strided across the eight warps.
/// `addresses` is `[code plane, scale plane]` in CTA shared memory.
///
/// # Safety
/// Q is the validated BF16 `[rows, 24, 256]` matrix; every thread of the CTA calls this once
/// and the caller publishes the shared planes with a later CTA barrier.
#[inline(always)]
pub(super) unsafe fn prepare(input: Inputs, head: usize, thread: usize, addresses: [u32; 2]) {
    let (warp, lane) = (thread / 32, (thread % 32) as u32);
    for m in (warp..input.rows * GROUP).step_by(WARPS) {
        let row = ((m / GROUP) * 24 + head * GROUP + m % GROUP) * WIDTH;
        let mut v = [0.0_f32; 8];
        unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] {
            // SAFETY: One channel per lane and register inside the validated 256-element row.
            v[R] = unsafe { f32::from_bits(u32::from(input.q.add(row + R * 32 + lane as usize).read()) << 16) };
        });
        lane_stage(&mut v, 1, lane);
        lane_stage(&mut v, 2, lane);
        lane_stage(&mut v, 4, lane);
        lane_stage(&mut v, 8, lane);
        lane_stage(&mut v, 16, lane);
        register_stage::<1>(&mut v);
        register_stage::<2>(&mut v);
        register_stage::<4>(&mut v);
        let mut local = 0.0_f32;
        unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] {
            v[R] *= 0.0625;
            local = ops::max(local, v[R].abs());
        });
        let maximum = warp_max(local);
        let scale = if maximum == 0.0 { 1.0 } else { math::divide(maximum, 448.0) };
        if lane == 0 {
            rotation::store(addresses[1] + m as u32 * 4, scale.to_bits());
        }
        unroll!(R in [0, 1, 2, 3, 4, 5, 6, 7] {
            let code = rotation::quantize(math::divide(v[R], scale));
            rotation::store_byte(addresses[0] + (m * WIDTH + R * 32) as u32 + lane, code);
        });
    }
}
