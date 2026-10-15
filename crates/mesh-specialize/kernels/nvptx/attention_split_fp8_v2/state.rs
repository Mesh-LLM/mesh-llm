//! Lane-per-key QK, tile softmax, and channel-owned PV.
use super::{Inputs, STRIDE, WIDTH, math, ops, staging};
use core::arch::asm;

#[repr(align(16))]
struct Aligned([u32; 4]);

#[inline(always)]
fn shuffle(value: f32, source: u32) -> f32 {
    let other: f32;
    // SAFETY: All lanes execute with a warp-uniform source in 0..32.
    unsafe {
        asm!("shfl.sync.idx.b32 {other}, {value}, {source}, 31, -1;",
            other=out(reg32)other, value=in(reg32)value, source=in(reg32)source,
            options(nomem, nostack));
    }
    other
}

#[inline(always)]
fn warp_max(mut value: f32) -> f32 {
    let mut mask = 16;
    while mask != 0 {
        let other: f32;
        // SAFETY: Full warp participates in every butterfly step.
        unsafe {
            asm!("shfl.sync.bfly.b32 {other}, {value}, {mask}, 31, -1;",
                other=out(reg32)other, value=in(reg32)value, mask=in(reg32)mask,
                options(nomem, nostack));
        }
        value = ops::max(value, other);
        mask >>= 1;
    }
    value
}

pub(super) struct State<const M: usize> {
    acc: [[f32; 8]; M],
    maximum: [f32; M],
    sum: [f32; M],
}

impl<const M: usize> State<M> {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self { acc: [[0.0; 8]; M], maximum: [f32::NEG_INFINITY; M], sum: [0.0; M] }
    }

    #[inline(always)]
    pub(super) unsafe fn scores(input: Inputs, qhead: usize, kbuf: u32, lane: usize) -> [f32; M] {
        let mut scores = [0.0; M];
        for chunk in 0..WIDTH / 8 {
            let key = staging::load(kbuf + lane as u32 * 512 + ((chunk ^ (lane & 7)) * 16) as u32);
            for row in 0..M {
                let index = (row * 24 + qhead) * WIDTH + chunk * 8;
                // SAFETY: Admitted Q is aligned and row/head/channel lie inside its extent.
                let query = staging::unpack(unsafe { input.q.add(index).cast::<Aligned>().read().0 });
                for channel in 0..8 {
                    scores[row] = ops::fma(query[channel], key[channel], scores[row]);
                }
            }
        }
        scores
    }

    #[inline(always)]
    pub(super) fn update(&mut self, input: Inputs, position: usize, scores: [f32; M]) -> ([f32; M], [f32; M]) {
        let mut probability = [0.0; M];
        let mut alpha = [1.0; M];
        for row in 0..M {
            let score = if position <= input.past + row { scores[row] * input.scale } else { f32::NEG_INFINITY };
            let maximum = warp_max(score);
            if maximum > f32::NEG_INFINITY {
                let next = self.maximum[row].max(maximum);
                alpha[row] = if self.maximum[row] == f32::NEG_INFINITY { 0.0 }
                    else { ops::exp2((self.maximum[row] - next) * core::f32::consts::LOG2_E) };
                probability[row] = ops::exp2((score - next) * core::f32::consts::LOG2_E);
                self.sum[row] = self.sum[row] * alpha[row] + probability[row];
                self.maximum[row] = next;
            }
        }
        (probability, alpha)
    }

    #[inline(always)]
    pub(super) fn accumulate(&mut self, vbuf: u32, lane: usize, count: usize, probability: &[f32; M], alpha: &[f32; M]) {
        for row in 0..M {
            for channel in 0..8 { self.acc[row][channel] *= alpha[row]; }
        }
        for key in 0..count {
            let value = staging::load(vbuf + key as u32 * 512 + lane as u32 * 16);
            for row in 0..M {
                let weight = shuffle(probability[row], key as u32);
                for channel in 0..8 {
                    self.acc[row][channel] = ops::fma(weight, value[channel], self.acc[row][channel]);
                }
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn store(&self, input: Inputs, qhead: usize, split: usize, lane: usize) {
        for row in 0..M {
            let offset = ((row * 24 + qhead) * input.slots + split) * STRIDE;
            let sum = math::warp_sum(self.sum[row]);
            // SAFETY: Warp owns one record; metadata and channel writes are disjoint.
            unsafe {
                if lane == 0 {
                    input.partial.add(offset).write(self.maximum[row]);
                    input.partial.add(offset + 1).write(sum);
                }
                for channel in 0..8 {
                    input.partial.add(offset + 2 + lane * 8 + channel).write(self.acc[row][channel]);
                }
            }
        }
    }
}
