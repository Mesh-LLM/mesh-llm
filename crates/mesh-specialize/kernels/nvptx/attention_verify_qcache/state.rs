use super::{memory::*, *};

pub(super) struct State<const M: usize> {
    acc: [[f32; 8]; M],
    maximum: [f32; M],
    sum: [f32; M],
}

impl<const M: usize> State<M> {
    #[inline(always)]
    pub(super) fn new() -> Self {
        Self {
            acc: [[0.0; 8]; M],
            maximum: [f32::NEG_INFINITY; M],
            sum: [0.0; M],
        }
    }

    /// Only Q's load address changes; chunk then dimension order remains ascending.
    #[inline(always)]
    pub(super) fn scores(qbuf: u32, local_head: usize, kbuf: u32, lane: usize) -> [f32; M] {
        let mut scores = [0.0_f32; M];
        let row = kbuf + lane as u32 * ROW_BYTES;
        let swizzle = (lane & 7) as u32;
        for chunk in 0..(WIDTH / 8) as u32 {
            let k = unpack(load_shared_v4(row + ((chunk ^ swizzle) << 4)));
            for r in 0..M {
                let address = qbuf + (r * 6 + local_head) as u32 * ROW_BYTES + chunk * 16;
                let q = unpack(load_shared_v4(address));
                for i in 0..8 {
                    scores[r] = ops::fma(q[i], k[i], scores[r]);
                }
            }
        }
        scores
    }

    #[inline(always)]
    pub(super) fn update(
        &mut self,
        input: Inputs,
        position: usize,
        s: [f32; M],
    ) -> ([f32; M], [f32; M]) {
        let mut p = [0.0_f32; M];
        let mut alpha = [1.0_f32; M];
        for r in 0..M {
            let score = if position <= input.past + r {
                s[r] * input.scale
            } else {
                f32::NEG_INFINITY
            };
            let tile_max = warp_max(score);
            if tile_max > f32::NEG_INFINITY {
                let next = self.maximum[r].max(tile_max);
                alpha[r] = if self.maximum[r] == f32::NEG_INFINITY {
                    0.0
                } else {
                    ops::exp2((self.maximum[r] - next) * LOG2_E)
                };
                p[r] = ops::exp2((score - next) * LOG2_E);
                self.sum[r] = self.sum[r] * alpha[r] + p[r];
                self.maximum[r] = next;
            }
        }
        (p, alpha)
    }

    #[inline(always)]
    pub(super) fn accumulate(
        &mut self,
        vbuf: u32,
        lane: usize,
        count: usize,
        p: &[f32; M],
        alpha: &[f32; M],
    ) {
        for r in 0..M {
            for i in 0..8 {
                self.acc[r][i] *= alpha[r];
            }
        }
        for key in 0..count {
            let v = unpack(load_shared_v4(
                vbuf + key as u32 * ROW_BYTES + lane as u32 * 16,
            ));
            for r in 0..M {
                let weight = shuffle_index(p[r], key as u32);
                for i in 0..8 {
                    self.acc[r][i] = ops::fma(weight, v[i], self.acc[r][i]);
                }
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn store(&self, input: Inputs, qhead: usize, split: usize, lane: usize) {
        for row in 0..M {
            let offset = ((row * 24 + qhead) * input.slots + split) * STRIDE;
            let sum = math::warp_sum(self.sum[row]);
            // SAFETY: One warp owns this head/slot; lane0 owns metadata, lanes own channels.
            unsafe {
                if lane == 0 {
                    input.partial.add(offset).write(self.maximum[row]);
                    input.partial.add(offset + 1).write(sum);
                }
                for i in 0..8 {
                    input
                        .partial
                        .add(offset + 2 + lane * 8 + i)
                        .write(self.acc[row][i]);
                }
            }
        }
    }
}
