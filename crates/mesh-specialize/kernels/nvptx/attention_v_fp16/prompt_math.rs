//! Arithmetic order from the read-only non-pipelined `attention_prompt.rs`.
//! Only names/ownership differ. BF16 QK and FP16 PV use the same shared leaf ops.

use super::{ops, tiles::{Bases, Output}};

#[inline(always)]
pub(super) fn scores(bases: Bases) -> [[f32; 4]; 8] {
    let mut score = [[0.0_f32; 4]; 8];
    let mut query = [[0_u32; 4]; 2];
    let mut key = [[[0_u32; 2]; 8]; 2];
    query[0] = ops::load_matrix_x4(ops::swizzle_address(bases.query, 0, bases.query_chunk, bases.query_row));
    unroll!(PAIR in [0, 2, 4, 6] {
        let words = ops::load_matrix_x4(ops::swizzle_address(
            bases.key + PAIR as u32 * 4096, 0, bases.key_chunk, bases.key_row));
        key[0][PAIR] = [words[0], words[1]];
        key[0][PAIR + 1] = [words[2], words[3]];
    });
    unroll!(STEP in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
        if STEP + 1 < 16 {
            let column = ((STEP + 1) << 5) as u32;
            query[(STEP & 1) ^ 1] = ops::load_matrix_x4(ops::swizzle_address(
                bases.query, column, bases.query_chunk, bases.query_row));
            unroll!(PAIR in [0, 2, 4, 6] {
                let words = ops::load_matrix_x4(ops::swizzle_address(
                    bases.key + PAIR as u32 * 4096, column, bases.key_chunk, bases.key_row));
                key[(STEP & 1) ^ 1][PAIR] = [words[0], words[1]];
                key[(STEP & 1) ^ 1][PAIR + 1] = [words[2], words[3]];
            });
        }
        unroll!(TILE in [0, 1, 2, 3, 4, 5, 6, 7] {
            ops::mma_bf16(&mut score[TILE], query[STEP & 1], key[STEP & 1][TILE][0], key[STEP & 1][TILE][1]);
        });
    });
    score
}

#[derive(Clone, Copy)]
pub(super) struct TileRows {
    pub(super) rows: u32,
    pub(super) query_row: u32,
    pub(super) query_abs: [u32; 2],
    pub(super) key_start: u32,
    pub(super) lane_in_quad: u32,
    pub(super) full: bool,
}

pub(super) struct Running {
    pub(super) maximum: [f32; 2],
    pub(super) sum: [f32; 2],
    pub(super) accumulator: [[f32; 4]; 32],
}

#[inline(always)]
fn masked(score: f32, valid: bool, key: u32, query_abs: u32) -> f32 {
    if valid && key <= query_abs { score } else { f32::NEG_INFINITY }
}

#[inline(always)]
fn probability(score: f32, scaled: (f32, f32), full: bool) -> f32 {
    if full || score > f32::NEG_INFINITY {
        ops::exp2(ops::fma(score, scaled.0, -scaled.1))
    } else {
        0.0
    }
}

impl Running {
    #[inline(always)]
    pub(super) fn softmax(&mut self, score: &mut [[f32; 4]; 8], tile: (TileRows, f32)) -> [[u32; 4]; 4] {
        let (tile, scale_l2) = tile;
        let valid0 = tile.query_row < tile.rows;
        let valid1 = tile.query_row + 8 < tile.rows;
        let mut block_max0 = f32::NEG_INFINITY;
        let mut block_max1 = f32::NEG_INFINITY;
        unroll!(TILE in [0, 1, 2, 3, 4, 5, 6, 7] {
            if !tile.full {
                let key0 = tile.key_start + TILE as u32 * 8 + 2 * tile.lane_in_quad;
                let key1 = key0 + 1;
                score[TILE][0] = masked(score[TILE][0], valid0, key0, tile.query_abs[0]);
                score[TILE][1] = masked(score[TILE][1], valid0, key1, tile.query_abs[0]);
                score[TILE][2] = masked(score[TILE][2], valid1, key0, tile.query_abs[1]);
                score[TILE][3] = masked(score[TILE][3], valid1, key1, tile.query_abs[1]);
            }
            block_max0 = ops::max(block_max0, ops::max(score[TILE][0], score[TILE][1]));
            block_max1 = ops::max(block_max1, ops::max(score[TILE][2], score[TILE][3]));
        });
        let block_max0 = ops::quad_max(block_max0);
        let block_max1 = ops::quad_max(block_max1);
        let next0 = ops::max(self.maximum[0], block_max0);
        let next1 = ops::max(self.maximum[1], block_max1);
        let scaled0 = next0 * scale_l2;
        let scaled1 = next1 * scale_l2;
        let alpha0 = ops::exp2(ops::fma(self.maximum[0], scale_l2, -scaled0));
        let alpha1 = ops::exp2(ops::fma(self.maximum[1], scale_l2, -scaled1));
        let mut block_sum0 = 0.0_f32;
        let mut block_sum1 = 0.0_f32;
        let mut probability_words = [[0_u32; 4]; 4];
        unroll!(TILE in [0, 1, 2, 3, 4, 5, 6, 7] {
            let p00 = probability(score[TILE][0], (scale_l2, scaled0), tile.full);
            let p01 = probability(score[TILE][1], (scale_l2, scaled0), tile.full);
            let p10 = probability(score[TILE][2], (scale_l2, scaled1), tile.full);
            let p11 = probability(score[TILE][3], (scale_l2, scaled1), tile.full);
            block_sum0 += p00 + p01;
            block_sum1 += p10 + p11;
            probability_words[TILE >> 1][(TILE & 1) * 2] = ops::pack_f16x2(p00, p01);
            probability_words[TILE >> 1][(TILE & 1) * 2 + 1] = ops::pack_f16x2(p10, p11);
        });
        self.sum[0] = ops::fma(self.sum[0], alpha0, block_sum0);
        self.sum[1] = ops::fma(self.sum[1], alpha1, block_sum1);
        self.maximum[0] = next0;
        self.maximum[1] = next1;
        unroll!(TILE in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] {
            self.accumulator[TILE][0] *= alpha0;
            self.accumulator[TILE][1] *= alpha0;
            self.accumulator[TILE][2] *= alpha1;
            self.accumulator[TILE][3] *= alpha1;
        });
        probability_words
    }

    #[inline(always)]
    pub(super) fn accumulate_values(&mut self, bases: Bases, probability: &[[u32; 4]; 4]) {
        let mut value = [[0_u32; 4]; 2];
        value[0] = ops::load_matrix_x4_trans(ops::swizzle_address(bases.value, 0, bases.value_chunk, bases.value_row));
        unroll!(STEP in [0, 1, 2, 3] {
            unroll!(TILE in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
                if STEP * 16 + TILE + 1 < 64 {
                    let next_row = ((STEP * 16 + TILE + 1) / 16) as u32;
                    let column = ((((STEP * 16 + TILE + 1) % 16) * 2) << 4) as u32;
                    value[(TILE & 1) ^ 1] = ops::load_matrix_x4_trans(ops::swizzle_address(
                        bases.value + next_row * 8192, column, bases.value_chunk, bases.value_row));
                }
                ops::mma_f16(&mut self.accumulator[TILE * 2], probability[STEP], value[TILE & 1][0], value[TILE & 1][1]);
                ops::mma_f16(&mut self.accumulator[TILE * 2 + 1], probability[STEP], value[TILE & 1][2], value[TILE & 1][3]);
            });
        });
    }

    /// # Safety
    /// Output owns the current CTA's rows/head; each lane owns its two-channel pairs.
    #[inline(always)]
    pub(super) unsafe fn epilogue(&self, output: Output, row_lane: (u32, u32)) {
        let (query_row, lane) = row_lane;
        let sum0 = ops::quad_sum(self.sum[0]);
        let sum1 = ops::quad_sum(self.sum[1]);
        let inverse0 = if sum0 > 0.0 { ops::reciprocal(sum0) } else { 0.0 };
        let inverse1 = if sum1 > 0.0 { ops::reciprocal(sum1) } else { 0.0 };
        unroll!(TILE in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31] {
            let channel = TILE as u32 * 8 + 2 * lane;
            // SAFETY: Both row guards and the lane mapping bound exclusive channel pairs.
            unsafe {
                if query_row < output.rows {
                    output.store((query_row, channel), [self.accumulator[TILE][0] * inverse0, self.accumulator[TILE][1] * inverse0]);
                }
                if query_row + 8 < output.rows {
                    output.store((query_row + 8, channel), [self.accumulator[TILE][2] * inverse1, self.accumulator[TILE][3] * inverse1]);
                }
            }
        });
    }
}
