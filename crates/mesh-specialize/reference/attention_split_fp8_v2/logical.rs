//! Complete logical dot and normalized FP64 value sum, with no split schedule.
use super::{Attention, Shape, Staged};
use crate::entry_reference::{bf16_to_f32, round_bf16};
use anyhow::{Result, ensure};

pub(super) fn run(query: &[u16], staged: &Staged, shape: Shape) -> Result<Attention> {
    let mut result = Attention {
        output: Vec::with_capacity(query.len()),
        unrounded: Vec::with_capacity(query.len()),
        value_bounds: Vec::with_capacity(query.len()),
    };
    for row in 0..shape.rows {
        for head in 0..24 {
            let count = shape.past + row + 1;
            let mut scores = Vec::with_capacity(count);
            for token in 0..count {
                let mut dot = 0.0_f64;
                for channel in 0..256 {
                    let q = bf16_to_f32(query[(row * 24 + head) * 256 + channel]);
                    let k = bf16_to_f32(staged.k[(token * 4 + head / 6) * 256 + channel]);
                    dot += f64::from(q) * f64::from(k);
                }
                let score = dot * f64::from(shape.scale);
                ensure!(score.is_finite(), "nonfinite logical score");
                scores.push(score);
            }
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - maximum).exp()).collect();
            let sum: f64 = weights.iter().sum();
            for channel in 0..256 {
                let mut value = 0.0_f64;
                let mut bound = 0.0_f32;
                for (token, weight) in weights.iter().enumerate() {
                    let source = bf16_to_f32(staged.v[(token * 4 + head / 6) * 256 + channel]);
                    value += weight / sum * f64::from(source);
                    bound = bound.max(source.abs());
                }
                let raw = value as f32;
                ensure!(raw.is_finite(), "nonfinite logical output");
                result.unrounded.push(raw);
                result.output.push(round_bf16(raw));
                result.value_bounds.push(bound);
            }
        }
    }
    Ok(result)
}
