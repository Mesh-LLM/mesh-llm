//! Selected logical prompt outputs using exact FP64 softmax over represented V.
//! This is a numerical oracle, not an emulation of MMA or approximate exp2.

use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub rows: usize,
    pub past: usize,
    pub capacity: usize,
}

pub struct Input<'a> {
    pub query_bf16: &'a [u16],
    pub keys_bf16: &'a [u16],
    pub values_fp16: &'a [u16],
}

#[derive(Clone, Copy)]
pub struct Coordinate {
    pub row: usize,
    pub head: usize,
    pub channel: usize,
}

/// Bottom-right causal alignment with 24 Q heads, four KV heads and width 256.
pub fn channel(input: &Input<'_>, shape: Shape, at: Coordinate) -> Result<f64> {
    ensure!(
        (1..=2048).contains(&shape.rows),
        "prompt rows outside 1..=2048"
    );
    ensure!(
        (1..=262_144).contains(&shape.capacity),
        "prompt capacity outside 1..=262144"
    );
    ensure!(
        shape.past <= shape.capacity && shape.rows <= shape.capacity - shape.past,
        "prompt exceeds cache capacity"
    );
    ensure!(
        at.row < shape.rows && at.head < 24 && at.channel < 256,
        "prompt coordinate outside output"
    );
    ensure!(
        input.query_bf16.len() == shape.rows * 6144
            && input.keys_bf16.len() == shape.capacity * 1024
            && input.values_fp16.len() == shape.capacity * 1024,
        "prompt input extent mismatch"
    );
    let query_start = (at.row * 24 + at.head) * 256;
    let mut scores = Vec::with_capacity(shape.past + at.row + 1);
    for token in 0..=shape.past + at.row {
        let key_start = (token * 4 + at.head / 6) * 256;
        let mut dot = 0.0_f64;
        for dimension in 0..256 {
            let query = f64::from(f32::from_bits(
                u32::from(input.query_bf16[query_start + dimension]) << 16,
            ));
            let key = f64::from(f32::from_bits(
                u32::from(input.keys_bf16[key_start + dimension]) << 16,
            ));
            ensure!(query.is_finite() && key.is_finite(), "nonfinite prompt Q/K");
            dot += query * key;
        }
        scores.push(dot * 0.0625);
    }
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut denominator = 0.0_f64;
    let mut numerator = 0.0_f64;
    for (token, score) in scores.into_iter().enumerate() {
        let weight = (score - maximum).exp();
        let value =
            super::fp16_value(input.values_fp16[(token * 4 + at.head / 6) * 256 + at.channel]);
        ensure!(value.is_finite(), "nonfinite prompt V");
        denominator += weight;
        numerator += weight * value;
    }
    Ok(numerator / denominator)
}

pub const SHAPES: &[Shape] = &[
    Shape {
        rows: 1,
        past: 0,
        capacity: 2,
    },
    Shape {
        rows: 9,
        past: 3,
        capacity: 13,
    },
    Shape {
        rows: 63,
        past: 1,
        capacity: 65,
    },
    Shape {
        rows: 64,
        past: 63,
        capacity: 128,
    },
    Shape {
        rows: 65,
        past: 64,
        capacity: 130,
    },
    Shape {
        rows: 129,
        past: 127,
        capacity: 257,
    },
];
