use super::{Inputs, Matrix};
use crate::entry_reference::{bf16_to_f32, round_bf16};
use anyhow::{Result, anyhow, ensure};

/// Decode logical sign, exponent, and fraction, including signed subnormal zero.
pub(super) fn bf16(bits: u16) -> Option<f64> {
    let exponent = (bits >> 7) & 255;
    let fraction = bits & 127;
    if exponent == 255 {
        return None;
    }
    let magnitude = if exponent == 0 {
        f64::from(fraction) * 2.0_f64.powi(-133)
    } else {
        f64::from(128 + fraction) * 2.0_f64.powi(i32::from(exponent) - 134)
    };
    Some(if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

pub(super) fn e4m3(code: u8) -> Option<f64> {
    let magnitude = code & 127;
    if magnitude == 127 {
        return None;
    }
    let exponent = magnitude >> 3;
    let fraction = magnitude & 7;
    let value = if exponent == 0 {
        f64::from(fraction) / 512.0
    } else {
        f64::from(8 + fraction) * 2.0_f64.powi(i32::from(exponent) - 10)
    };
    Some(if code & 128 == 0 { value } else { -value })
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "FP64 to FP32 is the explicit oracle dot rounding boundary"
)]
pub(super) fn run(inputs: &Inputs<'_>, matrix: Matrix<'_>) -> Result<(Vec<f32>, Vec<u16>)> {
    let shape = inputs.shape;
    let mut scaled = Vec::with_capacity(shape.rows * shape.n);
    let mut rounded = Vec::with_capacity(shape.rows * shape.n);
    for token in inputs.input.chunks_exact(shape.k) {
        for (codes, &scale) in matrix.codes.chunks_exact(shape.k).zip(matrix.scales) {
            let mut dot = 0.0_f64;
            for (&input, &code) in token.iter().zip(codes) {
                dot += bf16(input).ok_or_else(|| anyhow!("nonfinite input"))?
                    * e4m3(code).ok_or_else(|| anyhow!("nonfinite code"))?;
            }
            let value = (dot as f32) * bf16_to_f32(scale);
            ensure!(value.is_finite(), "projection overflows FP32");
            let bits = round_bf16(value);
            ensure!(bf16_to_f32(bits).is_finite(), "projection overflows BF16");
            scaled.push(value);
            rounded.push(bits);
        }
    }
    Ok((scaled, rounded))
}
