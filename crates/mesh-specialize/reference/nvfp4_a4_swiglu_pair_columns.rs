//! Logical group-16 oracle, not a simulation of tensor-core reduction or ex2.approx.
use anyhow::{Context, Result, ensure};

#[path = "nvfp4_a4_swiglu_pair_columns/arithmetic.rs"]
mod arithmetic;
#[path = "nvfp4_a4_swiglu_pair_columns/scales.rs"]
mod scales;
pub use arithmetic::{bf16_rne, epilogue};
pub use scales::{logical_to_native, native_to_logical};

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
}

pub struct Input<'a> {
    pub shape: [usize; 3],
    pub activation: Matrix<'a>,
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub factor: f32,
}

pub struct Output {
    pub raw: Vec<[f64; 2]>,
    pub absolute: Vec<[f64; 2]>,
    pub scaled: Vec<[f32; 2]>,
    pub product: Vec<f32>,
    pub bf16: Vec<u16>,
}

/// Validate exact planes, decode native weight scales, then sum logical products.
pub fn run(input: &Input<'_>) -> Result<Output> {
    let [rows, channels, width] = input.shape;
    ensure!(
        rows > 0 && channels > 0 && channels.is_multiple_of(64),
        "invalid M/N"
    );
    ensure!(width >= 384 && width.is_multiple_of(256), "invalid K");
    ensure!(
        input.factor.is_finite() && input.factor > 0.0,
        "invalid factor"
    );
    let output_count = rows
        .checked_mul(channels)
        .context("output extent overflow")?;
    for (matrix, count) in [
        (input.activation, rows),
        (input.gate, channels),
        (input.up, channels),
    ] {
        let bytes = count
            .checked_mul(width / 2)
            .context("code extent overflow")?;
        ensure!(matrix.codes.len() == bytes, "wrong code extent");
        ensure!(
            matrix.scales.iter().all(|&code| code <= 126),
            "invalid UE4M3 scale"
        );
    }
    let activation_scales = rows
        .checked_mul(width / 16)
        .context("scale extent overflow")?;
    ensure!(
        input.activation.scales.len() == activation_scales,
        "wrong activation scale extent"
    );
    let gate_scales = native_to_logical([channels, width], input.gate.scales)?;
    let up_scales = native_to_logical([channels, width], input.up.scales)?;
    let mut output = Output {
        raw: Vec::with_capacity(output_count),
        absolute: Vec::with_capacity(output_count),
        scaled: Vec::with_capacity(output_count),
        product: Vec::with_capacity(output_count),
        bf16: Vec::with_capacity(output_count),
    };
    for row in 0..rows {
        let activation = Matrix {
            codes: &input.activation.codes[row * width / 2..(row + 1) * width / 2],
            scales: &input.activation.scales[row * width / 16..(row + 1) * width / 16],
        };
        for channel in 0..channels {
            let branches = [
                (input.gate.codes, &gate_scales),
                (input.up.codes, &up_scales),
            ];
            let dots = branches.map(|(codes, scales)| {
                arithmetic::dot(
                    activation,
                    Matrix {
                        codes: &codes[channel * width / 2..(channel + 1) * width / 2],
                        scales: &scales[channel * width / 16..(channel + 1) * width / 16],
                    },
                )
            });
            let raw = dots.map(|(sum, _)| sum);
            // The oracle rounds the mathematical dot to FP32, not a GPU MMA simulation.
            let fp32 = raw.map(|sum| sum as f32);
            let (scaled, product, bf16) = epilogue(fp32, input.factor);
            output.raw.push(raw);
            output.absolute.push(dots.map(|(_, absolute)| absolute));
            output.scaled.push(scaled);
            output.product.push(product);
            output.bf16.push(bf16);
        }
    }
    Ok(output)
}

#[cfg(test)]
#[path = "nvfp4_a4_swiglu_pair_columns/tests.rs"]
mod tests;
