//! Logical FP64-dot oracle, not an emulation of the device reduction.
use anyhow::{Result, ensure};

#[path = "fp8_mlp_verify_fused/projection.rs"]
mod projection;
#[cfg(test)]
#[path = "fp8_mlp_verify_fused/tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
}

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u16],
}

pub struct Inputs<'a> {
    pub shape: Shape,
    pub input: &'a [u16],
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
}

#[derive(Debug)]
pub struct Output {
    pub gate: Vec<u16>,
    pub up: Vec<u16>,
    pub gate_scaled: Vec<f32>,
    pub up_scaled: Vec<f32>,
    pub activation: crate::mlp_activation_reference::Activation,
}

/// FP64 logical dot -> FP32 RNE -> represented BF16 scale multiply in FP32
/// -> BF16 RNE gate/up -> independent stable FP64 logistic -> FP32 -> BF16
/// activated -> FP32 multiply with rounded up -> BF16 RNE product.
/// General FP32 device-dot errors and quality budgets remain unspecified.
pub fn run(inputs: &Inputs<'_>) -> Result<Output> {
    validate(inputs)?;
    let (gate_scaled, gate) = projection::run(inputs, inputs.gate)?;
    let (up_scaled, up) = projection::run(inputs, inputs.up)?;
    let activation = crate::mlp_activation_reference::run(&gate, &up)?;
    Ok(Output {
        gate,
        up,
        gate_scaled,
        up_scaled,
        activation,
    })
}

fn validate(inputs: &Inputs<'_>) -> Result<()> {
    let Shape { rows, n, k } = inputs.shape;
    ensure!((2..=5).contains(&rows), "rows must be 2..=5");
    ensure!((1..=32768).contains(&n), "N must be 1..=32768");
    ensure!(
        (256..=32768).contains(&k) && k.is_multiple_of(256),
        "invalid K"
    );
    ensure!(inputs.input.len() == rows * k, "input extent mismatch");
    ensure!(
        inputs
            .input
            .iter()
            .all(|&bits| projection::bf16(bits).is_some()),
        "nonfinite input"
    );
    for matrix in [inputs.gate, inputs.up] {
        ensure!(
            matrix.codes.len() == n * k && matrix.scales.len() == n,
            "matrix extent mismatch"
        );
        ensure!(
            matrix
                .codes
                .iter()
                .all(|&code| projection::e4m3(code).is_some()),
            "nonfinite code"
        );
        ensure!(
            matrix
                .scales
                .iter()
                .all(|&bits| projection::bf16(bits).is_some()),
            "nonfinite scale"
        );
    }
    Ok(())
}
