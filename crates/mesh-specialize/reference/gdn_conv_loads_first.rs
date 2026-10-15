//! Independent CPU schedule/history oracle, not an emulator of ex2.approx.

#[path = "gdn_conv_loads_first/arithmetic.rs"]
mod arithmetic;
#[cfg(test)]
#[path = "gdn_conv_loads_first/tests.rs"]
mod tests;

use anyhow::{Result, ensure};
use arithmetic::{bf16, decode, projection, silu};

pub struct Matrix<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u16],
}

pub struct Inputs<'a> {
    pub input: &'a [u16],
    pub qkv: Matrix<'a>,
    pub z: Matrix<'a>,
    pub taps: &'a [u16],
    pub history: &'a [u16],
}

pub struct Output {
    pub projected: Vec<f32>,
    pub convolution: Vec<f32>,
    pub qkv: Vec<u16>,
    pub z: Vec<u16>,
    pub history: Vec<u16>,
}

/// Models RN FP32 chains, reduction, scaling, convolution and RNE history.
/// CPU exp2 supplies a logical FP32 SiLU comparison, not bit-exact GPU ex2.
pub fn run(inputs: &Inputs<'_>) -> Result<Output> {
    let n = inputs.qkv.scales.len();
    let k = inputs.input.len();
    let z_rows = inputs.z.scales.len();
    ensure!(
        n > 0 && n.is_multiple_of(2),
        "QKV rows must be positive and even"
    );
    ensure!(z_rows > 0, "Z rows must be positive");
    ensure!(
        k > 0 && k.is_multiple_of(256),
        "K must be positive and divisible by 256"
    );
    let total = n
        .checked_add(z_rows)
        .ok_or_else(|| anyhow::anyhow!("row count overflow"))?;
    ensure!(
        u32::try_from(total).is_ok() && u32::try_from(k).is_ok(),
        "dimensions exceed ABI"
    );
    validate_matrix(&inputs.qkv, k)?;
    validate_matrix(&inputs.z, k)?;
    ensure!(
        n.checked_mul(4) == Some(inputs.taps.len()),
        "tap extent mismatch"
    );
    ensure!(
        n.checked_mul(3) == Some(inputs.history.len()),
        "history extent mismatch"
    );
    ensure!(
        inputs
            .input
            .iter()
            .chain(inputs.taps)
            .chain(inputs.history)
            .all(|&bits| decode(bits).is_finite()),
        "nonfinite BF16 input"
    );
    let projected = project(inputs.input, &inputs.qkv);
    let z = project(inputs.input, &inputs.z)
        .into_iter()
        .map(bf16)
        .collect();
    let mut convolution = Vec::with_capacity(n);
    let mut qkv = Vec::with_capacity(n);
    let mut history = inputs.history.split_at(n).1.to_vec();
    for (row, &value) in projected.iter().enumerate() {
        let mut conv = 0.0_f32;
        for tap in 0..3 {
            conv = decode(inputs.taps[tap * n + row])
                .mul_add(decode(inputs.history[tap * n + row]), conv);
        }
        conv = decode(inputs.taps[3 * n + row]).mul_add(value, conv);
        convolution.push(conv);
        qkv.push(bf16(silu(conv)));
        history.push(bf16(value));
    }
    Ok(Output {
        projected,
        convolution,
        qkv,
        z,
        history,
    })
}

fn validate_matrix(matrix: &Matrix<'_>, k: usize) -> Result<()> {
    ensure!(
        matrix.scales.len().checked_mul(k) == Some(matrix.codes.len()),
        "matrix extent mismatch"
    );
    ensure!(
        matrix.codes.iter().all(|code| code & 0x7f != 0x7f),
        "nonfinite E4M3FN weight"
    );
    ensure!(
        matrix.scales.iter().all(|&bits| decode(bits).is_finite()),
        "nonfinite scale"
    );
    Ok(())
}

fn project(input: &[u16], matrix: &Matrix<'_>) -> Vec<f32> {
    matrix
        .codes
        .chunks_exact(input.len())
        .zip(matrix.scales)
        .map(|(codes, &scale)| projection(input, codes) * decode(scale))
        .collect()
}
