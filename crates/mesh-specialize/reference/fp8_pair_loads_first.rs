use anyhow::{Result, ensure};

#[path = "fp8_pair_loads_first/arithmetic.rs"]
mod arithmetic;
#[cfg(test)]
#[path = "fp8_pair_loads_first/tests.rs"]
mod tests;

/// One independent row-major matrix; scale count determines N.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub weights: &'a [u8],
    pub scales: &'a [u16],
}

#[derive(Debug)]
pub struct Projection {
    pub unrounded_fp32: Vec<f32>,
    pub output_bf16: Vec<u16>,
    pub oracle_fp64: Vec<f64>,
}

/// Independently emulate baseline FP32 chains and shuffle order, plus an FP64 dot.
///
/// No device helper or candidate source is used. Both raw outputs are always
/// returned for qualification; the kernel may independently omit either raw store.
pub fn run(input_bf16: &[u16], matrices: [Matrix<'_>; 2]) -> Result<[Projection; 2]> {
    let width = input_bf16.len();
    ensure!(
        width > 0 && width.is_multiple_of(256),
        "K must be a nonzero multiple of 256"
    );
    ensure!(
        input_bf16
            .iter()
            .all(|&bits| arithmetic::bf16(bits).is_finite()),
        "activations must be finite BF16"
    );
    let input: Vec<f32> = input_bf16
        .iter()
        .map(|&bits| arithmetic::bf16(bits))
        .collect();
    let [first, second] = matrices;
    Ok([projection(&input, first)?, projection(&input, second)?])
}

fn projection(input: &[f32], matrix: Matrix<'_>) -> Result<Projection> {
    let width = input.len();
    ensure!(!matrix.scales.is_empty(), "N must be nonzero");
    ensure!(
        matrix.scales.len().checked_mul(width) == Some(matrix.weights.len()),
        "weight extent must equal N*K"
    );
    ensure!(
        matrix
            .scales
            .iter()
            .all(|&bits| arithmetic::bf16(bits).is_finite()),
        "scales must be finite BF16"
    );
    ensure!(
        matrix.weights.iter().all(|code| code & 0x7f != 0x7f),
        "weights must be finite E4M3FN"
    );
    let mut result = Projection {
        unrounded_fp32: Vec::with_capacity(matrix.scales.len()),
        output_bf16: Vec::with_capacity(matrix.scales.len()),
        oracle_fp64: Vec::with_capacity(matrix.scales.len()),
    };
    for (codes, &scale) in matrix.weights.chunks_exact(width).zip(matrix.scales) {
        let weights: Vec<f32> = codes.iter().map(|&code| arithmetic::e4m3(code)).collect();
        let scaled = arithmetic::scheduled_dot(input, &weights) * arithmetic::bf16(scale);
        result.unrounded_fp32.push(scaled);
        result.output_bf16.push(arithmetic::round_bf16(scaled));
        let ideal: f64 = input
            .iter()
            .zip(&weights)
            .map(|(&activation, &weight)| f64::from(activation) * f64::from(weight))
            .sum();
        result
            .oracle_fp64
            .push(ideal * f64::from(arithmetic::bf16(scale)));
    }
    Ok(result)
}
