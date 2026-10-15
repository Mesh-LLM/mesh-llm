//! Independent logical signed-G32 oracle, with no device imports or fragment mapping.
//! Scalar FP32 order is diagnostic, not tensor-core bit-identity certification.
#[path = "native_mtp_q8_fc_r64t128/arithmetic.rs"]
mod arithmetic;
#[cfg(test)]
#[path = "native_mtp_q8_fc_r64t128/tests.rs"]
mod tests;

use anyhow::ensure;

pub const N: usize = 5120;
pub const K: usize = 10240;
pub const GROUPS: usize = 320;

pub struct Parent<'a> {
    codes: &'a [u8],
    scales: &'a [u16],
}

impl<'a> Parent<'a> {
    /// Parse full unchanged row-major parent planes. Signed finite scales are valid.
    ///
    /// # Errors
    /// Rejects incomplete planes or nonfinite FP16 scales.
    pub fn new(codes: &'a [u8], scales: &'a [u16]) -> anyhow::Result<Self> {
        ensure!(
            codes.len() == N * K,
            "FC requires full N5120/K10240 code plane"
        );
        ensure!(
            scales.len() == N * GROUPS,
            "FC requires full N5120/G320 scale plane"
        );
        ensure!(
            scales
                .iter()
                .all(|&bits| arithmetic::half(bits).is_finite()),
            "FC scale is nonfinite"
        );
        Ok(Self { codes, scales })
    }
}

pub struct Reference {
    /// Token-major, selected-row order. No GPU comparison tolerance is implied.
    pub scalar_f32: Vec<f32>,
    pub output_bf16: Vec<u16>,
    pub mathematical_f64: Vec<f64>,
    /// FP64 summation diagnostic only, never a candidate admission budget.
    pub mathematical_error_bound: Vec<f64>,
}

/// Compute a unique selected-row subset from the complete parent, for 1..=2048 tokens.
/// Uses 320 ascending groups, 32 ascending scalar FMAs, then one FP32 scale FMA.
/// Also computes a separate FP64 logical dot without GPU packing or split geometry.
///
/// # Errors
/// Rejects invalid rows, incomplete/nonfinite inputs, or nonfinite FP32 results.
pub fn run(parent: &Parent<'_>, input: &[u16], rows: &[usize]) -> anyhow::Result<Reference> {
    ensure!(
        input.len().is_multiple_of(K) && (1..=2048).contains(&(input.len() / K)),
        "FC token extent is invalid"
    );
    ensure!(
        input.iter().all(|&bits| arithmetic::bf16(bits).is_finite()),
        "FC input is nonfinite"
    );
    let mut seen = [false; N];
    ensure!(!rows.is_empty(), "FC selected rows are empty");
    for &row in rows {
        ensure!(row < N && !seen[row], "FC row is absent or repeated");
        seen[row] = true;
    }
    let count = input.len() / K * rows.len();
    let mut result = Reference {
        scalar_f32: Vec::with_capacity(count),
        output_bf16: Vec::with_capacity(count),
        mathematical_f64: Vec::with_capacity(count),
        mathematical_error_bound: Vec::with_capacity(count),
    };
    for token in input.as_chunks::<K>().0 {
        for &row in rows {
            let values = arithmetic::row(
                &parent.codes[row * K..(row + 1) * K],
                &parent.scales[row * GROUPS..(row + 1) * GROUPS],
                token,
            )?;
            result.scalar_f32.push(values.scalar);
            result
                .output_bf16
                .push(arithmetic::round_bf16(values.scalar));
            result.mathematical_f64.push(values.mathematical);
            result.mathematical_error_bound.push(values.bound);
        }
    }
    Ok(result)
}
