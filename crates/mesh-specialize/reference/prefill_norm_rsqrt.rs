//! Independent f64-sum oracle and BF16 observation contract for the rsqrt trial.
//! Never emulates the device reduction or approximates the hardware rsqrt.
use crate::entry_reference::{bf16_to_f32, round_bf16};
use anyhow::{Result, ensure};

pub(crate) const WIDTH: usize = 5120;
pub(crate) const EPSILON: f32 = 1e-6;
pub(crate) const ROWS: [usize; 7] = [1, 5, 9, 127, 128, 129, 2048];

#[derive(Clone, Copy, Debug)]
pub(crate) enum Fixture {
    Zero,
    Large,
    Cancellation,
}

pub(crate) struct Inputs {
    pub(crate) residual: Vec<u16>,
    pub(crate) branch: Vec<u16>,
    pub(crate) weight: Vec<u16>,
}

pub(crate) fn fixture(rows: usize, kind: Fixture) -> Inputs {
    let residual: Vec<_> = (0..rows * WIDTH)
        .map(|i| {
            round_bf16(match kind {
                Fixture::Zero => {
                    if i % 2 == 0 {
                        0.0
                    } else {
                        -0.0
                    }
                }
                Fixture::Large => {
                    if i % 2 == 0 {
                        65536.0
                    } else {
                        -32768.0
                    }
                }
                Fixture::Cancellation => ((i % 31) as f32 - 15.0) / 8.0,
            })
        })
        .collect();
    let branch = residual
        .iter()
        .enumerate()
        .map(|(i, &x)| match kind {
            Fixture::Zero => x,
            Fixture::Large => round_bf16(256.0),
            Fixture::Cancellation => match i % 3 {
                0 => x ^ 0x8000,
                1 => round_bf16(1.0 / 256.0),
                _ => round_bf16(0.75),
            },
        })
        .collect();
    let weight = (0..WIDTH)
        .map(|i| {
            round_bf16(match i % 5 {
                0 => -1.0,
                1 => 0.0,
                2 => -2.0,
                3 => 16.0,
                _ => -0.5,
            })
        })
        .collect();
    Inputs {
        residual,
        branch,
        weight,
    }
}

pub(crate) fn oracle(
    input: &Inputs,
    rows: usize,
    residual: bool,
) -> Result<crate::entry_reference::EntryReference> {
    if residual {
        let value = crate::residual_norm_reference::run(
            &input.residual,
            &input.branch,
            &input.weight,
            rows,
            WIDTH,
            EPSILON,
        )?;
        Ok(crate::entry_reference::EntryReference {
            residual: value.residual,
            normalized: value.normalized,
            unrounded: value.unrounded,
        })
    } else {
        let ids: Vec<_> = (0..rows).map(u32::try_from).collect::<Result<_, _>>()?;
        crate::entry_reference::embedding_norm(
            &bytes(&input.residual),
            &ids,
            &bytes(&input.weight),
            WIDTH,
            EPSILON,
        )
    }
}

pub(crate) fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The entries do not expose FP32 output. Require a BF16 result reachable by
/// rounding a value within the established 2e-6 + 2e-6*abs(reference) FP32 bound,
/// and at most one BF16 ULP, as in cuda/embedding_norm.rs. This does not certify
/// the unobservable actual FP32 intermediate. No enlarged dequantized tolerance.
pub(crate) fn normalized_passes(actual: u16, reference: f32) -> bool {
    let value = bf16_to_f32(actual);
    if !value.is_finite() || !reference.is_finite() {
        return false;
    }
    let expected = round_bf16(reference);
    if actual == expected {
        return true;
    }
    if (actual ^ expected) & 0x8000 != 0 || actual.abs_diff(expected) > 1 {
        return false;
    }
    // Adjacent BF16 rounding cells meet at this midpoint, including negative values.
    let boundary = (f64::from(value) + f64::from(bf16_to_f32(expected))) * 0.5;
    (f64::from(reference) - boundary).abs() <= 2e-6 + 2e-6 * f64::from(reference).abs()
}

pub(crate) fn check(actual: &[u16], expected: &[f32]) -> Result<()> {
    ensure!(actual.len() == expected.len(), "normalized extent mismatch");
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        ensure!(
            normalized_passes(actual, expected),
            "rsqrt BF16 oracle mismatch at {i}: {actual:#06x} vs {expected}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_oracles_cover_requested_rows_and_extreme_inputs() {
        for rows in ROWS {
            for kind in [Fixture::Zero, Fixture::Large, Fixture::Cancellation] {
                let input = fixture(rows, kind);
                for residual in [false, true] {
                    let expected = oracle(&input, rows, residual).unwrap();
                    check(&expected.normalized, &expected.unrounded).unwrap();
                    if residual {
                        for ((&a, &b), &sum) in input
                            .residual
                            .iter()
                            .zip(&input.branch)
                            .zip(&expected.residual)
                        {
                            assert_eq!(sum, round_bf16(bf16_to_f32(a) + bf16_to_f32(b)));
                        }
                    } else {
                        assert_eq!(expected.residual, input.residual);
                    }
                }
            }
        }
    }

    #[test]
    fn comparison_rejects_one_ulp_away_from_boundary_and_nonfinite() {
        assert!(normalized_passes(0x3f80, 1.0));
        assert!(!normalized_passes(0x3f81, 1.0));
        assert!(normalized_passes(0x3f81, f32::from_bits(0x3f80_8000)));
        assert!(!normalized_passes(0x3f82, f32::from_bits(0x3f80_8000)));
        assert!(!normalized_passes(0x7fc0, 1.0));
        assert!(!normalized_passes(0x8000, 0.0));
        assert!(check(&[], &[1.0]).is_err());
    }

    #[test]
    fn cancellation_rounds_residual_before_independent_normalization() {
        let mut input = fixture(1, Fixture::Zero);
        input.residual.fill(round_bf16(1.0));
        input.branch.fill(round_bf16(1.0 / 256.0));
        input.weight.fill(0);
        let expected = oracle(&input, 1, true).unwrap();
        // Exact BF16 halfway addition rounds back to one. Using the unrounded
        // sum in the denominator would change this independently computed value.
        let value = 1.0 / (1.0_f32 + EPSILON).sqrt();
        assert!(expected.residual.iter().all(|&x| x == 0x3f80));
        assert!(
            expected
                .unrounded
                .iter()
                .all(|&x| x.to_bits() == value.to_bits())
        );
    }
}
