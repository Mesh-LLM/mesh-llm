//! Independent logical oracle. No device source or projected BF16 input is reused.
use crate::entry_reference::{bf16_to_f32, round_bf16};
use anyhow::{Result, ensure};

pub(crate) struct Reference {
    pub convolution: Vec<f32>,
    pub wide: Vec<f64>,
    pub absolute_sums: Vec<f64>,
    pub activated: Vec<f32>,
    pub record: Vec<u16>,
    pub history: Vec<u16>,
}

/// Explicit FP32 FMA accumulation and separate FP64 dot-product evidence.
pub(crate) fn run(
    input: &[f32],
    weights: &[u16],
    history: &[u16],
    rows: usize,
    channels: usize,
) -> Result<Reference> {
    ensure!(
        (2..=3).contains(&rows) && (1..=32768).contains(&channels),
        "invalid FP32-window shape"
    );
    ensure!(
        input.len() == rows * channels
            && weights.len() == 4 * channels
            && history.len() == 3 * channels,
        "FP32-window extent mismatch"
    );
    ensure!(
        input.iter().all(|v| v.is_finite())
            && weights
                .iter()
                .chain(history)
                .all(|&v| bf16_to_f32(v).is_finite()),
        "FP32-window inputs must be finite"
    );
    let mut result = Reference {
        convolution: Vec::with_capacity(input.len()),
        wide: Vec::with_capacity(input.len()),
        absolute_sums: Vec::with_capacity(input.len()),
        activated: Vec::with_capacity(input.len()),
        record: input.iter().copied().map(round_bf16).collect(),
        history: Vec::with_capacity(history.len()),
    };
    let source = |time: usize, channel: usize| {
        if time < 3 {
            bf16_to_f32(history[time * channels + channel])
        } else {
            input[(time - 3) * channels + channel]
        }
    };
    for row in 0..rows {
        for channel in 0..channels {
            let (mut sum, mut wide, mut absolute) = (0.0_f32, 0.0_f64, 0.0_f64);
            for tap in 0..4 {
                let x = source(row + tap, channel);
                let w = bf16_to_f32(weights[tap * channels + channel]);
                sum = x.mul_add(w, sum);
                let product = f64::from(x) * f64::from(w);
                wide += product;
                absolute += product.abs();
            }
            ensure!(
                sum.is_finite() && wide.is_finite(),
                "FP32-window accumulation overflow"
            );
            result.convolution.push(sum);
            result.wide.push(wide);
            result.absolute_sums.push(absolute);
            result
                .activated
                .push(crate::causal_conv4_reference::silu(sum));
        }
    }
    for time in rows..rows + 3 {
        for channel in 0..channels {
            result.history.push(round_bf16(source(time, channel)));
        }
    }
    Ok(result)
}

pub(crate) const CASES: [&str; 5] = ["zero", "large", "cancellation", "signed-zero", "random"];

/// Fixed seed, no environment or clock dependence. Random rows retain non-BF16 bits.
pub(crate) fn fixture(case: &str, rows: usize, channels: usize) -> (Vec<f32>, Vec<u16>, Vec<u16>) {
    let mut seed = 0x7a19_2513_u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (f32::from((seed & 65535) as u16) - 32768.0) / 8191.0
    };
    let input = (0..rows * channels)
        .map(|i| match case {
            "zero" => 0.0,
            "large" => {
                if i % 2 == 0 {
                    1e20
                } else {
                    -1e20
                }
            }
            "cancellation" => {
                if i % 2 == 0 {
                    1.0039063
                } else {
                    -1.0039063
                }
            }
            "signed-zero" => {
                if i % 2 == 0 {
                    -0.0
                } else {
                    0.0
                }
            }
            _ => random(),
        })
        .collect();
    let weights = (0..4 * channels)
        .map(|i| {
            round_bf16(match case {
                "cancellation" => [1.0, -1.0, -1.0, 1.0][i / channels],
                "zero" | "signed-zero" | "large" => 1.0,
                _ => random() / 4.0,
            })
        })
        .collect();
    let history = (0..3 * channels)
        .map(|i| {
            round_bf16(match case {
                "zero" => 0.0,
                "signed-zero" => -0.0,
                "large" => {
                    if i % 2 == 0 {
                        1e20
                    } else {
                        -1e20
                    }
                }
                "cancellation" => 1.0,
                _ => random(),
            })
        })
        .collect();
    (input, weights, history)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_windows_keep_records_and_persistent_history_bf16_exact() {
        for rows in 2..=3 {
            for case in CASES {
                let (input, weights, old) = fixture(case, rows, 64);
                let got = run(&input, &weights, &old, rows, 64).unwrap();
                let record: Vec<_> = input.iter().copied().map(round_bf16).collect();
                let joined: Vec<_> = old.iter().chain(&record).copied().collect();
                assert_eq!(got.record, record);
                assert_eq!(got.history, joined[rows * 64..]);
                for i in 0..input.len() {
                    assert!(
                        (f64::from(got.convolution[i]) - got.wide[i]).abs()
                            <= 1e-6 + 2e-6 * got.absolute_sums[i]
                    );
                    assert!(got.activated[i].is_finite());
                }
            }
        }
    }

    #[test]
    fn second_row_uses_unrounded_projected_first_row() {
        let input = [1.0039063, 0.0];
        let weights = [0.0, 0.0, 1.0, 1.0].map(round_bf16);
        let got = run(&input, &weights, &[0; 3], 2, 1).unwrap();
        assert_eq!(got.convolution[1].to_bits(), input[0].to_bits());
        assert_ne!(
            got.convolution[1].to_bits(),
            bf16_to_f32(got.record[0]).to_bits()
        );
    }

    #[test]
    fn history_preserves_negative_zero_bytes() {
        let got = run(&[-0.0; 2], &[0x3f80; 4], &[0x8000; 3], 2, 1).unwrap();
        assert_eq!(got.record, [0x8000; 2]);
        assert_eq!(got.history, [0x8000; 3]);
    }

    #[test]
    fn cancellation_uses_fma_instead_of_separate_product_rounding() {
        let x = f32::from_bits(0x3f80_0001);
        let w = 1.0078125_f32;
        let input = [x, 0.0];
        let weights = [0.0, -w, w, 0.0].map(round_bf16);
        let history = [0.0, 0.0, 1.0].map(round_bf16);
        let got = run(&input, &weights, &history, 2, 1).unwrap();
        assert_eq!(got.convolution[1].to_bits(), x.mul_add(w, -w).to_bits());
        let rounded_product = std::hint::black_box(x * w);
        assert_ne!(
            got.convolution[1].to_bits(),
            (rounded_product - w).to_bits()
        );
    }

    #[test]
    fn rejects_invalid_extents_rows_and_nonfinite_input() {
        assert!(run(&[0.0], &[0; 4], &[0; 3], 1, 1).is_err());
        assert!(run(&[0.0], &[0; 4], &[0; 3], 2, 1).is_err());
        assert!(run(&[f32::NAN; 2], &[0; 4], &[0; 3], 2, 1).is_err());
    }
}
