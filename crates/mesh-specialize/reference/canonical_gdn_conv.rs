//! Logical indexed oracle, independent of the device's channel-owned state loop.
use crate::entry_reference::{bf16_to_f32, round_bf16};
use anyhow::{Result, ensure};

pub(crate) struct Reference {
    pub convolution: Vec<f32>,
    pub wide: Vec<f64>,
    pub absolute_sums: Vec<f64>,
    pub record: Vec<u16>,
    pub history: Vec<u16>,
}

/// Four weight-first exact FP32 FMAs, plus a separately accumulated FP64 bound.
/// Older in-window operands are BF16 roundtrips, while tap 3 is raw FP32.
pub(crate) fn run(
    input: &[f32],
    weights: &[u16],
    history: &[u16],
    rows: usize,
    channels: usize,
) -> Result<Reference> {
    ensure!(
        (1..=5).contains(&rows) && (1..=32768).contains(&channels),
        "invalid canonical shape"
    );
    ensure!(
        input.len() == rows * channels
            && weights.len() == 4 * channels
            && history.len() == 3 * channels,
        "canonical extent mismatch"
    );
    ensure!(
        input
            .iter()
            .all(|&v| v.is_finite() && bf16_to_f32(round_bf16(v)).is_finite())
            && weights
                .iter()
                .chain(history)
                .all(|&v| bf16_to_f32(v).is_finite()),
        "canonical operands must remain finite"
    );
    let record: Vec<_> = input.iter().copied().map(round_bf16).collect();
    let joined: Vec<_> = history.iter().chain(&record).copied().collect();
    let mut result = Reference {
        convolution: Vec::with_capacity(input.len()),
        wide: Vec::with_capacity(input.len()),
        absolute_sums: Vec::with_capacity(input.len()),
        history: joined[rows * channels..].to_vec(),
        record,
    };
    for row in 0..rows {
        for channel in 0..channels {
            let (mut sum, mut wide, mut absolute) = (0.0_f32, 0.0_f64, 0.0_f64);
            for tap in 0..4 {
                let x = if tap == 3 {
                    input[row * channels + channel]
                } else {
                    bf16_to_f32(joined[(row + tap) * channels + channel])
                };
                let w = bf16_to_f32(weights[tap * channels + channel]);
                sum = w.mul_add(x, sum);
                let product = f64::from(w) * f64::from(x);
                wide += product;
                absolute += product.abs();
            }
            ensure!(sum.is_finite(), "canonical accumulation overflow");
            result.convolution.push(sum);
            result.wide.push(wide);
            result.absolute_sums.push(absolute);
        }
    }
    Ok(result)
}

pub(crate) const CASES: [&str; 6] = [
    "zero",
    "signed-zero",
    "lowbits",
    "cancellation",
    "random",
    "large",
];

/// Deterministic raw FP32 rows. Lowbits isolates the older-source rounding boundary.
pub(crate) fn fixture(case: &str, rows: usize, channels: usize) -> (Vec<f32>, Vec<u16>, Vec<u16>) {
    let mut seed = 0x7129_3155_u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (f32::from((seed & 65535) as u16) - 32768.0) / 8191.0
    };
    let input = (0..rows * channels)
        .map(|i| match case {
            "zero" => 0.0,
            "signed-zero" => {
                if i % 2 == 0 {
                    -0.0
                } else {
                    0.0
                }
            }
            "lowbits" => f32::from_bits(0x3f80_0001 + (i / channels) as u32),
            "cancellation" => {
                if (i / channels).is_multiple_of(2) {
                    1.0039064
                } else {
                    -1.0039064
                }
            }
            "large" => {
                if i % 2 == 0 {
                    1e20
                } else {
                    -1e20
                }
            }
            _ => random(),
        })
        .collect();
    let weights = (0..4 * channels)
        .map(|i| {
            round_bf16(match case {
                "lowbits" => {
                    if i / channels == 2 {
                        1.0
                    } else {
                        0.0
                    }
                }
                "cancellation" => [1.0, -1.0, -1.0, 1.0][i / channels],
                "random" => random() / 4.0,
                _ => 1.0,
            })
        })
        .collect();
    let history = (0..3 * channels)
        .map(|_| {
            round_bf16(match case {
                "signed-zero" => -0.0,
                "random" => random(),
                "cancellation" => 1.0,
                "large" => 1e20,
                _ => 0.0,
            })
        })
        .collect();
    (input, weights, history)
}

/// Diagnostic wrong-contract competitor, not an M1 control. Raw older window rows.
pub(crate) fn fp32_window(
    input: &[f32],
    weights: &[u16],
    history: &[u16],
    rows: usize,
    channels: usize,
) -> Vec<f32> {
    let mut values = Vec::with_capacity(input.len());
    for row in 0..rows {
        for channel in 0..channels {
            let mut sum = 0.0_f32;
            for tap in 0..4 {
                let time = row + tap;
                let x = if time < 3 {
                    bf16_to_f32(history[time * channels + channel])
                } else {
                    input[(time - 3) * channels + channel]
                };
                sum = bf16_to_f32(weights[tap * channels + channel]).mul_add(x, sum);
            }
            values.push(sum);
        }
    }
    values
}

#[cfg(test)]
#[path = "canonical_gdn_conv_tests.rs"]
mod tests;
