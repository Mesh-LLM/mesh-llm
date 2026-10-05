//! Independent FP64 oracle for the stream verify (small-token A16) projections.
//!
//! Decodes BF16 activations, E4M3FN weights and BF16 row scales (FP8), or E2M1 codes with
//! row-major E4M3 K16 group scales and a reciprocal weight divisor (NVFP4), from their
//! logical fields. For each token-major output it returns the FP64 scaled dot and the
//! FP64 sum of absolute scaled terms that error bounds are stated against. Shares no code
//! with the device kernels.

use anyhow::{Context, Result, ensure};

use crate::{entry_reference::bf16_to_f32, projection_reference};

const GROUP_WIDTH: usize = 16;
const E2M1_LEVELS: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Output rows.
    pub n: usize,
    /// Reduction width.
    pub k: usize,
    /// Activation rows.
    pub tokens: usize,
}

/// One output: `value = scale * sum_j a_j * w_j` and `absolute = |scale| * sum_j |a_j * w_j|`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dot {
    pub value: f64,
    pub absolute: f64,
}

/// BF16 `[tokens][k]` activations, E4M3FN `[n][k]` codes, BF16 `[n]` row scales.
pub struct Fp8Projection<'a> {
    pub input: &'a [u16],
    pub weight: &'a [u8],
    pub scale: &'a [u16],
    pub shape: Shape,
}

/// BF16 `[tokens][k]` activations, `[n][k / 2]` E2M1 bytes (low nibble first), `[n][k /
/// 16]` E4M3 group scales, and `alpha`, the reciprocal weight divisor.
pub struct Nvfp4Projection<'a> {
    pub input: &'a [u16],
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub alpha: f32,
    pub shape: Shape,
}

impl Shape {
    fn activations(self, input: &[u16]) -> Result<Vec<f64>> {
        ensure!(
            self.n > 0 && self.k > 0 && self.tokens > 0,
            "small-T projection needs nonzero n, k, and tokens"
        );
        let count = self
            .tokens
            .checked_mul(self.k)
            .context("small-T activation extent overflows usize")?;
        ensure!(
            input.len() == count,
            "small-T activation extent differs from tokens * k"
        );
        let decoded: Vec<f64> = input
            .iter()
            .map(|&bits| f64::from(bf16_to_f32(bits)))
            .collect();
        ensure!(
            decoded.iter().all(|value| value.is_finite()),
            "small-T activations must be finite BF16 values"
        );
        Ok(decoded)
    }

    fn weights(self) -> Result<usize> {
        self.n
            .checked_mul(self.k)
            .context("small-T weight extent overflows usize")
    }
}

/// `out[t * n + r] = scale[r] * dot(input[t], W[r])`.
pub fn fp8_projection(p: &Fp8Projection<'_>) -> Result<Vec<Dot>> {
    let input = p.shape.activations(p.input)?;
    ensure!(
        p.weight.len() == p.shape.weights()? && p.scale.len() == p.shape.n,
        "FP8 small-T weight or scale extent mismatch"
    );
    let weight: Vec<f64> = p
        .weight
        .iter()
        .map(|&code| f64::from(projection_reference::decode(code)))
        .collect();
    ensure!(
        weight.iter().all(|value| value.is_finite()),
        "FP8 small-T weights must be finite E4M3FN codes"
    );
    let scale: Vec<f64> = p
        .scale
        .iter()
        .map(|&bits| f64::from(bf16_to_f32(bits)))
        .collect();
    ensure!(
        scale.iter().all(|value| value.is_finite()),
        "FP8 small-T row scales must be finite BF16 values"
    );
    Ok(project(&input, &weight, p.shape, &scale))
}

/// `out[t * n + r] = alpha * dot(input[t], e2m1(W[r]) * e4m3(group scale))`.
pub fn nvfp4_projection(p: &Nvfp4Projection<'_>) -> Result<Vec<Dot>> {
    let input = p.shape.activations(p.input)?;
    let Shape { n, k, .. } = p.shape;
    ensure!(
        k.is_multiple_of(GROUP_WIDTH),
        "NVFP4 small-T K must be a multiple of 16"
    );
    let values = p.shape.weights()?;
    ensure!(
        p.codes.len() == values / 2 && p.scales.len() == values / GROUP_WIDTH,
        "NVFP4 small-T code or scale extent mismatch"
    );
    ensure!(
        p.alpha.is_finite() && p.alpha > 0.0,
        "NVFP4 small-T alpha must be finite and positive"
    );
    let scales: Vec<f64> = p
        .scales
        .iter()
        .map(|&code| f64::from(projection_reference::decode(code)))
        .collect();
    ensure!(
        scales.iter().all(|value| value.is_finite()),
        "NVFP4 small-T group scales must be finite E4M3FN codes"
    );
    let weight: Vec<f64> = (0..values)
        .map(|index| {
            let byte = p.codes[index / 2];
            let code = if index.is_multiple_of(2) {
                byte & 0x0f
            } else {
                byte >> 4
            };
            decode_e2m1(code) * scales[index / GROUP_WIDTH]
        })
        .collect();
    let alpha = vec![f64::from(p.alpha); n];
    Ok(project(&input, &weight, p.shape, &alpha))
}

/// `x * sigmoid(x)` in FP64, evaluated without overflow for either sign.
pub fn silu(value: f64) -> f64 {
    if value >= 0.0 {
        value / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        value * exponential / (1.0 + exponential)
    }
}

fn project(input: &[f64], weight: &[f64], shape: Shape, scale: &[f64]) -> Vec<Dot> {
    let Shape { n, k, tokens } = shape;
    let mut output = Vec::with_capacity(tokens * n);
    for activation in input.chunks_exact(k) {
        for (row, &factor) in weight.chunks_exact(k).zip(scale) {
            let (sum, absolute) =
                activation
                    .iter()
                    .zip(row)
                    .fold((0.0_f64, 0.0_f64), |(sum, absolute), (a, w)| {
                        let product = a * w;
                        (sum + product, absolute + product.abs())
                    });
            output.push(Dot {
                value: sum * factor,
                absolute: absolute * factor.abs(),
            });
        }
    }
    output
}

fn decode_e2m1(code: u8) -> f64 {
    let magnitude = E2M1_LEVELS[usize::from(code & 0x07)];
    if code & 0x08 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Dot, Fp8Projection, Nvfp4Projection, Shape, fp8_projection, nvfp4_projection, silu,
    };

    #[test]
    fn fp8_rows_are_token_major_with_signed_scales_and_absolute_sums() {
        // Tokens [1, 2] and [-1, 0.5]; one row of weights [1, -0.5]; scale 2.
        let output = fp8_projection(&Fp8Projection {
            input: &[0x3f80, 0x4000, 0xbf80, 0x3f00],
            weight: &[0x38, 0xb0],
            scale: &[0x4000],
            shape: Shape {
                n: 1,
                k: 2,
                tokens: 2,
            },
        })
        .unwrap();
        assert_eq!(
            output,
            [
                Dot {
                    value: 0.0,
                    absolute: 4.0
                },
                Dot {
                    value: -2.5,
                    absolute: 2.5
                },
            ]
        );
    }

    #[test]
    fn nvfp4_rows_decode_low_nibble_first_group_scales_and_alpha() {
        // Row 0: bytes 0x21 -> (0.5, 1.0); row 1: bytes 0xa9 -> (-0.5, -1.0); scale 2.
        let mut codes = [0x21_u8; 16];
        codes[8..].fill(0xa9);
        let output = nvfp4_projection(&Nvfp4Projection {
            input: &[0x3f80; 16],
            codes: &codes,
            scales: &[0x40, 0x40],
            alpha: 0.25,
            shape: Shape {
                n: 2,
                k: 16,
                tokens: 1,
            },
        })
        .unwrap();
        assert_eq!(
            output,
            [
                Dot {
                    value: 6.0,
                    absolute: 6.0
                },
                Dot {
                    value: -6.0,
                    absolute: 6.0
                },
            ]
        );
    }

    #[test]
    fn rejects_nonfinite_codes_and_extent_mismatches() {
        let shape = Shape {
            n: 1,
            k: 2,
            tokens: 1,
        };
        let nan = Fp8Projection {
            input: &[0x3f80; 2],
            weight: &[0x7f, 0x38],
            scale: &[0x3f80],
            shape,
        };
        assert!(fp8_projection(&nan).is_err());
        let short = Fp8Projection {
            input: &[0x3f80],
            weight: &[0x38; 2],
            scale: &[0x3f80],
            shape,
        };
        assert!(fp8_projection(&short).is_err());
    }

    #[test]
    fn silu_matches_its_definition_on_both_signs() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(2.0) - 2.0 / (1.0 + (-2.0_f64).exp())).abs() < 1e-15);
        assert!((silu(-2.0) + 2.0 / (1.0 + 2.0_f64.exp())).abs() < 1e-15);
        assert!(silu(-1000.0).abs() < 1e-300);
    }
}
