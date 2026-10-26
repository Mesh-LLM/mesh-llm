//! Independent FP64 dot plus residual, with bounded channel sampling.
//! The shared host decoder is independent of all device arithmetic helpers.
use crate::kernels::canonical_fp8_rows::reference as projection;
use anyhow::Result;
pub use projection::{Pattern, bf16, relative_bound, round_bf16};

pub struct Fixture {
    pub projection: projection::Fixture,
    pub residual: Vec<u16>,
}

impl Fixture {
    pub fn new(n: usize, k: usize, tokens: usize, pattern: Pattern) -> Self {
        let mut projection = projection::Fixture::new(n, k, tokens, pattern);
        let mut residual = (0..tokens * n)
            .map(|i| round_bf16((i % 31) as f32 / 8.0 - 2.0))
            .collect::<Vec<_>>();
        if matches!(pattern, Pattern::Bf16Boundary) {
            // A BF16-rounded projection would erase the small term before -1.
            // Columns 0/1 are even/odd ties after +1. Column 2 cancels 1.
            projection.input.fill(0);
            projection.weight.fill(0);
            for t in 0..tokens {
                let sign = if t % 2 == 0 { 0 } else { 0x8000 };
                projection.input[t * k] = 0x3f80 | sign;
                projection.input[t * k + 1] = 0x3c00 | sign; // 1/128
                projection.input[t * k + 2] = 0x3b80 | sign; // 1/256
                for c in 0..n {
                    projection.weight[c * k] = 0x38;
                    if c % 3 == 2 {
                        projection.weight[c * k + 2] = 0x38;
                        residual[t * n + c] = 0xbf80 ^ sign;
                    } else {
                        projection.weight[c * k + 1] = if c % 3 == 0 { 0x38 } else { 0x44 };
                        residual[t * n + c] = 0x3f80 | sign;
                    }
                }
            }
        }
        Self {
            projection,
            residual,
        }
    }

    pub fn reverse(&mut self) {
        let p = &mut self.projection;
        for t in 0..p.tokens / 2 {
            let other = p.tokens - 1 - t;
            for i in 0..p.k {
                p.input.swap(t * p.k + i, other * p.k + i);
            }
            for c in 0..p.n {
                self.residual.swap(t * p.n + c, other * p.n + c);
            }
        }
    }

    /// Same K/32+7 SIMT relative bound, then the existing BF16 half-ULP store
    /// allowance. Residual magnitude participates in the FMA error term sum.
    /// No identity tolerance: GPU-to-ordinary equality is checked separately.
    pub fn oracle(&self, t: usize, c: usize) -> Result<(f64, f64)> {
        let p = &self.projection;
        let dot = p.dot(t, c)?;
        let residual = f64::from(bf16(self.residual[t * p.n + c]));
        let value = dot.value + residual;
        let error = relative_bound(p.k)? * (dot.absolute + residual.abs());
        Ok((
            value,
            error + (value.abs() + error) / 256.0 + f64::from(f32::MIN_POSITIVE),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn residual_when_projection_rounding_would_erase_small_term() {
        // Given signed ties and cancellation, when independently summed and rounded.
        let f = Fixture::new(3, 256, 2, Pattern::Bf16Boundary);
        let values = (0..2)
            .flat_map(|t| {
                let f = &f;
                (0..3).map(move |c| round_bf16(f.oracle(t, c).unwrap().0 as f32))
            })
            .collect::<Vec<_>>();
        // Then ties are even, and cancellation retains the unrounded small term.
        assert_eq!(values, [0x4000, 0x4002, 0x3b80, 0xc000, 0xc002, 0xbb80]);
    }

    #[test]
    fn reversal_when_inputs_and_residual_have_distinct_rows() {
        // Given five independent rows, when both input planes are permuted.
        let mut f = Fixture::new(3, 256, 5, Pattern::RandomFinite);
        let before = (0..5)
            .map(|t| f.oracle(t, 0).unwrap().0)
            .collect::<Vec<_>>();
        f.reverse();
        // Then the independent FP64 results follow the same permutation.
        for t in 0..5 {
            assert_eq!(f.oracle(t, 0).unwrap().0, before[4 - t]);
        }
    }

    #[test]
    fn fma_when_residual_cancels_rounded_product() {
        // Given an exactly representable dot, scale, and negative residual.
        let total = 1.0_f32 + 1.0 / 131072.0;
        let scale = bf16(0x3f81);
        // When the original FMA is compared with separate FP32 mul/add.
        let fused = total.mul_add(scale, -1.0);
        let product = total * scale;
        // Then the FMA retains the low product bit, without intermediate rounding.
        assert_eq!(fused.to_bits(), (131201.0_f32 / 16777216.0).to_bits());
        assert_ne!(fused.to_bits(), (product - 1.0).to_bits());
    }
}
