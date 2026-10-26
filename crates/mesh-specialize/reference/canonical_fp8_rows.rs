//! Bounded, independently decoded FP64 arithmetic, not an emulation of GPU chains.
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug)]
pub enum Pattern {
    RandomFinite,
    Cancellation,
    Bf16Boundary,
}

pub struct Fixture {
    pub n: usize,
    pub k: usize,
    pub tokens: usize,
    pub input: Vec<u16>,
    pub weight: Vec<u8>,
    pub scale: Vec<u16>,
}

impl Fixture {
    pub fn new(n: usize, k: usize, tokens: usize, pattern: Pattern) -> Self {
        let mut state = 0x937a_3c65_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut input = (0..tokens * k)
            .map(|_| round_bf16((next() % 2049) as f32 / 128.0 - 8.0))
            .collect::<Vec<_>>();
        let mut weight = (0..n * k)
            .map(|_| {
                let code = (next() % 254) as u8;
                if code >= 127 { code + 1 } else { code }
            })
            .collect::<Vec<_>>();
        let mut scale = (0..n)
            .map(|c| round_bf16((c % 7 + 1) as f32 / 32.0))
            .collect::<Vec<_>>();
        match pattern {
            Pattern::RandomFinite => {}
            Pattern::Cancellation => {
                input.fill(0);
                for (t, row) in input.chunks_exact_mut(k).enumerate() {
                    row[0] = 0x4b80; // 2^24
                    row[4] = 0x3f80;
                    row[128] = 0xcb80;
                    row[k - 1] = round_bf16((t + 1) as f32);
                }
                weight.fill(0x38);
                scale.fill(0x3f80);
            }
            Pattern::Bf16Boundary => {
                input.fill(0);
                for (t, row) in input.chunks_exact_mut(k).enumerate() {
                    let sign = if t % 2 == 0 { 0 } else { 0x8000 };
                    row[0] = 0x3f80 | sign;
                    row[1] = 0x3b80 | sign; // 1/256
                }
                weight.fill(0);
                for (c, row) in weight.chunks_exact_mut(k).enumerate() {
                    row[0] = 0x38;
                    row[1] = if c % 2 == 0 { 0x38 } else { 0x44 }; // 1 or 3
                }
                scale.fill(0x3f80);
            }
        }
        Self {
            n,
            k,
            tokens,
            input,
            weight,
            scale,
        }
    }

    /// At most 17 evenly distributed channels, including both ends and channel 16.
    /// GPU-to-ordinary bit checks still cover EVERY channel.
    pub fn sampled_channels(&self) -> Vec<usize> {
        if self.n <= 17 {
            return (0..self.n).collect();
        }
        let mut channels = (0..16).map(|i| i * (self.n - 1) / 15).collect::<Vec<_>>();
        channels.push(16);
        channels.sort_unstable();
        channels.dedup();
        channels
    }

    pub fn dot(&self, token: usize, channel: usize) -> Result<Dot> {
        ensure!(
            token < self.tokens && channel < self.n,
            "oracle coordinate out of range"
        );
        let mut value = 0.0_f64;
        let mut absolute = 0.0_f64;
        for i in 0..self.k {
            let a = f64::from(bf16(self.input[token * self.k + i]));
            let w = decode(self.weight[channel * self.k + i])?;
            ensure!(a.is_finite(), "oracle input is not finite");
            let term = a * w;
            value += term;
            absolute += term.abs();
        }
        let scale = f64::from(bf16(self.scale[channel]));
        ensure!(scale.is_finite(), "oracle scale is not finite");
        Ok(Dot {
            value: value * scale,
            absolute: absolute * scale.abs(),
        })
    }
}

pub struct Dot {
    pub value: f64,
    pub absolute: f64,
}

/// Existing verify_small_t_trial/bound.rs SIMT tolerance, without added margin.
/// The four-chain M1 path is shallower than the existing K/32+7 bound.
pub fn relative_bound(k: usize) -> Result<f64> {
    let depth = f64::from(u32::try_from(k / 32 + 7)?);
    let eps = f64::from(f32::EPSILON);
    ensure!(depth * eps < 0.5, "SIMT error bound depth too large");
    Ok(depth * eps / (1.0 - depth * eps) + f64::from(u32::try_from(k)?) * f64::EPSILON)
}

pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub fn round_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}

fn decode(code: u8) -> Result<f64> {
    let magnitude = code & 127;
    ensure!(magnitude != 127, "nonfinite E4M3FN code");
    let exponent = i32::from(magnitude >> 3);
    let fraction = f64::from(magnitude & 7);
    let value = if exponent == 0 {
        fraction / 512.0
    } else {
        (8.0 + fraction) * 2.0_f64.powi(exponent - 10)
    };
    Ok(if code & 128 == 0 { value } else { -value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_when_even_and_odd_ties_have_both_signs() {
        // Given exact positive and negative midpoint fixtures.
        let f = Fixture::new(2, 256, 2, Pattern::Bf16Boundary);
        // When independently accumulating and rounding each value.
        let bits = (0..2)
            .flat_map(|t| {
                let f = &f;
                (0..2).map(move |c| round_bf16(f.dot(t, c).unwrap().value as f32))
            })
            .collect::<Vec<_>>();
        // Then ties round to the even BF16 significand, with sign preserved.
        assert_eq!(bits, [0x3f80, 0x3f82, 0xbf80, 0xbf82]);
    }

    #[test]
    fn cancellation_when_large_terms_hide_small_residuals() {
        // Given opposing 2^24 terms and a row-dependent residual.
        let f = Fixture::new(1, 256, 5, Pattern::Cancellation);
        // When the independent FP64 dot is evaluated.
        let dots = (0..5)
            .map(|t| f.dot(t, 0).unwrap().value)
            .collect::<Vec<_>>();
        // Then no small residual is lost to FP32 reassociation.
        assert_eq!(dots, [2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn sampling_when_model_channels_would_make_full_oracle_expensive() {
        // Given a real channel count without allocating its matrix.
        let f = Fixture {
            n: 10240,
            k: 5120,
            tokens: 5,
            input: vec![],
            weight: vec![],
            scale: vec![],
        };
        // When the bounded oracle selects channels.
        let channels = f.sampled_channels();
        // Then both tails and the second CTA are checked in at most 17 dots per token.
        assert!(channels.len() <= 17);
        assert!(channels.contains(&0) && channels.contains(&16) && channels.contains(&10239));
    }

    #[test]
    fn bound_when_using_existing_simt_depth() {
        // Given K=5120 and the established SIMT formula.
        let eps = f64::from(f32::EPSILON);
        let expected = 167.0 * eps / (1.0 - 167.0 * eps) + 5120.0 * f64::EPSILON;
        // When calculating the error limit, then no extra tolerance is added.
        assert_eq!(relative_bound(5120).unwrap(), expected);
    }

    #[test]
    fn decoding_when_finite_extremes_and_nan_codes_are_supplied() {
        // Given E4M3FN subnormal, maximum, and NaN codes.
        let codes = [1, 126, 254, 127, 255];
        // When decoded independently, then finite values are exact and NaNs rejected.
        assert_eq!(decode(codes[0]).unwrap(), 1.0 / 512.0);
        assert_eq!(decode(codes[1]).unwrap(), 448.0);
        assert_eq!(decode(codes[2]).unwrap(), -448.0);
        assert!(decode(codes[3]).is_err() && decode(codes[4]).is_err());
    }
}
