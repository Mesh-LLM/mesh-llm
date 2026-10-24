//! Op check for `MESH_SPECIALIZE_MTP_DRAFT_FP8_KV`: draft attention, FP8 path vs BF16 path vs host FP64.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::mtp_draft_fp8_kv_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("draft FP8 KV qualification requires Linux CUDA")
    }
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) mod reference {
    pub(crate) const WIDTH: usize = 256;
    pub(crate) const KV_HEADS: usize = 4;
    pub(crate) const QUERY_HEADS: usize = 24;

    /// Accepted (max, mean) absolute error between two attention outputs.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Bound {
        pub(crate) max: f64,
        pub(crate) mean: f64,
    }

    impl Bound {
        pub(crate) fn admits(self, (max, mean): (f64, f64)) -> bool {
            max.is_finite() && mean.is_finite() && max <= self.max && mean <= self.mean
        }
    }

    /// FP8 kernel vs FP64 over the dequantized cache: the `kv-fp8-grouped-check` bound.
    pub(crate) const KERNEL: Bound = Bound {
        max: 2e-2,
        mean: 2e-3,
    };
    /// BF16 split path vs FP64 over the original K/V: BF16 output rounding only.
    pub(crate) const BF16: Bound = Bound {
        max: 1e-2,
        mean: 2e-3,
    };
    /// FP8 path vs original K/V: one E4M3 element carries up to 2^-4 relative error.
    pub(crate) const QUANTIZATION: Bound = Bound {
        max: 8e-2,
        mean: 2e-2,
    };

    pub(crate) fn bf16(bits: u16) -> f64 {
        f64::from(f32::from_bits(u32::from(bits) << 16))
    }

    fn half(bits: u16) -> f64 {
        let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
        let exponent = i32::from((bits >> 10) & 31);
        let mantissa = f64::from(bits & 1023);
        if exponent == 0 {
            sign * mantissa * 2_f64.powi(-24)
        } else {
            sign * (1.0 + mantissa / 1024.0) * 2_f64.powi(exponent - 15)
        }
    }

    fn e4m3(code: u8) -> f64 {
        let sign = if code & 128 == 0 { 1.0 } else { -1.0 };
        let exponent = i32::from((code >> 3) & 15);
        let fraction = f64::from(code & 7);
        if code & 127 == 127 {
            f64::NAN
        } else if exponent == 0 {
            sign * fraction / 512.0
        } else {
            sign * (1.0 + fraction / 8.0) * 2_f64.powi(exponent - 7)
        }
    }

    fn hadamard(row: &mut [f64]) {
        for stride in [1, 2, 4, 8, 16, 32, 64, 128] {
            for block in (0..WIDTH).step_by(stride * 2) {
                for j in 0..stride {
                    let (a, b) = (row[block + j], row[block + j + stride]);
                    row[block + j] = a + b;
                    row[block + j + stride] = a - b;
                }
            }
        }
        row.iter_mut().for_each(|x| *x /= 16.0);
    }

    /// Host decode of one cache's rows. The key cache stores H256(K), so `rotated` inverts it.
    pub(crate) fn decode(codes: &[u8], scales: &[u16], rows: usize, rotated: bool) -> Vec<f64> {
        let mut decoded = Vec::with_capacity(rows * WIDTH);
        for row in 0..rows {
            let mut values = [0.0; WIDTH];
            for (channel, value) in values.iter_mut().enumerate() {
                *value = e4m3(codes[row * WIDTH + channel]) * half(scales[row]);
            }
            if rotated {
                hadamard(&mut values);
            }
            decoded.extend(values);
        }
        decoded
    }

    /// Causal FP64 attention: query row `r` sees keys `0..past + r + 1`; GQA 24:4, scale 1/16.
    pub(crate) fn attention(
        q: &[u16],
        (k, v): (&[f64], &[f64]),
        rows: usize,
        past: usize,
    ) -> Vec<f64> {
        let mut output = vec![0.0; rows * QUERY_HEADS * WIDTH];
        let group = QUERY_HEADS / KV_HEADS;
        for row in 0..rows {
            for head in 0..QUERY_HEADS {
                let base = (row * QUERY_HEADS + head) * WIDTH;
                let at = |key: usize| (key * KV_HEADS + head / group) * WIDTH;
                let scores: Vec<f64> = (0..=past + row)
                    .map(|key| {
                        (0..WIDTH)
                            .map(|c| bf16(q[base + c]) * k[at(key) + c])
                            .sum::<f64>()
                            / 16.0
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = weights.iter().sum();
                for (key, weight) in weights.iter().enumerate() {
                    for c in 0..WIDTH {
                        output[base + c] += weight * v[at(key) + c] / sum;
                    }
                }
            }
        }
        output
    }

    /// `(max, mean)` absolute error; any nonfinite difference reports infinity.
    pub(crate) fn errors(a: &[f64], b: &[f64]) -> (f64, f64) {
        let mut max = 0_f64;
        let mut sum = 0.0;
        for (x, y) in a.iter().zip(b) {
            let error = (x - y).abs();
            if !error.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }
            max = max.max(error);
            sum += error;
        }
        (max, sum / a.len().max(1) as f64)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn bits(x: f32) -> u16 {
            (x.to_bits() >> 16) as u16
        }

        #[test]
        fn single_key_attention_returns_that_values_row_for_every_head() {
            // Given one cached key, when attending, then each head returns its KV group's V row.
            let q = vec![bits(0.5); QUERY_HEADS * WIDTH];
            let k = vec![0.25; KV_HEADS * WIDTH];
            let v: Vec<f64> = (0..KV_HEADS * WIDTH).map(|i| (i / WIDTH) as f64).collect();
            let out = attention(&q, (&k, &v), 1, 0);
            for head in 0..QUERY_HEADS {
                assert!(
                    out[head * WIDTH..(head + 1) * WIDTH]
                        .iter()
                        .all(|x| (*x - (head / 6) as f64).abs() < 1e-12)
                );
            }
        }

        #[test]
        fn causal_rows_see_only_their_prefix() {
            // Given two query rows over zero scores, then row 0 sees 1 key and row 1 averages 2.
            let q = vec![bits(0.0); 2 * QUERY_HEADS * WIDTH];
            let k = vec![0.0; 2 * KV_HEADS * WIDTH];
            let v: Vec<f64> = (0..2 * KV_HEADS * WIDTH)
                .map(|i| (i / (KV_HEADS * WIDTH)) as f64 * 2.0)
                .collect();
            let out = attention(&q, (&k, &v), 2, 0);
            assert!(out[..WIDTH].iter().all(|x| x.abs() < 1e-12));
            let second = QUERY_HEADS * WIDTH;
            assert!(
                out[second..second + WIDTH]
                    .iter()
                    .all(|x| (x - 1.0).abs() < 1e-12)
            );
        }

        #[test]
        fn decode_inverts_the_key_rotation_and_applies_the_scale() {
            // Given code 0x38 (1.0) in every channel with scale 2.0, then V decodes to 2.0 and
            // the inverse rotation sends a constant row to 256 * 2 / 16 = 32 in channel 0 only.
            let codes = vec![0x38_u8; WIDTH];
            let two = 0x4000_u16;
            let value = decode(&codes, &[two], 1, false);
            assert!(value.iter().all(|x| (*x - 2.0).abs() < 1e-12));
            let key = decode(&codes, &[two], 1, true);
            assert!((key[0] - 2.0 * 16.0).abs() < 1e-9);
            assert!(key[1..].iter().all(|x| x.abs() < 1e-9));
        }

        #[test]
        fn errors_report_max_mean_and_reject_nonfinite() {
            assert_eq!(errors(&[1.0, 2.0], &[1.5, 2.0]), (0.5, 0.25));
            assert_eq!(errors(&[f64::NAN], &[0.0]).0, f64::INFINITY);
        }

        #[test]
        fn bounds_are_ordered_and_admit_only_finite_in_bound_errors() {
            assert!(KERNEL.admits((2e-2, 2e-3)));
            assert!(!KERNEL.admits((2.1e-2, 1e-3)));
            assert!(!KERNEL.admits((1e-3, 3e-3)));
            assert!(!KERNEL.admits((f64::NAN, 0.0)));
            const { assert!(BF16.max < KERNEL.max && KERNEL.max < QUANTIZATION.max) };
        }
    }
}
