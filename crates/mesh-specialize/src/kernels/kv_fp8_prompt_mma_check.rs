//! Independent FP64 qualification for rotated FP8 prompt MMA.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_prompt_mma_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 prompt MMA qualification requires Linux SM120a");
    }
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) mod reference {
    /// Independent scalar normalized Sylvester transform. H256 is its own inverse.
    pub(crate) fn hadamard(row: &mut [f64]) {
        assert_eq!(row.len(), 256);
        let mut stride = 1;
        while stride < 256 {
            for base in (0..256).step_by(2 * stride) {
                for i in base..base + stride {
                    let (a, b) = (row[i], row[i + stride]);
                    row[i] = a + b;
                    row[i + stride] = a - b;
                }
            }
            stride *= 2;
        }
        for v in row {
            *v *= 0.0625;
        }
    }

    pub(crate) fn rows(rows: usize) -> Vec<usize> {
        // Sixteen stride points plus mandatory edges bound CPU cost while
        // exercising early causal masks and both 64/128-row tile boundaries.
        let mut picked = vec![0, 1, 63, 64, 127, 128, 129, rows - 2, rows - 1];
        picked.retain(|&row| row < rows);
        picked.extend((0..rows).step_by(rows.div_ceil(16)));
        picked.sort_unstable();
        picked.dedup();
        picked
    }

    /// FP64 QK, softmax and PV, every head/channel of selected query rows.
    #[cfg(target_os = "linux")]
    pub(crate) fn oracle(q: &[u16], k: &[f64], v: &[f64], rows: usize, past: usize) -> Vec<f64> {
        let mut output = Vec::new();
        for row in self::rows(rows) {
            for head in 0..24 {
                let count = past + row + 1;
                let mut score = vec![0.0_f64; count];
                for (key, s) in score.iter_mut().enumerate() {
                    let qi = (row * 24 + head) * 256;
                    let ki = (key * 4 + head / 6) * 256;
                    *s = (0..256)
                        .map(|d| f64::from(f32::from_bits(u32::from(q[qi + d]) << 16)) * k[ki + d])
                        .sum::<f64>()
                        * 0.0625;
                }
                let maximum = score.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0;
                for s in &mut score {
                    *s = (*s - maximum).exp();
                    sum += *s;
                }
                let mut result = [0.0; 256];
                for (key, &s) in score.iter().enumerate() {
                    let vi = (key * 4 + head / 6) * 256;
                    for (d, r) in result.iter_mut().enumerate() {
                        *r += s * v[vi + d];
                    }
                }
                output.extend(result.map(|x| x / sum));
            }
        }
        output
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn normalized_transform_is_self_inverse_and_preserves_dot() {
            let a: Vec<_> = (0..256).map(|i| f64::from(i) / 256.0 - 0.5).collect();
            let mut b = a.clone();
            hadamard(&mut b);
            let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
            assert!((norm(&a) - norm(&b)).abs() < 1e-12);
            hadamard(&mut b);
            assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12));
        }
        #[test]
        fn oracle_samples_are_bounded_and_include_ragged_tail() {
            for count in [64, 512, 513, 2048] {
                let samples = rows(count);
                assert!(samples.len() <= 128);
                for row in [0, 1, 63, 64, 127, 128, 129, count - 2, count - 1] {
                    if row < count {
                        assert!(samples.contains(&row));
                    }
                }
                assert!(samples.windows(2).all(|pair| pair[0] < pair[1]));
                assert!(samples.iter().all(|&row| row < count));
                for row in (0..count).step_by(count.div_ceil(16)) {
                    assert!(samples.contains(&row));
                }
            }
        }
    }
}
