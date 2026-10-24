//! V3 numerical limits and platform-independent comparison tests.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_prompt_mma_trial::v3::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 prompt MMA v3 qualification requires Linux SM120a");
    }
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn comparison(actual: &[f32], expected: &[f32]) -> serde_json::Value {
    let (mut maximum, mut sum, mut finite, mut mismatches) = (0.0_f64, 0.0, true, 0_usize);
    for (&a, &b) in actual.iter().zip(expected) {
        let error = (f64::from(a) - f64::from(b)).abs();
        finite &= a.is_finite() && b.is_finite();
        maximum = maximum.max(error);
        sum += error;
        mismatches += usize::from(a.to_bits() != b.to_bits());
    }
    let mean = sum / actual.len() as f64;
    serde_json::json!({"max_abs":maximum,"mean_abs":mean,"finite":finite,
        "bit_mismatches":mismatches,"elements":actual.len(),
        "all_passed":!actual.is_empty() && actual.len()==expected.len() && finite && maximum<=2e-2 && mean<=2e-3})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changed_arithmetic_passes_within_both_limits() {
        let actual = [0.001_f32; 16];
        let result = comparison(&actual, &[0.0; 16]);
        assert_eq!(result["all_passed"], true);
        assert_eq!(result["bit_mismatches"], 16);
    }
    #[test]
    fn maximum_error_fails_even_when_mean_is_small() {
        let mut actual = [0.0; 64];
        actual[0] = 0.021;
        assert_eq!(comparison(&actual, &[0.0; 64])["all_passed"], false);
    }
    #[test]
    fn mean_error_fails_even_when_maximum_is_small() {
        assert_eq!(comparison(&[0.003; 16], &[0.0; 16])["all_passed"], false);
    }
    #[test]
    fn nonfinite_or_incomplete_outputs_fail_closed() {
        for actual in [vec![f32::NAN], vec![f32::INFINITY], vec![], vec![0.0, 0.0]] {
            assert_eq!(comparison(&actual, &[0.0])["all_passed"], false);
        }
    }
}
