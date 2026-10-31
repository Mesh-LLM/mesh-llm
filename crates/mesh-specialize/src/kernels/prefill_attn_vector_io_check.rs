//! Operator check: the vector-I/O producer must match v3 bit for bit (EXACT).
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_prompt_mma_trial::vector_io::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill attention vector-I/O qualification requires Linux SM120a");
    }
}

/// Byte-exact comparison of two device downloads; `all_passed` requires equal, non-empty data.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn identical(candidate: &[u8], control: &[u8]) -> serde_json::Value {
    let mismatched = candidate
        .iter()
        .zip(control)
        .filter(|(a, b)| a != b)
        .count();
    let same_length = candidate.len() == control.len();
    serde_json::json!({"bytes":candidate.len(),"mismatched_bytes":mismatched,
        "same_length":same_length,
        "all_passed":!candidate.is_empty() && same_length && mismatched == 0})
}

#[cfg(test)]
mod tests {
    use super::identical;

    #[test]
    fn identical_requires_equal_nonempty_bytes() {
        assert_eq!(identical(&[1, 2, 3], &[1, 2, 3])["all_passed"], true);
        assert_eq!(identical(&[1, 2, 3], &[1, 2, 4])["mismatched_bytes"], 1);
        assert_eq!(identical(&[1, 2, 3], &[1, 2, 4])["all_passed"], false);
        assert_eq!(identical(&[1, 2], &[1, 2, 3])["all_passed"], false);
        assert_eq!(identical(&[], &[])["all_passed"], false);
    }
}
