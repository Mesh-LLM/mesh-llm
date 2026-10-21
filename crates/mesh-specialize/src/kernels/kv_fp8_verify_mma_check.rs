//! Standalone FP8-KV tensor-core verify qualification.

pub fn kv_fp8_verify_mma_trial(
    ptx: &str,
    device: i32,
    shape: super::candidate_checks::PromptVShape,
) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_verify_mma_trial::run(ptx, device, shape);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device, shape);
        anyhow::bail!("FP8-KV verify MMA qualification requires Linux")
    }
}
