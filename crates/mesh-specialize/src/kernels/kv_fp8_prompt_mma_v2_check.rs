//! Compare the scheduling refinement with v1 and the existing FP64 host oracle.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::kv_fp8_prompt_mma_trial::v2::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 prompt MMA v2 qualification requires Linux SM120a");
    }
}
