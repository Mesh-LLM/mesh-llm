//! Verify v2 operator check against the F1b grouped path and a host FP64 attention.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return crate::kernels::cuda::kv_fp8_grouped_trial::verify_v2::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 verify v2 qualification requires Linux CUDA")
    }
}
