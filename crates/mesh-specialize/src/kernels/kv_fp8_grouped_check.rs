//! Complete rotated-cache operator check against host FP64 attention.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return crate::kernels::cuda::kv_fp8_grouped_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("grouped FP8 qualification requires Linux CUDA")
    }
}
