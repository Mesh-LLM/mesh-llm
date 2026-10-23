//! Real-shaped fused TMA SwiGLU comparison against the qualified cp.async kernel.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fp8_swiglu_tma_check::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 SwiGLU TMA qualification requires Linux SM120a");
    }
}
