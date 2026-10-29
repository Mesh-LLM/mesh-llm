//! Isolated CHANGED prefill norm qualification. No timing or default promotion.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::prefill_norm_rsqrt_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill rsqrt qualification requires Linux CUDA");
    }
}
