//! Independent pinned GDN T16 FP8 projection operator check.
pub fn check(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::gdn_t5_projection_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("GDN T16 projection check requires Linux CUDA");
    }
}
