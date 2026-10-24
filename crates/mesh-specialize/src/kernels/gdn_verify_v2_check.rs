//! Old-versus-new qualification of the GDN verify v2 launches.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::gdn_verify_v2_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("GDN verify v2 qualification requires Linux CUDA");
    }
}
