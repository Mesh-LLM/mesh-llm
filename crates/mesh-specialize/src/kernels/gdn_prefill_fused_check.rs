//! Old-versus-new device qualification for the fused GDN prefill prepare.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::gdn_prefill_fused_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("fused GDN prefill qualification requires Linux CUDA");
    }
}
