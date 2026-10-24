//! Old-versus-new device qualification of the prefill residual/embedding norm entries.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::prefill_residual_norm_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill residual norm qualification requires Linux CUDA");
    }
}
