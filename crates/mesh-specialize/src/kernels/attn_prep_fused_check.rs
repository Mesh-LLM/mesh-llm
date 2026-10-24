//! Old-chain versus fused prefill attention preparation, every production output.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::attn_prep_fused_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("attention preparation fusion qualification requires Linux CUDA");
    }
}
