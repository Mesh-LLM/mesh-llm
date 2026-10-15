pub fn fp8_add(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::candidate_fp8_add_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("K17408 FP8 add qualification requires Linux and CUDA")
    }
}
