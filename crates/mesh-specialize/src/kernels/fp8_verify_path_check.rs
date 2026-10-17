//! Same-compressed-input diagnostic only. Does not select an inference path.

/// Compare direct FP8 v1 verify attention with explicit decode plus BF16 v2.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fp8_verify_path_check::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 verify path diagnostic requires Linux")
    }
}
