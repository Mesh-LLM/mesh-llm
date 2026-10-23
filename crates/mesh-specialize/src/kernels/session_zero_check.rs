//! Operator check for the device session-arena zero path.

/// Full-model poison qualification of target and native draft persistent state.
pub fn model(
    artifact: &std::path::Path,
    ptx: &str,
    device: i32,
) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::stream_forward::zero_check::run(artifact, ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (artifact, ptx, device);
        anyhow::bail!("session-zero model qualification requires Linux CUDA")
    }
}

pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    let _ = ptx;
    #[cfg(target_os = "linux")]
    return super::cuda::session_zero_trial::run(device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = device;
        anyhow::bail!("session-zero qualification requires Linux")
    }
}
