//! Operator check for the device session-arena zero path.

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
