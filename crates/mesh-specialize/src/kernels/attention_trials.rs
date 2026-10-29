#[cfg(target_os = "linux")]
use super::cuda;

/// Qualify the three-stage M=1 schedule; defaults to short cases and no timing.
pub fn attention_staged_trial(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return cuda::attention_staged_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("Staged FP64 attention qualification requires Linux")
    }
}

/// Qualify isolated exponential delivery against original attention bits and FP64 oracle.
pub fn attention_unrolled_trial(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return cuda::attention_unrolled_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("Unrolled attention qualification requires Linux")
    }
}

/// Standalone raw-FP64 old/new exponential bit probe, including NaN payloads.
pub fn exponential_unrolled_trial(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return cuda::exponential_trial::standalone(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("Exponential bit qualification requires Linux")
    }
}

/// Qualify exact-order warp attention against unchanged control bits and FP64 oracle.
pub fn attention_warp_trial(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return cuda::attention_warp_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("Warp FP64 attention qualification requires Linux")
    }
}

/// Qualify the standalone BF16 split-attention candidate; no resident dispatch change.
pub fn attention_v2_trial(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return cuda::attention_v2_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("Split attention qualification requires Linux")
    }
}
