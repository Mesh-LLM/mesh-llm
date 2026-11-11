//! Independent FP8 tail GEMM check entry.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fp8_gemm_tail_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 tail GEMM qualification requires Linux CUDA");
    }
}

/// Producer-warp 128x256 mainloop check (`MESH_SPECIALIZE_FP8_PREFILL_MAINLOOP=on`).
pub fn mainloop(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fp8_gemm_tail_trial::mainloop::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 prefill mainloop qualification requires Linux CUDA");
    }
}

/// N=5120 64x64 tile check (`MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64`).
pub fn n5120_t64r64(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fp8_gemm_tail_trial::t64r64::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 N=5120 64x64 tile qualification requires Linux CUDA");
    }
}

/// Default FP8 prefill entries' opt-in launch bounds (`MESH_SPECIALIZE_FP8_PREFILL_BOUNDS`).
pub fn prefill_bounds(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fp8_gemm_tail_trial::prefill_bounds::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 prefill launch-bounds qualification requires Linux CUDA");
    }
}

/// Suspend-hinted pair check (`MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT`).
pub fn wait_hint(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fp8_gemm_tail_trial::wait_hint::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 suspend-hinted pair qualification requires Linux CUDA");
    }
}
