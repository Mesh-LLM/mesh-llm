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
