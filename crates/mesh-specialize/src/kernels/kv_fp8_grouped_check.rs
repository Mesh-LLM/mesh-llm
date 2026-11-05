//! Complete rotated-cache operator check against host FP64 attention.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return crate::kernels::cuda::kv_fp8_grouped_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("grouped FP8 qualification requires Linux CUDA")
    }
}

/// Warp-query decode partial (`MESH_SPECIALIZE_MTP_FP8_WARP_QUERY`) against the existing
/// decode entry, bitwise, and host FP64 attention.
pub fn warp_query(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return crate::kernels::cuda::kv_fp8_grouped_trial::warp_query::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("FP8 warp-query qualification requires Linux CUDA")
    }
}
