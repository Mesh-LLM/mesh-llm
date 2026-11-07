//! Public entry for the static-K NVFP4 down candidate check (`MESH_SPECIALIZE_NVFP4_DOWN_NINFER`).

/// Bitwise BF16 check of `nvfp4_a4_linear_add_prefill_t32ldm_r128_k17408`, `_ua`, and `_fold`
/// against the default `nvfp4_a4_linear_add_prefill_t32ldm_r128` at N = 5120, K = 17,408,
/// including distinct and in-place residual cases.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::nvfp4_down_ninfer_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("NVFP4 static-K down qualification requires Linux CUDA");
    }
}
