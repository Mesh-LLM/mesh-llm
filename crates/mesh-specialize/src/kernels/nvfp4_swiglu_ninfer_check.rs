//! Public entry for the static-K NVFP4 gate/up SwiGLU candidate check
//! (`MESH_SPECIALIZE_NVFP4_SWIGLU_NINFER`).

/// Bitwise BF16 check of `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16_k5120` against the default
/// `nvfp4_a4_swiglu_prefill_t128ldm_r128_w16` at N = 17,408, K = 5,120.
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::nvfp4_swiglu_ninfer_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("NVFP4 static-K SwiGLU qualification requires Linux CUDA");
    }
}
