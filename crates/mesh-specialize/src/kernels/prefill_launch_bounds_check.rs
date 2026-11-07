//! Default NVFP4 down / FP8 SwiGLU prefill entries' opt-in launch bounds
//! (`MESH_SPECIALIZE_PREFILL_LAUNCH_BOUNDS`).
pub fn run(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::prefill_launch_bounds_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill launch-bounds qualification requires Linux CUDA");
    }
}
