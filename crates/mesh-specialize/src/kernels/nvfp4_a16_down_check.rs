//! Public entry for the standalone NVFP4 A16 down-projection linear-add check.

/// Qualify `nvfp4_a16_linear_add_decode_k17408` against an independent FP64 reference at
/// the real MLP down shape, then time it against quantize + exact GEMV + residual add with
/// AB/BA CUDA-event ordering; no dispatch change.
pub fn nvfp4_a16_down_trial(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::nvfp4_a16_down_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("NVFP4 A16 down linear-add qualification requires Linux")
    }
}
