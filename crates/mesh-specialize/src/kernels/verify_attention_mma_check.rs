//! Public entry for the standalone grouped tensor-core verify attention check.

/// Qualify `attention_split_fine_bf16_mma[_position]` against the FP64 oracle and
/// `attention_split_fine_bf16_v2`, using each path's production merge, then time
/// both with AB/BA ordering. Includes five rows at 512/8192/32767 keys.
pub fn verify_attention_mma_trial(
    ptx: &str,
    device: i32,
    shape: super::candidate_checks::PromptVShape,
) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::verify_attention_mma_trial::run(ptx, device, shape);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device, shape.rows, shape.keys);
        anyhow::bail!("Verify attention MMA qualification requires Linux")
    }
}
