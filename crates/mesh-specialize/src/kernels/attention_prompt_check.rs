//! Public entry for the standalone NInfer-port prompt attention check.

/// Qualify `attention_prompt_bf16` against the independent FP64 oracle; no dispatch change.
pub fn attention_prompt_trial(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::attention_prompt_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("Prompt attention qualification requires Linux")
    }
}

/// Qualify `attention_prompt_bf16_tiled` against the pipelined control and the FP64 oracle,
/// then time both with AB/BA ordering; no dispatch change.
pub fn attention_prompt_tiled_trial(
    ptx: &str,
    device: i32,
    shape: super::candidate_checks::PromptVShape,
) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::attention_prompt_trial::run_tiled(ptx, device, shape);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device, shape.rows, shape.keys);
        anyhow::bail!("Prompt attention tiled qualification requires Linux")
    }
}
