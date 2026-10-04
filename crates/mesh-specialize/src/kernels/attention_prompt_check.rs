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
