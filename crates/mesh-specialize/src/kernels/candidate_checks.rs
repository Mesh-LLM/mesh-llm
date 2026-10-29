pub fn prefill_fp8_quantize(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::prefill_fp8_quantize_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill reciprocal FP8 qualification requires Linux and CUDA")
    }
}

pub fn fp8_add(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::candidate_fp8_add_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("K17408 FP8 add qualification requires Linux and CUDA")
    }
}

#[derive(Clone, Copy)]
pub struct PromptVShape {
    pub(crate) rows: usize,
    pub(crate) keys: Option<usize>,
}

impl PromptVShape {
    pub fn new(rows: usize, keys: Option<usize>) -> anyhow::Result<Self> {
        anyhow::ensure!((1..=2048).contains(&rows), "rows must be in 1..=2048");
        if let Some(keys) = keys {
            anyhow::ensure!(
                (rows..=262_144).contains(&keys),
                "keys must be in rows..=262144"
            );
        }
        Ok(Self { rows, keys })
    }
}

pub fn prompt_v_fp16(
    ptx: &str,
    device: i32,
    shape: PromptVShape,
) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::candidate_prompt_v_trial::run(ptx, device, shape);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device, shape.rows, shape.keys);
        anyhow::bail!("prompt V operator comparison requires Linux and CUDA")
    }
}
