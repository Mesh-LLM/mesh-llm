/// G-1 merge selection and its exact check.
pub mod attention_split_reduce;
/// Wave-2 prefill exact checks and kernel timings (`prefill-wave2-20261114`).
pub mod prefill_wave2;

pub fn mtp_ops(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::mtp_ops_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("MTP operator qualification requires Linux and CUDA")
    }
}

pub fn prefill_fp8_quantize(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::prefill_fp8_quantize_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill reciprocal FP8 qualification requires Linux and CUDA")
    }
}

pub fn prefill_fused_quant(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::prefill_fused_quant_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("prefill fused quant qualification requires Linux and CUDA")
    }
}

/// E-1: old vs packed NVFP4 quantize (standalone and fused norm) vs host reference.
pub fn nvfp4_quantize_packed(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::nvfp4_quantize_packed_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("packed NVFP4 quantize qualification requires Linux and CUDA")
    }
}

/// E-2: explicit residual add + fused norm vs the folded fused norm vs host references.
pub fn residual_fold(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::residual_fold_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("residual fold qualification requires Linux and CUDA")
    }
}

pub fn draft_fc_k64(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::native_mtp_q8_fc_operator::run_k64(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("draft FC K64 qualification requires Linux and CUDA")
    }
}

pub fn draft_fc_mma(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::native_mtp_q8_fc_operator::run_mma(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("draft FC MMA qualification requires Linux and CUDA")
    }
}

pub fn draft_fc_vector(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::native_mtp_q8_fc_operator::run_vector(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("draft FC vector qualification requires Linux and CUDA")
    }
}

pub fn draft_fc_pipeline(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::native_mtp_q8_fc_operator::run_pipeline(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("draft FC C8 pipeline qualification requires Linux and CUDA")
    }
}

pub fn draft_fc_pipeline_resident(
    artifact: &std::path::Path,
    ptx: &str,
    device: i32,
) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::native_mtp_q8_fc_operator::run_pipeline_resident(artifact, ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (artifact, ptx, device);
        anyhow::bail!("draft FC C8 pipeline real-weight qualification requires Linux and CUDA")
    }
}

pub fn verify_down_projection(ptx: &str, device: i32) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::verify_down_projection_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("verify down projection comparison requires Linux and CUDA")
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
