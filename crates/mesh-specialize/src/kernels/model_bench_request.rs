pub struct ModelBenchRequest<'a> {
    pub tokens: &'a [u32],
    pub output_tokens: usize,
    pub repetitions: usize,
    pub capacity: Option<usize>,
}

pub fn model_benchmark(
    ptx: &str,
    device: i32,
    artifact: &mut crate::artifact::model_source::ModelArtifact,
    objects: &[crate::artifact::schema::Object],
    config: &super::DecoderConfig,
    request: &ModelBenchRequest<'_>,
) -> anyhow::Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::resident_model_bench::run_with_lifetime_receipt(
        ptx, device, artifact, objects, config, request,
    );
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device, artifact, objects, config, request);
        anyhow::bail!("Model benchmark requires Linux")
    }
}
