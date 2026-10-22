//! Real-weight exact comparison of eager and graph native recursive proposals.
use anyhow::Result;
use serde_json::Value;
use std::path::Path;

pub fn run(artifact: &Path, ptx: &str, device: i32) -> Result<Value> {
    #[cfg(target_os = "linux")]
    {
        super::cuda::native_draft_graph::check::run(artifact, ptx, device)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (artifact, ptx, device);
        anyhow::bail!("MTP draft graph check requires Linux CUDA")
    }
}
