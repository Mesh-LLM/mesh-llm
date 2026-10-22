//! Op check for `MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8`: window vs wide Q8 draft
//! K/V cache rows on random 2048-row hidden chunks (tolerance check, class CHANGED).

use anyhow::Result;
use serde_json::Value;
use std::path::Path;

/// Load the NInfer artifact's native MTP draft and compare the KV-only wide draft
/// prefill under the 5-row window and wide Q8 schedules on `device`.
pub fn run(artifact: &Path, ptx: &str, device: i32) -> Result<Value> {
    #[cfg(target_os = "linux")]
    return linux::run(artifact, ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (artifact, ptx, device);
        anyhow::bail!("wide Q8 draft prefill check requires Linux")
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use crate::{
        artifact::model_source::ModelArtifact,
        kernels::cuda::mtp_draft_prefill_wide_check::{self, CAPACITY, Request},
        packages::qwen3_8_27b::{decoder, inventory, schedule},
    };
    use anyhow::{Context as _, Result};
    use serde_json::{Value, json};
    use std::path::Path;

    pub(super) fn run(artifact: &Path, ptx: &str, device: i32) -> Result<Value> {
        let mut artifact = ModelArtifact::open(artifact)?;
        let result = (|| {
            inventory::validate(artifact.directory())?;
            let config = decoder::config(CAPACITY)?;
            let embedding_scale = config
                .embedding_table
                .strip_suffix(".weight")
                .context("embedding name must end in .weight")?
                .to_owned()
                + ".weight_scale";
            // The draft binds only the target embedding table (and its FP8 scale) and
            // the target final norm; skip the other text tensors.
            let objects: Vec<_> = schedule::text_objects(artifact.directory())?
                .into_iter()
                .filter(|object| {
                    [
                        &config.embedding_table,
                        &embedding_scale,
                        &config.final_norm,
                    ]
                    .contains(&&object.name)
                })
                .collect();
            mtp_draft_prefill_wide_check::run(Request {
                artifact: &mut artifact,
                objects: &objects,
                config: &config,
                ptx,
                device,
            })
        })();
        let mut report = result
            .unwrap_or_else(|error| json!({"all_passed": false, "error": format!("{error:#}")}));
        report["identity"] = json!(artifact.identity());
        report["model_source"] = artifact.verification_report();
        Ok(report)
    }
}
