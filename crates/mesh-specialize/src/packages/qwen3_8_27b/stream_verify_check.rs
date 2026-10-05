//! Qwen3.8-27B binding for the stream multi-row verify / rollback check.

use crate::{
    artifact::model_source::ModelArtifact,
    kernels::stream_verify_check::{
        StreamVerifyLoadRequest, VerifyDepth, required_capacity, stream_verify_check,
    },
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

/// Longest prompt the check prefills in one stream forward.
pub const MAX_PROMPT_TOKENS: usize = 512;

pub struct Request<'a> {
    pub artifact: &'a Path,
    pub ptx: &'a str,
    pub device: i32,
    pub tokens: &'a [u32],
    pub depth: VerifyDepth,
}

/// Open and validate the artifact, run the check, and attach artifact identity.
/// Load failures become a failed report so the caller can retain it.
pub fn run(request: Request<'_>) -> Result<Value> {
    ensure!(request.device >= 0, "device ordinal must be nonnegative");
    ensure!(
        (1..=MAX_PROMPT_TOKENS).contains(&request.tokens.len()),
        "stream verify check requires 1..={MAX_PROMPT_TOKENS} prompt tokens"
    );
    let mut artifact = ModelArtifact::open(request.artifact)?;
    let result = (|| {
        super::inventory::validate(artifact.directory())?;
        let objects = super::schedule::text_objects(artifact.directory())?;
        let config =
            super::decoder::config(required_capacity(request.tokens.len(), request.depth)?)?;
        ensure!(
            request
                .tokens
                .iter()
                .all(|&token| usize::try_from(token).is_ok_and(|id| id < config.vocabulary)),
            "stream verify prompt contains an ID outside the vocabulary"
        );
        stream_verify_check(StreamVerifyLoadRequest {
            artifact: &mut artifact,
            objects: &objects,
            config: &config,
            ptx: request.ptx,
            device: request.device,
            tokens: request.tokens,
            depth: request.depth,
        })
    })();
    let mut report = result.unwrap_or_else(|error| {
        json!({
            "all_passed": false, "error": format!("{error:#}")
        })
    });
    report["identity"] = json!(artifact.identity());
    report["model_source"] = artifact.verification_report();
    Ok(report)
}
