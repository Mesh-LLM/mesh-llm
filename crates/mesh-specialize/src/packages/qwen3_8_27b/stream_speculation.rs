//! Qwen3.8-27B binding for the stream native-MTP speculative decode check.

use crate::{
    artifact::model_source::ModelArtifact,
    kernels::stream_verify_check::{
        VerifyDepth,
        speculation::{
            OutputTokens, StreamSpeculationLoadRequest, required_capacity,
            stream_speculation_check,
        },
    },
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

pub use super::stream_verify_check::MAX_PROMPT_TOKENS;

pub struct Request<'a> {
    pub artifact: &'a Path,
    pub ptx: &'a str,
    pub device: i32,
    pub tokens: &'a [u32],
    pub depth: VerifyDepth,
    pub output_tokens: OutputTokens,
}

/// Open and validate the artifact, run the check, and attach artifact identity.
/// Load failures become a failed report so the caller can retain it.
pub fn run(request: Request<'_>) -> Result<Value> {
    ensure!(request.device >= 0, "device ordinal must be nonnegative");
    ensure!(
        (1..=MAX_PROMPT_TOKENS).contains(&request.tokens.len()),
        "stream speculation requires 1..={MAX_PROMPT_TOKENS} prompt tokens"
    );
    let mut artifact = ModelArtifact::open(request.artifact)?;
    let result = (|| {
        super::inventory::validate(artifact.directory())?;
        let objects = super::schedule::text_objects(artifact.directory())?;
        let capacity = required_capacity(request.tokens.len(), request.output_tokens)?;
        let config = super::decoder::config(capacity)?;
        ensure!(
            request
                .tokens
                .iter()
                .all(|&token| usize::try_from(token).is_ok_and(|id| id < config.vocabulary)),
            "stream speculation prompt contains an ID outside the vocabulary"
        );
        stream_speculation_check(StreamSpeculationLoadRequest {
            artifact: &mut artifact,
            objects: &objects,
            config: &config,
            ptx: request.ptx,
            device: request.device,
            tokens: request.tokens,
            depth: request.depth,
            output_tokens: request.output_tokens,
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
