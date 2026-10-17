//! Public entry for the stream native-MTP speculative decode check.
//!
//! One run decodes a fixed number of output tokens twice on the same loaded
//! target: ordinary M=1 stream greedy decode (the reference), and a speculative
//! loop where the native MTP draft proposes `depth` tokens per round and one
//! stream multi-row verify forward accepts the longest greedy-matching prefix.

pub mod mode;
pub mod stop;

use super::VerifyDepth;
use crate::{
    artifact::{model_source::ModelArtifact, schema::Object},
    kernels::DecoderConfig,
};
use anyhow::{Result, ensure};
use serde_json::Value;

/// Bounds on the number of generated tokens, including the prefill token.
pub const MIN_OUTPUT_TOKENS: usize = 2;
pub const MAX_OUTPUT_TOKENS: usize = 512;

/// Generated tokens per decode, including the token selected by prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputTokens(usize);

impl OutputTokens {
    pub fn get(self) -> usize {
        self.0
    }
}

impl TryFrom<usize> for OutputTokens {
    type Error = anyhow::Error;

    fn try_from(count: usize) -> Result<Self> {
        ensure!(
            (MIN_OUTPUT_TOKENS..=MAX_OUTPUT_TOKENS).contains(&count),
            "output tokens must be in {MIN_OUTPUT_TOKENS}..={MAX_OUTPUT_TOKENS} (found {count})"
        );
        Ok(Self(count))
    }
}

pub struct StreamSpeculationLoadRequest<'a> {
    pub artifact: &'a mut ModelArtifact,
    pub objects: &'a [Object],
    pub config: &'a DecoderConfig,
    pub ptx: &'a str,
    pub device: i32,
    pub tokens: &'a [u32],
    pub depth: VerifyDepth,
    pub output_tokens: OutputTokens,
}

/// The last generated token is never consumed, so both decodes end at
/// `prompt + output - 1`; one spare row keeps every verify window in range.
pub fn required_capacity(prompt: usize, output_tokens: OutputTokens) -> Result<usize> {
    ensure!(prompt > 0, "stream speculation requires a nonempty prompt");
    prompt
        .checked_add(output_tokens.get())
        .ok_or_else(|| anyhow::anyhow!("stream speculation capacity overflows usize"))
}

/// Run the reference greedy decode and the native MTP speculative loop on one GPU.
pub fn stream_speculation_check(request: StreamSpeculationLoadRequest<'_>) -> Result<Value> {
    #[cfg(target_os = "linux")]
    {
        crate::kernels::cuda::stream_forward::speculation::run(request)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = request;
        anyhow::bail!("Stream speculation check requires Linux")
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_OUTPUT_TOKENS, OutputTokens, required_capacity};

    #[test]
    fn output_tokens_parse_only_inside_bounds() {
        assert_eq!(OutputTokens::try_from(2).unwrap().get(), 2);
        assert_eq!(
            OutputTokens::try_from(MAX_OUTPUT_TOKENS).unwrap().get(),
            MAX_OUTPUT_TOKENS
        );
        for count in [0, 1, MAX_OUTPUT_TOKENS + 1] {
            assert!(OutputTokens::try_from(count).is_err(), "{count}");
        }
    }

    #[test]
    fn capacity_covers_prompt_and_every_generated_token() {
        let output = OutputTokens::try_from(64).unwrap();
        assert_eq!(required_capacity(106, output).unwrap(), 170);
        assert!(required_capacity(0, output).is_err());
    }
}
