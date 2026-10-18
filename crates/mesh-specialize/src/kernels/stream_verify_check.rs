//! Public entries for the stream multi-row verify / GDN rollback check and the standalone
//! small-T verify projection check.

pub mod speculation;

#[cfg(any(test, target_os = "linux"))]
#[path = "cuda/stream_forward/gdn_record/recovery_capture/contract.rs"]
pub(crate) mod recovery_capture_contract;

#[cfg(any(test, target_os = "linux"))]
#[path = "cuda/stream_forward/gdn_record/recovery_capture/lease.rs"]
pub(crate) mod recovery_lease;

#[cfg(any(test, target_os = "linux"))]
#[path = "cuda/stream_forward/gdn_record/recovery_capture/fold_precondition.rs"]
pub(crate) mod recovery_fold_precondition;

#[cfg(any(test, target_os = "linux"))]
#[path = "cuda/stream_forward/gdn_record/recovery_capture/payload.rs"]
pub(crate) mod recovery_record_payload;

#[cfg(any(test, target_os = "linux"))]
#[path = "cuda/stream_forward/verify_check/recovery/request.rs"]
pub(crate) mod recovery_request;

#[cfg(any(test, target_os = "linux"))]
#[path = "cuda/stream_forward/verify_check/recovery/report.rs"]
pub(crate) mod recovery_report;

#[cfg(any(test, target_os = "linux"))]
#[path = "cuda/stream_forward/verify_check/recovery/expectations.rs"]
pub(crate) mod recovery_expectations;

#[cfg(all(test, not(target_os = "linux")))]
#[path = "cuda/stream_forward/verify_check/layer00_comparison.rs"]
mod layer00_comparison;

#[cfg(all(test, not(target_os = "linux")))]
#[path = "cuda/stream_forward/verify_check/layer00_diagnostic/operands.rs"]
mod recurrence_operands;

#[cfg(all(test, not(target_os = "linux")))]
#[path = "cuda/stream_forward/verify_check/layer00_diagnostic/normalization_values.rs"]
mod normalization_values;

#[cfg(all(test, not(target_os = "linux")))]
#[path = "cuda/stream_forward/verify_check/layer00_diagnostic/same_fixture.rs"]
mod same_fixture;

use super::DecoderConfig;
use crate::artifact::{model_source::ModelArtifact, schema::Object};
use anyhow::{Result, ensure};
use serde_json::Value;

/// Speculation depths the check exercises: proposals per verify forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyDepth {
    One,
    Four,
}

impl VerifyDepth {
    pub fn get(self) -> usize {
        match self {
            Self::One => 1,
            Self::Four => 4,
        }
    }
}

impl TryFrom<usize> for VerifyDepth {
    type Error = anyhow::Error;

    fn try_from(depth: usize) -> Result<Self> {
        match depth {
            1 => Ok(Self::One),
            4 => Ok(Self::Four),
            other => anyhow::bail!("verify depth must be 1 or 4 (found {other})"),
        }
    }
}

pub struct StreamVerifyLoadRequest<'a> {
    pub artifact: &'a mut ModelArtifact,
    pub objects: &'a [Object],
    pub config: &'a DecoderConfig,
    pub ptx: &'a str,
    pub device: i32,
    pub tokens: &'a [u32],
    pub depth: VerifyDepth,
}

/// Prompt plus reference decodes plus one full verify window must fit `capacity`.
pub fn required_capacity(prompt: usize, depth: VerifyDepth) -> Result<usize> {
    ensure!(prompt > 0, "stream verify check requires a nonempty prompt");
    prompt
        .checked_add(depth.get() + 1)
        .ok_or_else(|| anyhow::anyhow!("stream verify capacity overflows usize"))
}

/// Run the multi-row verify, GDN restore, rewind and replay check on one GPU.
pub fn stream_verify_check(request: StreamVerifyLoadRequest<'_>) -> Result<Value> {
    #[cfg(target_os = "linux")]
    {
        super::cuda::stream_forward::verify_check::run(request)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = request;
        anyhow::bail!("Stream verify check requires Linux")
    }
}

/// Check the small-T verify projection kernels against the independent FP64 oracle on
/// synthetic operands; no dispatch change.
pub fn verify_small_t_trial(ptx: &str, device: i32) -> Result<Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::verify_small_t_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        anyhow::bail!("Verify small-T qualification requires Linux")
    }
}

#[cfg(test)]
mod tests {
    use super::{VerifyDepth, required_capacity};

    #[test]
    fn only_depths_one_and_four_parse() {
        assert_eq!(VerifyDepth::try_from(1).unwrap(), VerifyDepth::One);
        assert_eq!(VerifyDepth::try_from(4).unwrap().get(), 4);
        for depth in [0, 2, 3, 5] {
            assert!(VerifyDepth::try_from(depth).is_err());
        }
    }

    #[test]
    fn capacity_covers_prompt_and_one_verify_window() {
        assert_eq!(required_capacity(32, VerifyDepth::Four).unwrap(), 37);
        assert_eq!(required_capacity(1, VerifyDepth::One).unwrap(), 3);
        assert!(required_capacity(0, VerifyDepth::One).is_err());
    }
}
