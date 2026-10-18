use super::{Report, retain};
use crate::kernels::stream_verify_check::recovery_lease::Completion;
use anyhow::Result;
use serde_json::Value;

pub(crate) trait TrialReadback {
    /// Returns only after a completion boundary permits readback and owner release.
    fn drain(&self) -> Result<()>;
    fn raw_evidence(&self) -> Result<Value>;
}

pub(crate) fn finish_trial<T>(
    completion: &mut Completion,
    operation: Result<T>,
    (report, sources): (&mut Report, &impl TrialReadback),
) -> Result<T> {
    let result = completion.finish(operation, sources.drain());
    result.map_err(|primary| {
        if report.first_failure.is_some() {
            return primary;
        }
        retain(report, primary, sources.raw_evidence())
    })
}

#[cfg(test)]
#[path = "finalization_tests.rs"]
mod tests;
