//! Decode/verify RMSNorm schedule (`MESH_SPECIALIZE_DECODE_NORM=wide|legacy`).
//!
//! In a one-row decode forward every `embedding_norm_bf16` launch is a single
//! 256-thread CTA (82 per token on Qwen 27B with the default GDN fusion and fused FP8
//! linear+add). Its column loop stores each residual element before loading the next
//! table element, and `table` may alias `residual`, so the loads serialize; the second
//! pass then rereads table and weight. `embedding_norm_bf16_wide` issues all of a
//! thread's loads up front and keeps them in registers. It keeps the column-to-thread
//! map, the per-thread accumulation order, the shared/shuffle reduction tree and every
//! rounded FP32 operation of the legacy kernel, so its outputs are bit-identical by
//! construction. That is why `wide` is the default; `legacy` restores the old launch.
//! Prefill (more than `MAX_ROWS` rows) always keeps the legacy kernel.

use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_DECODE_NORM";
pub(super) const KERNEL: &str = "embedding_norm_bf16_wide";
/// Largest forward routed to the wide kernel: decode and every verify forward.
const MAX_ROWS: usize = 8;
/// `256 threads * 24 registers per thread`, the kernel's admitted width.
const MAX_WIDTH: usize = 6144;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Legacy,
    Wide,
}

impl Schedule {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Wide => "wide",
        }
    }

    const fn is_wide(self) -> bool {
        match self {
            Self::Legacy => false,
            Self::Wide => true,
        }
    }

    pub(super) fn admits(self, rows: usize, width: usize) -> bool {
        self.is_wide() && (1..=MAX_ROWS).contains(&rows) && (1..=MAX_WIDTH).contains(&width)
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        None | Some("wide") => Ok(Schedule::Wide),
        Some("legacy") => Ok(Schedule::Legacy),
        Some(other) => bail!("{ENV} must be wide or legacy, got {other:?}"),
    }
}

pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    SCHEDULE
        .get_or_init(|| match std::env::var(ENV) {
            Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => parse(None).map_err(|e| e.to_string()),
            Err(error) => Err(error.to_string()),
        })
        .clone()
        .map_err(|error| anyhow!(error))
}

/// Read the schedule and resolve the wide kernel when it is selected.
pub(super) fn resolve<T>(get: impl Fn(&str) -> Result<T>) -> Result<(Schedule, Option<T>)> {
    let schedule = current()?;
    let function = schedule.is_wide().then(|| get(KERNEL)).transpose()?;
    Ok((schedule, function))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_admits_decode_and_verify_rows_only() {
        assert!(Schedule::Wide.admits(1, 5120));
        assert!(Schedule::Wide.admits(5, 5120));
        assert!(Schedule::Wide.admits(8, 6144));
        assert!(!Schedule::Wide.admits(9, 5120));
        assert!(!Schedule::Wide.admits(1, 6145));
        assert!(!Schedule::Wide.admits(0, 5120));
        assert!(!Schedule::Legacy.admits(1, 5120));
    }

    #[test]
    fn defaults_to_wide_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::Wide);
        assert_eq!(parse(Some("legacy")).unwrap(), Schedule::Legacy);
        assert!(parse(Some("fused")).is_err());
    }
}
