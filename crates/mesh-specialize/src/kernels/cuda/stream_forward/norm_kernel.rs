//! Single-pass RMSNorm kernels (`MESH_SPECIALIZE_NORM_KERNEL=legacy|v2`, default v2 since 2026-10-12).
//!
//! `v2` routes every stream-forward `residual_norm_bf16` launch to
//! `residual_norm_bf16_v2` and every `embedding_norm_bf16` launch (entry, GDN and
//! attention input norms, post-block norm after a fused linear-add, head norm) to
//! `embedding_norm_bf16_v2`, for every row count (decode, verify, prefill). Both are one
//! 512-thread CTA per row with bf16x2 loads held in registers and a warp-shuffle block
//! reduction (NInfer `rmsnorm_cta_bf16x2_kernel` structure), and neither writes the FP32
//! `raw` slot, which no stream-forward code reads.
//!
//! Per-element arithmetic matches legacy, but the sum of squares is reduced in a
//! different order, so `normalized` is not guaranteed bit-identical: this switch is
//! arithmetic-changing; it passed the decode, verify and FP8-KV quality gate
//! (score-w15, NLL vs NInfer -0.0026/-0.0041/-0.0031) and is the default. The residual copy
//! and the BF16 residual sum are bit-identical.
//!
//! When `v2` admits a launch it replaces `embedding_norm_bf16_wide` too; launches it
//! does not admit (odd or >6144 width, a pointer not 4-byte aligned) keep the legacy
//! choice, including the `MESH_SPECIALIZE_DECODE_NORM` decision.

use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_NORM_KERNEL";
pub(super) const RESIDUAL_KERNEL: &str = "residual_norm_bf16_v2";
pub(super) const EMBEDDING_KERNEL: &str = "embedding_norm_bf16_v2";
pub(super) const THREADS: u32 = 512;
/// `512 threads * 6 bf16x2 registers * 2`, the kernels' admitted width.
const MAX_WIDTH: usize = 6144;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Legacy,
    V2,
}

impl Schedule {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::V2 => "v2",
        }
    }

    const fn is_v2(self) -> bool {
        match self {
            Self::Legacy => false,
            Self::V2 => true,
        }
    }

    /// Even width in 2..=6144 and every BF16 pointer 4-byte aligned (bf16x2 access).
    pub(super) fn admits(self, width: usize, pointers: &[u64]) -> bool {
        self.is_v2()
            && (2..=MAX_WIDTH).contains(&width)
            && width.is_multiple_of(2)
            && pointers.iter().all(|pointer| pointer.is_multiple_of(4))
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("legacy") => Ok(Schedule::Legacy),
        None | Some("v2") => Ok(Schedule::V2),
        Some(other) => bail!("{ENV} must be legacy or v2, got {other:?}"),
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

/// Resolved v2 handles.
pub(super) struct Kernels<T> {
    pub(super) residual: T,
    pub(super) embedding: T,
}

/// Read the schedule and resolve both v2 kernels when it is selected.
pub(super) fn resolve<T>(
    get: impl Fn(&str) -> Result<T>,
) -> Result<(Schedule, Option<Kernels<T>>)> {
    let schedule = current()?;
    let kernels = schedule
        .is_v2()
        .then(|| {
            Ok::<_, anyhow::Error>(Kernels {
                residual: get(RESIDUAL_KERNEL)?,
                embedding: get(EMBEDDING_KERNEL)?,
            })
        })
        .transpose()?;
    Ok((schedule, kernels))
}

pub(super) fn report(schedule: Schedule) -> serde_json::Value {
    serde_json::json!({
        "schedule": schedule.name(),
        "env": ENV,
        "kernels": [RESIDUAL_KERNEL, EMBEDDING_KERNEL],
        "threads": THREADS,
        "scope": "all stream residual/embedding norms, every row count; even width <= 6144 and 4-byte aligned BF16 pointers, else legacy",
        "arithmetic": "sum-of-squares reduction order differs from legacy; normalized output not bit-identical; FP32 raw slot not written",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_v2_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), Schedule::V2);
        assert_eq!(parse(Some("legacy")).unwrap(), Schedule::Legacy);
        assert_eq!(parse(Some("v2")).unwrap(), Schedule::V2);
        assert!(parse(Some("V2")).is_err());
        assert!(parse(Some("on")).is_err());
        assert!(parse(Some("")).is_err());
    }

    #[test]
    fn v2_admits_even_aligned_widths_up_to_limit() {
        let aligned = [0x1000_u64, 0x2004];
        assert!(Schedule::V2.admits(5120, &aligned));
        assert!(Schedule::V2.admits(6144, &aligned));
        assert!(Schedule::V2.admits(2, &aligned));
        assert!(!Schedule::V2.admits(6146, &aligned));
        assert!(!Schedule::V2.admits(5121, &aligned));
        assert!(!Schedule::V2.admits(0, &aligned));
        assert!(!Schedule::V2.admits(5120, &[0x1000, 0x2002]));
        assert!(!Schedule::Legacy.admits(5120, &aligned));
    }
}
