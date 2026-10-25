//! Process-fixed selector for the stream GDN decode fusions.
//!
//! `ninfer` (the default, matching NInfer decode) runs fused kernels; `separate` keeps the GDN input norm, the A/B projections, the gate
//! launch, the QKV projection, and the causal convolution as distinct launches.
//! `ninfer` runs NInfer's fused decode kernels (pin e31bc99) for single-row decode:
//! `gdn_norm_gating_ninfer` (norm + both gating dots + gate arithmetic) and
//! `fp8_a16_gdn_conv_decode` (QKV/Z A16 GEMV + QKV convolution + SiLU + history update).
//! Both keep FP32 intermediates that the separate path rounds to BF16, so this is
//! NInfer's arithmetic and not a bit-exact replacement. Z retains the standalone
//! A16 scale multiply and BF16 rounding without convolution.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_GDN_FUSION_SCHEDULE";
pub(super) const NORM_GATING_KERNEL: &str = "gdn_norm_gating_ninfer";
pub(super) const CONV_KERNEL: &str = "fp8_a16_gdn_conv_decode";
/// `on` (default since 2026-10-12; quality gate score-w15 vfg PASS) also runs the
/// fused norm + gating kernel for 2..=8 verify rows (one grid row per token); `off`
/// keeps the separate launches for verify.
pub(super) const VERIFY_ENV: &str = "MESH_SPECIALIZE_VERIFY_FUSED_GDN";
const VERIFY_MAX_ROWS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Separate,
    Ninfer,
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Ninfer => "ninfer",
        }
    }

    /// Whether this process may launch the fused kernels at all.
    pub(super) fn is_ninfer(self) -> bool {
        match self {
            Self::Separate => false,
            Self::Ninfer => true,
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("separate") => Ok(Schedule::Separate),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        Some(other) => bail!("{ENV} must be separate or ninfer (found {other:?})"),
    }
}

fn parse_verify(value: Option<&str>) -> Result<bool> {
    match value {
        Some("off") => Ok(false),
        None | Some("on") => Ok(true),
        Some(other) => bail!("{VERIFY_ENV} must be on or off (found {other:?})"),
    }
}

fn resolve_verify(value: Result<String, std::env::VarError>) -> Result<bool> {
    match value {
        Ok(value) => parse_verify(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_verify(None),
        Err(error) => Err(error.into()),
    }
}

/// Whether the fused norm + gating kernel also serves `rows` verify rows.
pub(super) fn verify_rows(rows: usize) -> Result<bool> {
    static VERIFY: OnceLock<Result<bool, String>> = OnceLock::new();
    let enabled = match VERIFY.get_or_init(|| {
        resolve_verify(std::env::var(VERIFY_ENV)).map_err(|error| error.to_string())
    }) {
        Ok(enabled) => *enabled,
        Err(error) => return Err(anyhow!(error.clone())),
    };
    Ok(enabled && (2..=VERIFY_MAX_ROWS).contains(&rows))
}

pub(super) fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match SCHEDULE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(schedule) => Ok(*schedule),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::{Schedule, parse, parse_verify, resolve_verify};

    #[test]
    fn absent_process_value_uses_the_promoted_parser_default() {
        assert!(resolve_verify(Err(std::env::VarError::NotPresent)).unwrap());
        assert!(resolve_verify(Ok("on".into())).unwrap());
        assert!(!resolve_verify(Ok("off".into())).unwrap());
        assert!(resolve_verify(Ok("".into())).is_err());
        assert!(resolve_verify(Err(std::env::VarError::NotUnicode("bad".into()))).is_err());
    }

    #[test]
    fn verify_fusion_defaults_on_and_rejects_junk() {
        assert!(parse_verify(None).unwrap());
        assert!(!parse_verify(Some("off")).unwrap());
        assert!(parse_verify(Some("on")).unwrap());
        assert!(parse_verify(Some("1")).is_err());
    }

    #[test]
    fn defaults_to_ninfer_and_parses_separate() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("separate")).unwrap(), Schedule::Separate);
        assert_eq!(parse(Some("ninfer")).unwrap(), Schedule::Ninfer);
        for schedule in [Schedule::Separate, Schedule::Ninfer] {
            assert_eq!(parse(Some(schedule.name())).unwrap(), schedule);
        }
    }

    #[test]
    fn rejects_empty_and_unknown_values() {
        for junk in ["", "Ninfer", "ninfer ", "fused", "on", "1"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn only_ninfer_enables_the_kernels() {
        assert!(Schedule::Ninfer.is_ninfer());
        assert!(!Schedule::Separate.is_ninfer());
    }
}
