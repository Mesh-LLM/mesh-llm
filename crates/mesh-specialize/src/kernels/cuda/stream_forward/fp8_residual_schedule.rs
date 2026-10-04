//! Process-fixed selector for the stream FP8 residual epilogue.
//!
//! `fused` is the default. `separate` keeps each FP8 output projection and the following
//! `residual_norm_bf16` / `residual_add_bf16` as distinct launches. `fused` runs
//! NInfer's decode linear-add (`fp8_a16_linear_add_decode`) for single-row FP8
//! projections that the A16 decode schedule already admits: the FP32 projection is
//! added to the BF16 residual before one BF16 rounding, so the projection is never
//! rounded to BF16 on its own. That is NInfer's arithmetic, not a bit-exact
//! replacement for the separate path.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_FP8_RESIDUAL_SCHEDULE";
pub(super) const KERNEL: &str = "fp8_a16_linear_add_decode";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Separate,
    Fused,
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Fused => "fused",
        }
    }

    /// Whether this process may launch the fused kernel at all.
    pub(super) fn is_fused(self) -> bool {
        match self {
            Self::Separate => false,
            Self::Fused => true,
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("separate") => Ok(Schedule::Separate),
        None | Some("fused") => Ok(Schedule::Fused),
        Some(other) => bail!("{ENV} must be separate or fused (found {other:?})"),
    }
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
    use super::{Schedule, parse};

    #[test]
    fn defaults_to_fused_and_parses_separate() {
        assert_eq!(parse(None).unwrap(), Schedule::Fused);
        assert_eq!(parse(Some("separate")).unwrap(), Schedule::Separate);
        assert_eq!(parse(Some("fused")).unwrap(), Schedule::Fused);
        for schedule in [Schedule::Separate, Schedule::Fused] {
            assert_eq!(parse(Some(schedule.name())).unwrap(), schedule);
        }
    }

    #[test]
    fn rejects_empty_and_unknown_values() {
        for junk in ["", "Fused", "fused ", "a16", "linear-add", "1"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn only_fused_enables_the_kernel() {
        assert!(Schedule::Fused.is_fused());
        assert!(!Schedule::Separate.is_fused());
    }
}
