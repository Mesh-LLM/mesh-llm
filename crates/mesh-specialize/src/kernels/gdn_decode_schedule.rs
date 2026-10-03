//! Process-fixed GDN decode scheduling. `baseline` is the per-column serial
//! recurrence (`gdn_recurrent`) and the default. `ninfer` is an opt-in port of
//! Ninfer's register-resident warp schedule for single-row forwards; its
//! warp-reduced dots are not bit-identical to the baseline.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_GDN_DECODE_SCHEDULE";
pub const NINFER_KERNEL: &str = "gdn_recurrent_ninfer";
/// The ported schedule hard-codes Ninfer's `kStateDim`.
pub const NINFER_WIDTH: usize = 128;
/// Ninfer `kBlockDv`: value columns per CTA.
pub const NINFER_BLOCK_DV: usize = 16;
/// Ninfer block `(kWarpSize, kNumWarps, 1)`.
pub const NINFER_BLOCK: [u32; 3] = [32, 4, 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Baseline,
    Ninfer,
}

impl Schedule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Ninfer => "ninfer",
        }
    }

    /// Whether this forward launches the Ninfer kernel: decode rows at its width.
    pub fn uses_ninfer(self, rows: usize, width: usize) -> bool {
        match self {
            Self::Baseline => false,
            Self::Ninfer => rows == 1 && width == NINFER_WIDTH,
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        None | Some("baseline") => Ok(Schedule::Baseline),
        Some("ninfer") => Ok(Schedule::Ninfer),
        Some(other) => bail!("{ENV} must be baseline or ninfer (found {other:?})"),
    }
}

pub fn current() -> Result<Schedule> {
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
    use super::{NINFER_WIDTH, Schedule, parse};

    #[test]
    fn defaults_to_baseline_and_parses_ninfer() {
        assert_eq!(parse(None).unwrap(), Schedule::Baseline);
        assert_eq!(parse(Some("baseline")).unwrap(), Schedule::Baseline);
        assert_eq!(parse(Some("ninfer")).unwrap(), Schedule::Ninfer);
    }

    #[test]
    fn rejects_empty_and_unknown_values() {
        for junk in ["", "Ninfer", "ninfer ", "recurrent", "auto", "1"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn ninfer_applies_only_to_single_row_at_state_dim() {
        assert!(Schedule::Ninfer.uses_ninfer(1, NINFER_WIDTH));
        assert!(!Schedule::Ninfer.uses_ninfer(2, NINFER_WIDTH));
        assert!(!Schedule::Ninfer.uses_ninfer(1, 64));
        assert!(!Schedule::Baseline.uses_ninfer(1, NINFER_WIDTH));
    }
}
