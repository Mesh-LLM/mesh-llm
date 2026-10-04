//! Process-fixed prompt (multi-row) attention schedule for the stream path.
//! `baseline` keeps the existing exact causal kernel for rows above the split-decode
//! range. `ninfer`, the default, selects the ported NInfer BF16 prompt kernel.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_PROMPT_ATTENTION";
/// Rows at or below this count stay on the decode/split schedule.
pub(super) const MIN_ROWS: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Schedule {
    Baseline,
    Ninfer,
}

impl Schedule {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Ninfer => "ninfer",
        }
    }

    /// Whether a forward of `rows` rows uses the prompt kernel.
    pub(super) fn uses_prompt(self, rows: usize) -> bool {
        self == Self::Ninfer && rows >= MIN_ROWS
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("baseline") => Ok(Schedule::Baseline),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        _ => bail!("{ENV} must be baseline or ninfer"),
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
    fn defaults_to_ninfer_and_parses_baseline() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("baseline")).unwrap(), Schedule::Baseline);
        assert_eq!(parse(Some("ninfer")).unwrap(), Schedule::Ninfer);
    }

    #[test]
    fn rejects_unknown_values() {
        for junk in ["", "Ninfer", "ninfer ", "online", "1", "default"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn ninfer_applies_only_above_split_rows() {
        for rows in [0, 1, 2, 8] {
            assert!(!Schedule::Ninfer.uses_prompt(rows));
        }
        for rows in [9, 17, 106, 512] {
            assert!(Schedule::Ninfer.uses_prompt(rows));
            assert!(!Schedule::Baseline.uses_prompt(rows));
        }
    }
}
