//! Process-fixed GDN prefill scheduling. `ninfer` is the default: the NInfer
//! two-launch chunked port (prepare + register-resident recurrence), which,
//! like NInfer, keeps the serial recurrence below 16 rows. `chunked` selects
//! the earlier per-chunk matrix-form schedule and `recurrent` the serial
//! per-row recurrence; the three are not bit-identical.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

/// NInfer `kMinTokens`: shorter forwards keep the recurrence.
pub const NINFER_MIN_ROWS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Recurrent,
    Chunked,
    Ninfer,
}

impl Schedule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Recurrent => "recurrent",
            Self::Chunked => "chunked",
            Self::Ninfer => "ninfer",
        }
    }

    pub fn is_chunked(self) -> bool {
        self == Self::Chunked
    }

    pub fn is_ninfer(self) -> bool {
        self == Self::Ninfer
    }

    /// Schedule admission for a forward of at most `rows` rows. Single-row
    /// forwards are decode and always keep the recurrence.
    pub fn select(self, rows: usize) -> Self {
        match self {
            Self::Chunked if rows > 1 => Self::Chunked,
            Self::Ninfer if rows >= NINFER_MIN_ROWS => Self::Ninfer,
            _ => Self::Recurrent,
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("recurrent") => Ok(Schedule::Recurrent),
        Some("chunked") => Ok(Schedule::Chunked),
        None | Some("ninfer") => Ok(Schedule::Ninfer),
        _ => bail!("MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE must be recurrent, chunked or ninfer"),
    }
}

pub fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match SCHEDULE.get_or_init(
        || match std::env::var("MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE") {
            Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
            Err(error) => Err(error.to_string()),
        },
    ) {
        Ok(schedule) => Ok(*schedule),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::{NINFER_MIN_ROWS, Schedule, parse};

    #[test]
    fn defaults_to_ninfer_and_parses_alternatives() {
        assert_eq!(parse(None).unwrap(), Schedule::Ninfer);
        assert_eq!(parse(Some("recurrent")).unwrap(), Schedule::Recurrent);
        assert_eq!(parse(Some("chunked")).unwrap(), Schedule::Chunked);
        assert_eq!(parse(Some("ninfer")).unwrap(), Schedule::Ninfer);
    }

    #[test]
    fn rejects_unknown_values() {
        for junk in ["", "auto", "Chunked", "chunked ", "chunk", "1", "Ninfer"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn chunked_applies_only_to_multi_row_forwards() {
        assert_eq!(Schedule::Chunked.select(1), Schedule::Recurrent);
        assert_eq!(Schedule::Chunked.select(2), Schedule::Chunked);
        assert_eq!(Schedule::Chunked.select(512), Schedule::Chunked);
        assert_eq!(Schedule::Recurrent.select(512), Schedule::Recurrent);
        assert!(Schedule::Chunked.is_chunked() && !Schedule::Recurrent.is_chunked());
        assert_eq!(Schedule::Chunked.name(), "chunked");
        assert_eq!(Schedule::Recurrent.name(), "recurrent");
    }

    #[test]
    fn ninfer_applies_from_sixteen_rows() {
        assert_eq!(Schedule::Ninfer.select(1), Schedule::Recurrent);
        assert_eq!(
            Schedule::Ninfer.select(NINFER_MIN_ROWS - 1),
            Schedule::Recurrent
        );
        assert_eq!(Schedule::Ninfer.select(NINFER_MIN_ROWS), Schedule::Ninfer);
        assert_eq!(Schedule::Ninfer.select(8192), Schedule::Ninfer);
        assert!(Schedule::Ninfer.is_ninfer() && !Schedule::Ninfer.is_chunked());
        assert_eq!(Schedule::Ninfer.name(), "ninfer");
    }
}
