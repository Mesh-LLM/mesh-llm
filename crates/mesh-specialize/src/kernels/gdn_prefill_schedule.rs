//! Process-fixed GDN prefill scheduling. `recurrent` is the serial per-row
//! recurrence and the default. `chunked` is an opt-in matrix-form schedule whose
//! reassociated arithmetic is not bit-identical to the recurrence.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Recurrent,
    Chunked,
}

impl Schedule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Recurrent => "recurrent",
            Self::Chunked => "chunked",
        }
    }

    pub fn is_chunked(self) -> bool {
        self == Self::Chunked
    }

    /// Schedule admission for a forward of at most `rows` rows. Single-row
    /// forwards are decode and always keep the recurrence.
    pub fn select(self, rows: usize) -> Self {
        if self == Self::Chunked && rows > 1 {
            Self::Chunked
        } else {
            Self::Recurrent
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        None | Some("recurrent") => Ok(Schedule::Recurrent),
        Some("chunked") => Ok(Schedule::Chunked),
        _ => bail!("MESH_SPECIALIZE_GDN_PREFILL_SCHEDULE must be recurrent or chunked"),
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
    use super::{Schedule, parse};

    #[test]
    fn defaults_to_recurrent_and_parses_chunked() {
        assert_eq!(parse(None).unwrap(), Schedule::Recurrent);
        assert_eq!(parse(Some("recurrent")).unwrap(), Schedule::Recurrent);
        assert_eq!(parse(Some("chunked")).unwrap(), Schedule::Chunked);
    }

    #[test]
    fn rejects_unknown_values() {
        for junk in ["", "auto", "Chunked", "chunked ", "chunk", "1"] {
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
}
