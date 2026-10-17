//! `MESH_SPECIALIZE_SPECULATION=off|mtp1|mtp4` selection for `qwen-model-bench`.
//!
//! Absent or `off` keeps the plain decode path. `mtp1`/`mtp4` decode with the
//! stream native-MTP speculative loop at that depth (proposals per verify).
//! Lives outside the CUDA tree because the package sizes the session capacity
//! from it before any device work.

use crate::kernels::stream_verify_check::VerifyDepth;
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_SPECULATION";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Mtp(VerifyDepth),
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mtp(VerifyDepth::One) => "mtp1",
            Self::Mtp(VerifyDepth::Four) => "mtp4",
        }
    }
}

fn parse(value: Option<&str>) -> Result<Mode> {
    match value {
        None | Some("off") => Ok(Mode::Off),
        Some("mtp1") => Ok(Mode::Mtp(VerifyDepth::One)),
        Some("mtp4") => Ok(Mode::Mtp(VerifyDepth::Four)),
        Some(other) => bail!("{ENV} must be off, mtp1 or mtp4 (found {other:?})"),
    }
}

/// Read once per process; absent means off, anything else invalid is an error.
pub fn current() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            let parsed = match std::env::var(ENV) {
                Ok(value) => parse(Some(&value)),
                Err(std::env::VarError::NotPresent) => parse(None),
                Err(error) => Err(anyhow!("{ENV} is not valid Unicode: {error}")),
            };
            parsed.map_err(|error| error.to_string())
        })
        .clone()
        .map_err(|message| anyhow!(message))
}

#[cfg(test)]
mod tests {
    use super::{Mode, parse};
    use crate::kernels::stream_verify_check::VerifyDepth;

    #[test]
    fn absent_and_off_select_the_plain_path() {
        assert_eq!(parse(None).unwrap(), Mode::Off);
        assert_eq!(parse(Some("off")).unwrap(), Mode::Off);
    }

    #[test]
    fn mtp_values_select_their_depth() {
        assert_eq!(parse(Some("mtp1")).unwrap(), Mode::Mtp(VerifyDepth::One));
        assert_eq!(parse(Some("mtp4")).unwrap(), Mode::Mtp(VerifyDepth::Four));
    }

    #[test]
    fn names_round_trip_through_parse() {
        for mode in [
            Mode::Off,
            Mode::Mtp(VerifyDepth::One),
            Mode::Mtp(VerifyDepth::Four),
        ] {
            assert_eq!(parse(Some(mode.name())).unwrap(), mode);
        }
    }

    #[test]
    fn unknown_values_are_rejected() {
        for value in ["", "on", "mtp", "mtp2", "mtp0", "MTP1", "mtp4 ", "legacy"] {
            assert!(parse(Some(value)).is_err(), "{value:?}");
        }
    }
}
