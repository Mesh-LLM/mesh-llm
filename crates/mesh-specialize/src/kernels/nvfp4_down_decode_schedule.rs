//! Process-fixed selector for the stream NVFP4 MLP down projection at M=1 decode.
//!
//! `off` (default) keeps the three-launch sequence: activation quantize, exact GEMV,
//! residual add. `a16-add` replaces all three with `nvfp4_a16_linear_add_decode_k17408`,
//! which reads the BF16 activation directly and adds the residual in FP32 before one BF16
//! rounding. That is an A16 arithmetic profile, not a bit-exact replacement. The
//! requested selection, including a rejected value, is fixed for the process.
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub const ENV: &str = "MESH_SPECIALIZE_NVFP4_DOWN_DECODE";
pub const A16_ADD_KERNEL: &str = "nvfp4_a16_linear_add_decode_k17408";

/// The kernel's compile-time reduction width (the MLP intermediate size).
const WIDTH: usize = 17_408;
const MIN_CHANNELS: usize = 16;
const MAX_CHANNELS: usize = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Off,
    A16Add,
}

impl Schedule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::A16Add => "a16-add",
        }
    }

    /// Single-row decode within the kernel's geometry contract: `width == 17408` and
    /// `channels` a multiple of 16 in 16..=32768.
    pub fn admits(self, rows: usize, width: usize, channels: usize) -> bool {
        match self {
            Self::Off => false,
            Self::A16Add => {
                rows == 1
                    && width == WIDTH
                    && (MIN_CHANNELS..=MAX_CHANNELS).contains(&channels)
                    && channels.is_multiple_of(16)
            }
        }
    }
}

fn parse(value: Option<&OsStr>) -> Result<Schedule> {
    match value {
        None => Ok(Schedule::Off),
        Some(value) => match value.to_str() {
            Some("off") => Ok(Schedule::Off),
            Some("a16-add") => Ok(Schedule::A16Add),
            Some(other) => bail!("{ENV} must be off or a16-add (found {other:?})"),
            None => bail!("{ENV} must be valid Unicode off or a16-add (found {value:?})"),
        },
    }
}

pub fn current() -> Result<Schedule> {
    static SCHEDULE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    match SCHEDULE
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|error| error.to_string()))
    {
        Ok(schedule) => Ok(*schedule),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::{A16_ADD_KERNEL, Schedule, parse};
    use std::ffi::OsStr;

    #[test]
    fn default_is_off_and_explicit_values_parse() {
        assert_eq!(parse(None).unwrap(), Schedule::Off);
        assert_eq!(parse(Some(OsStr::new("off"))).unwrap(), Schedule::Off);
        assert_eq!(
            parse(Some(OsStr::new("a16-add"))).unwrap(),
            Schedule::A16Add
        );
        assert_eq!(Schedule::Off.name(), "off");
        assert_eq!(Schedule::A16Add.name(), "a16-add");
        assert_eq!(A16_ADD_KERNEL, "nvfp4_a16_linear_add_decode_k17408");
    }

    #[test]
    fn rejects_empty_and_unknown_values() {
        for junk in [
            "", "A16-ADD", "Off", "a16", "a16_add", "a16-add ", " off", "1", "on",
        ] {
            let error = parse(Some(OsStr::new(junk))).unwrap_err().to_string();
            assert!(
                error.contains("MESH_SPECIALIZE_NVFP4_DOWN_DECODE"),
                "{junk:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_non_unicode_values() {
        use std::os::unix::ffi::OsStrExt;
        let error = parse(Some(OsStr::from_bytes(b"a16\xff")))
            .unwrap_err()
            .to_string();
        assert!(error.contains("valid Unicode"), "{error}");
    }

    #[test]
    fn admits_only_single_row_k17408_down_projections() {
        assert!(Schedule::A16Add.admits(1, 17408, 5120));
        for (rows, width, channels) in [
            (2, 17408, 5120),
            (1, 6144, 5120),
            (1, 17408, 5128),
            (1, 17408, 0),
            (1, 17408, 32784),
        ] {
            assert!(!Schedule::A16Add.admits(rows, width, channels));
        }
        assert!(!Schedule::Off.admits(1, 17408, 5120));
    }
}
