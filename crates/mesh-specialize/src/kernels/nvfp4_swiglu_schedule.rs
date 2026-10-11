//! Process-fixed selector for the stream NVFP4 gate/up + SwiGLU decode.
//!
//! `a16` is the default, matching NInfer decode. `separate` keeps the NVFP4 activation quantize, the two gate/up projections and
//! the SiLU product as distinct launches. `a16` replaces them for exact single-row
//! decode with the fused `nvfp4_swiglu_a16` kernel, which reads the BF16 activation
//! directly. That is an A16 arithmetic profile, not a bit-exact replacement.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_NVFP4_SWIGLU_SCHEDULE";
pub const A16_KERNEL: &str = "nvfp4_swiglu_a16";

const MIN_WIDTH: usize = 16;
const MAX_WIDTH: usize = 32_768;
const MAX_CHANNELS: usize = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Separate,
    A16,
}

impl Schedule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::A16 => "a16",
        }
    }

    /// Single-row decode within the kernel's documented geometry contract
    /// (`width` a multiple of 16 in 16..=32768, `channels` in 1..=32768).
    pub fn admits(self, rows: usize, width: usize, channels: usize) -> bool {
        match self {
            Self::Separate => false,
            Self::A16 => {
                rows == 1
                    && (MIN_WIDTH..=MAX_WIDTH).contains(&width)
                    && width.is_multiple_of(16)
                    && (1..=MAX_CHANNELS).contains(&channels)
            }
        }
    }
}

fn parse(value: Option<&str>) -> Result<Schedule> {
    match value {
        Some("separate") => Ok(Schedule::Separate),
        None | Some("a16") => Ok(Schedule::A16),
        Some(other) => bail!("{ENV} must be separate or a16 (found {other:?})"),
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
    use super::{A16_KERNEL, Schedule, parse};

    #[test]
    fn default_is_a16_and_explicit_values_parse() {
        assert_eq!(parse(None).unwrap(), Schedule::A16);
        assert_eq!(parse(Some("separate")).unwrap(), Schedule::Separate);
        assert_eq!(parse(Some("a16")).unwrap(), Schedule::A16);
        assert_eq!(Schedule::Separate.name(), "separate");
        assert_eq!(Schedule::A16.name(), "a16");
        assert_eq!(A16_KERNEL, "nvfp4_swiglu_a16");
    }

    #[test]
    fn unknown_values_fail_closed() {
        for bad in ["", "auto", "A16", "a16 ", "fused", "baseline"] {
            assert!(parse(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn only_a16_admits_single_row_in_contract_geometry() {
        assert!(Schedule::A16.admits(1, 5120, 17_408));
        assert!(Schedule::A16.admits(1, 16, 1));
        assert!(Schedule::A16.admits(1, 32_768, 32_768));
        assert!(!Schedule::Separate.admits(1, 5120, 17_408));
        for rows in [0, 2, 4, 16, 512] {
            assert!(!Schedule::A16.admits(rows, 5120, 17_408), "rows {rows}");
        }
        for (width, channels) in [
            (0, 8),
            (8, 8),
            (24, 8),
            (32_784, 8),
            (5120, 0),
            (5120, 32_769),
        ] {
            assert!(
                !Schedule::A16.admits(1, width, channels),
                "{width}x{channels}"
            );
        }
    }
}
