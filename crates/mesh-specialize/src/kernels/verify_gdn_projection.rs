//! Default-off CHANGED pinned GDN T5 FP8 projection selection. No device work here.
use anyhow::{Result, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub const ENV: &str = "MESH_SPECIALIZE_VERIFY_GDN_PROJECTION";
pub const KERNEL: &str = "fp8_a16_gdn_t16_w4s7";
pub const SHARED_BYTES: u32 = 7 * (16 * 256 + 4 * 16 * 64 * 2);
pub const THREADS: u32 = 128;

/// Unchanged `verify_small_t_trial/bound.rs` sliced-K formula, including FP64
/// oracle error. W4 changes accumulation depth, not the acceptance formula.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn relative_bound(k: usize, warps: usize) -> Result<f64> {
    let depth = f64::from(u32::try_from(k / warps + warps / 2 + 1)?);
    let eps = f64::from(f32::EPSILON);
    anyhow::ensure!(depth * eps < 0.5, "small-T error bound depth is too large");
    Ok(depth * eps / (1.0 - depth * eps) + f64::from(u32::try_from(k)?) * f64::EPSILON)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Legacy,
    NinferT16,
}

impl Schedule {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::NinferT16 => "ninfer-t16",
        }
    }

    /// Live dispatch is deliberately narrower than the operator's 1..=16 tokens.
    pub const fn admits(self, ninfer: bool, rows: usize, width: usize, channels: usize) -> bool {
        matches!(self, Self::NinferT16)
            && ninfer
            && rows == 5
            && width == 5120
            && (channels == 10240 || channels == 6144)
    }
}

fn parse(value: Option<&OsStr>) -> Result<Schedule> {
    match value {
        None => Ok(Schedule::Legacy),
        Some(v) if v == "legacy" => Ok(Schedule::Legacy),
        Some(v) if v == "ninfer-t16" => Ok(Schedule::NinferT16),
        Some(v) => bail!("{ENV} must be legacy or ninfer-t16 (found {v:?})"),
    }
}

pub fn current() -> Result<Schedule> {
    static VALUE: OnceLock<Result<Schedule, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_default_off_selection() {
        assert_eq!(parse(None).unwrap(), Schedule::Legacy);
        for schedule in [Schedule::Legacy, Schedule::NinferT16] {
            assert_eq!(parse(Some(OsStr::new(schedule.name()))).unwrap(), schedule);
        }
        for bad in ["", "on", "ninfer", "NINFER-T16", " ninfer-t16", "legacy "] {
            assert!(parse(Some(OsStr::new(bad))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_non_unicode() {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse(Some(OsStr::from_bytes(&[0xff]))).is_err());
    }

    #[test]
    fn higham_depth_uses_four_warps_without_extra_margin() {
        let eps = f64::from(f32::EPSILON);
        let expected = 1283.0 * eps / (1.0 - 1283.0 * eps) + 5120.0 * f64::EPSILON;
        assert_eq!(relative_bound(5120, 4).unwrap(), expected);
        assert!(relative_bound(5120, 4).unwrap() > relative_bound(5120, 16).unwrap());
    }

    #[test]
    fn live_admission_preserves_every_other_shape() {
        for schedule in [Schedule::Legacy, Schedule::NinferT16] {
            for ninfer in [false, true] {
                for rows in 0..=17 {
                    for width in [5120, 6144, 17408] {
                        for channels in [0, 48, 1024, 6144, 10240, 12288, 17408, 248320] {
                            assert_eq!(
                                schedule.admits(ninfer, rows, width, channels),
                                schedule == Schedule::NinferT16
                                    && ninfer
                                    && rows == 5
                                    && width == 5120
                                    && [6144, 10240].contains(&channels)
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(SHARED_BYTES, 86016);
        assert_eq!(THREADS, 4 * 32);
    }
}
