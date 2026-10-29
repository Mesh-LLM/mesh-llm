//! Process-fixed CHANGED prefill arithmetic; independent of input-reuse scheduling.
#[cfg(target_os = "linux")]
use anyhow::anyhow;
use anyhow::{Result, bail};
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(super) const ENV: &str = "MESH_SPECIALIZE_PREFILL_FP8_QUANTIZE";
pub(super) const RECIPROCAL: &str = "fp8_quantize_bf16_rows_reciprocal";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Exact,
    Reciprocal,
}

fn parse(value: Option<&OsStr>) -> Result<Mode> {
    match value {
        None => Ok(Mode::Exact),
        Some(v) if v == "exact" => Ok(Mode::Exact),
        Some(v) if v == "reciprocal" => Ok(Mode::Reciprocal),
        Some(v) => bail!("{ENV} must be exact or reciprocal (found {v:?})"),
    }
}

#[cfg(target_os = "linux")]
pub(super) fn current() -> Result<Mode> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    match MODE.get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string())) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

pub(super) const fn entry(mode: Mode, small: bool, prefill: bool, width: usize) -> &'static str {
    match (mode, small, prefill, width) {
        (Mode::Reciprocal, _, true, 5120 | 6144 | 17408) => RECIPROCAL,
        (Mode::Exact, true, true, 5120 | 6144 | 17408) => "fp8_quantize_bf16_rows",
        _ => "fp8_quantize_bf16",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_is_strict_and_defaults_exact() {
        assert_eq!(parse(None).unwrap(), Mode::Exact);
        assert_eq!(parse(Some(OsStr::new("exact"))).unwrap(), Mode::Exact);
        assert_eq!(
            parse(Some(OsStr::new("reciprocal"))).unwrap(),
            Mode::Reciprocal
        );
        for value in ["", "on", "off", "RECIPROCAL", "reuse-input"] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn standalone_candidate_is_prefill_and_width_bounded() {
        for small in [false, true] {
            for width in [1, 5119, 5120, 5121, 6144, 17408, 17409, 32768] {
                assert_eq!(
                    entry(Mode::Reciprocal, small, false, width),
                    "fp8_quantize_bf16"
                );
                let selected = entry(Mode::Reciprocal, small, true, width);
                assert_eq!(selected == RECIPROCAL, matches!(width, 5120 | 6144 | 17408));
                assert_eq!(
                    entry(Mode::Exact, small, true, width) == "fp8_quantize_bf16_rows",
                    small && matches!(width, 5120 | 6144 | 17408)
                );
            }
        }
    }
}
