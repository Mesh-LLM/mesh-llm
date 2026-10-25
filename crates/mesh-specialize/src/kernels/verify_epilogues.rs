//! Process-fixed, default-on verify-only epilogues. Both change arithmetic.
#[cfg(any(test, target_os = "linux"))]
use anyhow::anyhow;
use anyhow::{Result, bail};
#[cfg(any(test, target_os = "linux"))]
use std::{ffi::OsStr, sync::OnceLock};

pub const DOWN_ENV: &str = "MESH_SPECIALIZE_VERIFY_DOWN_ADD";
pub const SWIGLU_ENV: &str = "MESH_SPECIALIZE_VERIFY_FP8_SWIGLU";
pub const DOWN_KERNEL: &str = "nvfp4_verify_down_add";
pub const SWIGLU_KERNEL: &str = "fp8_verify_swiglu_w4s1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(test, target_os = "linux"))]
pub(crate) struct Selection {
    pub(crate) down_add: bool,
    pub(crate) fp8_swiglu: bool,
}

#[cfg(any(test, target_os = "linux"))]
fn parse(env: &str, value: Option<&OsStr>, default_on: bool) -> Result<bool> {
    match value {
        None => Ok(default_on),
        Some(value) => match value.to_str() {
            Some("off") => Ok(false),
            Some("on") => Ok(true),
            Some(other) => bail!("{env} must be off or on (found {other:?})"),
            None => bail!("{env} must be Unicode off or on"),
        },
    }
}

#[cfg(any(test, target_os = "linux"))]
fn fixed(
    slot: &OnceLock<Result<Selection, String>>,
    read: impl FnOnce() -> Result<Selection>,
) -> Result<Selection> {
    match slot.get_or_init(|| read().map_err(|e| e.to_string())) {
        Ok(value) => Ok(*value),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn current() -> Result<Selection> {
    static SELECTED: OnceLock<Result<Selection, String>> = OnceLock::new();
    fixed(&SELECTED, || {
        let default_on = std::env::var_os("MESH_SPECIALIZE_VERIFY_SCHEDULE")
            .is_none_or(|value| value == "ninfer");
        Ok(Selection {
            down_add: parse(DOWN_ENV, std::env::var_os(DOWN_ENV).as_deref(), default_on)?,
            fp8_swiglu: parse(
                SWIGLU_ENV,
                std::env::var_os(SWIGLU_ENV).as_deref(),
                default_on,
            )?,
        })
    })
}

/// Check private kernels directly against the independent decoded FP64 oracle.
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::verify_epilogues_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        bail!("Verify epilogue checks require Linux CUDA");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selectors_default_on_and_reject_invalid_values() {
        for env in [DOWN_ENV, SWIGLU_ENV] {
            assert!(parse(env, None, true).unwrap());
            assert!(!parse(env, None, false).unwrap());
            assert!(!parse(env, Some(OsStr::new("off")), true).unwrap());
            assert!(parse(env, Some(OsStr::new("on")), false).unwrap());
            for bad in ["", "ON", "yes", " on"] {
                assert!(parse(env, Some(OsStr::new(bad)), true).is_err());
            }
        }
    }
    #[cfg(unix)]
    #[test]
    fn selectors_reject_non_unicode() {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse(DOWN_ENV, Some(OsStr::from_bytes(&[0xff])), true).is_err());
    }
    #[test]
    fn selection_and_failure_are_process_fixed() {
        let slot = OnceLock::new();
        let selected = Selection {
            down_add: true,
            fp8_swiglu: false,
        };
        assert_eq!(fixed(&slot, || Ok(selected)).unwrap(), selected);
        assert_eq!(
            fixed(&slot, || bail!("must not read twice")).unwrap(),
            selected
        );
        let slot = OnceLock::new();
        assert!(fixed(&slot, || bail!("invalid selection")).is_err());
        assert!(fixed(&slot, || Ok(selected)).is_err());
    }
}
