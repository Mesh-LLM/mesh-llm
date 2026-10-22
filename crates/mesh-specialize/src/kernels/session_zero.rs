//! Process-fixed selector for how per-request session arenas are zeroed.
//!
//! `host` (default) zero-fills with 1 MiB synchronous host uploads. `device` zeroes with
//! `cuMemsetD8_v2` and one context synchronize, so the arena is zero before return either way.
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_SESSION_ZERO";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Host,
    Device,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value {
            None => Ok(Self::Host),
            Some(value) => match value.to_str() {
                Some("host") => Ok(Self::Host),
                Some("device") => Ok(Self::Device),
                Some(other) => bail!("{ENV} must be host or device (found {other:?})"),
                None => bail!("{ENV} must be Unicode host or device"),
            },
        }
    }
}

fn fixed_selection(
    selected: &OnceLock<Result<Mode, String>>,
    read: impl FnOnce() -> Result<Mode>,
) -> Result<Mode> {
    match selected.get_or_init(|| read().map_err(|error| error.to_string())) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn from_env() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || Mode::parse(std::env::var_os(ENV).as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_defaults_host_and_rejects_invalid_values() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Host);
        assert_eq!(Mode::parse(Some(OsStr::new("host"))).unwrap(), Mode::Host);
        assert_eq!(
            Mode::parse(Some(OsStr::new("device"))).unwrap(),
            Mode::Device
        );
        for value in ["", "DEVICE", "device ", "on", "off", "gpu"] {
            assert!(Mode::parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_is_rejected() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(b"device\xff"))).is_err());
    }

    #[test]
    fn selection_and_error_are_process_fixed() {
        let cache = OnceLock::new();
        assert_eq!(
            fixed_selection(&cache, || Ok(Mode::Device)).unwrap(),
            Mode::Device
        );
        assert_eq!(
            fixed_selection(&cache, || panic!("reread")).unwrap(),
            Mode::Device
        );
        let error = OnceLock::new();
        assert!(fixed_selection(&error, || Mode::parse(Some(OsStr::new("bad")))).is_err());
        assert!(fixed_selection(&error, || panic!("reread")).is_err());
    }
}
