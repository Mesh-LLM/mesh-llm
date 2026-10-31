//! Device-resident proposal handoff to the target verify. Unset selects `auto`: `on`
//! wherever it applies (host-seed device-suffix token mode), `off` elsewhere. An explicit
//! `on` stays strict and fails outside that mode; `off` is the host-readback control.
//!
//! `off` reads the native host-seed device-suffix proposals on the host (one blocking
//! chain download) before the verify forward is enqueued. `on` enqueues the verify
//! forward first: the target stream waits on an event recorded after the draft, the
//! suffix IDs are copied on the device from the token chain into the verify ingress,
//! and the host reads the chain for acceptance bookkeeping while verify executes.
//! The verify reads the same token words, so generated IDs and acceptance are unchanged.
use anyhow::{Result, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_DEVICE_PROPOSAL";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Auto,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value.and_then(OsStr::to_str) {
            None if value.is_none() => Ok(Self::Auto),
            Some("off") => Ok(Self::Off),
            Some("on") => Ok(Self::On),
            _ => bail!("{ENV} must be Unicode off or on"),
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Auto => "auto",
        }
    }
}

fn fixed(
    cell: &OnceLock<Result<Mode, String>>,
    read: impl FnOnce() -> Result<Mode>,
) -> Result<Mode> {
    cell.get_or_init(|| read().map_err(|error| error.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(target_os = "linux")]
pub(crate) fn current() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed(&VALUE, || Mode::parse(std::env::var_os(ENV).as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_defaults_auto_and_rejects_invalid_values() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Auto);
        assert_eq!(Mode::parse(Some(OsStr::new("on"))).unwrap(), Mode::On);
        assert_eq!(Mode::parse(Some(OsStr::new("off"))).unwrap(), Mode::Off);
        for value in ["", "ON", "true", "1", "on "] {
            assert!(Mode::parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_is_not_an_unset_flag() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(&[255]))).is_err());
    }

    #[test]
    fn value_and_error_are_cached() {
        let value = OnceLock::new();
        assert_eq!(fixed(&value, || Ok(Mode::On)).unwrap(), Mode::On);
        assert_eq!(fixed(&value, || panic!("reread")).unwrap(), Mode::On);
        let error = OnceLock::new();
        assert!(fixed(&error, || bail!("invalid")).is_err());
        assert!(fixed(&error, || panic!("reread")).is_err());
    }
}
