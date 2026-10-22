//! Exact recursive native draft replay. Unset preserves the eager implementation.
use anyhow::{Result, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_MTP_DRAFT_GRAPH";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value.and_then(OsStr::to_str) {
            None if value.is_none() => Ok(Self::Off),
            Some("off") => Ok(Self::Off),
            Some("on") => Ok(Self::On),
            _ => bail!("{ENV} must be Unicode off or on"),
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

pub(crate) fn prerequisites(
    host_seed_suffix: bool,
    device_selection: bool,
    split_decode: bool,
) -> Result<()> {
    ensure!(
        host_seed_suffix,
        "{ENV}=on requires HostSeedDeviceSuffix token mode"
    );
    ensure!(
        device_selection,
        "{ENV}=on requires device proposal selection"
    );
    ensure!(
        split_decode,
        "{ENV}=on requires BF16 draft attention profile split-decode"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mode_defaults_off_and_rejects_invalid_values() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("on"))).unwrap(), Mode::On);
        assert_eq!(Mode::parse(Some(OsStr::new("off"))).unwrap(), Mode::Off);
        for value in ["", "ON", "true", "1", "off "] {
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
    #[test]
    fn each_missing_prerequisite_fails_closed() {
        assert!(prerequisites(true, true, true).is_ok());
        for flags in [
            (false, true, true),
            (true, false, true),
            (true, true, false),
        ] {
            assert!(prerequisites(flags.0, flags.1, flags.2).is_err());
        }
    }
}
