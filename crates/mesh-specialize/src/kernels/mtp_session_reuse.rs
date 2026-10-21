//! Process-fixed opt-in MTP request storage reuse.
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_MTP_SESSION_REUSE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value {
            None => Ok(Self::Off),
            Some(value) => match value.to_str() {
                Some("off") => Ok(Self::Off),
                Some("on") => Ok(Self::On),
                Some(other) => bail!("{ENV} must be off or on (found {other:?})"),
                None => bail!("{ENV} must be Unicode off or on"),
            },
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
        }
    }
}

fn fixed(
    selected: &OnceLock<Result<Mode, String>>,
    read: impl FnOnce() -> Result<Mode>,
) -> Result<Mode> {
    selected
        .get_or_init(|| read().map_err(|error| error.to_string()))
        .clone()
        .map_err(|error| anyhow!(error))
}

#[cfg(target_os = "linux")]
pub(crate) fn current() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed(&SELECTED, || Mode::parse(std::env::var_os(ENV).as_deref()))
}

/// Only recurrent state is read before writing at past=0. Every attention
/// plane, including FP8 scale/status, is written before its cursor exposes it.
pub(crate) fn reset_regions(
    layout: &crate::engine::layout::Layout,
) -> impl Iterator<Item = &crate::engine::layout::Region> {
    layout
        .regions
        .iter()
        .filter(|region| region.name.contains(".gdn."))
}

pub(crate) fn reset_cursor(cursor: &mut crate::engine::session::Cursor) -> Result<()> {
    anyhow::ensure!(!cursor.is_poisoned(), "cannot reset a poisoned MTP cursor");
    *cursor = crate::engine::session::Cursor::new(cursor.capacity())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{engine::session::Cursor, packages::qwen3_8_27b::schedule::Schedule};

    #[test]
    fn selector_defaults_off_and_rejects_invalid_values() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Off);
        for (value, mode) in [("off", Mode::Off), ("on", Mode::On)] {
            assert_eq!(Mode::parse(Some(OsStr::new(value))).unwrap(), mode);
            assert_eq!(mode.name(), value);
        }
        for value in ["", "ON", "true", " on", "off "] {
            assert!(Mode::parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn selector_rejects_non_unicode() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(&[255]))).is_err());
    }

    #[test]
    fn selection_and_errors_are_process_fixed() {
        let selected = OnceLock::new();
        assert_eq!(fixed(&selected, || Ok(Mode::On)).unwrap(), Mode::On);
        assert_eq!(fixed(&selected, || panic!("read twice")).unwrap(), Mode::On);
        let failed = OnceLock::new();
        assert!(fixed(&failed, || bail!("invalid")).is_err());
        assert!(fixed(&failed, || panic!("read twice")).is_err());
    }

    #[test]
    fn reset_covers_all_recurrence_and_hides_stale_kv() {
        for dtype in [
            super::super::kv_dtype::KvDtype::Bf16,
            super::super::kv_dtype::KvDtype::Fp8,
        ] {
            let schedule = Schedule::with_kv_dtype(64, dtype).unwrap();
            let regions: Vec<_> = reset_regions(&schedule.states).collect();
            assert_eq!(regions.len(), 96);
            assert_eq!(
                regions.iter().map(|r| r.length).sum::<u64>(),
                48 * (61_440 + 3_145_728)
            );
            assert!(
                regions
                    .iter()
                    .all(|r| r.name.ends_with(".history") || r.name.ends_with(".recurrent"))
            );
            let mut cursor = Cursor::new(64).unwrap();
            cursor.begin(32).unwrap().commit();
            reset_cursor(&mut cursor).unwrap();
            assert_eq!(cursor.past(), 0);
            assert_eq!(cursor.capacity(), 64);
            assert_eq!(cursor.begin(1).unwrap().past(), 0);
        }
    }

    #[test]
    fn reset_rejects_incomplete_request_cursor() {
        let mut cursor = Cursor::new(64).unwrap();
        cursor.begin(12).unwrap().commit();
        drop(cursor.begin(1).unwrap());
        assert!(reset_cursor(&mut cursor).is_err());
        assert_eq!(cursor.past(), 12);
        assert!(cursor.is_poisoned());
    }
}
