//! Process-fixed selector for how per-request session arenas are zeroed.
//!
//! `selective` (default) uses device zeroing only for read-before-write state; known KV
//! planes stay uninitialized until an append exposes their rows. `device` zeroes the whole
//! arena with `cuMemsetD8_v2` and one context synchronize. `host` zero-fills with 1 MiB
//! synchronous host uploads and remains the explicit whole-arena control; it costs about
//! 124 ms per cold request (session-zero-ttft-ab-20261029) with identical token IDs.
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_SESSION_ZERO";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Host,
    Device,
    Selective,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value {
            None => Ok(Self::Selective),
            Some(value) => match value.to_str() {
                Some("host") => Ok(Self::Host),
                Some("device") => Ok(Self::Device),
                Some("selective") => Ok(Self::Selective),
                Some(other) => bail!("{ENV} must be host, device or selective (found {other:?})"),
                None => bail!("{ENV} must be Unicode host, device or selective"),
            },
        }
    }
}

/// GDN history and recurrence need zero initial conditions. Only known KV
/// planes may be skipped: append writes codes, scales and status before reads.
/// Unclassified regions retain zero initialization, including future controls.
pub(crate) fn initial_regions(
    layout: &crate::engine::layout::Layout,
) -> impl Iterator<Item = &crate::engine::layout::Region> {
    layout
        .regions
        .iter()
        .filter(|region| !super::kv_dtype::is_kv_region(&region.name))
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
    fn selector_defaults_selective_and_rejects_invalid_values() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Selective);
        assert_eq!(Mode::parse(Some(OsStr::new("host"))).unwrap(), Mode::Host);
        assert_eq!(
            Mode::parse(Some(OsStr::new("device"))).unwrap(),
            Mode::Device
        );
        assert_eq!(
            Mode::parse(Some(OsStr::new("selective"))).unwrap(),
            Mode::Selective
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
    fn selective_regions_cover_recurrence_but_exclude_every_kv_plane() {
        use crate::{kernels::kv_dtype::KvDtype, packages::qwen3_8_27b::schedule::Schedule};
        for dtype in [KvDtype::Bf16, KvDtype::Fp8] {
            let layout = Schedule::with_kv_dtype(128, dtype).unwrap().states;
            let selected: Vec<_> = initial_regions(&layout).collect();
            let reset: Vec<_> = crate::kernels::mtp_session_reuse::reset_regions(&layout).collect();
            assert_eq!(selected, reset);
            assert_eq!(selected.len(), 96);
            assert_eq!(selected.iter().map(|r| r.length).sum::<u64>(), 153_944_064);
        }
    }

    #[test]
    fn selective_preserves_unknown_controls_and_skips_draft_kv() {
        let layout = crate::engine::layout::Layout::new([
            ("mtp.attention.k".into(), 1024),
            ("mtp.attention.v".into(), 1024),
            ("control.accumulator".into(), 4),
        ])
        .unwrap();
        let selected: Vec<_> = initial_regions(&layout).map(|r| r.name.as_str()).collect();
        assert_eq!(selected, ["control.accumulator"]);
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
