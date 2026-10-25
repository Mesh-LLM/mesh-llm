//! Process-fixed tensor-core FP8-KV verify attention, default on for direct FP8 split decode.
//!
//! Explicit `off` keeps the selected v2/v1 partial kernel. `on` replaces the partial
//! kernel with `attention_split_fine_fp8_mma[_position]` for verify rows 2..=5 at any
//! past; other row counts keep the existing kernel. The entry packs `rows * 6` GQA
//! query heads into `mma.sync.m16n8k16` BF16 (FP32 accumulate) and writes the v2
//! partial layout, so `attention_split_reduce_bf16` is reused unchanged. The kernel
//! choice depends only on `rows`, so a captured verify graph never needs to fall back.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

use super::kv_dtype::KvDtype;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_VERIFY_MMA";
#[cfg(target_os = "linux")]
pub(crate) const KERNELS: [&str; 2] = [
    "attention_split_fine_fp8_mma",
    "attention_split_fine_fp8_mma_position",
];
/// Hardware-decode twins of [`KERNELS`] (`MESH_SPECIALIZE_KV_FP8_HW_DECODE=on`).
#[cfg(target_os = "linux")]
pub(crate) const KERNELS_HW: [&str; 2] = [
    "attention_split_fine_fp8_mma_hw",
    "attention_split_fine_fp8_mma_hw_position",
];

/// Entries selected by the hardware-decode switch.
#[cfg(target_os = "linux")]
pub(crate) fn kernels(hw: bool) -> [&'static str; 2] {
    if hw { KERNELS_HW } else { KERNELS }
}
/// Fewest and most verify rows the kernel packs into two 16-row MMA tiles.
pub(crate) const MIN_ROWS: usize = 2;
pub(crate) const MAX_ROWS: usize = 5;
/// Block width of the partial kernel (four warps).
#[cfg(target_os = "linux")]
pub(crate) const THREADS: u32 = 128;
const MAX_CAPACITY: usize = 262_144;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    On,
}

impl Mode {
    fn parse(value: Option<&OsStr>, default_on: bool) -> Result<Self> {
        match value {
            None => Ok(if default_on { Self::On } else { Self::Off }),
            Some(value) => match value.to_str() {
                Some("off") => Ok(Self::Off),
                Some("on") => Ok(Self::On),
                Some(other) => bail!("{ENV} must be off or on (found {other:?})"),
                None => bail!("{ENV} must be Unicode off or on"),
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

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn from_env() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || {
        let default_on = super::kv_dtype::current()? == KvDtype::Fp8
            && super::kv_dtype::direct_requested()?
            && std::env::var_os("MESH_SPECIALIZE_VERIFY_ATTENTION_SCHEDULE")
                .is_none_or(|value| value == "fine")
            && super::attention_profile::current()?
                == super::attention_profile::Profile::SplitDecode;
        Mode::parse(std::env::var_os(ENV).as_deref(), default_on)
    })
}

/// Startup admission for `on`: every unmet prerequisite is an error, never a fallback.
pub(crate) fn ensure_prerequisites(kv: KvDtype, fine: bool, direct: bool) -> Result<()> {
    ensure!(
        kv == KvDtype::Fp8,
        "{ENV}=on requires FP8 KV (found {})",
        kv.name()
    );
    ensure!(fine, "{ENV}=on requires the fine verify attention schedule");
    ensure!(direct, "{ENV}=on requires direct FP8 attention");
    Ok(())
}

/// Whether a verify forward launches the MMA partial (eager and graph alike).
pub(crate) fn uses(rows: usize) -> bool {
    (MIN_ROWS..=MAX_ROWS).contains(&rows)
}

/// Host check of the device admission, so the kernel's silent no-op is never relied on.
pub(crate) fn ensure_launch(rows: usize, past: usize, capacity: usize, slots: usize) -> Result<()> {
    ensure!(
        uses(rows),
        "MMA attention needs rows {MIN_ROWS}..={MAX_ROWS} (rows {rows})"
    );
    ensure!(
        (1..=MAX_CAPACITY).contains(&capacity) && rows <= capacity.saturating_sub(past),
        "MMA attention interval exceeds capacity"
    );
    ensure!(
        (1..=512).contains(&slots),
        "MMA attention needs 1..=512 split slots (found {slots})"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selector_defaults_follow_eligibility_and_reject_invalid_values() {
        assert_eq!(Mode::parse(None, false).unwrap(), Mode::Off);
        assert_eq!(Mode::parse(None, true).unwrap(), Mode::On);
        assert_eq!(
            Mode::parse(Some(OsStr::new("off")), true).unwrap(),
            Mode::Off
        );
        assert_eq!(
            Mode::parse(Some(OsStr::new("on")), false).unwrap(),
            Mode::On
        );
        for value in ["", "ON", "on ", "v1", "true"] {
            assert!(Mode::parse(Some(OsStr::new(value)), true).is_err());
        }
    }
    #[cfg(unix)]
    #[test]
    fn non_unicode_is_rejected() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(b"on\xff")), true).is_err());
    }
    #[test]
    fn selection_and_error_are_process_fixed() {
        let cache = OnceLock::new();
        assert_eq!(fixed_selection(&cache, || Ok(Mode::On)).unwrap(), Mode::On);
        assert_eq!(
            fixed_selection(&cache, || panic!("reread")).unwrap(),
            Mode::On
        );
        let error = OnceLock::new();
        assert!(fixed_selection(&error, || Mode::parse(Some(OsStr::new("bad")), true)).is_err());
        assert!(fixed_selection(&error, || panic!("reread")).is_err());
    }
    #[test]
    fn prerequisites_reject_bf16_nonfine_and_staged() {
        assert!(ensure_prerequisites(KvDtype::Fp8, true, true).is_ok());
        assert!(ensure_prerequisites(KvDtype::Bf16, true, true).is_err());
        assert!(ensure_prerequisites(KvDtype::Fp8, false, true).is_err());
        assert!(ensure_prerequisites(KvDtype::Fp8, true, false).is_err());
    }
    #[test]
    fn launch_bounds_cover_only_verify_rows() {
        for rows in 0..=9 {
            assert_eq!(uses(rows), (2..=5).contains(&rows));
        }
        assert!(ensure_launch(5, 0, 40960, 85).is_ok());
        assert!(ensure_launch(2, 32765, 40960, 85).is_ok());
        for (rows, past, capacity, slots) in [
            (1, 0, 64, 4),
            (6, 0, 64, 4),
            (5, 60, 64, 4),
            (5, 0, 262145, 85),
            (5, 0, 64, 0),
            (5, 0, 64, 513),
        ] {
            assert!(ensure_launch(rows, past, capacity, slots).is_err());
        }
    }
}
