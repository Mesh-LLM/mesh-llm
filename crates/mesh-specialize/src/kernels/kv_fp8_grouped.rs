//! Process-fixed grouped FP8 QK / FP16 PV attention, arithmetic class CHANGED.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

use super::KvDtype;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_GROUPED";
#[cfg(target_os = "linux")]
pub(crate) const KERNELS: [&str; 2] = [
    "fp8_kv_grouped_mma_kernel",
    "fp8_kv_grouped_mma_kernel_position",
];
#[cfg(target_os = "linux")]
pub(crate) const APPEND: [&str; 2] = [
    "attention_kv_append_fp8_hadamard",
    "attention_kv_append_fp8_hadamard_position",
];
#[cfg(target_os = "linux")]
pub(crate) const ENCODE: &str = "kv_fp8_encode_bf16_width256_hadamard";
#[cfg(target_os = "linux")]
pub(crate) const DECODE: &str = "kv_fp8_decode_bf16_width256_hadamard";
#[cfg(target_os = "linux")]
pub(crate) const THREADS: u32 = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

pub(crate) fn from_env() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || Mode::parse(std::env::var_os(ENV).as_deref()))
}

pub(crate) fn ensure_prerequisites(
    kv: KvDtype,
    direct: bool,
    split: bool,
    prompt_direct: bool,
) -> Result<()> {
    ensure!(
        kv == KvDtype::Fp8,
        "{ENV}=on requires MESH_SPECIALIZE_KV_DTYPE=fp8"
    );
    ensure!(
        direct && split,
        "{ENV}=on requires direct FP8 split-decode attention"
    );
    ensure!(
        !prompt_direct,
        "{ENV}=on is incompatible with MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT=on"
    );
    Ok(())
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn uses(rows: usize) -> bool {
    (1..=5).contains(&rows)
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn ensure_launch(rows: usize, past: usize, capacity: usize, slots: usize) -> Result<()> {
    ensure!(uses(rows), "grouped FP8 attention requires rows 1..=5");
    ensure!(
        (1..=262_144).contains(&capacity) && rows <= capacity.saturating_sub(past),
        "grouped FP8 interval exceeds capacity"
    );
    ensure!(
        (1..=512).contains(&slots),
        "grouped FP8 attention requires 1..=512 split slots"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_defaults_off_and_rejects_unknown_values() {
        // Given an unset or explicitly selected mode, when parsed, then admit only off/on.
        assert_eq!(Mode::parse(None).unwrap(), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("off"))).unwrap(), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("on"))).unwrap(), Mode::On);
        for value in ["", "ON", "on ", "true"] {
            assert!(Mode::parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn cached_selection_never_rereads_environment() {
        // Given a fresh selection cell, when selected twice, then retain its first value.
        let selected = OnceLock::new();
        assert_eq!(
            fixed_selection(&selected, || Ok(Mode::On)).unwrap(),
            Mode::On
        );
        assert_eq!(
            fixed_selection(&selected, || panic!("reread")).unwrap(),
            Mode::On
        );
    }

    #[test]
    fn rotated_cache_admission_rejects_incompatible_readers() {
        // Given the prerequisite combinations, when admitted, then reject unsafe cache readers.
        assert!(ensure_prerequisites(KvDtype::Fp8, true, true, false).is_ok());
        for (kv, direct, split, prompt) in [
            (KvDtype::Bf16, true, true, false),
            (KvDtype::Fp8, false, true, false),
            (KvDtype::Fp8, true, false, false),
            (KvDtype::Fp8, true, true, true),
        ] {
            assert!(ensure_prerequisites(kv, direct, split, prompt).is_err());
        }
    }

    #[test]
    fn launch_checks_bound_rows_and_workspace() {
        // Given legal and out-of-contract extents, when checked, then admit only complete rows.
        for rows in 1..=5 {
            assert!(ensure_launch(rows, 32767, 40960, 85).is_ok());
        }
        for (rows, past, capacity, slots) in [
            (0, 0, 64, 1),
            (6, 0, 64, 1),
            (5, 60, 64, 1),
            (1, 0, 64, 0),
            (1, 0, 64, 513),
        ] {
            assert!(ensure_launch(rows, past, capacity, slots).is_err());
        }
    }
}
