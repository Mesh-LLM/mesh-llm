//! Process-fixed grouped FP8 QK / FP16 PV attention, arithmetic class CHANGED.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

use super::KvDtype;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_GROUPED";
#[cfg(target_os = "linux")]
pub(crate) const KERNELS: [&str; 4] = [
    "fp8_kv_grouped_mma_kernel",
    "fp8_kv_grouped_mma_kernel_position",
    "fp8_kv_grouped_mma_decode",
    "fp8_kv_grouped_mma_decode_position",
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
pub(crate) const THREADS: u32 = 256;
#[cfg(target_os = "linux")]
pub(crate) const APPEND_THREADS: u32 = 128;

#[cfg(any(test, target_os = "linux"))]
pub(crate) const fn kernel_index(rows: usize, positional: bool) -> usize {
    (if rows == 1 { 2 } else { 0 }) + positional as usize
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) const fn shared_bytes(rows: usize) -> u32 {
    if rows == 1 { 40_320 } else { 83_712 }
}

/// Rust equivalent of the existing build-time PTX entry-directive post-processing.
/// Only grouped entries change; unrelated modules remain borrowed and byte-identical.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    for (name, blocks) in [
        ("fp8_kv_grouped_mma_kernel", 1),
        ("fp8_kv_grouped_mma_kernel_position", 1),
        ("fp8_kv_grouped_mma_decode", 2),
        ("fp8_kv_grouped_mma_decode_position", 2),
    ] {
        let entry = format!(".entry {name}(");
        let Some(start) = result.find(&entry) else {
            continue;
        };
        let end = start
            + result[start..]
                .find(')')
                .ok_or_else(|| anyhow!("unterminated {name} PTX entry"))?
            + 1;
        let body = end
            + result[end..]
                .find('{')
                .ok_or_else(|| anyhow!("missing {name} PTX body"))?;
        let directives = format!("\n.maxntid 256, 1, 1\n.minnctapersm {blocks}\n");
        let header = result[end..body]
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default().trim())
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if header.contains(".maxntid") || header.contains(".minnctapersm") {
            ensure!(
                header.trim() == directives.trim(),
                "unexpected launch bounds for {name}"
            );
        } else {
            result.to_mut().insert_str(end, &directives);
        }
    }
    Ok(result)
}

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

pub(crate) fn from_env() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || {
        let default_on = super::current()? == KvDtype::Fp8
            && super::direct_requested()?
            && std::env::var_os("MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT")
                .is_none_or(|value| value == "off")
            && super::super::attention_profile::current()?
                == super::super::attention_profile::Profile::SplitDecode;
        Mode::parse(std::env::var_os(ENV).as_deref(), default_on)
    })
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
    fn launch_bounds_only_change_grouped_entries_and_are_idempotent() {
        // Given mixed kernel entries, when prepared for JIT, then only grouped schedules change.
        let source = ".entry unrelated() { ret; }\n.entry fp8_kv_grouped_mma_decode(\n.param .u64 q\n) // @fp8_kv_grouped_mma_decode\n{ ret; }\n.entry fp8_kv_grouped_mma_kernel() { ret; }";
        let bounded = launch_bounds(source).unwrap();
        assert!(bounded.starts_with(".entry unrelated() { ret; }"));
        assert!(bounded.contains(".maxntid 256, 1, 1\n.minnctapersm 2"));
        assert!(bounded.contains(".maxntid 256, 1, 1\n.minnctapersm 1"));
        assert_eq!(launch_bounds(&bounded).unwrap(), bounded);
        assert!(matches!(
            launch_bounds(".entry other() {}").unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        assert!(launch_bounds(".entry fp8_kv_grouped_mma_decode(").is_err());
    }

    #[test]
    fn launch_schedule_separates_decode_verify_and_append() {
        // Given all admitted widths, when selecting a launch, then both ABIs select the width schedule.
        for rows in 1..=5 {
            assert_eq!(kernel_index(rows, true), kernel_index(rows, false) + 1);
            assert_eq!(kernel_index(rows, false), if rows == 1 { 2 } else { 0 });
            let row_tiles = if rows == 1 { 1 } else { 2 };
            let keys = if rows == 1 { 32 } else { 64 };
            let q = row_tiles * 16 * 256;
            let scale_alpha = row_tiles * 16 * 8;
            let p = row_tiles * keys * 16 * 4;
            assert_eq!(
                shared_bytes(rows),
                q + scale_alpha + 1024 + keys * (1024 + 8) + p
            );
        }
    }

    #[test]
    fn selection_defaults_follow_eligibility_and_reject_unknown_values() {
        // Given an unset or explicitly selected mode, when parsed, then admit only off/on.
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
        for value in ["", "ON", "on ", "true"] {
            assert!(Mode::parse(Some(OsStr::new(value)), true).is_err());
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
