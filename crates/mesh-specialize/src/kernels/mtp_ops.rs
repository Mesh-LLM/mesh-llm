//! Native MTP rows 1..=5: wide norms default on (`off` is the control).
//!
//! Draft attention (`MESH_SPECIALIZE_MTP_ATTENTION`, BF16 grouped MMA partial plus natural
//! merge, CHANGED) is a tri-state. Unset is `auto`: the candidate runs exactly where explicit
//! `on` would be valid (native MTP, rows <= 5, BF16 V storage) and every other draft attention
//! keeps the existing path. `on` keeps the strict "requires BF16 V storage" error; `off` is the
//! control. FP8 draft KV takes its grouped FP8 path before this selector is consulted.
use anyhow::{Result, anyhow, bail, ensure};
use std::{
    ffi::OsStr,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

pub(crate) const NORMS_ENV: &str = "MESH_SPECIALIZE_MTP_OPS";
pub(crate) const ATTENTION_ENV: &str = "MESH_SPECIALIZE_MTP_ATTENTION";
#[cfg(target_os = "linux")]
const DECODE_BOOKKEEPING_ENV: &str = "MESH_SPECIALIZE_MTP_DECODE_BOOKKEEPING";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    On,
    /// Unset: selected exactly where its prerequisites hold.
    Auto,
}

impl Mode {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Auto => "auto",
        }
    }
}

fn parse(value: Option<&OsStr>, name: &str) -> Result<Mode> {
    match value {
        None => Ok(Mode::Auto),
        Some(value) => match value.to_str() {
            Some("off") => Ok(Mode::Off),
            Some("on") => Ok(Mode::On),
            _ => bail!("{name} must be off or on"),
        },
    }
}

fn selected(cell: &OnceLock<Result<Mode, String>>, name: &str) -> Result<Mode> {
    cell.get_or_init(|| parse(std::env::var_os(name).as_deref(), name).map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| anyhow!(e))
}

/// Norms have no unsupported shape inside their own gate, so unset means on.
pub(crate) fn norms() -> Result<bool> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    Ok(selected(&MODE, NORMS_ENV)? != Mode::Off)
}

/// Default to fewer decode launches; `off` keeps the original sequences.
#[cfg(target_os = "linux")]
pub(crate) fn decode_bookkeeping() -> Result<bool> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    Ok(selected(&MODE, DECODE_BOOKKEEPING_ENV)? != Mode::Off)
}

pub(crate) fn attention() -> Result<Mode> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    selected(&MODE, ATTENTION_ENV)
}

/// Resolve one BF16 draft attention preparation. `eligible` is native MTP with rows <= 5;
/// `bf16_v` is whether the session's V storage resolves the candidate's BF16 reader.
/// `on` errors on eligible non-BF16 V, `auto` falls back to the existing path there.
pub(crate) fn attention_selected(mode: Mode, eligible: bool, bf16_v: bool) -> Result<bool> {
    match mode {
        Mode::Off => Ok(false),
        Mode::Auto => Ok(eligible && bf16_v),
        Mode::On => {
            ensure!(
                !eligible || bf16_v,
                "MTP attention candidate requires BF16 V storage"
            );
            Ok(eligible)
        }
    }
}

static ATTENTION_APPLIED: AtomicUsize = AtomicUsize::new(0);
static ATTENTION_EXISTING: AtomicUsize = AtomicUsize::new(0);

/// Count one resolved BF16 draft attention preparation (eager prepare or graph build).
pub(crate) fn record_attention(candidate: bool) {
    let counter = if candidate {
        &ATTENTION_APPLIED
    } else {
        &ATTENTION_EXISTING
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// Process totals of BF16 draft attention preparations: (candidate, existing path).
pub(crate) fn attention_counts() -> (usize, usize) {
    (
        ATTENTION_APPLIED.load(Ordering::Relaxed),
        ATTENTION_EXISTING.load(Ordering::Relaxed),
    )
}

pub(crate) fn norm_entry(
    native: bool,
    rows: usize,
    width: usize,
    residual: bool,
) -> Result<&'static str> {
    let candidate = native && rows <= 5 && width == 5120 && norms()?;
    Ok(match (candidate, residual) {
        (true, false) => "mtp_embedding_norm_wide",
        (true, true) => "mtp_residual_norm_wide",
        (false, false) => "embedding_norm_bf16",
        (false, true) => "residual_norm_bf16",
    })
}

/// The non-candidate merge follows `MESH_SPECIALIZE_ATTENTION_REDUCE` (default v2, bit-identical).
pub(crate) fn merge_entry(candidate: bool) -> anyhow::Result<&'static str> {
    if candidate {
        Ok("fp8_kv_verify_v2_merge")
    } else {
        super::candidate_checks::attention_split_reduce::kernel()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::layout::Layout;
    use crate::kernels::mtp_draft_fp8_kv as draft;

    #[test]
    fn unset_is_auto_explicit_values_parse_and_unknown_values_fail() {
        for name in [NORMS_ENV, ATTENTION_ENV] {
            assert_eq!(parse(None, name).unwrap(), Mode::Auto);
            assert_eq!(parse(Some(OsStr::new("off")), name).unwrap(), Mode::Off);
            assert_eq!(parse(Some(OsStr::new("on")), name).unwrap(), Mode::On);
            for value in ["yes", "auto", "", "ON"] {
                assert!(parse(Some(OsStr::new(value)), name).is_err(), "{value:?}");
            }
        }
        assert_eq!(
            [Mode::Off, Mode::On, Mode::Auto].map(Mode::name),
            ["off", "on", "auto"]
        );
    }

    #[test]
    fn auto_selects_only_where_on_is_valid_and_on_stays_strict() {
        assert!(attention_selected(Mode::Auto, true, true).unwrap());
        assert!(!attention_selected(Mode::Auto, true, false).unwrap());
        assert!(!attention_selected(Mode::Auto, false, true).unwrap());
        assert!(!attention_selected(Mode::Auto, false, false).unwrap());
        assert!(attention_selected(Mode::On, true, true).unwrap());
        assert!(attention_selected(Mode::On, true, false).is_err());
        assert!(!attention_selected(Mode::On, false, false).unwrap());
        for (eligible, bf16_v) in [(true, true), (true, false), (false, true)] {
            assert!(!attention_selected(Mode::Off, eligible, bf16_v).unwrap());
        }
    }

    #[test]
    fn fp8_draft_layout_carries_the_scale_region_that_routes_before_the_selector() {
        // Given both draft layouts, when routed by `resident_attention_draft_fp8::selected` and
        // `native_draft_graph::attention::core`, then only FP8 has the K scale plane.
        let layout = |fp8| Layout::new(draft::regions(fp8, 128, 4, 256).unwrap()).unwrap();
        assert!(layout(true).region(draft::K_SCALE).is_ok());
        assert!(layout(false).region(draft::K_SCALE).is_err());
    }
}
