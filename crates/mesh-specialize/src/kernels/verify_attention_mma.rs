//! Process-fixed selector for the grouped tensor-core BF16 verify attention.
//!
//! `on` (default) replaces the partial kernel with
//! `attention_split_fine_bf16_mma[_position]` for verify rows 2..=5 at any past; `off`
//! keeps the v2/v1 partial kernel as the explicit control; other row counts keep the
//! existing kernel. The entry packs `rows * 6` GQA
//! query heads into `mma.sync.m16n8k16` BF16 (FP32 accumulate) and writes the v2
//! partial layout, with the existing natural merge `fp8_kv_verify_v2_merge`. The kernel
//! choice depends only on `rows`, so a captured verify graph never needs to fall back.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

use super::kv_dtype::KvDtype;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_VERIFY_ATTENTION_MMA";
#[cfg(target_os = "linux")]
pub(crate) const KERNELS: [&str; 2] = [
    "attention_split_fine_bf16_mma",
    "attention_split_fine_bf16_mma_position",
];
/// Fewest and most verify rows the kernel packs into two 16-row MMA tiles.
pub(crate) const MIN_ROWS: usize = 2;
pub(crate) const MAX_ROWS: usize = 5;
/// Block width: two QK producer warps, four channel-half PV consumers.
#[cfg(target_os = "linux")]
pub(crate) const THREADS: u32 = 128;
#[cfg(target_os = "linux")]
pub(crate) const MERGE: &str = "fp8_kv_verify_v2_merge";
/// RTX 5090: two CTAs per SM / four KV heads. Same target below/above 32768.
pub(crate) const SPLIT_TARGET: usize = 85;
const MAX_CAPACITY: usize = 262_144;

/// Graph-stable envelope covering every live length up to capacity.
pub(crate) fn slots(capacity: usize) -> usize {
    capacity.div_ceil(64).clamp(1, SPLIT_TARGET)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Mode {
    Off,
    On,
    /// Unset: selected exactly when its prerequisites hold (BF16 KV fast path default).
    Auto,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value {
            None => Ok(Self::Auto),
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

#[cfg(target_os = "linux")]
pub(crate) fn from_env() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || Mode::parse(std::env::var_os(ENV).as_deref()))
}

/// Startup admission for `on`: every unmet prerequisite is an error, never a fallback.
pub(crate) fn ensure_prerequisites(kv: KvDtype, fine: bool, qcache_on: bool) -> Result<()> {
    ensure!(
        kv == KvDtype::Bf16,
        "{ENV}=on requires BF16 KV (found {})",
        kv.name()
    );
    ensure!(fine, "{ENV}=on requires the fine verify attention schedule");
    ensure!(
        !qcache_on,
        "{ENV}=on is incompatible with {}=on",
        super::verify_attention_qcache::ENV
    );
    Ok(())
}

/// Resolve the mode at startup: `on` requires every prerequisite, `auto` takes the MMA
/// path only where they hold (FP8 KV keeps its own verify attention), `off` never does.
pub(crate) fn selected(mode: Mode, kv: KvDtype, fine: bool, qcache_on: bool) -> Result<bool> {
    match mode {
        Mode::Off => Ok(false),
        Mode::On => ensure_prerequisites(kv, fine, qcache_on).map(|()| true),
        Mode::Auto => Ok(kv == KvDtype::Bf16 && fine && !qcache_on),
    }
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
        (self::slots(capacity)..=256).contains(&slots),
        "MMA attention needs {}..=256 split slots (found {slots})",
        self::slots(capacity)
    );
    Ok(())
}

#[cfg(test)]
#[path = "verify_attention_mma/tests.rs"]
mod tests;
