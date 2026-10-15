//! Process-fixed opt-in selector for the BF16 verify shared-query-cache attention.
//!
//! `off` (default) keeps `attention_split_fine_bf16_v2`. `on` replaces the partial
//! kernel with `attention_split_fine_bf16_v2_qcache[_position]` for verify rows
//! 2..=8 when the actual past is at least [`MIN_PAST`]; shorter pasts keep v2.
//! Verify graph replay cannot switch kernels, so the executor only replays a graph
//! captured with the qcache position entry for forwards with past >= [`MIN_PAST`]
//! and runs every shorter forward eagerly.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

use super::kv_dtype::KvDtype;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_VERIFY_ATTENTION_QCACHE";
#[cfg(target_os = "linux")]
pub(crate) const KERNELS: [&str; 2] = [
    "attention_split_fine_bf16_v2_qcache",
    "attention_split_fine_bf16_v2_qcache_position",
];
/// Static shared is zero; the launch passes this as dynamic shared bytes.
pub(crate) const SHARED_BYTES: u32 = 73_728;
/// Smallest actual past the host dispatches to the qcache kernel.
pub(crate) const MIN_PAST: usize = 4096;
const MAX_CAPACITY: usize = 262_144;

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

#[cfg(target_os = "linux")]
pub(crate) fn from_env() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || Mode::parse(std::env::var_os(ENV).as_deref()))
}

/// Startup admission for `on`: every unmet prerequisite is an error, never a fallback.
pub(crate) fn ensure_prerequisites(kv: KvDtype, fine: bool, v2: bool) -> Result<()> {
    ensure!(
        kv == KvDtype::Bf16,
        "{ENV}=on requires BF16 KV (found {})",
        kv.name()
    );
    ensure!(fine, "{ENV}=on requires the fine verify attention schedule");
    ensure!(v2, "{ENV}=on requires the v2 verify attention kernel");
    Ok(())
}

/// Whether a verify forward launches the qcache partial. A captured position-form
/// graph (`graph`) always contains it; eager forwards need `past >= MIN_PAST`.
pub(crate) fn uses(rows: usize, past: usize, graph: bool) -> bool {
    (2..=8).contains(&rows) && (graph || past >= MIN_PAST)
}

/// A graph captured with the qcache entry may replay only where it is admitted;
/// other forwards run eagerly on the v2 entry.
pub(crate) fn graph_admits(rows: usize, past: usize) -> bool {
    !(2..=8).contains(&rows) || past >= MIN_PAST
}

/// Host check of the device admission, so the kernel's silent no-op is never relied on.
pub(crate) fn ensure_launch(rows: usize, past: usize, capacity: usize, slots: usize) -> Result<()> {
    ensure!(
        (2..=8).contains(&rows) && past >= MIN_PAST,
        "qcache attention needs rows 2..=8 and past >= {MIN_PAST} (rows {rows}, past {past})"
    );
    ensure!(
        (1..=MAX_CAPACITY).contains(&capacity) && rows <= capacity.saturating_sub(past),
        "qcache attention interval exceeds capacity"
    );
    ensure!(
        (1..=512).contains(&slots) && slots >= 85.min((past + rows).div_ceil(16)),
        "qcache attention needs at least min(85, ceil(length/16)) split slots (found {slots})"
    );
    Ok(())
}

#[cfg(test)]
#[path = "verify_attention_qcache/tests.rs"]
mod tests;
