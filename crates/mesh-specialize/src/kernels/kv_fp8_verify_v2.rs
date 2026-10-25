//! FP8-KV verify attention v2, default on with grouped verify MMA (arithmetic class CHANGED).
//!
//! `on` replaces, for verify rows 2..=5 only, the F1b grouped partial and the BF16 split-reduce
//! with `fp8_kv_verify_v2_kernel[_position]` and `fp8_kv_verify_v2_merge`. It requires
//! `MESH_SPECIALIZE_KV_FP8_GROUPED=on` and `MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on`. Rows == 1 keep
//! the F1b decode entry. The split grid depends only on the session capacity, so a captured
//! verify graph is fixed; inactive splits are skipped on the device (NInfer `partition.active`).
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_VERIFY_V2";
#[cfg(target_os = "linux")]
pub(crate) const KERNELS: [&str; 2] = [
    "fp8_kv_verify_v2_kernel",
    "fp8_kv_verify_v2_kernel_position",
];
#[cfg(target_os = "linux")]
pub(crate) const MERGE: &str = "fp8_kv_verify_v2_merge";
#[cfg(target_os = "linux")]
pub(crate) const THREADS: u32 = 256;
/// Registers the partial entry may use; the op check rejects any spill below it.
pub(crate) const MAX_REGISTERS: u32 = 232;
/// Multiprocessors of the target part (RTX 5090). NInfer reads the live count; the host driver
/// wrapper has no attribute query, so the rule is pinned to the qualification device.
pub(crate) const SM_COUNT: usize = 170;
/// log2 of the minimum keys per split for 24 query heads and more than one query row
/// (`causal_cache/fp8/plan.cpp:98`).
const KEY_SHIFT: usize = 8;
const KV_HEADS: usize = 4;
const MAX_CAPACITY: usize = 262_144;
pub(crate) const MIN_ROWS: usize = 2;
pub(crate) const MAX_ROWS: usize = 5;

/// Dynamic shared bytes: Q codes and scales, K/V code tiles, FP16 V, K/V scales, one FP16 P
/// plane and the row rescale factors, for 2 row tiles and 64 keys per tile.
#[cfg(any(test, target_os = "linux"))]
pub(crate) const fn shared_bytes() -> u32 {
    let (row_tiles, keys) = (2, 64);
    let q = row_tiles * 16 * 256 + row_tiles * 16 * 4;
    let tiles = 2 * keys * 256 + keys * 256 * 2;
    let scales = 2 * keys * 4;
    let p = keys / 16 * 4 * row_tiles * 32 * 4;
    (q + tiles + scales + p + row_tiles * 16 * 4) as u32
}

/// Split count of NInfer's FP8 plan for `2..=5` rows: independent tiles are the KV heads; the
/// CTA budget is one per SM (two when complete tile groups would leave over 10% of the SMs
/// idle); each split keeps at least `1 << KEY_SHIFT` keys. The grid covers `capacity`.
pub(crate) fn slots(capacity: usize, sm_count: usize) -> usize {
    let filled = sm_count / KV_HEADS * KV_HEADS;
    let budget = if filled < sm_count * 9 / 10 {
        2 * sm_count
    } else {
        sm_count
    };
    let target = (budget / KV_HEADS).clamp(1, 256);
    capacity.div_ceil(1 << KEY_SHIFT).clamp(1, target)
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

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn from_env() -> Result<Mode> {
    static SELECTED: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || {
        let default_on = super::kv_dtype::grouped::from_env()?
            == super::kv_dtype::grouped::Mode::On
            && super::kv_fp8_verify_mma::from_env()? == super::kv_fp8_verify_mma::Mode::On;
        Mode::parse(std::env::var_os(ENV).as_deref(), default_on)
    })
}

/// Startup admission for `on`: every unmet prerequisite is an error, never a fallback.
pub(crate) fn ensure_prerequisites(grouped_on: bool, verify_mma_on: bool) -> Result<()> {
    ensure!(
        grouped_on,
        "{ENV}=on requires MESH_SPECIALIZE_KV_FP8_GROUPED=on"
    );
    ensure!(
        verify_mma_on,
        "{ENV}=on requires MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on"
    );
    Ok(())
}

/// Whether a forward of `rows` rows launches the v2 entries (eager and graph alike).
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn uses(rows: usize) -> bool {
    (MIN_ROWS..=MAX_ROWS).contains(&rows)
}

/// Host check of the device admission, so the kernel's silent no-op is never relied on.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn ensure_launch(rows: usize, past: usize, capacity: usize, slots: usize) -> Result<()> {
    ensure!(
        uses(rows),
        "verify v2 needs rows {MIN_ROWS}..={MAX_ROWS} (rows {rows})"
    );
    ensure!(
        (1..=MAX_CAPACITY).contains(&capacity) && rows <= capacity.saturating_sub(past),
        "verify v2 interval exceeds capacity"
    );
    ensure!(
        (1..=256).contains(&slots),
        "verify v2 needs 1..=256 split slots (found {slots})"
    );
    Ok(())
}

/// Entry post-processing before CUDA JIT: block width and register cap for the partial entries
/// only. Idempotent; every other entry stays borrowed and byte-identical.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn launch_bounds(ptx: &str) -> Result<std::borrow::Cow<'_, str>> {
    let mut result = std::borrow::Cow::Borrowed(ptx);
    let directives = format!("\n.maxntid 256, 1, 1\n.maxnreg {MAX_REGISTERS}\n");
    for name in [
        "fp8_kv_verify_v2_kernel",
        "fp8_kv_verify_v2_kernel_position",
    ] {
        let Some(start) = result.find(&format!(".entry {name}(")) else {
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
        let header = result[end..body]
            .lines()
            .map(|line| line.split("//").next().unwrap_or_default().trim())
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if header.contains(".maxntid") || header.contains(".maxnreg") {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_defaults_follow_parents_and_reject_unknown_values() {
        // Given unset or explicit values, when parsed, then admit only off/on.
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
        for value in ["", "ON", "on ", "v2", "true"] {
            assert!(Mode::parse(Some(OsStr::new(value)), true).is_err());
        }
    }

    #[test]
    fn selection_is_process_fixed() {
        // Given a fresh cell, when selected twice, then the first value is kept.
        let cell = OnceLock::new();
        assert_eq!(fixed_selection(&cell, || Ok(Mode::On)).unwrap(), Mode::On);
        assert_eq!(
            fixed_selection(&cell, || panic!("reread")).unwrap(),
            Mode::On
        );
    }

    #[test]
    fn on_requires_grouped_and_verify_mma() {
        // Given each prerequisite combination, when admitted, then both flags are required.
        assert!(ensure_prerequisites(true, true).is_ok());
        for (grouped, mma) in [(false, true), (true, false), (false, false)] {
            assert!(ensure_prerequisites(grouped, mma).is_err());
        }
    }

    #[test]
    fn split_rule_follows_ninfer_plan_for_the_5090() {
        // Given the 170-SM part, when sizing, then 42 splits cap the grid and 256 keys floor a split.
        assert_eq!(slots(40_960, SM_COUNT), 42);
        assert_eq!(slots(32_768, SM_COUNT), 42);
        assert_eq!(slots(8_192, SM_COUNT), 32);
        assert_eq!(slots(1, SM_COUNT), 1);
        // 96 SMs: 96/4*4 = 96 fills fully, budget 96 -> 24 splits; 98 SMs: 96 < 88 is false.
        assert_eq!(slots(1 << 20, 96), 24);
        // 30 SMs: 28 < 27 is false -> budget 30 -> 7; 10 SMs: 8 < 9 -> budget 20 -> 5.
        assert_eq!(slots(1 << 20, 10), 5);
    }

    #[test]
    fn merge_layout_fits_one_record_per_split() {
        // Given the grid for the largest capacity, when sized, then it stays inside the merge limit.
        assert!(slots(MAX_CAPACITY, 10_000) <= 256);
        assert_eq!(shared_bytes(), 78_592);
        assert!(shared_bytes() <= 99 * 1024);
    }

    #[test]
    fn launch_checks_bound_rows_and_workspace() {
        // Given legal and illegal extents, when checked, then only complete verify rows pass.
        assert!(ensure_launch(5, 32_766, 40_960, 42).is_ok());
        for (rows, past, capacity, slots) in [
            (1, 0, 64, 1),
            (6, 0, 64, 1),
            (5, 60, 64, 1),
            (2, 0, 64, 0),
            (2, 0, 64, 257),
        ] {
            assert!(ensure_launch(rows, past, capacity, slots).is_err());
        }
    }

    #[test]
    fn launch_bounds_only_change_v2_partial_entries_and_are_idempotent() {
        // Given mixed entries, when prepared, then only the v2 partial entries gain directives.
        let source = ".entry other() { ret; }\n.entry fp8_kv_verify_v2_kernel(\n.param .u64 q\n) // x\n{ ret; }\n.entry fp8_kv_verify_v2_merge() { ret; }";
        let bounded = launch_bounds(source).unwrap();
        assert!(bounded.starts_with(".entry other() { ret; }"));
        assert!(bounded.contains(".maxntid 256, 1, 1\n.maxnreg 232"));
        assert_eq!(bounded.matches(".maxnreg").count(), 1);
        assert_eq!(launch_bounds(&bounded).unwrap(), bounded);
        assert!(matches!(
            launch_bounds(".entry other() {}").unwrap(),
            std::borrow::Cow::Borrowed(_)
        ));
        assert!(launch_bounds(".entry fp8_kv_verify_v2_kernel(").is_err());
    }
}
