//! Warp-query FP8 draft decode partial, arithmetic class EXACT.
//!
//! `MESH_SPECIALIZE_MTP_FP8_WARP_QUERY=off|on`, default on with an FP8 draft cache.
//! `on` replaces only the draft's single-row grouped partial (`fp8_kv_grouped_mma_decode[_position]`) with
//! `fp8_kv_grouped_mma_decode_warp[_position]`: one warp per packed query row instead of the
//! 156-barrier CTA transform, and a rolled QK k-loop. Partition, tiles, softmax, P, PV, records,
//! grid, shared bytes and the split reduce are unchanged, so the partial bytes must equal the
//! existing entry's. Verify rows 2..=5 and the target stream path never consult this selector.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_MTP_FP8_WARP_QUERY";
/// By-value and device-position entries, in the order of the `grouped::KERNELS` decode pair.
pub(crate) const KERNELS: [&str; 2] = [
    "fp8_kv_grouped_mma_decode_warp",
    "fp8_kv_grouped_mma_decode_warp_position",
];

fn parse(value: Option<&OsStr>, draft_fp8: bool) -> Result<bool> {
    match value {
        None => Ok(draft_fp8),
        Some(value) => match value.to_str() {
            Some("off") => Ok(false),
            Some("on") => Ok(true),
            Some(other) => bail!("{ENV} must be off or on (found {other:?})"),
            None => bail!("{ENV} must be Unicode off or on"),
        },
    }
}

fn fixed_selection(
    selected: &OnceLock<Result<bool, String>>,
    read: impl FnOnce() -> Result<bool>,
) -> Result<bool> {
    match selected.get_or_init(|| read().map_err(|error| error.to_string())) {
        Ok(on) => Ok(*on),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

pub(crate) fn ensure_prerequisites(draft_fp8: bool) -> Result<()> {
    ensure!(
        draft_fp8,
        "{ENV}=on requires the FP8 draft KV cache ({})",
        crate::kernels::mtp_draft_fp8_kv::ENV
    );
    Ok(())
}

/// Process-fixed selection; explicit `on` without an FP8 draft cache is a startup error.
pub(crate) fn selected() -> Result<bool> {
    static SELECTED: OnceLock<Result<bool, String>> = OnceLock::new();
    fixed_selection(&SELECTED, || {
        let draft_fp8 = crate::kernels::mtp_draft_fp8_kv::active()?;
        let on = parse(std::env::var_os(ENV).as_deref(), draft_fp8)?;
        if on {
            ensure_prerequisites(draft_fp8)?;
        }
        Ok(on)
    })
}

/// Entry for one draft partial launch: the warp form only for a selected single-row launch.
pub(crate) fn entry(
    selected: bool,
    rows: usize,
    positional: bool,
    existing: &'static str,
) -> &'static str {
    if selected && rows == 1 {
        KERNELS[usize::from(positional)]
    } else {
        existing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_follows_the_draft_cache_and_only_off_or_on_parse() {
        // Given an unset or explicit value, when parsed, then admit only off/on.
        assert!(!parse(None, false).unwrap());
        assert!(parse(None, true).unwrap());
        assert!(!parse(Some(OsStr::new("off")), true).unwrap());
        assert!(parse(Some(OsStr::new("on")), true).unwrap());
        for value in ["", "ON", "on ", "auto", "true", "1"] {
            assert!(parse(Some(OsStr::new(value)), true).is_err(), "{value:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_value_is_rejected_not_defaulted() {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse(Some(OsStr::from_bytes(&[0xff])), true).is_err());
    }

    #[test]
    fn selection_is_process_fixed() {
        // Given a fresh cell, when selected twice, then the first value is retained.
        let cell = OnceLock::new();
        assert!(fixed_selection(&cell, || Ok(true)).unwrap());
        assert!(fixed_selection(&cell, || panic!("reread")).unwrap());
    }

    #[test]
    fn on_requires_the_fp8_draft_cache() {
        assert!(ensure_prerequisites(true).is_ok());
        assert!(ensure_prerequisites(false).is_err());
    }

    #[test]
    fn only_selected_single_row_launches_take_the_warp_entries() {
        // Given every draft width and ABI, when routed, then only selected rows == 1 change.
        for positional in [false, true] {
            let warp = KERNELS[usize::from(positional)];
            assert_eq!(entry(true, 1, positional, "existing"), warp);
            assert_eq!(entry(false, 1, positional, "existing"), "existing");
            for rows in 2..=5 {
                assert_eq!(entry(true, rows, positional, "existing"), "existing");
            }
        }
    }

    #[test]
    fn warp_entries_keep_the_decode_launch_bounds() {
        // Given both warp entries, when prepared for JIT, then each gets the decode bounds once.
        let source = ".entry fp8_kv_grouped_mma_decode_warp(\n.param .u64 q\n)\n{ ret; }\n\
                      .entry fp8_kv_grouped_mma_decode_warp_position() { ret; }";
        let bounded = crate::kernels::ptx_launch_bounds::grouped::launch_bounds(source).unwrap();
        let directives = ".maxntid 256, 1, 1\n.minnctapersm 2";
        assert_eq!(bounded.matches(directives).count(), 2);
        assert_eq!(
            crate::kernels::ptx_launch_bounds::grouped::launch_bounds(&bounded).unwrap(),
            bounded
        );
    }

    #[test]
    fn only_the_position_entry_is_a_reviewed_pdl_entry() {
        assert!(crate::kernels::pdl::ENTRIES.contains(&KERNELS[1]));
        assert!(!crate::kernels::pdl::ENTRIES.contains(&KERNELS[0]));
    }
}
