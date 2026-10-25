//! Native MTP draft FP8 K/V cache, default on with an FP8 target and split-decode attention.
//!
//! Explicit `off` keeps the BF16 `mtp.attention.{k,v}` regions and every existing launch.
//! `on` stores the draft cache in the target's FP8 format (E4M3FN codes `[capacity, kv_heads,
//! 256]`, one FP16 scale and one u32 encode status per row, K rows Hadamard-rotated) and runs
//! attention through the grouped FP8 kernel plus the unchanged split reduce. Class CHANGED.
use super::{
    attention_profile::{self, Profile},
    kv_dtype::{self, KvDtype},
};
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_MTP_DRAFT_FP8_KV";
const BF16_BYTES: usize = 2;
const SCALE_BYTES: usize = 2;
const STATUS_BYTES: usize = 4;

pub(crate) const K: &str = "mtp.attention.k";
pub(crate) const V: &str = "mtp.attention.v";
pub(crate) const K_SCALE: &str = "mtp.attention.k_scale";
pub(crate) const V_SCALE: &str = "mtp.attention.v_scale";
pub(crate) const K_STATUS: &str = "mtp.attention.k_status";
pub(crate) const V_STATUS: &str = "mtp.attention.v_status";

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
        let default_on = kv_dtype::current()? == KvDtype::Fp8
            && attention_profile::current()? == Profile::SplitDecode;
        Mode::parse(std::env::var_os(ENV).as_deref(), default_on)
    })
}

/// The target cache must be FP8 and attention the split-decode profile, whose D256 24:4
/// geometry the grouped kernel serves.
pub(crate) fn ensure_prerequisites(kv: KvDtype, split_decode: bool) -> Result<()> {
    ensure!(
        kv == KvDtype::Fp8,
        "{ENV}=on requires {}=fp8",
        kv_dtype::ENV
    );
    ensure!(
        split_decode,
        "{ENV}=on requires MESH_SPECIALIZE_ATTENTION_PROFILE=split-decode"
    );
    Ok(())
}

/// Process-fixed: whether this process stores the draft cache as FP8.
pub(crate) fn active() -> Result<bool> {
    if from_env()? == Mode::Off {
        return Ok(false);
    }
    ensure_prerequisites(
        kv_dtype::current()?,
        attention_profile::current()? == Profile::SplitDecode,
    )?;
    Ok(true)
}

/// KV dtype the draft session is constructed with.
pub(crate) fn state_kv_dtype() -> Result<KvDtype> {
    Ok(if active()? {
        KvDtype::Fp8
    } else {
        KvDtype::Bf16
    })
}

/// Byte extents of one cache: code bytes (BF16 rows take twice this), scales, statuses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Extents {
    pub(crate) codes: usize,
    pub(crate) scales: usize,
    pub(crate) status: usize,
}

pub(crate) fn extents(capacity: usize, kv_heads: usize, width: usize) -> Result<Extents> {
    let overflow = || anyhow!("draft KV extent overflows usize");
    let rows = capacity.checked_mul(kv_heads).ok_or_else(overflow)?;
    let codes = rows.checked_mul(width).ok_or_else(overflow)?;
    ensure!(codes > 0, "draft KV needs at least one cache row");
    Ok(Extents {
        codes,
        scales: rows.checked_mul(SCALE_BYTES).ok_or_else(overflow)?,
        status: rows.checked_mul(STATUS_BYTES).ok_or_else(overflow)?,
    })
}

/// Named state regions of the draft K/V cache, BF16 or FP8.
pub(crate) fn regions(
    fp8: bool,
    capacity: usize,
    kv_heads: usize,
    width: usize,
) -> Result<Vec<(String, u64)>> {
    let extent = extents(capacity, kv_heads, width)?;
    let entries = if fp8 {
        ensure!(
            width == kv_dtype::ROW_WIDTH,
            "{ENV}=on requires attention width {}",
            kv_dtype::ROW_WIDTH
        );
        vec![
            (K, extent.codes),
            (V, extent.codes),
            (K_SCALE, extent.scales),
            (V_SCALE, extent.scales),
            (K_STATUS, extent.status),
            (V_STATUS, extent.status),
        ]
    } else {
        let bytes = extent
            .codes
            .checked_mul(BF16_BYTES)
            .ok_or_else(|| anyhow!("draft KV extent overflows usize"))?;
        vec![(K, bytes), (V, bytes)]
    };
    entries
        .into_iter()
        .map(|(name, bytes)| Ok((name.to_owned(), u64::try_from(bytes)?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::layout::Layout;

    #[test]
    fn selection_defaults_follow_eligibility_and_reject_unknown_values() {
        // Given an unset or explicit value, when parsed, then admit only off/on.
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
        for value in ["", "ON", "on ", "1", "true", "fp8"] {
            assert!(
                Mode::parse(Some(OsStr::new(value)), true).is_err(),
                "{value:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_value_is_rejected_not_defaulted() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(&[0xff])), true).is_err());
    }

    #[test]
    fn selection_is_cached_and_an_unset_environment_stays_bf16() {
        // Given a fresh cell, when selected twice, then the first value is retained.
        let cell = OnceLock::new();
        assert_eq!(fixed_selection(&cell, || Ok(Mode::On)).unwrap(), Mode::On);
        assert_eq!(
            fixed_selection(&cell, || panic!("reread")).unwrap(),
            Mode::On
        );
        if std::env::var_os(ENV).is_none() {
            assert!(!active().unwrap());
            assert_eq!(state_kv_dtype().unwrap(), KvDtype::Bf16);
        }
    }

    #[test]
    fn prerequisites_require_fp8_target_cache_and_split_decode() {
        assert!(ensure_prerequisites(KvDtype::Fp8, true).is_ok());
        assert!(ensure_prerequisites(KvDtype::Bf16, true).is_err());
        assert!(ensure_prerequisites(KvDtype::Fp8, false).is_err());
    }

    #[test]
    fn fp8_regions_hold_codes_scales_and_status_per_row() {
        // Given the draft shape at capacity 128, when laid out, then sizes follow the rows.
        let regions = regions(true, 128, 4, 256).unwrap();
        let sizes: Vec<_> = regions.iter().map(|(n, b)| (n.as_str(), *b)).collect();
        assert_eq!(
            sizes,
            [
                (K, 128 * 4 * 256),
                (V, 128 * 4 * 256),
                (K_SCALE, 128 * 4 * 2),
                (V_SCALE, 128 * 4 * 2),
                (K_STATUS, 128 * 4 * 4),
                (V_STATUS, 128 * 4 * 4),
            ]
        );
        assert!(Layout::new(regions).is_ok());
    }

    #[test]
    fn bf16_regions_are_the_unchanged_two_plane_layout() {
        let regions = regions(false, 128, 4, 256).unwrap();
        assert_eq!(
            regions,
            [
                (K.to_owned(), 128 * 4 * 256 * 2),
                (V.to_owned(), 128 * 4 * 256 * 2)
            ]
        );
        assert!(super::regions(false, 16, 4, 128).is_ok());
        assert!(super::regions(true, 16, 4, 128).is_err());
    }

    #[test]
    fn fp8_cache_needs_2096_bytes_per_token_against_4096_and_extents_are_checked() {
        // Given one capacity, when both layouts align, then FP8 is 1024 + 8 + 16 per cache token.
        let total = |fp8| {
            Layout::new(regions(fp8, 4096, 4, 256).unwrap())
                .unwrap()
                .bytes
        };
        assert_eq!(total(false), 4096 * 4096);
        assert_eq!(total(true), 4096 * 2096);
        assert_eq!(
            extents(40_960, 4, 256).unwrap(),
            Extents {
                codes: 40_960 * 1024,
                scales: 40_960 * 8,
                status: 40_960 * 16
            }
        );
        assert!(extents(0, 4, 256).is_err());
        assert!(extents(usize::MAX, 4, 256).is_err());
    }
}
