//! Default-on fused prefill attention preparation: selection and launch geometry.
use anyhow::{Result, bail};
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_ATTN_PREP_FUSED";
/// Heads (or gate packs) handled by one 256-thread CTA of the Q/K and gate kernels.
const HEADS_PER_CTA: usize = 8;
const GATE_PACK: usize = 8;
const GATE_PACKS_PER_CTA: usize = 256;

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(true),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string())) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow::anyhow!(error.clone())),
    }
}

/// E-3 (`prefill-wave2-20261114`): `v2` launches `attention_prep_qk_fused_v2` (register-resident
/// normalize, RoPE partner by `shfl.bfly 16`; same output bits) where `rotary_dim == 64` and the
/// norm weights are 4-byte aligned; `v1` (default) keeps `attention_prep_qk_fused`.
pub(crate) const QK_ENV: &str = "MESH_SPECIALIZE_ATTN_PREP_QK";
pub(crate) const QK_V1: &str = "attention_prep_qk_fused";
pub(crate) const QK_V2: &str = "attention_prep_qk_fused_v2";

fn parse_qk(value: Option<&OsStr>) -> Result<&'static str> {
    match value.map(OsStr::to_str) {
        None | Some(Some("v1")) => Ok(QK_V1),
        Some(Some("v2")) => Ok(QK_V2),
        Some(other) => bail!("{QK_ENV} must be v1 or v2 (found {other:?})"),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn qk_kernel() -> Result<&'static str> {
    static KERNEL: OnceLock<Result<&'static str, String>> = OnceLock::new();
    KERNEL
        .get_or_init(|| parse_qk(std::env::var_os(QK_ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| anyhow::anyhow!(e))
}

/// Whether the v2 Q/K entry admits a launch (it requires the 64-channel rotary half-split).
pub(crate) const fn qk_v2_admits(rotary_dim: usize, weights: [u64; 2]) -> bool {
    rotary_dim == 64 && weights[0].is_multiple_of(4) && weights[1].is_multiple_of(4)
}

/// CTAs of `attention_prep_qk_fused`: one warp per Q or K head of every row.
pub(crate) fn qk_grid(rows: usize, query_heads: usize, kv_heads: usize) -> usize {
    (rows * (query_heads + kv_heads)).div_ceil(HEADS_PER_CTA)
}

/// CTAs of `attention_prep_kv_encode`: one per encoded row, V only when K is rotated.
pub(crate) fn kv_encode_grid(rows: usize, rotated: bool) -> usize {
    rows * if rotated { 1 } else { 2 }
}

/// CTAs of `attention_gate_fused`, or none when the 16-byte packs would not tile `count`.
pub(crate) fn gate_grid(count: usize) -> Option<usize> {
    count
        .is_multiple_of(GATE_PACK)
        .then(|| (count / GATE_PACK).div_ceil(GATE_PACKS_PER_CTA))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_when_unset_or_explicit() {
        // An explicit off overrides the qualified default.
        for (value, expected) in [(None, true), (Some("off"), false), (Some("on"), true)] {
            assert_eq!(parse(value.map(OsStr::new)).unwrap(), expected);
        }
        for value in ["", "ON", "true", "1"] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn qk_v2_is_opt_in_and_admits_only_rotary_64_aligned_weights() {
        assert_eq!(parse_qk(None).unwrap(), QK_V1);
        assert_eq!(parse_qk(Some(OsStr::new("v1"))).unwrap(), QK_V1);
        assert_eq!(parse_qk(Some(OsStr::new("v2"))).unwrap(), QK_V2);
        for junk in ["", "V2", "on", "2"] {
            assert!(parse_qk(Some(OsStr::new(junk))).is_err());
        }
        assert!(qk_v2_admits(64, [256, 512]));
        assert!(!qk_v2_admits(128, [256, 512]));
        assert!(!qk_v2_admits(64, [258, 512]));
    }

    #[test]
    fn qk_units_when_rows_and_partial_warps() {
        // Given the kernel's unit = cta * 8 + warp decomposition, when walking every
        // launched warp, then each (row, slot) is visited once and the tail is guarded.
        for rows in [1_usize, 7, 2048] {
            for (q, k) in [(24, 4), (3, 2)] {
                let total = q + k;
                let mut seen = vec![false; rows * total];
                for cta in 0..qk_grid(rows, q, k) {
                    for warp in 0..HEADS_PER_CTA {
                        let unit = cta * HEADS_PER_CTA + warp;
                        if unit < rows * total {
                            assert!(!std::mem::replace(&mut seen[unit], true));
                        }
                    }
                }
                assert!(seen.iter().all(|&visited| visited));
            }
        }
    }

    #[test]
    fn kv_cta_when_past_and_rotation() {
        // Given the kernel's CTA -> (plane, row) map, when walking the grid, then every
        // cache row of each encoded plane is written once at `past * heads + row`.
        for rows in [1_usize, 7, 2048] {
            for past in [0_usize, 30719] {
                for rotated in [false, true] {
                    let count = rows * 4;
                    let mut written = std::collections::BTreeSet::new();
                    for cta in 0..kv_encode_grid(count, rotated) {
                        let key = !rotated && cta < count;
                        let row = if !rotated && !key { cta - count } else { cta };
                        assert!(written.insert((key, past * 4 + row)));
                    }
                    assert_eq!(written.len(), kv_encode_grid(count, rotated));
                    assert!(
                        written
                            .iter()
                            .all(|&(_, r)| r >= past * 4 && r < (past + rows) * 4)
                    );
                }
            }
        }
    }

    #[test]
    fn gate_packs_when_count_tiles_or_not() {
        // Given eight channels per thread, when counting launched packs, then they cover count.
        for rows in [1_usize, 7, 2048] {
            let count = rows * 24 * 256;
            let ctas = gate_grid(count).unwrap();
            assert!(ctas * GATE_PACKS_PER_CTA * GATE_PACK >= count);
            assert!((ctas - 1) * GATE_PACKS_PER_CTA * GATE_PACK < count);
        }
        assert_eq!(gate_grid(2052), None);
    }
}
