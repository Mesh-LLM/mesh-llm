//! Process-fixed CHANGED prompt attention, default on with session-wide rotated FP8 K.
use super::kv_dtype::KvDtype;
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_PROMPT_MMA";
pub(crate) const GROUPED_ENV: &str = super::kv_dtype::grouped::ENV;
pub(crate) const KERNEL: &str = "attention_prompt_fp8_mma_k_rotated";
pub(crate) const MERGE: &str = "attention_prompt_fp8_mma_merge";
pub(crate) const APPEND: &str = "attention_kv_append_fp8_hadamard_prompt";
pub(crate) const SHARED: u32 = 99_328;
pub(crate) const MAX_SPLITS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
}

impl Mode {
    fn parse(value: Option<&OsStr>, default_on: bool) -> Result<Self> {
        match value {
            None => Ok(if default_on { Self::On } else { Self::Off }),
            Some(v) if v == "off" => Ok(Self::Off),
            Some(v) if v == "on" => Ok(Self::On),
            Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
        }
    }
}

pub(crate) fn from_env() -> Result<Mode> {
    static MODE: OnceLock<Result<Mode, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        let selected = || {
            let default_on = super::kv_dtype::grouped::from_env()?
                == super::kv_dtype::grouped::Mode::On
                && std::env::var_os("MESH_SPECIALIZE_PROMPT_ATTENTION")
                    .is_none_or(|value| value == "ninfer")
                && std::env::var_os("MESH_SPECIALIZE_PROMPT_ATTENTION_PIPELINE")
                    .is_none_or(|value| value == "on")
                && std::env::var_os("MESH_SPECIALIZE_PROMPT_ATTENTION_TILED")
                    .is_none_or(|value| value == "on");
            Mode::parse(std::env::var_os(ENV).as_deref(), default_on)
        };
        selected().map_err(|e: anyhow::Error| e.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

pub(crate) fn ensure_prerequisites(
    kv: KvDtype,
    grouped: bool,
    direct: bool,
    tiled: bool,
) -> Result<()> {
    ensure!(
        kv == KvDtype::Fp8,
        "{ENV}=on requires MESH_SPECIALIZE_KV_DTYPE=fp8"
    );
    ensure!(
        grouped,
        "{ENV}=on requires {GROUPED_ENV}=on: every decode/verify reader must understand rotated K"
    );
    ensure!(
        !direct,
        "{ENV}=on conflicts with MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT=on"
    );
    ensure!(tiled, "{ENV}=on requires the ninfer tiled prompt schedule");
    Ok(())
}

/// Minimize padded waves on the qualified 170-SM Carrack target, then partition count.
pub(crate) fn splits(rows: usize, keys: usize) -> usize {
    let ctas = rows.div_ceil(128) * 24;
    (1..=MAX_SPLITS.min(keys.div_ceil(64)))
        .min_by_key(|&s| {
            let waves = (ctas * s).div_ceil(170);
            (waves * 170 - ctas * s, s)
        })
        .unwrap_or(1)
}

pub(crate) fn workspace_bytes(rows: usize) -> usize {
    rows * 24 * 258 * MAX_SPLITS * 4
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_fails_closed() {
        assert!(matches!(from_env().unwrap(), Mode::Off | Mode::On));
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
        assert!(Mode::parse(Some(OsStr::new("true")), true).is_err());
        assert!(ensure_prerequisites(KvDtype::Fp8, true, false, true).is_ok());
        for (kv, g, d, t) in [
            (KvDtype::Bf16, true, false, true),
            (KvDtype::Fp8, false, false, true),
            (KvDtype::Fp8, true, true, true),
            (KvDtype::Fp8, true, false, false),
        ] {
            assert!(ensure_prerequisites(kv, g, d, t).is_err());
        }
    }
    #[test]
    fn workspace_and_partition_bounds() {
        for rows in [64, 512, 513, 2048] {
            for keys in [rows, 2048 + rows, 30719 + rows] {
                assert!((1..=8).contains(&splits(rows, keys)));
            }
        }
        assert_eq!(workspace_bytes(1), 24 * 258 * 8 * 4);
        assert_eq!([KERNEL, MERGE, APPEND].len(), 3);
        assert_eq!(SHARED, 99328);
    }
}
