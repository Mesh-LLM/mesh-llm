//! Process-fixed direct FP8-KV prompt selection. Disabled unless explicitly on.
use anyhow::{Result, anyhow, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

use super::kv_dtype::KvDtype;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT";
#[cfg(target_os = "linux")]
pub(crate) const KERNEL: &str = "attention_prompt_tiled_fp8";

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

pub(crate) fn ensure_prerequisites(kv: KvDtype, tiled: bool) -> Result<()> {
    ensure!(kv == KvDtype::Fp8, "{ENV}=on requires FP8 KV");
    ensure!(tiled, "{ENV}=on requires tiled prompt attention");
    Ok(())
}

pub(crate) fn uses(rows: usize) -> bool {
    (9..=2048).contains(&rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_defaults_off_and_rejects_invalid_values() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("off"))).unwrap(), Mode::Off);
        assert_eq!(Mode::parse(Some(OsStr::new("on"))).unwrap(), Mode::On);
        for value in ["", "ON", "on ", "true"] {
            assert!(Mode::parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_is_rejected() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(b"on\xff"))).is_err());
    }

    #[test]
    fn selection_and_error_are_process_fixed() {
        let cache = OnceLock::new();
        assert_eq!(fixed_selection(&cache, || Ok(Mode::On)).unwrap(), Mode::On);
        assert_eq!(
            fixed_selection(&cache, || panic!("reread")).unwrap(),
            Mode::On
        );
        let error = OnceLock::new();
        assert!(fixed_selection(&error, || Mode::parse(Some(OsStr::new("bad")))).is_err());
        assert!(fixed_selection(&error, || panic!("reread")).is_err());
    }

    #[test]
    fn prerequisites_and_prompt_row_boundaries_are_enforced() {
        assert!(ensure_prerequisites(KvDtype::Fp8, true).is_ok());
        assert!(ensure_prerequisites(KvDtype::Bf16, true).is_err());
        assert!(ensure_prerequisites(KvDtype::Fp8, false).is_err());
        for (rows, expected) in [
            (0, false),
            (8, false),
            (9, true),
            (2048, true),
            (2049, false),
        ] {
            assert_eq!(uses(rows), expected);
        }
    }

    #[test]
    fn staging_chunks_cover_swizzle_once_and_keep_v_conversion_ownership() {
        let mut owners = vec![None; 64 * 256 / 2];
        for thread in 0..128 {
            let (warp, lane) = (thread / 32, thread % 32);
            let even = warp * 512 + ((lane ^ warp) << 4);
            for pass in 0..16 {
                let row = warp + pass * 4;
                let at = if pass % 2 == 0 { even } else { even ^ 64 } + pass * 2048;
                let expected = row * 512 + ((lane ^ (row & 7)) << 4);
                assert_eq!(at, expected);
                for pair in 0..4 {
                    let word = (at + pair * 4) / 4;
                    assert!(owners[word].replace(thread).is_none());
                }
            }
        }
        assert!(owners.iter().all(Option::is_some));
    }
}
