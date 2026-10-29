//! Process-fixed, default-on prefill residual/embedding RMSNorm kernel selection.
#[cfg(target_os = "linux")]
use anyhow::anyhow;
use anyhow::{Result, bail};
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_PREFILL_RESIDUAL_NORM";
pub(crate) const ARITHMETIC_ENV: &str = "MESH_SPECIALIZE_PREFILL_NORM_ARITHMETIC";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arithmetic {
    Exact,
    Rsqrt,
}

impl Arithmetic {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Rsqrt => "rsqrt",
        }
    }

    pub(crate) const fn kernels(self) -> [&'static str; 2] {
        match self {
            Self::Exact => ["residual_norm_bf16_prefill", "embedding_norm_bf16_prefill"],
            Self::Rsqrt => [
                "residual_norm_bf16_prefill_rsqrt",
                "embedding_norm_bf16_prefill_rsqrt",
            ],
        }
    }
}

fn parse_arithmetic(value: Option<&OsStr>, enabled: bool) -> Result<Arithmetic> {
    match value {
        None => Ok(Arithmetic::Exact),
        Some(v) if v == "exact" => Ok(Arithmetic::Exact),
        Some(v) if v == "rsqrt" && enabled => Ok(Arithmetic::Rsqrt),
        Some(v) if v == "rsqrt" => bail!("{ARITHMETIC_ENV}=rsqrt requires {ENV}=on"),
        Some(v) => bail!("{ARITHMETIC_ENV} must be exact or rsqrt (found {v:?})"),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn arithmetic() -> Result<Arithmetic> {
    static MODE: OnceLock<Result<Arithmetic, String>> = OnceLock::new();
    match MODE.get_or_init(|| {
        enabled()
            .and_then(|on| parse_arithmetic(std::env::var_os(ARITHMETIC_ENV).as_deref(), on))
            .map_err(|e| e.to_string())
    }) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}
/// Threads per row CTA; each owns ten bf16x2 words (two virtual v2 lanes of five slots).
pub(crate) const THREADS: u32 = 256;
/// Hidden width the entries are compiled for (Qwen 27B).
pub(crate) const WIDTH: usize = 5120;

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
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Only the compiled hidden width is specialized; any other width keeps the v2 kernels.
#[cfg(any(test, target_os = "linux"))]
pub(crate) const fn admits(width: usize) -> bool {
    width == WIDTH
}

/// Pair index touched by `thread`'s virtual half `half` at `slot`: virtual v2 thread
/// `thread + THREADS * half`, v2 slot stride 512. Mirrors `pair_of` in `norm_prefill.rs`.
#[cfg(test)]
const V2_THREADS: usize = 512;
#[cfg(test)]
const HALVES: usize = V2_THREADS / THREADS as usize;
#[cfg(test)]
const SLOTS: usize = 5;

#[cfg(test)]
fn pair_of(thread: usize, half: usize, slot: usize) -> usize {
    thread + half * THREADS as usize + slot * V2_THREADS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_defaults_exact_and_requires_parent_for_rsqrt() {
        assert_eq!(parse_arithmetic(None, false).unwrap(), Arithmetic::Exact);
        assert_eq!(
            parse_arithmetic(Some(OsStr::new("exact")), false).unwrap(),
            Arithmetic::Exact
        );
        assert_eq!(
            parse_arithmetic(Some(OsStr::new("rsqrt")), true).unwrap(),
            Arithmetic::Rsqrt
        );
        assert!(parse_arithmetic(Some(OsStr::new("rsqrt")), false).is_err());
        for value in ["", "RSQRT", "on", "true", "1"] {
            assert!(parse_arithmetic(Some(OsStr::new(value)), true).is_err());
        }
        assert_eq!(Arithmetic::Exact.name(), "exact");
        assert_ne!(Arithmetic::Exact.kernels(), Arithmetic::Rsqrt.kernels());
    }

    #[cfg(unix)]
    #[test]
    fn arithmetic_rejects_non_unicode_even_with_parent_disabled() {
        use std::os::unix::ffi::OsStrExt;
        let invalid = OsStr::from_bytes(&[0xff]);
        for enabled in [false, true] {
            assert!(parse_arithmetic(Some(invalid), enabled).is_err());
        }
    }

    #[test]
    fn selector_defaults_on_and_rejects_unknown_values() {
        assert!(parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for value in ["", "ON", "true", "1", "v2"] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn geometry_covers_every_pair_once_with_the_v2_owner() {
        let pairs = WIDTH / 2;
        assert_eq!(pairs, THREADS as usize * HALVES * SLOTS);
        let mut seen = vec![false; pairs];
        for thread in 0..THREADS as usize {
            for half in 0..HALVES {
                for slot in 0..SLOTS {
                    let pair = pair_of(thread, half, slot);
                    assert!(!seen[pair], "pair {pair} visited twice");
                    seen[pair] = true;
                    // The v2 owner of this pair is virtual thread `pair % 512`, slot `pair / 512`.
                    assert_eq!(pair % V2_THREADS, thread + half * THREADS as usize);
                    assert_eq!(pair / V2_THREADS, slot);
                }
            }
        }
        assert!(seen.iter().all(|&visited| visited));
    }

    #[test]
    fn virtual_warps_keep_the_v2_ascending_order() {
        for thread in 0..THREADS as usize {
            for half in 0..HALVES {
                let virtual_thread = thread + half * THREADS as usize;
                assert_eq!(
                    thread / 32 + half * (THREADS as usize / 32),
                    virtual_thread / 32
                );
            }
        }
    }

    #[test]
    fn only_the_compiled_width_is_admitted() {
        assert!(admits(5120));
        for width in [0, 2, 4096, 5118, 6144, 10240] {
            assert!(!admits(width));
        }
    }
}
