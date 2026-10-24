//! Process-fixed, default-off prefill residual/embedding RMSNorm kernel selection.
#[cfg(target_os = "linux")]
use anyhow::anyhow;
use anyhow::{Result, bail};
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_PREFILL_RESIDUAL_NORM";
#[cfg(target_os = "linux")]
pub(crate) const RESIDUAL_KERNEL: &str = "residual_norm_bf16_prefill";
#[cfg(target_os = "linux")]
pub(crate) const EMBEDDING_KERNEL: &str = "embedding_norm_bf16_prefill";
/// Threads per row CTA; each owns ten bf16x2 words (two virtual v2 lanes of five slots).
pub(crate) const THREADS: u32 = 256;
/// Hidden width the entries are compiled for (Qwen 27B).
pub(crate) const WIDTH: usize = 5120;

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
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
    fn selector_defaults_off_and_rejects_unknown_values() {
        assert!(!parse(None).unwrap());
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
