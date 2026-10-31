//! EXACT five-row FP8 projection launch (`MESH_SPECIALIZE_FIVEROW_PROJ`, default on;
//! `off` keeps the pair/single launches as the control).
//!
//! Selected, it replaces the five-row GDN `qkv`+`z` pair launch and the attention `q`+gate
//! single plus `k`+`v` pair launches with one `fp8_a16_small_t_w4v16_segments` grid
//! each. The entry keeps `fp8_a16_small_t_w16s1`'s sixteen K-slice MMA chains and
//! pairwise reduction per output (bit-identical) on NInfer's 128-thread
//! `Fp8A16SlicedKMmaSchedule<4, 16, 7, ...>` CTA, so the 1024/896 row tiles fit one
//! wave. No device work here.
use anyhow::{Result, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub const ENV: &str = "MESH_SPECIALIZE_FIVEROW_PROJ";
pub const KERNEL: &str = "fp8_a16_small_t_w4v16_segments";
pub const THREADS: u32 = 128;
pub const ROWS_PER_CTA: usize = 16;
/// Segments the entry accepts; unused trailing segments pass `n = 0`.
pub const MAX_SEGMENTS: usize = 3;
/// GDN `qkv`, `z` and attention `q`+gate, `k`, `v` output channels (Qwen3.8-27B).
pub const GDN: [usize; 2] = [10_240, 6144];
pub const ATTENTION: [usize; 3] = [12_288, 1024, 1024];

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(true),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

pub fn current() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    VALUE
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Live scope: the two measured five-row K=5120 segment sets only.
pub fn admits(enabled: bool, rows: usize, width: usize, channels: &[usize]) -> bool {
    enabled && rows == 5 && width == 5120 && (channels == GDN || channels == ATTENTION)
}

/// Independent bitwise/oracle operator check (Linux CUDA only).
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::fiverow_projection_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        bail!("five-row projection check requires Linux CUDA");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_default_on_selection() {
        assert!(parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for bad in ["", "ON", "1", "auto", " on", "off "] {
            assert!(parse(Some(OsStr::new(bad))).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn admission_is_only_the_two_five_row_segment_sets() {
        for enabled in [false, true] {
            for rows in 0..=9 {
                for width in [5120, 6144, 17_408] {
                    for channels in [
                        &[10_240, 6144][..],
                        &[12_288, 1024, 1024],
                        &[1024, 1024],
                        &[6144, 10_240],
                        &[17_408, 17_408],
                        &[12_288],
                    ] {
                        let expected = enabled
                            && rows == 5
                            && width == 5120
                            && (channels == GDN || channels == ATTENTION);
                        assert_eq!(admits(enabled, rows, width, channels), expected);
                    }
                }
            }
        }
        for set in [&GDN[..], &ATTENTION] {
            assert!(set.len() <= MAX_SEGMENTS);
            assert!(set.iter().all(|n| n % ROWS_PER_CTA == 0));
        }
        assert_eq!(GDN.iter().sum::<usize>() / ROWS_PER_CTA, 1024);
        assert_eq!(ATTENTION.iter().sum::<usize>() / ROWS_PER_CTA, 896);
    }
}
