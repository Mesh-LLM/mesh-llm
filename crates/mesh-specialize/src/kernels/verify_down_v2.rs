//! Process-fixed NVFP4 verify down projection v2, default on with the down-add epilogue.
//! Selected only together with `MESH_SPECIALIZE_VERIFY_DOWN_ADD=on`; EXACT versus that kernel.
#[cfg(any(test, target_os = "linux"))]
use anyhow::anyhow;
use anyhow::{Result, bail};
#[cfg(any(test, target_os = "linux"))]
use std::{ffi::OsStr, sync::OnceLock};

pub const ENV: &str = "MESH_SPECIALIZE_NVFP4_VERIFY_DOWN_V2";
pub const KERNEL: &str = "nvfp4_verify_down_add_v2";
/// Output channels per CTA: four warps, two rows each.
#[cfg(any(test, target_os = "linux"))]
const CHANNELS_PER_CTA: usize = 8;
/// Rows of one M128x4 scale tile; the row permutation needs complete tiles.
#[cfg(any(test, target_os = "linux"))]
const TILE_ROWS: usize = 128;

#[cfg(any(test, target_os = "linux"))]
fn parse(value: Option<&OsStr>, default_on: bool) -> Result<bool> {
    match value {
        None => Ok(default_on),
        Some(value) => match value.to_str() {
            Some("off") => Ok(false),
            Some("on") => Ok(true),
            Some(other) => bail!("{ENV} must be off or on (found {other:?})"),
            None => bail!("{ENV} must be Unicode off or on"),
        },
    }
}

#[cfg(any(test, target_os = "linux"))]
fn fixed(
    slot: &OnceLock<Result<bool, String>>,
    read: impl FnOnce() -> Result<bool>,
) -> Result<bool> {
    match slot.get_or_init(|| read().map_err(|e| e.to_string())) {
        Ok(value) => Ok(*value),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn enabled() -> Result<bool> {
    static SELECTED: OnceLock<Result<bool, String>> = OnceLock::new();
    fixed(&SELECTED, || {
        parse(
            std::env::var_os(ENV).as_deref(),
            super::verify_epilogues::current()?.down_add,
        )
    })
}

/// Grid size for `channels` output rows, or `None` when the row permutation does not apply.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn grid(channels: usize) -> Option<usize> {
    (channels != 0 && channels.is_multiple_of(TILE_ROWS)).then_some(channels / CHANNELS_PER_CTA)
}

/// Bitwise mismatches and the largest absolute BF16 difference between two output planes.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn compare(left: &[u16], right: &[u16], to_f32: impl Fn(u16) -> f32) -> (usize, f64) {
    let mut mismatches = 0;
    let mut worst = 0.0_f64;
    for (&a, &b) in left.iter().zip(right) {
        if a != b {
            mismatches += 1;
            worst = worst.max((f64::from(to_f32(a)) - f64::from(to_f32(b))).abs());
        }
    }
    (mismatches, worst)
}

/// Check the v2 entry against the current down kernel bitwise and the FP64 oracle.
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::cuda::verify_down_v2_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        bail!("NVFP4 verify down v2 check requires Linux CUDA");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_defaults_follow_parent_and_reject_invalid_values() {
        assert!(!parse(None, false).unwrap());
        assert!(parse(None, true).unwrap());
        assert!(!parse(Some(OsStr::new("off")), true).unwrap());
        assert!(parse(Some(OsStr::new("on")), false).unwrap());
        for bad in ["", "ON", "yes", " on", "1"] {
            assert!(parse(Some(OsStr::new(bad)), true).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn selector_rejects_non_unicode() {
        use std::os::unix::ffi::OsStrExt;
        assert!(parse(Some(OsStr::from_bytes(&[0xff])), true).is_err());
    }

    #[test]
    fn selection_and_failure_are_process_fixed() {
        let slot = OnceLock::new();
        assert!(fixed(&slot, || Ok(true)).unwrap());
        assert!(fixed(&slot, || bail!("must not read twice")).unwrap());
        let slot = OnceLock::new();
        assert!(fixed(&slot, || bail!("invalid selection")).is_err());
        assert!(fixed(&slot, || Ok(true)).is_err());
    }

    #[test]
    fn grid_covers_the_model_down_shape_and_rejects_partial_scale_tiles() {
        assert_eq!(grid(5120), Some(640));
        assert_eq!(grid(128), Some(16));
        for bad in [0, 8, 24, 120, 5128] {
            assert_eq!(grid(bad), None);
        }
    }

    #[test]
    fn compare_counts_bit_mismatches_and_reports_largest_difference() {
        let to_f32 = |bits: u16| f32::from_bits(u32::from(bits) << 16);
        let one = 0x3f80;
        let two = 0x4000;
        let three = 0x4040;
        assert_eq!(
            compare(&[one, two, three], &[one, two, three], to_f32),
            (0, 0.0)
        );
        assert_eq!(
            compare(&[one, two, three], &[two, two, one], to_f32),
            (2, 2.0)
        );
    }
}
