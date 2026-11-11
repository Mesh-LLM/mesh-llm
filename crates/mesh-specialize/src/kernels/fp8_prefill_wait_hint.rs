//! Opt-in suspend-hinted FP8 prefill pair (`MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT=on`, default
//! `off`): loads `fp8_a8_prefill_tma_mxf8_pair_wait_hint` in place of the default 256-thread,
//! three-stage `fp8_a8_prefill_tma_mxf8_pair`. Same launch geometry (grid, 256 threads, 74,816 B
//! dynamic shared), tile order, ldmatrix addresses, MMA sequence and epilogue: bit-identical by
//! construction, UNQUALIFIED. The entry waits on its mbarriers with NInfer's
//! `mbarrier.try_wait.parity ..., 0x989680` suspend hint and carries the stage index, phase
//! parity and ldmatrix offsets instead of recomputing them per K tile. Unset or `off` loads and
//! launches exactly the previous pair entry.

use anyhow::Result;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_FP8_PREFILL_WAIT_HINT";
/// The default pair entry this candidate replaces.
pub(crate) const BASE_KERNEL: &str = "fp8_a8_prefill_tma_mxf8_pair";
pub(crate) const KERNEL: &str = "fp8_a8_prefill_tma_mxf8_pair_wait_hint";
/// Dynamic shared bytes of both entries (three 24,576-byte stages plus slack and barriers).
pub(crate) const SHARED: u32 = 74_816;
pub(crate) const THREADS: u32 = 256;

/// `off` (default when unset) or `on`; non-Unicode and every other value are errors.
pub(crate) fn parse(value: Option<&std::ffi::OsStr>) -> Result<bool> {
    match value.map(std::ffi::OsStr::to_str) {
        None | Some(Some("off")) => Ok(false),
        Some(Some("on")) => Ok(true),
        Some(other) => anyhow::bail!("{ENV} must be Unicode off or on, got {other:?}"),
    }
}

/// The process-fixed flag, read once.
#[cfg(target_os = "linux")]
pub(crate) fn process_flag() -> Result<bool> {
    static VALUE: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn parser_is_strict_off_or_on() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for junk in ["", "1", "true", "ON", "Off", " on", "on "] {
            assert!(parse(Some(OsStr::new(junk))).is_err(), "{junk:?}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            assert!(parse(Some(OsStr::from_bytes(b"o\xffn"))).is_err());
        }
    }

    #[test]
    fn candidate_is_a_new_entry_with_the_base_geometry() {
        // The unset path keeps the base name; the candidate is a distinct symbol, not a rename,
        // and FP8_PREFILL_BOUNDS bounds it through EXTRA_KERNELS (outside the bounds-check inventory).
        assert_ne!(KERNEL, BASE_KERNEL);
        assert!(KERNEL.starts_with(BASE_KERNEL));
        use super::super::ptx_launch_bounds::fp8_prefill_bounds::{EXTRA_KERNELS, KERNELS};
        assert!(KERNELS.contains(&BASE_KERNEL) && !KERNELS.contains(&KERNEL));
        assert!(EXTRA_KERNELS.contains(&KERNEL));
        assert_eq!(SHARED, 1024 + 3 * (64 * 128 + 128 * 128) + 64);
        assert_eq!(THREADS, 256);
    }
}
