//! `MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO`: EXACT v3 prompt producer with one 16-byte Q
//! load per lane-row and 8-byte partial stores. Same ABI, grid, shared and merge as v3.
//! Unset selects `auto`: the vio entry wherever it applies (the FP8 KV prompt MMA v3 path with
//! its prerequisites), the existing entry elsewhere, including BF16 KV. An explicit `on`
//! stays strict and fails outside that path; `off` is the v3 control.
use anyhow::{Result, bail, ensure};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO";
pub(crate) use super::ptx_launch_bounds::prompt_v3::VECTOR_IO_KERNEL as KERNEL;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Auto,
}

impl Mode {
    fn parse(value: Option<&OsStr>) -> Result<Self> {
        match value.and_then(OsStr::to_str) {
            None if value.is_none() => Ok(Self::Auto),
            Some("off") => Ok(Self::Off),
            Some("on") => Ok(Self::On),
            _ => bail!("{ENV} must be Unicode off or on"),
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Auto => "auto",
        }
    }

    /// Whether the vio producer runs. `v3` is the resolved FP8 prompt MMA v3 selection, which
    /// already implies FP8 KV, grouped rotated K and the ninfer tiled schedule.
    pub(crate) fn resolve(self, v3: bool) -> Result<bool> {
        match self {
            Self::Off => Ok(false),
            Self::Auto => Ok(v3),
            Self::On => {
                ensure!(
                    v3,
                    "{ENV}=on requires {}=on and its prerequisites",
                    super::kv_fp8_prompt_mma_v3::ENV
                );
                Ok(true)
            }
        }
    }
}

fn fixed(
    cell: &OnceLock<Result<Mode, String>>,
    read: impl FnOnce() -> Result<Mode>,
) -> Result<Mode> {
    cell.get_or_init(|| read().map_err(|error| error.to_string()))
        .clone()
        .map_err(anyhow::Error::msg)
}

pub(crate) fn current() -> Result<Mode> {
    static VALUE: OnceLock<Result<Mode, String>> = OnceLock::new();
    fixed(&VALUE, || Mode::parse(std::env::var_os(ENV).as_deref()))
}

/// Swap the producer entry only; merge and shared bytes stay v3's.
pub(crate) fn entries(
    selected: bool,
    previous: (&'static str, &'static str, u32),
) -> (&'static str, &'static str, u32) {
    if selected {
        (KERNEL, previous.1, previous.2)
    } else {
        previous
    }
}

pub(crate) fn report(
    mode: Mode,
    applied: bool,
    mut report: serde_json::Value,
) -> serde_json::Value {
    let mma = &mut report["kv_fp8_prompt_mma"];
    mma["vector_io_env"] = ENV.into();
    mma["vector_io_selected"] = mode.name().into();
    mma["vector_io_applied"] = applied.into();
    if applied {
        mma["kernel"] = KERNEL.into();
        mma["vector_io_class"] = "EXACT vs v3".into();
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_defaults_auto_and_rejects_invalid_values() {
        assert_eq!(Mode::parse(None).unwrap(), Mode::Auto);
        assert_eq!(Mode::parse(Some(OsStr::new("on"))).unwrap(), Mode::On);
        assert_eq!(Mode::parse(Some(OsStr::new("off"))).unwrap(), Mode::Off);
        for value in ["", "ON", "true", "1", "on ", "auto"] {
            assert!(Mode::parse(Some(OsStr::new(value))).is_err());
        }
        assert_eq!(current().unwrap(), current().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_is_not_an_unset_flag() {
        use std::os::unix::ffi::OsStrExt;
        assert!(Mode::parse(Some(OsStr::from_bytes(&[255]))).is_err());
    }

    #[test]
    fn value_and_error_are_cached() {
        let value = OnceLock::new();
        assert_eq!(fixed(&value, || Ok(Mode::On)).unwrap(), Mode::On);
        assert_eq!(fixed(&value, || panic!("reread")).unwrap(), Mode::On);
        let error = OnceLock::new();
        assert!(fixed(&error, || bail!("invalid")).is_err());
        assert!(fixed(&error, || panic!("reread")).is_err());
    }

    #[test]
    fn auto_applies_exactly_where_strict_on_is_valid() {
        for v3 in [false, true] {
            assert_eq!(Mode::Auto.resolve(v3).unwrap(), v3);
            assert_eq!(Mode::On.resolve(v3).is_ok(), v3);
            assert!(!Mode::Off.resolve(v3).unwrap());
        }
        assert!(Mode::On.resolve(true).unwrap());
    }

    #[test]
    fn bf16_kv_is_not_applied_under_auto() {
        // The v3 path exists only where the prompt MMA prerequisites hold; BF16 KV fails
        // them, so auto keeps the existing entry, on fails strictly, off is the control.
        use crate::kernels::{kv_dtype::KvDtype, kv_fp8_prompt_mma as mma};
        let v3 = |kv| mma::ensure_prerequisites(kv, true, false, true).is_ok();
        assert!(!v3(KvDtype::Bf16) && v3(KvDtype::Fp8));
        assert!(!Mode::Auto.resolve(v3(KvDtype::Bf16)).unwrap());
        let error = Mode::On.resolve(v3(KvDtype::Bf16)).unwrap_err().to_string();
        assert!(error.contains(super::super::kv_fp8_prompt_mma_v3::ENV));
        assert!(!Mode::Off.resolve(v3(KvDtype::Bf16)).unwrap());
        assert!(Mode::Auto.resolve(v3(KvDtype::Fp8)).unwrap());
        assert!(!Mode::Off.resolve(v3(KvDtype::Fp8)).unwrap());
    }

    #[test]
    fn selection_swaps_only_the_producer() {
        use super::super::kv_fp8_prompt_mma_v3 as v3;
        let previous = (v3::KERNEL, v3::MERGE, v3::SHARED);
        assert_eq!(entries(false, previous), previous);
        assert_eq!(entries(true, previous), (KERNEL, v3::MERGE, v3::SHARED));
        assert_ne!(KERNEL, v3::KERNEL);
        let original = serde_json::json!({"kv_fp8_prompt_mma":{"kernel":v3::KERNEL}});
        let bf16 = report(Mode::Auto, false, original.clone());
        assert_eq!(bf16["kv_fp8_prompt_mma"]["kernel"], v3::KERNEL);
        assert_eq!(bf16["kv_fp8_prompt_mma"]["vector_io_selected"], "auto");
        assert_eq!(bf16["kv_fp8_prompt_mma"]["vector_io_applied"], false);
        let fp8 = report(Mode::Auto, true, original.clone());
        assert_eq!(fp8["kv_fp8_prompt_mma"]["kernel"], KERNEL);
        assert_eq!(fp8["kv_fp8_prompt_mma"]["vector_io_applied"], true);
        let off = report(Mode::Off, false, original);
        assert_eq!(off["kv_fp8_prompt_mma"]["vector_io_selected"], "off");
    }

    #[test]
    fn launch_bounds_touch_only_the_candidate_entry_and_are_idempotent() {
        use super::super::ptx_launch_bounds::prompt_v3 as bounds;
        let v3 = format!(".entry {}(\n.param .u64 a\n)\n{{\n}}\n", bounds::KERNEL);
        let source = format!("{v3}.entry {KERNEL}(\n.param .u64 a\n)\n{{\n}}\n");
        let bounded = bounds::vector_io_launch_bounds(&source).unwrap();
        assert!(bounded.starts_with(&v3));
        assert_eq!(bounded.matches(".maxnreg 255").count(), 1);
        assert_eq!(bounds::vector_io_launch_bounds(&bounded).unwrap(), bounded);
        let both = bounds::launch_bounds(&bounded).unwrap();
        assert_eq!(both.matches(".maxnreg 255").count(), 2);
        assert!(bounds::vector_io_launch_bounds(&format!(".entry {KERNEL}(")).is_err());
    }

    #[test]
    fn vector_accesses_are_aligned_for_every_launch_shape() {
        // Q: element offset ((q0+r)*24+head)*256 + lane*8 is a multiple of 8 BF16 = 16 bytes.
        // Work: float offset (((split*rows+row)*24+head)*258) + 2*k is even = 8 bytes.
        for rows in [9_u32, 64, 513, 2048] {
            for split in 0..8 {
                for row in [0, rows - 1] {
                    for head in [0, 23] {
                        let base = ((split * rows + row) * 24 + head) * 258;
                        for d in (0..258).step_by(2) {
                            assert_eq!((base + d) % 2, 0);
                        }
                        for lane in [0, 31] {
                            assert_eq!(((row * 24 + head) * 256 + lane * 8) % 8, 0);
                        }
                    }
                }
            }
        }
    }
}
