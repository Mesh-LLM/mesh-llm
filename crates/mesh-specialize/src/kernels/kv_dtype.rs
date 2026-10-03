//! Process-fixed opt-in selector for the stream attention KV cache storage dtype.
//!
//! `bf16` keeps the token-major BF16 `[capacity, kv_heads, width]` caches. `fp8`
//! stores each 256-wide K/V row as signed E4M3FN codes with one FP16 scale and one
//! u32 encode status per row, using the existing `kv_fp8` codec kernels. Only the
//! eager stream path implements `fp8`; every other consumer must call
//! [`ensure_bf16`] and fail closed.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_KV_DTYPE";
pub const ENCODE_KERNEL: &str = "kv_fp8_encode_bf16_width256";
pub const DECODE_KERNEL: &str = "kv_fp8_decode_bf16_width256";
/// Values per codec row; the kernels launch exactly one 256-thread CTA per row.
pub const ROW_WIDTH: usize = 256;
/// Largest `rows` argument either codec kernel accepts in one launch.
pub const MAX_LAUNCH_ROWS: usize = 262_144;
/// Encode status bits (`kernels/nvptx/kv_fp8.rs`).
pub const STATUS_NONFINITE_BF16: u32 = 1;
pub const STATUS_SCALE_OUT_OF_RANGE: u32 = 2;

/// Suffixes of every persistent attention KV state region, BF16 or FP8.
const KV_REGION_SUFFIXES: [&str; 6] = [
    ".attention.k",
    ".attention.v",
    ".attention.k_scale",
    ".attention.v_scale",
    ".attention.k_status",
    ".attention.v_status",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    Bf16,
    Fp8,
}

impl KvDtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }
}

fn parse(value: Option<&str>) -> Result<KvDtype> {
    match value {
        None | Some("bf16") => Ok(KvDtype::Bf16),
        Some("fp8") => Ok(KvDtype::Fp8),
        Some(other) => bail!("{ENV} must be bf16 or fp8 (found {other:?})"),
    }
}

pub fn current() -> Result<KvDtype> {
    static DTYPE: OnceLock<Result<KvDtype, String>> = OnceLock::new();
    match DTYPE.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(dtype) => Ok(*dtype),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Reject a path that only understands BF16 KV state when FP8 storage is selected.
pub fn ensure_bf16(path: &str) -> Result<()> {
    match current()? {
        KvDtype::Bf16 => Ok(()),
        KvDtype::Fp8 => bail!(
            "{ENV}=fp8 is implemented only by the eager stream forward; {path} requires bf16"
        ),
    }
}

/// Whether `name` is a persistent attention KV region (codes, BF16 rows, scales or status).
pub fn is_kv_region(name: &str) -> bool {
    KV_REGION_SUFFIXES
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

#[cfg(test)]
mod tests {
    use super::{DECODE_KERNEL, ENCODE_KERNEL, KvDtype, is_kv_region, parse};

    #[test]
    fn default_is_bf16_and_explicit_values_parse() {
        assert_eq!(parse(None).unwrap(), KvDtype::Bf16);
        assert_eq!(parse(Some("bf16")).unwrap(), KvDtype::Bf16);
        assert_eq!(parse(Some("fp8")).unwrap(), KvDtype::Fp8);
        assert_eq!(KvDtype::Bf16.name(), "bf16");
        assert_eq!(KvDtype::Fp8.name(), "fp8");
        assert_eq!(ENCODE_KERNEL, "kv_fp8_encode_bf16_width256");
        assert_eq!(DECODE_KERNEL, "kv_fp8_decode_bf16_width256");
    }

    #[test]
    fn unknown_or_empty_values_fail_closed() {
        for bad in ["", "FP8", "fp8 ", "e4m3", "fp16", "auto", "bf16,fp8"] {
            assert!(parse(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn classifies_bf16_and_fp8_kv_regions() {
        for name in [
            "layers.03.attention.k",
            "layers.03.attention.v",
            "layers.03.attention.k_scale",
            "layers.03.attention.v_scale",
            "layers.03.attention.k_status",
            "layers.03.attention.v_status",
            "mtp.attention.k",
        ] {
            assert!(is_kv_region(name), "{name}");
        }
        for name in [
            "layers.00.gdn.history",
            "layers.00.gdn.recurrent",
            "layers.03.attention.kv",
        ] {
            assert!(!is_kv_region(name), "{name}");
        }
    }
}
