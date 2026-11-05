//! Process-fixed opt-in selector for the stream attention KV cache storage dtype.
//!
//! `bf16` keeps the token-major BF16 `[capacity, kv_heads, width]` caches. `fp8`
//! stores each 256-wide K/V row as signed E4M3FN codes with one FP16 scale and one
//! u32 encode status per row, using the existing `kv_fp8` codec kernels. Only the
//! stream path implements `fp8`: stage 1 decodes the prefix into BF16 scratch, and
//! `MESH_SPECIALIZE_KV_FP8_DIRECT` (default on) reads codes in the attention kernels
//! for 1..=8 rows, with graph replay. Every other consumer must call
//! [`ensure_bf16`] and fail closed.
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

#[path = "kv_fp8_grouped.rs"]
pub(crate) mod grouped;
#[path = "kv_fp8_grouped_check.rs"]
pub mod grouped_check;
#[cfg(any(test, target_os = "linux"))]
#[path = "kv_fp8_grouped_warp.rs"]
pub(crate) mod grouped_warp;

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

/// `on` (default) routes FP8 KV decode/verify (rows <= 8) through the direct kernels that
/// read E4M3FN codes in-register; `off` keeps the stage-1 decode-into-scratch path.
pub const DIRECT_ENV: &str = "MESH_SPECIALIZE_KV_FP8_DIRECT";
/// Append entries (by-value past, device-position past).
pub const DIRECT_APPEND_KERNELS: [&str; 2] = [
    "attention_kv_append_fp8",
    "attention_kv_append_fp8_position",
];
/// Split partial entries: decode, verify, fine, then their device-position forms.
pub const DIRECT_SPLIT_KERNELS: [&str; 6] = [
    "attention_split_decode_fp8",
    "attention_split_fp8",
    "attention_split_fine_fp8",
    "attention_split_decode_fp8_position",
    "attention_split_fp8_position",
    "attention_split_fine_fp8_position",
];
/// Largest row count the direct split kernels accept; larger prompt chunks use stage 1.
pub const DIRECT_MAX_ROWS: usize = 8;

/// `on` makes every FP8 KV reader (prefix decode, direct split, v2 and MMA verify partials)
/// convert E4M3FN code pairs with `cvt.rn.f16x2.e4m3x2` through the `_hw` twin entries.
/// Output bits are identical to the software decode; `off` (default) keeps today's names.
pub const HW_DECODE_ENV: &str = "MESH_SPECIALIZE_KV_FP8_HW_DECODE";
/// Hardware-decode twin of [`DECODE_KERNEL`].
pub const DECODE_KERNEL_HW: &str = "kv_fp8_decode_bf16_width256_hw";
/// Hardware-decode twins of [`DIRECT_SPLIT_KERNELS`], same order.
pub const DIRECT_SPLIT_KERNELS_HW: [&str; 6] = [
    "attention_split_decode_fp8_hw",
    "attention_split_fp8_hw",
    "attention_split_fine_fp8_hw",
    "attention_split_decode_fp8_hw_position",
    "attention_split_fp8_hw_position",
    "attention_split_fine_fp8_hw_position",
];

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

fn parse_direct(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => bail!("{DIRECT_ENV} must be on or off (found {other:?})"),
    }
}

/// Whether the direct FP8 path was requested (process-fixed; default on).
pub fn direct_requested() -> Result<bool> {
    static DIRECT: OnceLock<Result<bool, String>> = OnceLock::new();
    match DIRECT.get_or_init(|| match std::env::var(DIRECT_ENV) {
        Ok(value) => parse_direct(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => {
            parse_direct(None).map_err(|error| error.to_string())
        }
        Err(error) => Err(error.to_string()),
    }) {
        Ok(direct) => Ok(*direct),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

fn parse_hw_decode(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(value) => match value.to_str() {
            Some("off") => Ok(false),
            Some("on") => Ok(true),
            Some(other) => bail!("{HW_DECODE_ENV} must be off or on (found {other:?})"),
            None => bail!("{HW_DECODE_ENV} must be Unicode off or on"),
        },
    }
}

/// Whether FP8 KV readers use the hardware-decode `_hw` entries (process-fixed; default off).
pub fn hw_decode() -> Result<bool> {
    static HW: OnceLock<Result<bool, String>> = OnceLock::new();
    match HW.get_or_init(|| {
        parse_hw_decode(std::env::var_os(HW_DECODE_ENV).as_deref()).map_err(|e| e.to_string())
    }) {
        Ok(hw) => Ok(*hw),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// Prefix decode entry selected by [`hw_decode`].
pub fn decode_kernel() -> Result<&'static str> {
    Ok(if hw_decode()? {
        DECODE_KERNEL_HW
    } else {
        DECODE_KERNEL
    })
}

/// Direct split entries selected by [`hw_decode`], in [`DIRECT_SPLIT_KERNELS`] order.
pub fn direct_split_kernels() -> Result<[&'static str; 6]> {
    Ok(if hw_decode()? {
        DIRECT_SPLIT_KERNELS_HW
    } else {
        DIRECT_SPLIT_KERNELS
    })
}

/// Direct FP8 attention applies to FP8 storage with the split-decode attention profile
/// (the only profile with the D256 24:4 split kernels it mirrors).
pub fn direct_active(kv: KvDtype, split_decode_profile: bool) -> Result<bool> {
    if grouped::from_env()? == grouped::Mode::On {
        let direct = direct_requested()?;
        #[cfg(target_os = "linux")]
        let prompt =
            super::kv_fp8_prompt_direct::from_env()? == super::kv_fp8_prompt_direct::Mode::On;
        #[cfg(not(target_os = "linux"))]
        let prompt = false;
        grouped::ensure_prerequisites(kv, direct, split_decode_profile, prompt)?;
    }
    Ok(kv == KvDtype::Fp8 && split_decode_profile && direct_requested()?)
}

/// Graph admission for KV storage: BF16 always; FP8 only when direct kernels carry the
/// device-resident position (stage 1 binds host-planned per-past codec ranges).
pub fn ensure_graph_kv(kv: KvDtype, split_decode_profile: bool, graph_env: &str) -> Result<()> {
    if kv == KvDtype::Bf16 || direct_active(kv, split_decode_profile)? {
        return Ok(());
    }
    bail!(
        "{graph_env}=on requires {ENV}=bf16, or {ENV}=fp8 with {DIRECT_ENV}=on and split-decode attention; \
         stage-1 FP8 KV binds host-planned per-past codec ranges"
    )
}

/// Reject a path that only understands BF16 KV state when FP8 storage is selected.
pub fn ensure_bf16(path: &str) -> Result<()> {
    match current()? {
        KvDtype::Bf16 => Ok(()),
        KvDtype::Fp8 => {
            bail!("{ENV}=fp8 is implemented only by the eager stream forward; {path} requires bf16")
        }
    }
}

/// Whether `name` is a persistent attention KV region (codes, BF16 rows, scales or status).
pub fn is_kv_region(name: &str) -> bool {
    KV_REGION_SUFFIXES
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

#[cfg(test)]
#[path = "kv_dtype/defaults_tests.rs"]
mod defaults_tests;

#[cfg(test)]
mod tests {
    use super::{
        DECODE_KERNEL, DECODE_KERNEL_HW, DIRECT_SPLIT_KERNELS, DIRECT_SPLIT_KERNELS_HW,
        ENCODE_KERNEL, KvDtype, ensure_graph_kv, is_kv_region, parse, parse_direct,
        parse_hw_decode,
    };
    use std::ffi::OsStr;

    #[test]
    fn hw_decode_defaults_off_and_fails_closed() {
        assert!(!parse_hw_decode(None).unwrap());
        assert!(!parse_hw_decode(Some(OsStr::new("off"))).unwrap());
        assert!(parse_hw_decode(Some(OsStr::new("on"))).unwrap());
        for bad in ["", "ON", "on ", "1", "true", "hw"] {
            assert!(parse_hw_decode(Some(OsStr::new(bad))).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn hw_tables_twin_the_software_tables() {
        let twin = |name: &str| match name.strip_suffix("_position") {
            Some(base) => format!("{base}_hw_position"),
            None => format!("{name}_hw"),
        };
        assert_eq!(twin(DECODE_KERNEL), DECODE_KERNEL_HW);
        for (software, hardware) in DIRECT_SPLIT_KERNELS.iter().zip(DIRECT_SPLIT_KERNELS_HW) {
            assert_eq!(twin(software), hardware);
        }
    }

    #[test]
    fn direct_switch_defaults_on_and_fails_closed() {
        assert!(parse_direct(None).unwrap());
        assert!(parse_direct(Some("on")).unwrap());
        assert!(!parse_direct(Some("off")).unwrap());
        for bad in ["", "ON", "1", "true", "stage1", "off "] {
            assert!(parse_direct(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn graph_admits_bf16_and_never_a_non_split_fp8_profile() {
        assert!(ensure_graph_kv(KvDtype::Bf16, false, "X").is_ok());
        assert!(ensure_graph_kv(KvDtype::Bf16, true, "X").is_ok());
        assert!(ensure_graph_kv(KvDtype::Fp8, false, "X").is_err());
    }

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
