//! Split-attention merge selection (G-1). `MESH_SPECIALIZE_ATTENTION_REDUCE=v1|v2`
//! (unset = `v2` since 2026-11-14: decode +1.22% at 32K, tokens identical) picks the
//! merge launched after the BF16 split partials of `SplitAttention`: `v1` is
//! `attention_split_reduce_bf16`, `v2` is `attention_split_reduce_bf16_v2`, which builds
//! the channel-independent softmax weights once per CTA and writes the same BF16 and FP32
//! bits (same ABI, grid, block).
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const ENV: &str = "MESH_SPECIALIZE_ATTENTION_REDUCE";
pub(crate) const V1: &str = "attention_split_reduce_bf16";
pub(crate) const V2: &str = "attention_split_reduce_bf16_v2";

fn parse(value: Option<&OsStr>) -> Result<&'static str> {
    match value.map(OsStr::to_str) {
        Some(Some("v1")) => Ok(V1),
        None | Some(Some("v2")) => Ok(V2),
        Some(other) => bail!("{ENV} must be v1 or v2 (found {other:?})"),
    }
}

/// Process-fixed merge entry name; a malformed value fails every resolution.
pub(crate) fn kernel() -> Result<&'static str> {
    static KERNEL: OnceLock<Result<&'static str, String>> = OnceLock::new();
    KERNEL
        .get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| anyhow!(e))
}

/// Three-way zero-tolerance merge check: v1 vs v2 on every output word, over real
/// partial workspaces of every model shape and capacity, plus the FP64 oracle gate.
pub fn check(ptx: &str, device: i32) -> Result<serde_json::Value> {
    #[cfg(target_os = "linux")]
    return super::super::cuda::attention_split_reduce_trial::run(ptx, device);
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptx, device);
        bail!("attention reduce v2 check requires Linux CUDA");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_v2_and_rejects_junk() {
        assert_eq!(parse(None).unwrap(), V2);
        assert_eq!(parse(Some(OsStr::new("v1"))).unwrap(), V1);
        assert_eq!(parse(Some(OsStr::new("v2"))).unwrap(), V2);
        for junk in ["", "V2", "v2 ", "on", "2"] {
            assert!(parse(Some(OsStr::new(junk))).is_err(), "{junk:?}");
        }
    }
}
