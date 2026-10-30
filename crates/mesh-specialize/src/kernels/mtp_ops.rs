//! Native MTP rows 1..=5: wide norms default on (`off` is the control); attention stays opt-in.
use anyhow::{Result, anyhow, bail};
use std::{ffi::OsStr, sync::OnceLock};

pub(crate) const NORMS_ENV: &str = "MESH_SPECIALIZE_MTP_OPS";
pub(crate) const ATTENTION_ENV: &str = "MESH_SPECIALIZE_MTP_ATTENTION";

fn parse(value: Option<&OsStr>, name: &str) -> Result<bool> {
    match value {
        None => Ok(name == NORMS_ENV),
        Some(value) => match value.to_str() {
            Some("off") => Ok(false),
            Some("on") => Ok(true),
            _ => bail!("{name} must be off or on"),
        },
    }
}

fn selected(cell: &OnceLock<Result<bool, String>>, name: &str) -> Result<bool> {
    cell.get_or_init(|| parse(std::env::var_os(name).as_deref(), name).map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| anyhow!(e))
}

pub(crate) fn norms() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    selected(&MODE, NORMS_ENV)
}

pub(crate) fn attention() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    selected(&MODE, ATTENTION_ENV)
}

pub(crate) fn norm_entry(
    native: bool,
    rows: usize,
    width: usize,
    residual: bool,
) -> Result<&'static str> {
    let candidate = native && rows <= 5 && width == 5120 && norms()?;
    Ok(match (candidate, residual) {
        (true, false) => "mtp_embedding_norm_wide",
        (true, true) => "mtp_residual_norm_wide",
        (false, false) => "embedding_norm_bf16",
        (false, true) => "residual_norm_bf16",
    })
}

pub(crate) fn merge_entry(candidate: bool) -> &'static str {
    if candidate {
        "fp8_kv_verify_v2_merge"
    } else {
        "attention_split_reduce_bf16"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norms_default_on_attention_default_off_and_both_reject_unknown_values() {
        assert!(parse(None, NORMS_ENV).unwrap());
        assert!(!parse(None, ATTENTION_ENV).unwrap());
        for name in [NORMS_ENV, ATTENTION_ENV] {
            assert!(!parse(Some(OsStr::new("off")), name).unwrap());
            assert!(parse(Some(OsStr::new("on")), name).unwrap());
            assert!(parse(Some(OsStr::new("yes")), name).is_err());
        }
    }
}
