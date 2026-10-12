//! Process-fixed selector for the decode codegen variants.
//!
//! `v1` (default) keeps the existing kernels. `v2` resolves the `_v2` entries of
//! `nvfp4_swiglu_a16_act`, `fp8_a16_gdn_conv_decode` and `fp8_a16_linear_add_decode`.
//! Both variants run the same arithmetic in the same order, so tokens are bit-identical;
//! only load instruction forms, load batching and shuffle interleave differ.
//!
//! `MESH_SPECIALIZE_DECODE_SILU=ninfer` (default since 2026-10-12, v1 only) resolves the `_ninfer_silu` entries of
//! `nvfp4_swiglu_a16_act` and `fp8_a16_gdn_conv_decode`, which use Ninfer's FP32
//! `x / (1 + expf(-x))` instead of the repository FP64 stable SiLU. That changes
//! arithmetic; it passed the quality gate (decode -0.00259, verify -0.00401 NLL vs
//! NInfer, score-w18) and is +9% decode. `repo` restores the FP64 SiLU. `decode` applies the
//! FP32 SiLU only to the one-row decode kernels and keeps the repository SiLU in the
//! verify kernels, so MTP verification rows keep their current arithmetic.
use anyhow::{Result, anyhow, bail};
use std::sync::OnceLock;

pub const ENV: &str = "MESH_SPECIALIZE_DECODE_CODEGEN";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codegen {
    V1,
    V2,
}

impl Codegen {
    pub fn name(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V2 => "v2",
        }
    }
}

fn parse(value: Option<&str>) -> Result<Codegen> {
    match value {
        None | Some("v1") => Ok(Codegen::V1),
        Some("v2") => Ok(Codegen::V2),
        Some(other) => bail!("{ENV} must be v1 or v2 (found {other:?})"),
    }
}

pub fn current() -> Result<Codegen> {
    static CODEGEN: OnceLock<Result<Codegen, String>> = OnceLock::new();
    match CODEGEN.get_or_init(|| match std::env::var(ENV) {
        Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(codegen) => Ok(*codegen),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// The module symbol to resolve for `kernel` under `codegen`.
pub fn symbol(kernel: &'static str, codegen: Codegen) -> &'static str {
    match (codegen, kernel) {
        (Codegen::V2, "nvfp4_swiglu_a16_act") => "nvfp4_swiglu_a16_act_v2",
        (Codegen::V2, "fp8_a16_gdn_conv_decode") => "fp8_a16_gdn_conv_decode_v2",
        (Codegen::V2, "fp8_a16_linear_add_decode") => "fp8_a16_linear_add_decode_v2",
        _ => kernel,
    }
}

pub const SILU_ENV: &str = "MESH_SPECIALIZE_DECODE_SILU";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Silu {
    Repo,
    Ninfer,
    Decode,
}

fn parse_silu(value: Option<&str>) -> Result<Silu> {
    match value {
        Some("repo") => Ok(Silu::Repo),
        None | Some("ninfer") => Ok(Silu::Ninfer),
        Some("decode") => Ok(Silu::Decode),
        Some(other) => bail!("{SILU_ENV} must be repo, ninfer or decode (found {other:?})"),
    }
}

pub fn current_silu() -> Result<Silu> {
    static SILU: OnceLock<Result<Silu, String>> = OnceLock::new();
    match SILU.get_or_init(|| match std::env::var(SILU_ENV) {
        Ok(value) => parse_silu(Some(&value)).map_err(|error| error.to_string()),
        Err(std::env::VarError::NotPresent) => parse_silu(None).map_err(|error| error.to_string()),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(silu) => Ok(*silu),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

/// The module symbol for `kernel` under both selectors. The SiLU variant exists only
/// for the v1 entries; v2 keeps the repository SiLU.
pub fn symbol_with(kernel: &'static str, codegen: Codegen, silu: Silu) -> &'static str {
    let decode_only = matches!(silu, Silu::Ninfer | Silu::Decode);
    match (codegen, silu, kernel) {
        (Codegen::V1, _, "nvfp4_swiglu_a16_act") if decode_only => {
            "nvfp4_swiglu_a16_act_ninfer_silu"
        }
        (Codegen::V1, _, "fp8_a16_gdn_conv_decode") if decode_only => {
            "fp8_a16_gdn_conv_decode_ninfer_silu"
        }
        (_, Silu::Ninfer, "nvfp4_swiglu_small_t_w8s2") => "nvfp4_swiglu_small_t_w8s2_ninfer_silu",
        (_, Silu::Ninfer, "causal_conv4_bf16") => "causal_conv4_bf16_ninfer_silu",
        _ => symbol(kernel, codegen),
    }
}

/// `symbol_with` under the process-wide selections.
pub fn selected_symbol(kernel: &'static str) -> Result<&'static str> {
    Ok(symbol_with(kernel, current()?, current_silu()?))
}

#[cfg(test)]
mod tests {
    use super::{Codegen, Silu, parse, parse_silu, symbol, symbol_with};

    #[test]
    fn silu_defaults_to_ninfer_and_maps_two_v1_kernels() {
        assert_eq!(parse_silu(None).unwrap(), Silu::Ninfer);
        assert_eq!(parse_silu(Some("repo")).unwrap(), Silu::Repo);
        assert_eq!(parse_silu(Some("ninfer")).unwrap(), Silu::Ninfer);
        assert!(parse_silu(Some("f32")).is_err());
        for kernel in ["nvfp4_swiglu_a16_act", "fp8_a16_gdn_conv_decode"] {
            assert_eq!(symbol_with(kernel, Codegen::V1, Silu::Repo), kernel);
            assert_eq!(
                symbol_with(kernel, Codegen::V1, Silu::Ninfer),
                format!("{kernel}_ninfer_silu")
            );
            assert_eq!(
                symbol_with(kernel, Codegen::V2, Silu::Ninfer),
                format!("{kernel}_v2")
            );
        }
        let verify = "nvfp4_swiglu_small_t_w8s2";
        assert_eq!(symbol_with(verify, Codegen::V1, Silu::Repo), verify);
        assert_eq!(
            symbol_with(verify, Codegen::V2, Silu::Ninfer),
            "nvfp4_swiglu_small_t_w8s2_ninfer_silu"
        );
        assert_eq!(
            symbol_with("causal_conv4_bf16", Codegen::V1, Silu::Ninfer),
            "causal_conv4_bf16_ninfer_silu"
        );
        assert_eq!(parse_silu(Some("decode")).unwrap(), Silu::Decode);
        assert_eq!(
            symbol_with("nvfp4_swiglu_a16_act", Codegen::V1, Silu::Decode),
            "nvfp4_swiglu_a16_act_ninfer_silu"
        );
        assert_eq!(symbol_with(verify, Codegen::V1, Silu::Decode), verify);
        assert_eq!(
            symbol_with("causal_conv4_bf16", Codegen::V1, Silu::Decode),
            "causal_conv4_bf16"
        );
        let add = "fp8_a16_linear_add_decode";
        assert_eq!(symbol_with(add, Codegen::V1, Silu::Ninfer), add);
    }

    #[test]
    fn defaults_to_v1_and_parses_v2() {
        assert_eq!(parse(None).unwrap(), Codegen::V1);
        assert_eq!(parse(Some("v1")).unwrap(), Codegen::V1);
        assert_eq!(parse(Some("v2")).unwrap(), Codegen::V2);
        for junk in ["", "V2", "v2 ", "on", "1"] {
            assert!(parse(Some(junk)).is_err(), "{junk:?}");
        }
    }

    #[test]
    fn only_the_three_decode_kernels_change_symbol() {
        for kernel in [
            "nvfp4_swiglu_a16_act",
            "fp8_a16_gdn_conv_decode",
            "fp8_a16_linear_add_decode",
        ] {
            assert_eq!(symbol(kernel, Codegen::V1), kernel);
            assert_eq!(symbol(kernel, Codegen::V2), format!("{kernel}_v2"));
        }
        assert_eq!(symbol("fp8_a16_decode", Codegen::V2), "fp8_a16_decode");
    }
}
