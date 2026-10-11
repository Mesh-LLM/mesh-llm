//! Process-fixed selector for the decode codegen variants.
//!
//! `v1` (default) keeps the existing kernels. `v2` resolves the `_v2` entries of
//! `nvfp4_swiglu_a16_act`, `fp8_a16_gdn_conv_decode` and `fp8_a16_linear_add_decode`.
//! Both variants run the same arithmetic in the same order, so tokens are bit-identical;
//! only load instruction forms, load batching and shuffle interleave differ.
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

/// `symbol` under the process-wide selection.
pub fn selected_symbol(kernel: &'static str) -> Result<&'static str> {
    Ok(symbol(kernel, current()?))
}

#[cfg(test)]
mod tests {
    use super::{Codegen, parse, symbol};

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
