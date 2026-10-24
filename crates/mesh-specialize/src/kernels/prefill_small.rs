//! Process-fixed, default-off small prefill kernel selection.
#[cfg(target_os = "linux")]
use anyhow::anyhow;
use anyhow::{Result, bail};
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_PREFILL_SMALL_KERNELS";

/// Prefill sub-operations that have a row-oriented candidate kernel.
#[cfg(any(target_os = "linux", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubOp {
    Fp8Quantize,
    GdnQkNorm,
    AttentionQkPrepare,
    AttentionGate,
    GatedRmsNorm,
}

#[cfg(any(target_os = "linux", test))]
pub(crate) const ALL: [SubOp; 5] = [
    SubOp::Fp8Quantize,
    SubOp::GdnQkNorm,
    SubOp::AttentionQkPrepare,
    SubOp::AttentionGate,
    SubOp::GatedRmsNorm,
];

/// Row-kernel entry the flag selects for `op`; `None` keeps the original launch.
/// Measured on RTX 5090 (32K wiki prompt): quantize and GDN Q/K norm win, while the
/// gate (90 ms vs 25.6 ms), gated norm (+3 ms) and attention prepare (+1.2 ms) do not.
#[cfg(any(target_os = "linux", test))]
pub(crate) const fn selected(op: SubOp, enabled: bool) -> Option<&'static str> {
    match (op, enabled) {
        (_, false)
        | (SubOp::AttentionQkPrepare | SubOp::AttentionGate | SubOp::GatedRmsNorm, true) => None,
        (SubOp::Fp8Quantize, true) => Some("fp8_quantize_bf16_rows"),
        (SubOp::GdnQkNorm, true) => Some("gdn_qk_norm_rows"),
    }
}

fn parse(value: Option<&OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(v) if v == "off" => Ok(false),
        Some(v) if v == "on" => Ok(true),
        Some(v) => bail!("{ENV} must be off or on (found {v:?})"),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn enabled() -> Result<bool> {
    static MODE: OnceLock<Result<bool, String>> = OnceLock::new();
    match MODE.get_or_init(|| parse(std::env::var_os(ENV).as_deref()).map_err(|e| e.to_string())) {
        Ok(mode) => Ok(*mode),
        Err(error) => Err(anyhow!(error.clone())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flag_on_selects_only_the_winning_row_kernels() {
        let table = |enabled| ALL.map(|op| selected(op, enabled));
        assert_eq!(table(false), [None; 5]);
        assert_eq!(
            table(true),
            [
                Some("fp8_quantize_bf16_rows"),
                Some("gdn_qk_norm_rows"),
                None,
                None,
                None
            ]
        );
    }

    #[test]
    fn selector_defaults_off_and_rejects_unknown_values() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for value in ["", "ON", "true", "1"] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn packed_even_odd_tree_matches_control_reduction() {
        for width in [128, 256] {
            for seed in [17_u32, 301, 65537] {
                let mut state = seed;
                let mut control = [0.0_f32; 256];
                for value in &mut control[..width] {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let x = f32::from(u16::try_from(state & 65535).unwrap()) / 4096.0;
                    *value = x * x;
                }
                let squares = control;
                let mut stride = 128;
                while stride > 0 {
                    for i in 0..stride {
                        control[i] += control[i + stride];
                    }
                    stride /= 2;
                }
                let mut even = [0.0_f32; 32];
                let mut odd = even;
                for lane in 0..32 {
                    let pair = lane * 2;
                    if width == 256 {
                        even[lane] = (squares[pair] + squares[pair + 128])
                            + (squares[pair + 64] + squares[pair + 192]);
                        odd[lane] = (squares[pair + 1] + squares[pair + 129])
                            + (squares[pair + 65] + squares[pair + 193]);
                    } else {
                        even[lane] = squares[pair] + squares[pair + 64];
                        odd[lane] = squares[pair + 1] + squares[pair + 65];
                    }
                }
                let mut offset = 16;
                while offset > 0 {
                    let (e, o) = (even, odd);
                    for lane in 0..32 {
                        even[lane] += e[lane ^ offset];
                        odd[lane] += o[lane ^ offset];
                    }
                    offset /= 2;
                }
                assert_eq!((even[0] + odd[0]).to_bits(), control[0].to_bits());
            }
        }
    }
}
