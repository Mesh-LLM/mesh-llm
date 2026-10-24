//! Process-fixed, default-off fused GDN prefill prepare.
//!
//! `MESH_SPECIALIZE_GDN_PREFILL_FUSED=on` folds the Q/K L2 normalization of
//! `gdn_qk_norm` into `gdn_chunk_ninfer_prepare` (NInfer's `prepare_kernel<true>`), so a
//! chunked-prefill GDN layer launches one kernel fewer and skips the FP32 Q/K round trip.
//! EXACT: the fused entry reproduces the control's reduction tree and rounding.
#[cfg(target_os = "linux")]
use anyhow::anyhow;
use anyhow::{Result, bail};
use std::ffi::OsStr;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

pub(crate) const ENV: &str = "MESH_SPECIALIZE_GDN_PREFILL_FUSED";
#[cfg(target_os = "linux")]
pub(crate) const KERNEL: &str = "gdn_chunk_ninfer_prepare_fused";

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

    const WIDTH: usize = 128;
    const GROUP: usize = 16;

    #[test]
    fn selector_defaults_off_and_rejects_unknown_values() {
        assert!(!parse(None).unwrap());
        assert!(!parse(Some(OsStr::new("off"))).unwrap());
        assert!(parse(Some(OsStr::new("on"))).unwrap());
        for value in ["", "ON", "true", "1"] {
            assert!(parse(Some(OsStr::new(value))).is_err());
        }
    }

    /// `gdn_qk_norm`: 256-wide shared array halved at strides 128, 64, ..., 1.
    fn control_sum(squares: &[f32; WIDTH]) -> f32 {
        let mut tree = [0.0_f32; 256];
        tree[..WIDTH].copy_from_slice(squares);
        let mut stride = 128;
        while stride > 0 {
            for i in 0..stride {
                tree[i] += tree[i + stride];
            }
            stride /= 2;
        }
        tree[0]
    }

    /// `row_square_sum`: 16 threads of eight columns, butterfly over threads then an
    /// in-thread tail.
    fn fused_sum(squares: &[f32; WIDTH]) -> f32 {
        let mut partial = [[0.0_f32; 8]; GROUP];
        for (thread, lanes) in partial.iter_mut().enumerate() {
            lanes.copy_from_slice(&squares[thread * 8..thread * 8 + 8]);
        }
        for delta in [8, 4, 2, 1] {
            let previous = partial;
            for (thread, lanes) in partial.iter_mut().enumerate() {
                for (element, value) in lanes.iter_mut().enumerate() {
                    *value += previous[thread ^ delta][element];
                }
            }
        }
        let d = partial[0];
        let (e0, e1, e2, e3) = (d[0] + d[4], d[1] + d[5], d[2] + d[6], d[3] + d[7]);
        (e0 + e2) + (e1 + e3)
    }

    #[test]
    fn butterfly_reduction_matches_halving_tree_bit_for_bit() {
        for seed in [1_u32, 17, 301, 65_537, 9_999_991] {
            let mut state = seed;
            let mut squares = [0.0_f32; WIDTH];
            for value in &mut squares {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let x = f32::from(u16::try_from(state >> 16).unwrap()) / 4096.0 - 8.0;
                *value = x * x;
            }
            assert_eq!(
                fused_sum(&squares).to_bits(),
                control_sum(&squares).to_bits()
            );
        }
    }
}
