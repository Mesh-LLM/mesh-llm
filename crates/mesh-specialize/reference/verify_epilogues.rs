//! Independent FP64 epilogue oracle, with recursive-sum error bounds.
use crate::{
    entry_reference::bf16_to_f32,
    stream_verify_small_t_reference::{Dot, silu},
};
use anyhow::Result;

/// FP32 summation depth plus coefficient/scale/reduction work and FP64 oracle error.
pub fn relative(k: usize, warps: usize) -> Result<f64> {
    let c = f64::from(u32::try_from(k / warps + 16)?);
    let eps = f64::from(f32::EPSILON);
    Ok(c * eps / (1.0 - c * eps) + f64::from(u32::try_from(k)?) * f64::EPSILON)
}

/// Fused residual has no intermediate BF16 projection rounding.
pub fn residual_bound(dot: Dot, residual: u16, relative: f64) -> (f64, f64) {
    let value = dot.value + f64::from(bf16_to_f32(residual));
    let error = relative * dot.absolute + f64::from(f32::EPSILON) * value.abs();
    (
        value,
        error + (value.abs() + error) / 256.0 + f64::from(f32::MIN_POSITIVE),
    )
}

/// SiLU slope <=1.1. Propagate projection errors through SiLU/product, allow
/// 32 FP32 epsilons for ex2/range reduction/division/product, then BF16 half-ulp.
pub fn swiglu_bound(g: Dot, u: Dot, relative: f64) -> (f64, f64) {
    let eg = relative * g.absolute;
    let eu = relative * u.absolute;
    let activated = silu(g.value);
    let value = activated * u.value;
    let error = 1.1 * eg * (u.value.abs() + eu)
        + activated.abs() * eu
        + 32.0 * f64::from(f32::EPSILON) * (activated.abs() + 1.1 * eg) * (u.value.abs() + eu);
    (
        value,
        error + (value.abs() + error) / 256.0 + f64::from(f32::MIN_POSITIVE),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entry_reference::round_bf16;
    #[test]
    fn residual_fusion_preserves_small_branch_before_final_rounding() {
        // A branch just above the BF16 midpoint rounds to 1+1/128 in the
        // separate path. Cancellation with -1 exposes that removed boundary.
        let branch = 1.004_f32;
        let separate = bf16_to_f32(round_bf16(branch)) - 1.0;
        let (fused, bound) = residual_bound(
            Dot {
                value: f64::from(branch),
                absolute: f64::from(branch),
            },
            0xbf80,
            0.0,
        );
        assert!((fused - f64::from(branch - 1.0)).abs() < 1e-12);
        assert!((fused - f64::from(separate)).abs() > bound);
    }
    #[test]
    fn swiglu_uses_unrounded_gate_and_signed_up() {
        let (value, bound) = swiglu_bound(
            Dot {
                value: 0.0,
                absolute: 2.0,
            },
            Dot {
                value: -3.0,
                absolute: 3.0,
            },
            0.001,
        );
        assert_eq!(value, 0.0);
        assert!(bound > 0.0066 && bound < 0.007);
    }
}
