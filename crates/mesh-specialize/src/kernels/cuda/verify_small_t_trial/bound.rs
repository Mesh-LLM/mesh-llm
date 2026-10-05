//! Per-output error bounds for the small-T verify check; derivation in the parent module.

use super::Accumulation;
use crate::stream_verify_small_t_reference::{Dot, silu};
use anyhow::{Result, ensure};

/// FP32 machine epsilon, 2^-23: twice the round-to-nearest unit roundoff, so a truncating
/// Tensor Core accumulation step is covered too.
pub(super) const EPS: f64 = 1.0 / 8_388_608.0;
/// Relative half-ulp of a BF16 round-to-nearest-even store (8 significand bits), 2^-8.
const BF16_HALF_ULP: f64 = 1.0 / 256.0;
/// `max |silu'(x)|` over the reals is 1.0998 (near x = 2.4); 1.1 bounds it.
const SILU_SLOPE: f64 = 1.1;

impl Accumulation {
    /// `c`: the most rounded FP32 operations any one product passes through, including
    /// the final scale or alpha multiply.
    pub(super) fn depth(self, k: usize) -> usize {
        match self {
            // K / (16 W) m16n8k16 MMAs per warp chain, each modeled as 16 rounded adds;
            // the split-K reduction adds W / 2 (odd->even, then warp zero over the even
            // slots); one scale multiply.
            Self::SlicedK { warps } => k / warps + warps / 2 + 1,
            // K / 32 FMAs per lane chain, `add_rn(0, chain)`, five shuffle adds, one
            // scale multiply.
            Self::Simt => k / 32 + 7,
        }
    }
}

/// `gamma(c) + k * 2^-52`: relative bound against the absolute term sum. `gamma(c) = c *
/// EPS / (1 - c * EPS)` covers the device; `k * 2^-52` covers the FP64 oracle itself.
pub(super) fn relative(accumulation: Accumulation, k: usize) -> Result<f64> {
    let depth = f64::from(u32::try_from(accumulation.depth(k))?);
    ensure!(depth * EPS < 0.5, "small-T error bound depth is too large");
    let oracle = f64::from(u32::try_from(k)?) * f64::EPSILON;
    Ok(depth * EPS / (1.0 - depth * EPS) + oracle)
}

/// `(value, bound)` of one plain projection output: `|raw - value| <= relative * sum|terms|`.
pub(super) fn projection(dot: Dot, relative: f64) -> (f64, f64) {
    (dot.value, relative * dot.absolute)
}

/// `(value, bound)` of one fused SwiGLU BF16 output `bf16(silu(g') * u')`.
///
/// With `e_g`, `e_u` the projection bounds on the gate and up FP32 values (alpha
/// included), the device `silu` (FP64 internally, one FP32 rounding: at most `EPS`) and
/// the FP32 product (`EPS / 2`):
/// `|f32 - silu(g) u| <= 1.1 e_g (|u| + e_u) + |silu(g)| e_u
///     + 2 EPS (|silu(g)| + 1.1 e_g)(|u| + e_u) = E`,
/// then the BF16 store adds `2^-8 (|silu(g) u| + E)` and one FP32 minimum normal for
/// values in the subnormal range.
pub(super) fn swiglu(gate: Dot, up: Dot, relative: f64) -> (f64, f64) {
    let gate_error = relative * gate.absolute;
    let up_error = relative * up.absolute;
    let activated = silu(gate.value);
    let up_high = up.value.abs() + up_error;
    let activated_high = activated.abs() + SILU_SLOPE * gate_error;
    let f32_error = SILU_SLOPE * gate_error * up_high
        + activated.abs() * up_error
        + 2.0 * EPS * activated_high * up_high;
    let value = activated * up.value;
    let bound =
        f32_error + BF16_HALF_ULP * (value.abs() + f32_error) + f64::from(f32::MIN_POSITIVE);
    (value, bound)
}

/// Worst output of one case.
pub(super) struct Summary {
    pub(super) max_error: f64,
    pub(super) max_bound: f64,
    /// `max(error / bound)`; infinite when a zero bound is exceeded.
    pub(super) worst_ratio: f64,
    /// Every error is finite and at most its bound.
    pub(super) within: bool,
}

pub(super) fn summarize(pairs: impl Iterator<Item = (f64, f64)>) -> Summary {
    let mut summary = Summary {
        max_error: 0.0,
        max_bound: 0.0,
        worst_ratio: 0.0,
        within: true,
    };
    for (error, bound) in pairs {
        let ratio = if error == 0.0 { 0.0 } else { error / bound };
        summary.max_error = summary.max_error.max(error);
        summary.max_bound = summary.max_bound.max(bound);
        summary.worst_ratio = summary.worst_ratio.max(ratio);
        summary.within &= error <= bound;
    }
    summary
}
