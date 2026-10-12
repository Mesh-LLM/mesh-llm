//! NInfer GDN decode fusions (`MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=ninfer`).
//!
//! Two single-row launches replace separate stream ops (pin e31bc99):
//! - `gdn_norm_gating_ninfer` (`bf16_gdn_norm_gating_proj_27.cu`) replaces the GDN
//!   `embedding_norm_bf16`, both A/B projections (`bf16_linear_decode` or the paired
//!   kernel), and `gdn_gates*`.
//! - `fp8_a16_gdn_conv_decode` (`fp8_gdn_conv_fused.cu`) replaces the QKV/Z projections,
//!   `causal_conv4_bf16`, and the history copy.
//!
//! Each returns `false` without enqueueing when the schedule or the shape/alignment
//! contract does not admit the launch; the caller then runs the separate ops.

use super::{
    gdn_fusion_schedule::Schedule,
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::{GdnSlots, Shapes, Slots},
    weights::{Arithmetic, GdnWeights},
};
use anyhow::{Context as _, Result};

const NORM_GATING_THREADS: u32 = 512;
const CONV_ROWS_PER_BLOCK: usize = 16;
const CONV_THREADS: u32 = 256;

impl Enqueue<'_, '_, '_, '_> {
    /// Launch `gdn_norm_gating_ninfer`: writes `g.norm.out`, beta, g and decay.
    /// Arguments: `(x, norm_weight, a_weight, b_weight, a_log, dt_bias, normalized,
    /// beta, g, decay, width, epsilon, f32_params)`; grid `[value_heads, rows]`, block 512.
    pub(super) fn gdn_norm_gating(
        &self,
        w: &GdnWeights,
        s: &Slots,
        shapes: &Shapes,
        rows: usize,
    ) -> Result<bool> {
        let (width, heads) = (shapes.hidden, shapes.gdn_value_heads);
        let aligned16 = [s.hidden, w.norm, w.a, w.b]
            .iter()
            .all(|p| p.is_multiple_of(16));
        let aligned4 = [s.gdn.norm.out, w.a_log, w.dt_bias]
            .iter()
            .all(|p| p.is_multiple_of(4));
        let fits = width.is_multiple_of(8)
            && width.div_ceil(2).div_ceil(heads) <= NORM_GATING_THREADS as usize;
        if !(aligned16 && aligned4 && fits) {
            return Ok(false);
        }
        let Some(function) = self.kernels.gdn_norm_gating(rows) else {
            return Ok(false);
        };
        let g = &s.gdn;
        let args = Args::new()
            .ptrs(&[s.hidden, w.norm, w.a, w.b, w.a_log, w.dt_bias])
            .ptrs(&[g.norm.out, g.gates[0], g.gates[1], g.gates[2]])
            .u32(to_u32(width)?)
            .f32(super::ops::EPSILON)
            .u32(u32::from(w.f32_params));
        self.launch(
            function,
            [to_u32(heads)?, to_u32(rows)?, 1],
            [NORM_GATING_THREADS, 1, 1],
            args,
        )?;
        Ok(true)
    }

    /// Launch `fp8_a16_gdn_conv_decode`: QKV/Z A16 GEMV, with convolution, SiLU and
    /// history update for QKV, writing `g.conv[1]` and `g.z.values`. Arguments:
    /// `(input, weight, weight_scale, conv_weight, history, out, z_weight, z_scale,
    /// z_out, n, k, z_rows)`; grid `ceil((n + z_rows) / 16)`, block 256.
    pub(super) fn gdn_conv_projection(
        &self,
        w: &GdnWeights,
        g: &GdnSlots,
        history: u64,
    ) -> Result<bool> {
        let q = &w.qkv;
        let z = &w.z;
        let aligned = g.norm.out.is_multiple_of(16)
            && q.weight.is_multiple_of(8)
            && z.weight.is_multiple_of(8)
            && [q.scale, z.scale, w.conv, history, g.conv[1], g.z.values]
                .iter()
                .all(|p| p.is_multiple_of(2));
        // Two rows per warp must not straddle separate matrices.
        if !matches!(
            (q.arithmetic, z.arithmetic),
            (Arithmetic::Fp8, Arithmetic::Fp8)
        ) || q.width != z.width
            || !q.channels.is_multiple_of(2)
            || !aligned
        {
            return Ok(false);
        }
        let Some(total_rows) = q.channels.checked_add(z.channels) else {
            return Ok(false);
        };
        let Some(function) = self.kernels.gdn_conv(1, q.width, [q.channels, z.channels]) else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[g.norm.out, q.weight, q.scale, w.conv, history, g.conv[1]])
            .ptrs(&[z.weight, z.scale, g.z.values])
            .u32(to_u32(q.channels)?)
            .u32(to_u32(q.width)?)
            .u32(to_u32(z.channels)?);
        let grid = [to_u32(total_rows.div_ceil(CONV_ROWS_PER_BLOCK))?, 1, 1];
        self.launch(function, grid, [CONV_THREADS, 1, 1], args)?;
        Ok(true)
    }
}

/// Fused launches write beta/g/decay at the norm step and convolved QKV plus Z at
/// the QKV projection step, earlier than the template ops that first wrote them. Their
/// intervals are widened to start there so nothing live at those steps can alias them.
/// Lifetimes only grow; every name is validated before any mutation.
fn extend_lifetimes(specs: &mut [BufferSpec]) -> Result<()> {
    let first = |specs: &[BufferSpec], name: &str| {
        specs
            .iter()
            .find(|spec| spec.name == name)
            .map(|spec| spec.first)
            .with_context(|| format!("GDN fusion plan is missing {name}"))
    };
    let norm_step = first(specs, "gdn.norm.out")?;
    let qkv_step = first(specs, "gdn.qkv.values")?;
    let targets = [
        ("gdn.beta", norm_step),
        ("gdn.g", norm_step),
        ("gdn.decay", norm_step),
        ("gdn.conv.values", qkv_step),
        ("gdn.z.values", qkv_step),
    ];
    for (name, _) in targets {
        first(specs, name)?;
    }
    for (name, step) in targets {
        for spec in specs.iter_mut().filter(|spec| spec.name == name) {
            spec.first = spec.first.min(step);
        }
    }
    Ok(())
}

/// Extend lifetimes only when the `ninfer` schedule is selected.
pub(super) fn prepare_selected(schedule: Schedule, specs: &mut [BufferSpec]) -> Result<()> {
    if schedule.is_ninfer() {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{
        plan::ArenaPlan,
        program::{Shapes, forward_program},
    };
    use super::*;

    fn qwen() -> Shapes {
        Shapes {
            hidden: 5120,
            intermediate: 17408,
            vocabulary: 248_320,
            gdn_key_heads: 16,
            gdn_value_heads: 48,
            gdn_head_width: 128,
            query_heads: 24,
            kv_heads: 4,
            attention_width: 256,
            rotary_dim: 64,
        }
    }

    fn disjoint(plan: &ArenaPlan, left: &str, right: &str) -> bool {
        let (a, b) = (plan.get(left).unwrap(), plan.get(right).unwrap());
        a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset
    }

    #[test]
    fn separate_schedule_leaves_the_plan_untouched() {
        let original = forward_program(&qwen(), 1, false).unwrap();
        let mut specs = original.clone();
        prepare_selected(Schedule::Separate, &mut specs).unwrap();
        assert_eq!(specs, original);
    }

    #[test]
    fn fused_outputs_are_disjoint_from_everything_live_at_their_write_step() {
        for rows in [1, 16, 512] {
            let mut specs = forward_program(&qwen(), rows, false).unwrap();
            prepare_selected(Schedule::Ninfer, &mut specs).unwrap();
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            let step = |name: &str| specs.iter().find(|s| s.name == name).unwrap().first;
            for name in ["gdn.beta", "gdn.g", "gdn.decay"] {
                assert_eq!(step(name), step("gdn.norm.out"), "{name}");
                assert!(disjoint(&plan, name, "gdn.norm.out"), "{name}");
                assert!(disjoint(&plan, name, "hidden"), "{name}");
            }
            assert_eq!(step("gdn.conv.values"), step("gdn.qkv.values"));
            for other in [
                "gdn.norm.out",
                "gdn.z.codes",
                "gdn.z.scales",
                "gdn.z.values",
            ] {
                assert!(
                    disjoint(&plan, "gdn.conv.values", other),
                    "{other} at {rows}"
                );
            }
            assert_eq!(step("gdn.z.values"), step("gdn.qkv.values"));
            let qkv_step = step("gdn.qkv.values");
            for other in specs.iter().filter(|spec| {
                spec.name != "gdn.z.values" && spec.first <= qkv_step && qkv_step <= spec.last
            }) {
                assert!(
                    disjoint(&plan, "gdn.z.values", &other.name),
                    "Z aliases {} at {rows}",
                    other.name
                );
            }
        }
    }

    #[test]
    fn missing_buffer_is_rejected_before_any_mutation() {
        for missing in [
            "gdn.norm.out",
            "gdn.qkv.values",
            "gdn.beta",
            "gdn.g",
            "gdn.decay",
            "gdn.conv.values",
            "gdn.z.values",
        ] {
            let mut specs = forward_program(&qwen(), 1, false).unwrap();
            specs.retain(|spec| spec.name != missing);
            let before = specs.clone();
            assert!(extend_lifetimes(&mut specs).is_err(), "{missing}");
            assert_eq!(specs, before, "{missing}");
        }
    }
}
