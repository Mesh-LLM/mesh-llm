//! Opt-in A16 NVFP4 decode MLP front half: the BF16 post-norm activation feeds the
//! existing `nvfp4_swiglu_a16` kernel directly, replacing the gate/up activation
//! quantize, both projections, and the SiLU product with one launch.

use super::{
    ops::{Args, Enqueue, to_u32},
    plan::BufferSpec,
    program::MlpSlots,
    weights::{Arithmetic, MlpWeights},
};
use crate::kernels::nvfp4_swiglu_schedule::{self, Schedule};
use anyhow::{Context as _, Result, ensure};

/// Eight warps per CTA, one gate/up channel pair per warp.
const WARPS_PER_BLOCK: usize = 8;
const THREADS: u32 = 256;

/// Outputs the kernel writes in one launch.
const OUTPUTS: [&str; 6] = [
    "mlp4.gate.values",
    "mlp4.gate.raw",
    "mlp4.up.values",
    "mlp4.up.raw",
    "mlp4.act.values",
    "mlp4.act.raw",
];
const INPUT: &str = "post.x";

impl Enqueue<'_, '_, '_, '_> {
    /// Launch `nvfp4_swiglu_a16` when the schedule admits this MLP and report
    /// whether it did. Arguments follow the resident launch: `(input, gate codes,
    /// gate scales, up codes, up scales, gate out, gate raw, up out, up raw,
    /// activation raw, activation, channels, width, gate and up inverse divisors)`.
    pub(super) fn nvfp4_swiglu_a16(
        &self,
        w: &MlpWeights,
        input: u64,
        s: &MlpSlots,
        rows: usize,
    ) -> Result<bool> {
        let (
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: gate_divisor,
                ..
            },
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: up_divisor,
                ..
            },
        ) = (w.gate.arithmetic, w.up.arithmetic)
        else {
            return Ok(false);
        };
        ensure!(
            w.gate.width == w.up.width && w.gate.channels == w.up.channels,
            "NVFP4 A16 SwiGLU gate/up geometry mismatch"
        );
        let Some(function) = self
            .kernels
            .nvfp4_swiglu_a16(rows, w.gate.width, w.gate.channels)?
        else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[
                input,
                w.gate.weight,
                w.gate.scale,
                w.up.weight,
                w.up.scale,
                s.gate.values,
                s.gate.raw,
                s.up.values,
                s.up.raw,
                s.activation[3],
                s.activation[0],
            ])
            .u32(to_u32(w.gate.channels)?)
            .u32(to_u32(w.gate.width)?)
            .f32(gate_divisor)
            .f32(up_divisor);
        let grid = [to_u32(w.gate.channels.div_ceil(WARPS_PER_BLOCK))?, 1, 1];
        self.launch(function, grid, [THREADS, 1, 1], args)?;
        Ok(true)
    }
}

/// Extend lifetimes only when the A16 schedule is selected; `separate` plans are untouched.
pub(super) fn prepare_selected(specs: &mut [BufferSpec]) -> Result<()> {
    if nvfp4_swiglu_schedule::current()? == Schedule::A16 {
        extend_lifetimes(specs)?;
    }
    Ok(())
}

/// The kernel reads the post-norm input while writing six outputs in one launch, and
/// the template only keeps some of them live together (`post.x` ends before the SiLU
/// step; each raw output lives one step). Cover the shared window so the planner can
/// never alias any two of the seven. Lifetimes only grow, so multi-row forwards on the
/// same arena stay valid. Validates every name before mutating.
fn extend_lifetimes(specs: &mut [BufferSpec]) -> Result<()> {
    let mut indices = [0_usize; 7];
    for (slot, name) in indices.iter_mut().zip(OUTPUTS.iter().chain([&INPUT])) {
        *slot = specs
            .iter()
            .position(|spec| spec.name == *name)
            .with_context(|| format!("NVFP4 A16 SwiGLU plan is missing {name}"))?;
    }
    let start = indices[..OUTPUTS.len()]
        .iter()
        .fold(usize::MAX, |start, &index| start.min(specs[index].first));
    let end = indices
        .iter()
        .fold(0, |end, &index| end.max(specs[index].last));
    for &index in &indices[..OUTPUTS.len()] {
        specs[index].first = start;
        specs[index].last = end;
    }
    let input = &mut specs[indices[OUTPUTS.len()]];
    input.first = input.first.min(start);
    input.last = end;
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

    #[test]
    fn extended_plans_keep_input_and_all_six_outputs_disjoint() {
        for rows in [1, 16, 512] {
            let original = forward_program(&qwen(), rows, false).unwrap();
            let mut specs = original.clone();
            extend_lifetimes(&mut specs).unwrap();
            for (before, after) in original.iter().zip(&specs) {
                assert!(after.first <= before.first && after.last >= before.last);
                if !OUTPUTS.contains(&after.name.as_str()) && after.name != INPUT {
                    assert_eq!(before, after, "{}", after.name);
                }
            }
            let plan = ArenaPlan::place(&specs).unwrap();
            plan.validate(&specs).unwrap();
            let names: Vec<&str> = OUTPUTS.iter().copied().chain([INPUT]).collect();
            for (i, left) in names.iter().enumerate() {
                for right in &names[i + 1..] {
                    let (a, b) = (plan.get(left).unwrap(), plan.get(right).unwrap());
                    assert!(
                        a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset,
                        "{left} overlaps {right} at {rows} rows"
                    );
                }
            }
        }
    }

    #[test]
    fn missing_buffer_is_rejected_before_any_mutation() {
        let mut specs = forward_program(&qwen(), 1, false).unwrap();
        specs.retain(|spec| spec.name != "mlp4.up.raw");
        let before = specs.clone();
        assert!(extend_lifetimes(&mut specs).is_err());
        assert_eq!(specs, before);
    }
}
