//! Private verify-only dispatch. No change to decode or prefill admission.
use super::{
    super::{
        ops::{Args, Enqueue, to_u32},
        program::MlpSlots,
        weights::{Arithmetic, MlpWeights, ProjectionWeights},
    },
    Pointers,
};
use crate::kernels::{
    cuda::driver::{Function, Module},
    verify_down_v2 as down_v2, verify_epilogues as selector,
};
use anyhow::{Context as _, Result, ensure};
use serde_json::{Value, json};
use std::cell::Cell;

/// Fusion reads inputs at the template output step. Keep them live until then,
/// preventing the arena from aliasing an output with its still-read input.
pub(super) fn prepare_selected(specs: &mut [super::BufferSpec]) -> Result<()> {
    let selected = selector::current()?;
    if selected.fp8_swiglu {
        extend_input(specs, ["post.x", "mlp8.act.values"])?;
    }
    if selected.down_add {
        extend_input(specs, ["mlp4.act.values", "mlp4.down.values"])?;
    }
    Ok(())
}

fn extend_input(specs: &mut [super::BufferSpec], names: [&str; 2]) -> Result<()> {
    let mut indices = [0; 2];
    for (index, name) in indices.iter_mut().zip(names) {
        *index = specs
            .iter()
            .position(|s| s.name == name)
            .with_context(|| format!("verify epilogue plan missing {name}"))?;
    }
    specs[indices[0]].last = specs[indices[0]].last.max(specs[indices[1]].last);
    Ok(())
}

pub(super) struct Epilogues<'m, 'ctx> {
    down: Option<Function<'m, 'ctx>>,
    swiglu: Option<Function<'m, 'ctx>>,
    down_v2: Option<Function<'m, 'ctx>>,
    counts: [Cell<usize>; 3],
}

impl<'m, 'ctx> Epilogues<'m, 'ctx> {
    pub(super) fn new(module: &'m Module<'ctx>, ninfer: bool) -> Result<Self> {
        let selected = selector::current()?;
        ensure!(
            ninfer || !(selected.down_add || selected.fp8_swiglu),
            "verify epilogues require MESH_SPECIALIZE_VERIFY_SCHEDULE=ninfer"
        );
        let v2 = down_v2::enabled()?;
        ensure!(
            !v2 || selected.down_add,
            "{} requires {}=on",
            down_v2::ENV,
            selector::DOWN_ENV
        );
        Ok(Self {
            down_v2: v2.then(|| module.function(down_v2::KERNEL)).transpose()?,
            down: selected
                .down_add
                .then(|| module.function(selector::DOWN_KERNEL))
                .transpose()?,
            swiglu: selected
                .fp8_swiglu
                .then(|| module.function(selector::SWIGLU_KERNEL))
                .transpose()?,
            counts: Default::default(),
        })
    }
    pub(super) fn report(&self) -> Value {
        json!({
            "down_add":{"env":selector::DOWN_ENV,"selected":self.down.is_some(),
                "kernel":selector::DOWN_KERNEL,"dispatches":self.counts[0].get(),"arithmetic":"CHANGED"},
            "fp8_swiglu":{"env":selector::SWIGLU_ENV,"selected":self.swiglu.is_some(),
                "kernel":selector::SWIGLU_KERNEL,"dispatches":self.counts[1].get(),"arithmetic":"CHANGED"},
            "down_v2":{"env":down_v2::ENV,"selected":self.down_v2.is_some(),
                "kernel":down_v2::KERNEL,"dispatches":self.counts[2].get(),"arithmetic":"EXACT"},
            "counts_are":"host dispatches including graph capture, excluding graph replays"
        })
    }
}

impl Enqueue<'_, '_, '_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn verify_down_add(
        &self,
        w: &ProjectionWeights,
        input: u64,
        output: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        let epilogues = &self.kernels.verify.epilogues;
        let Some(function) = epilogues.down.as_ref() else {
            return Ok(false);
        };
        let Arithmetic::Nvfp4 {
            inverse_weight_divisor: alpha,
            ..
        } = w.arithmetic
        else {
            return Ok(false);
        };
        let pointers = Pointers {
            input,
            weight: w.weight,
            scale: w.scale,
            values: output[1],
            raw: 0,
        };
        if self
            .kernels
            .verify
            .schedule
            .admit_nvfp4_down(rows, [w.width, w.channels], &pointers)
            .is_none()
            || !output[0].is_multiple_of(2)
        {
            return Ok(false);
        }
        let args = Args::new()
            .ptrs(&[input, w.weight, w.scale, output[0], output[1]])
            .u32(to_u32(w.channels)?)
            .u32(to_u32(rows)?)
            .f32(alpha);
        let v2 = epilogues
            .down_v2
            .as_ref()
            .filter(|_| down_v2::grid(w.channels).is_some());
        self.launch(
            v2.unwrap_or(function),
            [to_u32(w.channels / 8)?, 1, 1],
            [128, 1, 1],
            args,
        )?;
        epilogues.counts[0].set(epilogues.counts[0].get().saturating_add(1));
        if v2.is_some() {
            epilogues.counts[2].set(epilogues.counts[2].get().saturating_add(1));
        }
        Ok(true)
    }

    pub(in crate::kernels::cuda::stream_forward) fn verify_fp8_swiglu(
        &self,
        w: &MlpWeights,
        input: u64,
        s: &MlpSlots,
        rows: usize,
    ) -> Result<bool> {
        if self.canonical {
            return Ok(false);
        }
        let epilogues = &self.kernels.verify.epilogues;
        let Some(function) = epilogues.swiglu.as_ref() else {
            return Ok(false);
        };
        if !(2..=5).contains(&rows)
            || w.gate.width != 5120
            || w.up.width != 5120
            || w.gate.channels != w.up.channels
            || w.gate.channels == 0
            || !w.gate.channels.is_multiple_of(8)
            || !matches!(w.gate.arithmetic, Arithmetic::Fp8)
            || !matches!(w.up.arithmetic, Arithmetic::Fp8)
            || !input.is_multiple_of(16)
            || !w.gate.weight.is_multiple_of(16)
            || !w.up.weight.is_multiple_of(16)
            || !w.gate.scale.is_multiple_of(2)
            || !w.up.scale.is_multiple_of(2)
            || !s.activation[0].is_multiple_of(2)
        {
            return Ok(false);
        }
        let args = Args::new()
            .ptrs(&[
                input,
                w.gate.weight,
                w.gate.scale,
                w.up.weight,
                w.up.scale,
                s.activation[0],
            ])
            .u32(to_u32(w.gate.channels)?)
            .u32(to_u32(rows)?);
        self.launch(
            function,
            [to_u32(w.gate.channels / 8)?, 1, 1],
            [128, 1, 1],
            args,
        )?;
        epilogues.counts[1].set(epilogues.counts[1].get().saturating_add(1));
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fusion_extends_input_through_output_without_changing_other_intervals() {
        let mut specs = [
            super::super::BufferSpec {
                name: "input".into(),
                bytes: 16,
                first: 0,
                last: 1,
            },
            super::super::BufferSpec {
                name: "output".into(),
                bytes: 16,
                first: 4,
                last: 5,
            },
        ];
        extend_input(&mut specs, ["input", "output"]).unwrap();
        assert_eq!((specs[0].first, specs[0].last), (0, 5));
        assert_eq!((specs[1].first, specs[1].last), (4, 5));
    }
}
