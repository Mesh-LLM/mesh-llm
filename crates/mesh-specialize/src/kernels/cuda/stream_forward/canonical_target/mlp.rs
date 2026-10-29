//! Ordinary-arithmetic canonical NVFP4 MLP dispatch and default-off shared experiments.
use super::super::{
    ops::{Args, Enqueue, to_u32},
    program::MlpSlots,
    weights::{Arithmetic, MlpWeights, ProjectionWeights},
};
use anyhow::{Context as _, Result, ensure};

impl Enqueue<'_, '_, '_, '_> {
    pub(in crate::kernels::cuda::stream_forward) fn canonical_swiglu(
        &self,
        w: &MlpWeights,
        input: u64,
        s: &MlpSlots,
        rows: usize,
    ) -> Result<bool> {
        let (
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: gate,
                ..
            },
            Arithmetic::Nvfp4 {
                inverse_weight_divisor: up,
                ..
            },
        ) = (w.gate.arithmetic, w.up.arithmetic)
        else {
            anyhow::bail!("canonical SwiGLU requires NVFP4")
        };
        ensure!(
            w.gate.width == 5120 && w.up.width == 5120 && w.gate.channels == w.up.channels,
            "unsupported canonical SwiGLU shape"
        );
        let k = self
            .kernels
            .canonical
            .as_ref()
            .context("canonical kernels missing")?;
        let (function, grid) = match &k.swiglu_shared {
            Some(handles) => (
                handles
                    .get(rows.checked_sub(1).context("empty shared SwiGLU rows")?)
                    .context("shared SwiGLU requires at most five rows")?,
                crate::kernels::canonical_nvfp4_rows::shared_swiglu_geometry(
                    w.gate.channels,
                    rows,
                )?,
            ),
            None => (&k.swiglu, [to_u32(w.gate.channels / 8)?, to_u32(rows)?, 1]),
        };
        self.launch(
            function,
            grid,
            [256, 1, 1],
            Args::new()
                .ptrs(&[
                    input,
                    w.gate.weight,
                    w.gate.scale,
                    w.up.weight,
                    w.up.scale,
                    s.activation[0],
                ])
                .u32(to_u32(w.gate.channels)?)
                .u32(to_u32(rows)?)
                .f32(gate)
                .f32(up),
        )?;
        if k.swiglu_shared.is_some() {
            k.swiglu_shared_selections
                .set(k.swiglu_shared_selections.get() + 1);
        }
        k.selections.set(k.selections.get() + 1);
        Ok(true)
    }

    pub(in crate::kernels::cuda::stream_forward) fn canonical_down(
        &self,
        w: &ProjectionWeights,
        input: u64,
        output: [u64; 2],
        rows: usize,
    ) -> Result<bool> {
        let Arithmetic::Nvfp4 {
            inverse_weight_divisor: alpha,
            ..
        } = w.arithmetic
        else {
            anyhow::bail!("canonical down requires NVFP4")
        };
        ensure!(
            w.width == 17408 && w.channels.is_multiple_of(16),
            "unsupported canonical down shape"
        );
        let k = self
            .kernels
            .canonical
            .as_ref()
            .context("canonical kernels missing")?;
        let (function, grid) = match &k.down_shared {
            Some(handles) => (
                handles
                    .get(rows.checked_sub(1).context("empty shared down rows")?)
                    .context("shared down requires at most five rows")?,
                crate::kernels::canonical_nvfp4_rows::shared_down_geometry(w.channels, rows)?,
            ),
            None => (&k.down, [to_u32(w.channels / 16)?, to_u32(rows)?, 1]),
        };
        self.launch(
            function,
            grid,
            [256, 1, 1],
            Args::new()
                .ptrs(&[input, w.weight, w.scale, output[0], output[1]])
                .u32(to_u32(w.channels)?)
                .u32(to_u32(rows)?)
                .f32(alpha),
        )?;
        if k.down_shared.is_some() {
            k.down_shared_selections
                .set(k.down_shared_selections.get() + 1);
        }
        k.selections.set(k.selections.get() + 1);
        Ok(true)
    }
}
