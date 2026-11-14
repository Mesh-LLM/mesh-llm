//! Opt-in fused prefill attention preparation, independent of the small-kernel flag.
//! When both flags are on, the ops fused here take precedence over the small variants.
use super::super::driver::{Function, Module};
use super::{
    StreamForward,
    layers::Step,
    ops::{Args, EPSILON, Enqueue, to_u32},
    program::{AttentionSlots, Shapes},
    weights::AttentionWeights,
};
use crate::kernels::attn_prep_fused as geometry;
use anyhow::Result;

pub(super) struct Kernels<'m, 'ctx> {
    qk: Function<'m, 'ctx>,
    /// E-3 (`MESH_SPECIALIZE_ATTN_PREP_QK=v2`): the register-resident Q/K entry.
    qk_v2: Option<Function<'m, 'ctx>>,
    gate: Function<'m, 'ctx>,
    pub(super) kv_encode: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        if !geometry::enabled()? {
            return Ok(None);
        }
        let v2 = geometry::qk_kernel()? == geometry::QK_V2;
        Ok(Some(Self {
            qk: module.function(geometry::QK_V1)?,
            qk_v2: v2.then(|| module.function(geometry::QK_V2)).transpose()?,
            gate: module.function("attention_gate_fused")?,
            kv_encode: module.function("attention_prep_kv_encode")?,
        }))
    }
}

impl StreamForward<'_, '_, '_> {}

impl Enqueue<'_, '_, '_, '_> {
    pub(super) fn attn_prep(&self) -> Option<&Kernels<'_, '_>> {
        self.kernels
            .attn_prep
            .as_ref()
            .filter(|_| self.prefill && self.position.is_none())
    }

    /// Q and K norm + RoPE in one launch; false leaves the control launches to the caller.
    pub(super) fn fused_prepare(
        &self,
        (w, a): (&AttentionWeights, &AttentionSlots),
        (shapes, step): (&Shapes, &Step),
    ) -> Result<bool> {
        let Some(kernels) = self
            .attn_prep()
            .filter(|_| matches!(shapes.attention_width, 128 | 256))
        else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[
                a.q.values, a.k.values, w.q_norm, w.k_norm, step.cos, step.sin,
            ])
            .ptrs(&[a.q_prepared[0], a.k_prepared[0], a.q_prepared[3]])
            .u32(to_u32(step.rows)?)
            .u32(to_u32(shapes.query_heads)?)
            .u32(to_u32(shapes.kv_heads)?)
            .u32(to_u32(shapes.attention_width)?)
            .u32(to_u32(shapes.rotary_dim)?)
            .f32(EPSILON);
        let ctas = geometry::qk_grid(step.rows, shapes.query_heads, shapes.kv_heads);
        let function = kernels
            .qk_v2
            .as_ref()
            .filter(|_| geometry::qk_v2_admits(shapes.rotary_dim, [w.q_norm, w.k_norm]))
            .unwrap_or(&kernels.qk);
        self.launch(function, [to_u32(ctas)?, 1, 1], [256, 1, 1], args)?;
        Ok(true)
    }

    /// Sigmoid gate times attention into `gated[0]` without the unread diagnostics.
    pub(super) fn fused_gate(
        &self,
        [attention, gate, output]: [u64; 3],
        count: usize,
    ) -> Result<bool> {
        let Some((kernels, ctas)) = self.attn_prep().zip(geometry::gate_grid(count)) else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[attention, gate, output])
            .u32(to_u32(count)?);
        self.launch(&kernels.gate, [to_u32(ctas)?, 1, 1], [256, 1, 1], args)?;
        Ok(true)
    }
}
