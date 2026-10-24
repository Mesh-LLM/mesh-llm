use super::super::{
    driver::{Function, Module},
    resident_model::Session,
};
use super::{
    Head, StreamForward, StreamOutput,
    ops::{Args, EPSILON, Enqueue, to_u32},
};
use crate::kernels::prefill_residual_norm as flag;
use anyhow::Result;

pub(super) fn report(enabled: bool) -> serde_json::Value {
    serde_json::json!({
        "env": flag::ENV,
        "enabled": enabled,
        "kernels": [flag::RESIDUAL_KERNEL, flag::EMBEDDING_KERNEL],
        "threads": flag::THREADS,
        "width": flag::WIDTH,
        "scope": "explicit prefill chunks only, width 5120 with the v2 norm schedule; decode/verify/graph capture unchanged",
    })
}

pub(super) struct Kernels<'m, 'ctx> {
    residual: Function<'m, 'ctx>,
    embedding: Function<'m, 'ctx>,
}

impl<'m, 'ctx> Kernels<'m, 'ctx> {
    pub(super) fn resolve(module: &'m Module<'ctx>) -> Result<Option<Self>> {
        if !flag::enabled()? {
            return Ok(None);
        }
        Ok(Some(Self {
            residual: module.function(flag::RESIDUAL_KERNEL)?,
            embedding: module.function(flag::EMBEDDING_KERNEL)?,
        }))
    }
}

/// Row count, hidden width and whether the residual copy is read later.
pub(super) struct Shape {
    pub(super) rows: usize,
    pub(super) width: usize,
    pub(super) keep_copy: bool,
}

impl Enqueue<'_, '_, '_, '_> {
    fn prefill_norm(&self, width: usize, pointers: &[u64]) -> Option<&Kernels<'_, '_>> {
        self.prefill
            .then_some(self.kernels.prefill_norm.as_ref())
            .flatten()
            .filter(|_| {
                flag::admits(width) && self.kernels.norm_kernel_schedule.admits(width, pointers)
            })
    }

    /// `embedding_norm_bf16_prefill`. The residual copy is skipped (null pointer) when it
    /// is the identity alias of `table` or no later launch reads it. Returns whether it ran.
    pub(super) fn prefill_embedding_norm(
        &self,
        [table, ids, weight]: [u64; 3],
        [copy, normalized, raw]: [u64; 3],
        shape: Shape,
    ) -> Result<bool> {
        let copy = if copy == table || !shape.keep_copy {
            0
        } else {
            copy
        };
        let Some(k) = self.prefill_norm(shape.width, &[table, weight, copy, normalized]) else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[table, ids, weight, copy, normalized, raw])
            .u32(to_u32(shape.width)?)
            .f32(EPSILON);
        self.launch(
            &k.embedding,
            [to_u32(shape.rows)?, 1, 1],
            [flag::THREADS, 1, 1],
            args,
        )?;
        Ok(true)
    }

    /// `residual_norm_bf16_prefill`; outputs are `[sum, normalized, raw]`.
    pub(super) fn prefill_residual_norm(
        &self,
        [residual, branch, weight]: [u64; 3],
        outputs: [u64; 3],
        shape: Shape,
    ) -> Result<bool> {
        let [sum, normalized, _raw] = outputs;
        let Some(k) = self.prefill_norm(shape.width, &[residual, branch, weight, sum, normalized])
        else {
            return Ok(false);
        };
        let args = Args::new()
            .ptrs(&[residual, branch, weight])
            .ptrs(&outputs)
            .u32(to_u32(shape.width)?)
            .f32(EPSILON);
        self.launch(
            &k.residual,
            [to_u32(shape.rows)?, 1, 1],
            [flag::THREADS, 1, 1],
            args,
        )?;
        Ok(true)
    }
}

impl StreamForward<'_, '_, '_> {
    /// Explicit prompt chunk. Under the prefill-norm flag without the small-kernel flag,
    /// runs the `Head::Prefill` forward (which marks the enqueue as prefill) instead of
    /// `forward`; every other configuration is exactly `forward_prefill`.
    pub(super) fn forward_prompt_chunk(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
        return_logits: bool,
    ) -> Result<StreamOutput> {
        if self.kernels.small.is_some() || self.kernels.prefill_norm.is_none() {
            return self.forward_prefill(tokens, session, return_logits);
        }
        let ((token, logits), past) = self.execute(tokens, session, Head::Prefill, |forward| {
            Ok((
                forward.read_selection()?,
                return_logits
                    .then(|| forward.download_logits())
                    .transpose()?,
            ))
        })?;
        Ok(StreamOutput {
            token,
            past,
            logits,
        })
    }
}
