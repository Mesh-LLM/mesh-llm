use super::super::driver::{Function, Module};
use super::{
    StreamForward,
    ops::{Args, EPSILON, Enqueue, to_u32},
};
use crate::kernels::prefill_residual_norm as flag;
use anyhow::Result;

pub(super) fn report(enabled: bool) -> serde_json::Value {
    // resolve has already parsed this process-fixed selector before reports exist.
    let arithmetic = flag::arithmetic();
    let mode = arithmetic.as_ref().ok().copied();
    serde_json::json!({
        "env": flag::ENV,
        "enabled": enabled,
        "kernels": mode.map(flag::Arithmetic::kernels),
        "arithmetic_env": flag::ARITHMETIC_ENV,
        "arithmetic": mode.map(flag::Arithmetic::name),
        "arithmetic_error": arithmetic.err().map(|e| e.to_string()),
        "classification": if mode == Some(flag::Arithmetic::Rsqrt) { "CHANGED" } else { "EXACT" },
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
        let [residual, embedding] = flag::arithmetic()?.kernels();
        if !flag::enabled()? {
            return Ok(None);
        }
        Ok(Some(Self {
            residual: module.function(residual)?,
            embedding: module.function(embedding)?,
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

impl StreamForward<'_, '_, '_> {}
