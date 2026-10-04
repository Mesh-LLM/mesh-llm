//! Opt-in NInfer prompt attention (`MESH_SPECIALIZE_PROMPT_ATTENTION=ninfer`) for
//! stream forwards above the split-decode row range. No workspace; one launch.
use super::{
    layers::Step,
    ops::{Args, Enqueue, to_u32},
    program::Shapes,
    prompt_attention_schedule::{self as schedule, Schedule},
};
use crate::kernels::cuda::driver::{Function, Module};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) const KERNEL: &str = "attention_prompt_bf16";
/// Q, K and V tiles: three swizzled [64, 256] two-byte tiles.
pub(super) const SHARED_BYTES: u32 = 3 * 64 * 256 * 2;
pub(super) const BLOCK: [u32; 3] = [128, 1, 1];
const TILE_ROWS: usize = 64;
const MAX_ROWS: usize = 2048;
const MAX_CAPACITY: usize = 262_144;

/// Grid `[ceil(rows / 64), 24, 1]`.
pub(super) fn grid(rows: usize) -> Result<[u32; 3]> {
    Ok([to_u32(rows.div_ceil(TILE_ROWS))?, 24, 1])
}

/// Host admission mirroring the kernel's `valid_launch`; rejects before KV append.
pub(super) fn validate(rows: usize, past: usize, capacity: usize) -> Result<()> {
    ensure!(
        (1..=MAX_ROWS).contains(&rows),
        "prompt attention rows must be in 1..={MAX_ROWS}"
    );
    ensure!(
        (1..=MAX_CAPACITY).contains(&capacity),
        "prompt attention capacity must be in 1..={MAX_CAPACITY}"
    );
    ensure!(
        past.checked_add(rows).is_some_and(|end| end <= capacity),
        "prompt attention chunk exceeds cache capacity"
    );
    Ok(())
}

pub(super) struct PromptAttention<'m, 'ctx> {
    function: Function<'m, 'ctx>,
    scale: f32,
}

impl<'m, 'ctx> PromptAttention<'m, 'ctx> {
    /// Resolve the handle and raise its dynamic shared limit once, when selected.
    pub(super) fn new(module: &'m Module<'ctx>, shapes: &Shapes) -> Result<Option<Self>> {
        if schedule::current()? != Schedule::Ninfer {
            return Ok(None);
        }
        ensure!(
            (shapes.query_heads, shapes.kv_heads, shapes.attention_width) == (24, 4, 256),
            "{}=ninfer requires 24 query heads, 4 KV heads and width 256",
            schedule::ENV
        );
        let function = module.function(KERNEL)?;
        function.set_max_dynamic_shared(SHARED_BYTES)?;
        Ok(Some(Self {
            function,
            scale: 1.0 / (shapes.attention_width as f32).sqrt(),
        }))
    }

    pub(super) fn admits(&self, rows: usize) -> bool {
        Schedule::Ninfer.uses_prompt(rows)
    }

    pub(super) fn plan(&self, step: &Step) -> Result<()> {
        validate(step.rows, step.past, step.capacity)
    }

    /// `[q, k_state, v_state, out_bf16, out_raw]`. KV append must already be enqueued.
    pub(super) fn enqueue(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        pointers: [u64; 5],
        step: &Step,
    ) -> Result<()> {
        ensure!(
            e.position.is_none(),
            "prompt attention has no graph position variant"
        );
        self.plan(step)?;
        let args = Args::new()
            .ptrs(&pointers)
            .u32(to_u32(step.rows)?)
            .u32(to_u32(step.past)?)
            .u32(to_u32(step.capacity)?)
            .f32(self.scale);
        e.launch_shared(
            &self.function,
            [grid(step.rows)?, BLOCK],
            SHARED_BYTES,
            args,
        )
    }

    pub(super) fn report(&self) -> Value {
        json!({"env": schedule::ENV, "schedule": Schedule::Ninfer.name(), "kernel": KERNEL,
            "min_rows": schedule::MIN_ROWS, "block": BLOCK, "dynamic_shared_bytes": SHARED_BYTES,
            "source": "NInfer e31bc99 prompt_bf16.cuh, V rounded BF16->FP16 at stage",
            "status": "unqualified opt-in"})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_and_admission_match_kernel_contract() {
        assert_eq!(grid(9).unwrap(), [1, 24, 1]);
        assert_eq!(grid(64).unwrap(), [1, 24, 1]);
        assert_eq!(grid(65).unwrap(), [2, 24, 1]);
        assert_eq!(grid(512).unwrap(), [8, 24, 1]);
        assert!(validate(512, 0, 512).is_ok());
        assert!(validate(100, 412, 512).is_ok());
        assert!(validate(100, 413, 512).is_err());
        assert!(validate(0, 0, 8).is_err());
        assert!(validate(2049, 0, 4096).is_err());
        assert_eq!(SHARED_BYTES, 98_304);
    }
}
