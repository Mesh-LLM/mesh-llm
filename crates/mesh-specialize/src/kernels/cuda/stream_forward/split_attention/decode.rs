use super::super::{layers::Step, ops::Enqueue};
use crate::kernels::{
    attention_v2_plan,
    cuda::driver::{Function, Module},
    decode_attention_plan::{self, Kernel, Plan, Position, ReplayInterval},
    kv_dtype,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) struct Decode<'m, 'ctx> {
    frozen: Plan,
    partial: [Function<'m, 'ctx>; 2],
    capacity: usize,
}

impl<'m, 'ctx> Decode<'m, 'ctx> {
    /// `vf16`: `MESH_SPECIALIZE_KV_V_FP16=on`, resolve the FP16-V forms of the partial.
    pub(super) fn new(module: &'m Module<'ctx>, capacity: usize, vf16: bool) -> Result<Self> {
        let kernel = decode_attention_plan::from_env()?.resolve(kv_dtype::current()?)?;
        let frozen = Plan::new(
            kernel,
            ReplayInterval {
                past: 0,
                capacity,
                max_length: capacity,
            },
        )?;
        let name = |position| -> Result<&'static str> {
            let bf16 = frozen.partial_kernel(position);
            if vf16 {
                crate::kernels::kv_v_format::stream_fp16::split_entry(bf16)
            } else {
                Ok(bf16)
            }
        };
        let partial = [
            module.function(name(Position::Eager)?)?,
            module.function(name(Position::Device)?)?,
        ];
        Ok(Self {
            frozen,
            partial,
            capacity,
        })
    }

    pub(super) fn plan(&self, step: &Step) -> Result<attention_v2_plan::Plan> {
        ensure!(
            step.rows == 1 && step.capacity == self.capacity,
            "invalid decode attention step"
        );
        self.frozen.active_splits(step.past)?;
        Ok(Plan::new(
            self.frozen.kernel(),
            ReplayInterval {
                past: step.past,
                capacity: self.capacity,
                max_length: self.capacity,
            },
        )?
        .launch_plan())
    }

    pub(super) fn partial(&self, e: &Enqueue<'_, '_, '_, '_>) -> &Function<'m, 'ctx> {
        &self.partial[usize::from(e.position.is_some())]
    }

    pub(super) fn validate_inputs(&self, pointers: &[u64]) -> Result<()> {
        if self.frozen.kernel() == Kernel::V2 {
            ensure!(
                pointers.iter().all(|pointer| pointer.is_multiple_of(16)),
                "BF16 v2 decode attention inputs must be 16-byte aligned"
            );
        }
        Ok(())
    }

    pub(super) fn is_v2(&self) -> bool {
        self.frozen.kernel() == Kernel::V2
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        self.frozen.launch_plan().workspace_bytes
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "env": decode_attention_plan::ENV,
            "kernel": self.frozen.kernel().name(),
            "partial_kernels": [self.frozen.partial_kernel(Position::Eager), self.frozen.partial_kernel(Position::Device)],
            "dimensions_at_past_zero": self.frozen.dimensions(),
            "partial_block": self.frozen.partial_block(),
            "reduce_kernel": self.frozen.reduce_kernel(),
            "reduce_block": self.frozen.reduce_block(),
            "workspace_bytes": self.workspace_bytes(),
            "qualification": "BF16 v2 M1 default promoted with user approval 2026-10-16; bounded decode quality and speed evidence recorded",
        })
    }
}
