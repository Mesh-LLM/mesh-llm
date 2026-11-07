//! Explicit ordinary-v2 per-query arithmetic for default-off canonical verification.
use super::*;

pub(super) fn resolve<'m, 'ctx>(
    module: &'m Module<'ctx>,
) -> Result<Option<[Function<'m, 'ctx>; 2]>> {
    if !(crate::kernels::canonical_target::enabled()?
        || crate::kernels::canonical_target::verify_attention_enabled()?)
        || kv_dtype::current()? != kv_dtype::KvDtype::Bf16
    {
        return Ok(None);
    }
    ensure!(
        crate::kernels::decode_attention_plan::from_env()?.resolve(kv_dtype::KvDtype::Bf16)?
            == crate::kernels::decode_attention_plan::Kernel::V2,
        "canonical BF16 attention requires ordinary v2 decode"
    );
    Ok(Some([
        module.function(crate::kernels::canonical_bf16_attention::ENTRIES[0])?,
        module.function(crate::kernels::canonical_bf16_attention::ENTRIES[1])?,
    ]))
}

impl SplitAttention<'_, '_> {
    pub(super) fn enqueue_canonical(
        &self,
        e: &Enqueue<'_, '_, '_, '_>,
        pointers: [u64; 5],
        step: &Step,
    ) -> Result<()> {
        let ordinary = self.decode.plan(&Step {
            rows: 1,
            past: step.past,
            capacity: step.capacity,
            cos: step.cos,
            sin: step.sin,
        })?;
        let plan = crate::kernels::canonical_bf16_attention::Plan::new(
            step.rows,
            step.past,
            step.capacity,
            ordinary.split_slots,
        )?;
        ensure!(
            plan.partial_floats() * 4 <= self.workspace.len(),
            "canonical BF16 workspace too small"
        );
        let functions = self
            .canonical
            .as_ref()
            .ok_or_else(|| anyhow!("canonical BF16 attention unresolved"))?;
        self.decode.validate_inputs(&pointers[..3])?;
        let args = split_dimensions(
            Args::new().ptrs(&[
                pointers[0],
                pointers[1],
                pointers[2],
                self.workspace.pointer(),
            ]),
            [
                to_u32(step.rows)?,
                24,
                4,
                256,
                to_u32(step.past)?,
                to_u32(step.capacity)?,
                to_u32(plan.slots)?,
            ],
            e.position.map(|p| p.past),
        );
        e.launch(
            &functions[usize::from(e.position.is_some())],
            plan.grid()?,
            [192, 1, 1],
            args.f32(SCALE),
        )?;
        e.launch(
            &self.reduce,
            [to_u32(step.rows * 24)?, 1, 1],
            [256, 1, 1],
            Args::new()
                .ptrs(&[self.workspace.pointer(), pointers[3], pointers[4]])
                .u32(to_u32(step.rows)?)
                .u32(to_u32(plan.slots)?),
        )?;
        self.canonical_enqueues
            .set(self.canonical_enqueues.get() + 1);
        Ok(())
    }
}
