//! Flush original KV-only draft chunks as their target hidden rows become available.
use super::{
    driver::{Buffer, Context, Module},
    resident_native_mtp_forward::{Model, Session},
    resident_speculation::copy_hidden_rows,
};
use crate::kernels::{mtp_draft_prefill_fused as plan, mtp_q8_prefill_schedule::Choices};
use anyhow::{Result, ensure};

pub(super) struct Input<'a, 'ctx> {
    pub prompt: &'a [u32],
    pub raw: &'a Buffer<'ctx>,
    pub available: usize,
    pub chunk_rows: usize,
    /// The separate pass's Q8 schedule (`draft_prefill::wide_q8::schedule`).
    pub schedule: Choices,
}

pub(super) fn append_ready(
    context: &Context,
    module: &Module<'_>,
    model: &Model<'_, '_>,
    session: &mut Session<'_>,
    input: Input<'_, '_>,
) -> Result<()> {
    let head = plan::head(input.prompt.len());
    while let Some(count) = plan::ready(
        session.cursor.past(),
        input.available,
        head,
        input.chunk_rows,
    ) {
        let first = session.cursor.past();
        let raw = copy_hidden_rows(context, input.raw, input.prompt.len(), first, count, 5120)?;
        let normalized = model.target_hidden_wide(context, module, &raw, count)?;
        // All bulk rows precede the final row, so the next prompt token is known.
        // Only the retained full-forward tail needs the generated target token.
        let tokens = &input.prompt[first + 1..first + count + 1];
        let past = model.forward_kv_wide(
            context,
            module,
            tokens,
            &normalized,
            session,
            input.schedule,
        )?;
        ensure!(
            past == first + count,
            "fused draft KV cursor differs from chunk end"
        );
    }
    Ok(())
}
