mod attention_block;
mod feed_forward;
mod proposal;
mod rows;
mod stem;
mod stem_diagnostic;
mod stem_weights;
mod wide;
mod wide_kv;
mod wide_project;

pub(super) use stem::Output as StemOutput;
pub(in crate::kernels::cuda) use stem_diagnostic::Case as StemCase;

use super::{Model, Output, Session};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_state::ResidentState,
};
use anyhow::Result;

pub(super) fn forward_rows<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    session: &mut Session<'_>,
) -> Result<Output<'a>> {
    rows::forward_rows(model, context, module, tokens, target_hidden, session)
}

pub(super) fn forward_serial<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    session: &mut Session<'_>,
) -> Result<Output<'a>> {
    rows::forward_serial(model, context, module, tokens, target_hidden, session)
}

/// Draft rows without the proposal head: the K/V cache advances exactly as in
/// `forward_rows`, but no logits or token are produced.
pub(super) fn forward_hidden<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    session: &mut Session<'_>,
) -> Result<(Buffer<'a>, usize)> {
    rows::forward_hidden(model, context, module, tokens, target_hidden, session)
}

/// Wide-row `forward_hidden` (up to `MAX_WIDE_ROWS` rows per call).
pub(super) fn forward_hidden_wide<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    session: &mut Session<'_>,
) -> Result<(Buffer<'a>, usize)> {
    wide::forward_hidden(model, context, module, tokens, target_hidden, session)
}

/// KV-only wide prefill: advances the draft K/V cache over up to `MAX_WIDE_ROWS`
/// rows exactly as `forward_hidden_wide` does under the same Q8 `schedule`, without
/// the hidden output.
pub(super) fn forward_kv_wide(
    model: &Model<'_, '_>,
    context: &Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    session: &mut Session<'_>,
    schedule: crate::kernels::mtp_q8_prefill_schedule::Choices,
) -> Result<usize> {
    wide_kv::forward_kv(
        model,
        context,
        module,
        tokens,
        target_hidden,
        session,
        schedule,
    )
}

#[cfg(test)]
pub(super) use proposal::first_argmax;

fn run_rows<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    state: &mut ResidentState<'_>,
    past: usize,
) -> Result<(Buffer<'a>, Vec<u16>, usize, u32)> {
    let hidden = run_hidden(model, context, module, tokens, target_hidden, state, past)?;
    proposal::run(model, context, module, hidden)
}

/// The draft block without its proposal head.
fn run_hidden<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    state: &mut ResidentState<'_>,
    past: usize,
) -> Result<Buffer<'a>> {
    let attention =
        attention_block::run(model, context, module, tokens, target_hidden, state, past)?;
    feed_forward::run(model, context, module, &attention, tokens.len())
}
