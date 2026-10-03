use super::super::Model;
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_state::ResidentState,
};
use anyhow::Result;

pub(super) fn run<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    state: &mut ResidentState<'_>,
    past: usize,
) -> Result<super::super::attention::BlockOutput<'a>> {
    let stem = super::stem::run(model, context, module, tokens, target_hidden)?;
    super::super::attention::run(model, context, module, &stem, state, tokens.len(), past)
}
