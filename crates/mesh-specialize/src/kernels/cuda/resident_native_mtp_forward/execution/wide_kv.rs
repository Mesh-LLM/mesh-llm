//! KV-only wide draft prefill (`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV=on`).
//!
//! Mirrors NInfer's `mtp_prefill_chunk` for non-final prompt rows: the draft is one
//! block whose only state is its K/V cache, and the hidden output of non-final rows
//! is discarded, so only the cache rows matter. This runs the wide stem (shared with
//! `wide`), the K and V Q8 projections alone, key norm + RoPE and the K/V append,
//! and skips Q/gate, attention, attention output, post-attention norm, MLP and the
//! final norm.
//!
//! The cache rows are bit-identical to `wide::forward_hidden` over the same rows:
//! the stem is the same code; the K/V slice entries run the QKV schedule on the same
//! parent rows (`native_mtp_q8_projection::SliceKind`), and five or more rows take
//! one windowed launch while fewer take per-row T1 launches, as `wide::project`
//! does; `wide`'s K/V column gathers are copies; key preparation is
//! `attention_ops::prepare_key` with the same RoPE offset; and the append is the
//! same `attention_kv_append` launch `run_prompt` issues before attention
//! (`resident_attention_core::append_kv`).
//!
//! That identity holds under the process Q8 selectors. Draft prefill may instead pass
//! `Choices::WIDE` (`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_WIDE_Q8=on`), which runs the FC
//! and K/V as whole-chunk GEMMs and rounds differently (class CHANGED).
//! `MESH_SPECIALIZE_MTP_Q8_KV_PREFILL=mma` also changes draft rounding: it
//! rounds scaled K/V weights to BF16 before the dot on rows 86 and up.
use super::super::{
    HEAD_WIDTH, HIDDEN, KV_HEADS, Model, QUERY_HEADS, Session, attention_ops, checks,
};
use super::wide::{self, Stem};
use super::wide_project::{Rows, Widths, windows};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    native_mtp_q8_projection::{
        self, SliceKind, SlicePairProjectionRequest, SliceProjectionRequest,
    },
    resident_attention_core::{self, Shape},
    resident_state::ResidentState,
};
use crate::kernels::mtp_q8_prefill_schedule::Choices;
use anyhow::Result;

/// `ResidentState` prefix of the draft K/V cache (`wide` passes it to `run_prompt`).
const STATE_PREFIX: &str = "mtp";

/// Advance the draft cache over `tokens` without producing hidden rows, with the FC
/// and K/V entries chosen by `schedule`; returns the committed cursor (`past + rows`).
pub(super) fn forward_kv(
    model: &Model<'_, '_>,
    context: &Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    session: &mut Session<'_>,
    schedule: Choices,
) -> Result<usize> {
    checks::validate_wide_forward(model, context, module, tokens, target_hidden, session)?;
    let transaction = session.cursor.begin(tokens.len())?;
    run_kv(
        model,
        context,
        module,
        tokens,
        target_hidden,
        &mut session.state,
        (transaction.past(), schedule),
    )?;
    Ok(transaction.commit())
}

fn run_kv(
    model: &Model<'_, '_>,
    context: &Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    state: &mut ResidentState<'_>,
    (past, schedule): (usize, Choices),
) -> Result<()> {
    let rows = tokens.len();
    let Stem {
        input_normalized, ..
    } = wide::stem(model, context, module, tokens, target_hidden, schedule)?;
    let [key, value] = if schedule.kv_launch(rows)?.is_some() {
        native_mtp_q8_projection::project_resident_q8_slice_pair(SlicePairProjectionRequest {
            context,
            module,
            resident: model.native,
            input: &input_normalized,
            tokens: rows,
            schedule,
        })?
    } else {
        [
            project_slice(
                model,
                context,
                module,
                SliceKind::Key,
                &input_normalized,
                rows,
            )?,
            project_slice(
                model,
                context,
                module,
                SliceKind::Value,
                &input_normalized,
                rows,
            )?,
        ]
    };
    let key = attention_ops::prepare_key(context, module, model, &key, rows, past)?;
    resident_attention_core::append_kv(
        context,
        module,
        &key.values,
        &value,
        state,
        STATE_PREFIX,
        &Shape {
            rows,
            query_heads: QUERY_HEADS,
            kv_heads: KV_HEADS,
            width: HEAD_WIDTH,
            past,
            capacity: model.capacity,
        },
    )
}

/// One K or V slice projection over `rows` rows, windowed exactly as `wide::project`:
/// one launch for five or more rows, else per-row T1 launches.
fn project_slice<'a>(
    model: &'a Model<'_, '_>,
    context: &'a Context,
    module: &'a Module<'_>,
    kind: SliceKind,
    input: &'a Buffer<'_>,
    rows: usize,
) -> Result<Buffer<'a>> {
    if rows >= 5 {
        return native_mtp_q8_projection::project_resident_q8_slice_device(
            SliceProjectionRequest {
                context,
                module,
                resident: model.native,
                input,
                kind,
                tokens: rows,
            },
        );
    }
    let widths = Widths {
        input: HIDDEN,
        output: KV_HEADS * HEAD_WIDTH,
    };
    let output = Rows::new(context, widths, rows)?;
    for window in windows(rows) {
        let chunk = output.chunk(context, input, window)?;
        let part =
            native_mtp_q8_projection::project_resident_q8_slice_device(SliceProjectionRequest {
                context,
                module,
                resident: model.native,
                input: &chunk,
                kind,
                tokens: window.tokens,
            })?;
        output.store(window, &part)?;
    }
    Ok(output.finish())
}
