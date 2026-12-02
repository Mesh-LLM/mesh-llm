//! Wide-row draft block without the proposal head, for opt-in draft prefill
//! (`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS`).
//!
//! Rows scale through the embedding, norms, concat, RoPE preparation, gate and
//! residual kernels (all admit 2048 rows) and through NInfer prompt attention
//! (`attention_prompt_bf16`, one launch). The Q8 projections and the Q8 FC each
//! run as one launch whose grid y covers every 5-row window; fewer than five
//! rows fall back to T1 launches (see `wide_project`).
use super::super::{
    HEAD_WIDTH, HIDDEN, INTERMEDIATE, KV_HEADS, Model, QUERY_HEADS, Session, activation,
    attention_ops, checks,
};
use super::wide_project::{Rows, Widths, windows};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    native_mtp_q8_fc_operator::launch::{self as fc_launch, DeviceInputRequest as FcDeviceInput},
    native_mtp_q8_projection::{self, DeviceProjectionRequest, ProjectionKind},
    resident_attention_core::{self, Input, Shape},
    resident_norm::residual_add,
    resident_state::ResidentState,
};
use crate::kernels::mtp_q8_prefill_schedule::Choices;
use crate::packages::qwen3_8_27b::native_mtp_views::Q8MatrixView;
use anyhow::Result;

pub(super) fn forward_hidden<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    session: &mut Session<'_>,
) -> Result<(Buffer<'a>, usize)> {
    checks::validate_wide_forward(model, context, module, tokens, target_hidden, session)?;
    let transaction = session.cursor.begin(tokens.len())?;
    let hidden = run_hidden(
        model,
        context,
        module,
        tokens,
        target_hidden,
        &mut session.state,
        transaction.past(),
    )?;
    Ok((hidden, transaction.commit()))
}

fn run_hidden<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    state: &mut ResidentState<'_>,
    past: usize,
) -> Result<Buffer<'a>> {
    let rows = tokens.len();
    let Stem {
        fc,
        input_normalized,
    } = stem(
        model,
        context,
        module,
        tokens,
        target_hidden,
        crate::kernels::mtp_q8_prefill_schedule::current()?,
    )?;

    let views = model.native.views();
    let qkv = project(
        model,
        context,
        module,
        &Stage {
            kind: ProjectionKind::QueryKeyValue,
            view: &views.query_gate,
            widths: Widths {
                input: HIDDEN,
                output: 14_336,
            },
        },
        &input_normalized,
        rows,
    )?;
    let projections = attention_ops::prepare(context, module, model, &qkv, rows, past)?;
    let attended = resident_attention_core::run_prompt(
        context,
        module,
        Input {
            q: &projections.query.values,
            k: &projections.key.values,
            v: &projections.value,
        },
        state,
        "mtp",
        &Shape {
            rows,
            query_heads: QUERY_HEADS,
            kv_heads: KV_HEADS,
            width: HEAD_WIDTH,
            past,
            capacity: model.capacity,
        },
    )?;
    let gated = activation::attention_gate(context, module, &attended, &projections.query.gate)?;
    let projected = project(
        model,
        context,
        module,
        &Stage {
            kind: ProjectionKind::AttentionOutput,
            view: &views.attention_output,
            widths: Widths {
                input: QUERY_HEADS * HEAD_WIDTH,
                output: HIDDEN,
            },
        },
        &gated,
        rows,
    )?;
    let post = model
        .post_attention_norm
        .add(context, module, &fc, &projected, rows)?;

    let gate_up = project(
        model,
        context,
        module,
        &Stage {
            kind: ProjectionKind::MlpGateUp,
            view: &views.mlp_gate,
            widths: Widths {
                input: HIDDEN,
                output: 2 * INTERMEDIATE,
            },
        },
        &post.normalized,
        rows,
    )?;
    let activated = activation::silu_mul_paired(context, module, &gate_up, rows, INTERMEDIATE)?;
    let down = project(
        model,
        context,
        module,
        &Stage {
            kind: ProjectionKind::MlpDown,
            view: &views.mlp_down,
            widths: Widths {
                input: INTERMEDIATE,
                output: HIDDEN,
            },
        },
        &activated,
        rows,
    )?;
    let residual = residual_add(context, module, &post.residual, &down)?;
    model.final_norm.run(context, module, &residual, rows)
}

/// The wide stem's FC output (the attention residual) and its input norm.
pub(super) struct Stem<'a> {
    pub(super) fc: Buffer<'a>,
    pub(super) input_normalized: Buffer<'a>,
}

/// Embedding, hidden norm, concat, Q8 FC (entry chosen by `schedule`) and input norm
/// over `rows` rows; shared with the KV-only path (`wide_kv`) so both see the same
/// attention input under the same schedule.
pub(super) fn stem<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    tokens: &[u32],
    target_hidden: &Buffer<'_>,
    schedule: Choices,
) -> Result<Stem<'a>> {
    let rows = tokens.len();
    let embedding = model.embedding.run(context, module, tokens)?;
    let hidden = model
        .hidden_norm
        .run(context, module, target_hidden, rows)?;
    use crate::kernels::mtp_q8_prefill_schedule::{FC_MMA, KV_MMA};
    let fc = if schedule
        .kv_launch(rows)?
        .is_some_and(|plan| plan.entry == KV_MMA)
        && schedule.fc_launch(rows)?.entry == FC_MMA
    {
        let output = fc_launch::run_device_input_planes(
            FcDeviceInput {
                context,
                module,
                resident: model.native,
                view: &model.native.views().fc,
                input: &embedding.normalized,
                tokens: rows,
            },
            schedule,
            Some(&hidden),
        )?;
        model.mma_fc_enqueues.set(model.mma_fc_enqueues.get() + 1);
        output
    } else {
        let fc_input = activation::concat_rows(
            context,
            module,
            &embedding.normalized,
            &hidden,
            rows,
            HIDDEN,
        )?;
        project_fc(model, context, module, &fc_input, rows, schedule)?
    };
    let input_normalized = model.input_norm.run(context, module, &fc, rows)?;
    Ok(Stem {
        fc,
        input_normalized,
    })
}

struct Stage<'v> {
    kind: ProjectionKind,
    view: &'v Q8MatrixView,
    widths: Widths,
}

/// One Q8 projection over `rows` rows. Five or more rows run as one launch whose grid y
/// covers every five-token window; fewer rows fall back to T1 launches.
fn project<'a>(
    model: &'a Model<'_, '_>,
    context: &'a Context,
    module: &'a Module<'_>,
    stage: &Stage<'a>,
    input: &'a Buffer<'_>,
    rows: usize,
) -> Result<Buffer<'a>> {
    if rows >= 5 {
        return native_mtp_q8_projection::project_resident_q8_device(DeviceProjectionRequest {
            context,
            module,
            resident: model.native,
            carrier_view: stage.view,
            input,
            kind: stage.kind,
            tokens: rows,
        });
    }
    let output = Rows::new(context, stage.widths, rows)?;
    for window in windows(rows) {
        let chunk = output.chunk(context, input, window)?;
        let part = native_mtp_q8_projection::project_resident_q8_device(DeviceProjectionRequest {
            context,
            module,
            resident: model.native,
            carrier_view: stage.view,
            input: &chunk,
            kind: stage.kind,
            tokens: window.tokens,
        })?;
        output.store(window, &part)?;
    }
    Ok(output.finish())
}

/// The stem's Q8 FC over `rows` rows: one `schedule` launch (windowed or R64T128) for
/// five or more rows, else T1 launches.
fn project_fc<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    input: &Buffer<'a>,
    rows: usize,
    schedule: Choices,
) -> Result<Buffer<'a>> {
    if rows >= 5 {
        let output = fc_launch::run_device_input_scheduled(
            FcDeviceInput {
                context,
                module,
                resident: model.native,
                view: &model.native.views().fc,
                input,
                tokens: rows,
            },
            schedule,
        )?;
        if schedule.fc_launch(rows)?.entry == crate::kernels::mtp_q8_prefill_schedule::FC_VECTOR {
            model
                .vector_fc_enqueues
                .set(model.vector_fc_enqueues.get() + 1);
        }
        if schedule.fc_launch(rows)?.entry == crate::kernels::mtp_q8_prefill_schedule::FC_MMA {
            model.mma_fc_enqueues.set(model.mma_fc_enqueues.get() + 1);
        }
        return Ok(output);
    }
    let output = Rows::new(
        context,
        Widths {
            input: 2 * HIDDEN,
            output: HIDDEN,
        },
        rows,
    )?;
    for window in windows(rows) {
        let chunk = output.chunk(context, input, window)?;
        let part = fc_launch::run_device_input(FcDeviceInput {
            context,
            module,
            resident: model.native,
            view: &model.native.views().fc,
            input: &chunk,
            tokens: window.tokens,
        })?;
        output.store(window, &part)?;
    }
    Ok(output.finish())
}
