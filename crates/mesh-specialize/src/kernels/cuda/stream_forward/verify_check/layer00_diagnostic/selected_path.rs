use super::super::super::{
    gdn_gating_ninfer, gdn_record,
    ops::{Args, EPSILON, Enqueue, to_u32},
    weights::GdnWeights,
};
use super::StreamForward;
use crate::kernels::{cuda::resident_model::Session, gdn_decode_schedule};
use anyhow::{Context as _, Result, ensure};

pub(super) fn prepare(
    e: &Enqueue<'_, '_, '_, '_>,
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    rows: usize,
) -> Result<()> {
    let first = normalization(e, stream, session, rows)?;
    after_normalization(e, stream, session, (rows, first))
}

pub(super) fn normalization(
    e: &Enqueue<'_, '_, '_, '_>,
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    rows: usize,
) -> Result<Option<[u64; 2]>> {
    let w = super::weights(stream)?;
    let s = &stream.slots;
    let g = &s.gdn;
    let history = session.state.pointer(&w.history, 61440)?;
    let recurrent = session.state.pointer(&w.recurrent, 3145728)?;
    if let Some((record, ordinal)) = e.record {
        record.save_pre(e, ordinal, [history, recurrent], record.mode(true))?;
    }
    if rows == 1 {
        ensure!(
            e.gdn_norm_gating(w, s, &stream.shapes, rows)?,
            "unsupported fused norm/gating admission"
        );
        Ok(None)
    } else {
        let first = e.norm_projection_input(
            [s.hidden, s.row_ids, w.norm],
            &g.norm,
            [rows, 5120],
            (&w.qkv, &g.qkv),
            true,
        )?;
        ensure!(first.is_none(), "unsupported quantized preparation");
        Ok(first)
    }
}

pub(super) fn after_normalization(
    e: &Enqueue<'_, '_, '_, '_>,
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    (rows, first): (usize, Option<[u64; 2]>),
) -> Result<()> {
    let w = super::weights(stream)?;
    let s = &stream.slots;
    let g = &s.gdn;
    let history = session.state.pointer(&w.history, 61440)?;
    if rows == 1 {
        ensure!(
            e.gdn_conv_projection(w, g, history)?,
            "unsupported fused convolution admission"
        );
    } else {
        ensure!(
            !e.verify_fp8_pair([(&w.qkv, &g.qkv), (&w.z, &g.z)], g.norm.out, rows)?,
            "unsupported paired verify projection admission"
        );
        ensure!(
            !e.fp8_prefill_pair([(&w.qkv, &g.qkv), (&w.z, &g.z)], g.norm.out, rows, first)?,
            "unsupported paired prefill projection admission"
        );
        ensure!(
            e.verify_fp8(&w.qkv, g.norm.out, &g.qkv, rows)?,
            "unsupported QKV verify admission"
        );
        ensure!(
            e.verify_fp8(&w.z, g.norm.out, &g.z, rows)?,
            "unsupported Z verify admission"
        );
        ensure!(
            !e.conv_prefill(
                [g.qkv.values, w.conv, history, g.conv[0], g.conv[1]],
                rows,
                10240
            )?,
            "unsupported prefill convolution admission"
        );
        e.launch(
            &e.kernels.causal_conv4,
            [to_u32((rows * 10240).div_ceil(256))?, 1, 1],
            [256, 1, 1],
            Args::new()
                .ptrs(&[g.qkv.values, w.conv, history])
                .ptrs(&g.conv)
                .u32(to_u32(rows)?)
                .u32(10240),
        )?;
        e.copy(history, g.conv[0], 61440)?;
    }
    e.launch(
        &e.kernels.gdn_qk_norm,
        [to_u32(rows * 16)?, 1, 1],
        [256, 1, 1],
        dims(Args::new().ptrs(&[g.conv[1], g.q, g.k]), rows)?,
    )?;
    if rows == 2 {
        gdn_gating_ninfer::enqueue(e, s, [w.a, w.b, w.a_log, w.dt_bias], w.f32_params, rows)?;
    }
    Ok(())
}

fn dims(args: Args, rows: usize) -> Result<Args> {
    Ok(args.u32(to_u32(rows)?).u32(16).u32(48).u32(128))
}

pub(super) fn continuation(
    e: &Enqueue<'_, '_, '_, '_>,
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    rows: usize,
) -> Result<()> {
    let w: &GdnWeights = super::weights(stream)?;
    let s = &stream.slots;
    let g = &s.gdn;
    let recurrent = session.state.pointer(&w.recurrent, 3145728)?;
    if let Some((record, ordinal)) = e.record {
        record.record_layer(e, (ordinal, record.mode(true)), g, rows)?;
    }
    let args = dims(
        Args::new()
            .ptrs(&[g.q, g.k, g.conv[1], g.gates[0], g.gates[2]])
            .ptr(recurrent)
            .ptrs(&g.recurrent),
        rows,
    )?;
    let shape = [
        [48, 1, to_u32(128 / gdn_decode_schedule::NINFER_BLOCK_DV)?],
        gdn_decode_schedule::NINFER_BLOCK,
    ];
    match e
        .record
        .map(|(record, ordinal)| (record, ordinal, record.mode(true)))
    {
        Some((record, ordinal, gdn_record::Mode::Fused)) => {
            record.launch_fused(e, ordinal, args, shape)?
        }
        Some((_, _, gdn_record::Mode::Scratch)) | None => e.launch(
            e.kernels
                .gdn_recurrent_ninfer
                .as_ref()
                .context("missing live recurrence handle")?,
            shape[0],
            shape[1],
            args,
        )?,
    }
    ensure!(
        e.gated_norm_prefill(
            [g.recurrent[0], g.z.values, w.gated_norm, g.gated[0]],
            [rows, rows * 48, 128],
            EPSILON
        )?,
        "unsupported gated norm admission"
    );
    if rows == 1 {
        ensure!(
            e.fp8_linear_add(&w.out, g.gated[0], [s.hidden, s.post_sum], rows)?,
            "unsupported fused output admission"
        );
        e.post_norm(s, [w.post_norm, g.post_raw], rows, 5120)
    } else {
        ensure!(
            !e.fp8_linear_add(&w.out, g.gated[0], [s.hidden, s.post_sum], rows)?,
            "unsupported batched fused output admission"
        );
        ensure!(
            e.verify_fp8(&w.out, g.gated[0], &g.out, rows)?,
            "unsupported output projection admission"
        );
        e.residual_norm(
            [s.hidden, g.out.values, w.post_norm],
            [s.post_sum, s.post_x, g.post_raw],
            rows,
            5120,
        )
    }
}
