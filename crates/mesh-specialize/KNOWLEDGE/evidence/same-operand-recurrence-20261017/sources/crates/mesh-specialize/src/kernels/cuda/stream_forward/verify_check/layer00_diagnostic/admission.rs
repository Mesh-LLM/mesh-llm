use super::super::super::{gdn_fusion_schedule, weights::Arithmetic};
use super::StreamForward;
use crate::kernels::{cuda::resident_model::Session, kv_dtype::KvDtype};
use anyhow::Result;

pub(super) fn admit(
    stream: &StreamForward<'_, '_, '_>,
    session: &Session<'_>,
    rows: usize,
) -> Result<()> {
    let s = &stream.shapes;
    let k = &stream.kernels;
    let prefill = k.gdn_prefill_schedule.select(rows);
    let w = super::weights(stream)?;
    let g = &stream.slots.gdn;
    let history = session.state.pointer(&w.history, 61440)?;
    let recurrent = session.state.pointer(&w.recurrent, 3145728)?;
    let geometry = [
        s.hidden,
        s.gdn_key_heads,
        s.gdn_value_heads,
        s.gdn_head_width,
    ];
    let projection_dims =
        |p: &super::super::super::weights::ProjectionWeights| (p.width, p.channels);
    let aligned = |pointers: &[u64], alignment| {
        pointers
            .iter()
            .all(|p| *p != 0 && p.is_multiple_of(alignment))
    };
    super::operands::Admission {
        geometry,
        rows: [rows, stream.max_rows],
        bf16: stream.kv_dtype == KvDtype::Bf16
            && session
                .state
                .v_format()
                .ensure_same_storage(&stream.v_format)
                .is_ok(),
        context: session.state.belongs_to(stream.context)
            && stream.arena.belongs_to(stream.context)
            && stream._weights.belongs_to(stream.context),
        cursor: !session.cursor.is_poisoned()
            && session.cursor.capacity() == stream.rope.positions
            && session
                .cursor
                .past()
                .checked_add(rows)
                .is_some_and(|end| end <= session.cursor.capacity()),
        live_recurrence: !prefill.is_chunked()
            && !prefill.is_ninfer()
            && k.gdn_decode_schedule.uses_ninfer(rows, 128)
            && k.gdn_recurrent_ninfer.is_some(),
        preparation: k.gdn_fusion_schedule().is_ninfer()
            && !gdn_fusion_schedule::verify_rows(2)?
            && k.gdn_gating_schedule.applies(s, 2)
            && k.gdn_gating_ninfer.is_some()
            && stream.slots.gdn_gating.is_some(),
        projection: k.verify.schedule().is_ninfer() && !k.fp8_quantize_schedule.reuses_inputs(),
        gated_norm: k.gated_norm_prefill_schedule.admits(rows, 128)
            && k.gated_norm_prefill.is_some(),
        weights: w.f32_params
            && [
                projection_dims(&w.qkv),
                projection_dims(&w.z),
                projection_dims(&w.out),
            ] == [(5120, 10240), (5120, 6144), (6144, 5120)]
            && [&w.qkv, &w.z, &w.out]
                .iter()
                .all(|p| matches!(p.arithmetic, Arithmetic::Fp8)),
        alignment: aligned(
            &[
                stream.slots.hidden,
                w.norm,
                w.a,
                w.b,
                g.norm.out,
                g.q,
                g.k,
                recurrent,
            ],
            16,
        ) && aligned(&[w.qkv.weight, w.z.weight, w.out.weight], 8)
            && aligned(&[w.a_log, w.dt_bias, g.gates[2]], 4)
            && aligned(
                &[
                    w.qkv.scale,
                    w.z.scale,
                    w.out.scale,
                    w.conv,
                    history,
                    g.conv[1],
                    g.z.values,
                    g.gates[0],
                ],
                2,
            ),
    }
    .check()?;
    for (pointer, bytes) in [
        (g.k, rows * 8192),
        (g.q, rows * 8192),
        (g.conv[1], rows * 20480),
        (g.gates[0], rows * 96),
        (g.gates[2], rows * 192),
    ] {
        super::operands::range(stream.arena.pointer(), stream.arena.len(), pointer, bytes)?;
    }
    Ok(())
}
