//! Per-section enqueue sequences, in the exact order of the legacy forward and
//! of the arena template in `program.rs`.

use super::{
    ab_schedule::PairedAb,
    gdn_chunked, gdn_chunked_ninfer, gdn_gating_ninfer, gdn_record,
    graph_position::past_argument,
    kv_fp8::{KvFp8, direct::Direct},
    ops::{Args, EPSILON, Enqueue, to_u32},
    program::{AttentionSlots, NormSlots, SELECTION_BYTES, Shapes, Slots, VERIFY_ROWS},
    split_attention::SplitAttention,
    staged_attention::StagedAttention,
    weights::{AttentionWeights, GdnWeights, MlpWeights, ModelWeights},
};
use crate::kernels::cuda::resident_state::ResidentState;
use crate::kernels::gdn_decode_schedule;
use anyhow::{Context as _, Result};

/// Per-forward position data. RoPE addresses already point at row `past`.
pub(super) struct Step {
    pub(super) rows: usize,
    pub(super) past: usize,
    pub(super) capacity: usize,
    pub(super) cos: u64,
    pub(super) sin: u64,
}

/// Explicit multi-launch attention schedules, mutually exclusive by profile.
pub(super) struct AttentionSchedules<'a, 'm, 'ctx> {
    pub(super) split: Option<&'a SplitAttention<'m, 'ctx>>,
    pub(super) staged: Option<&'a StagedAttention<'m, 'ctx>>,
    pub(super) kv_fp8: Option<&'a KvFp8<'ctx>>,
    pub(super) kv_direct: Option<&'a Direct<'m, 'ctx>>,
    pub(super) prompt: Option<&'a super::prompt_attention::PromptAttention<'m, 'ctx>>,
    /// `MESH_SPECIALIZE_KV_V_FP16=on`: the guarded FP16-V append replaces the BF16 append.
    pub(super) vf16: Option<&'a super::vf16::Vf16<'m, 'ctx>>,
}

/// Embedding gather plus first norm; the residual output becomes `hidden`.
pub(super) fn entry(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &ModelWeights,
    s: &Slots,
    shapes: &Shapes,
    rows: usize,
) -> Result<()> {
    let outputs = NormSlots {
        copy: s.hidden,
        out: s.entry[0],
        raw: s.entry[1],
    };
    let (table, ids) = if let Some(scale) = w.embedding_scale {
        let args = Args::new()
            .ptrs(&[w.embedding_table, scale, s.tokens, s.hidden])
            .u32(to_u32(shapes.hidden)?);
        e.launch(
            &e.kernels.fp8_embedding_gather,
            [to_u32(rows)?, 1, 1],
            [256, 1, 1],
            args,
        )?;
        // The first block reads hidden, which already contains the rounded BF16 rows.
        // Neither of the entry norm's other two outputs is consumed.
        if !e.prefill && rows <= VERIFY_ROWS && crate::kernels::mtp_ops::decode_bookkeeping()? {
            return Ok(());
        }
        // Identity IDs make table==residual safe: each thread rewrites its own
        // already-rounded BF16 source bits. No cross-row or normalized-output alias.
        // hidden/tokens/row_ids are whole-forward slots, so no planner reuse occurs.
        (s.hidden, s.row_ids)
    } else {
        (w.embedding_table, s.tokens)
    };
    e.embedding_norm_entry([table, ids, w.first_norm], &outputs, rows, shapes.hidden)
}

/// GDN input norm plus the QKV/Z projections (or the fused rows=1 conv projection).
/// Returns whether the fused conv projection ran.
fn gdn_input_projections(
    e: &Enqueue<'_, '_, '_, '_>,
    (w, s): (&GdnWeights, &Slots),
    (h, rows): (usize, usize),
    history: u64,
    (ninfer, fused_gating): (bool, bool),
) -> Result<bool> {
    let g = &s.gdn;
    let norm = [s.hidden, s.row_ids, w.norm];
    let normalized = if ninfer {
        None
    } else {
        Some(e.norm_projection_input(norm, &g.norm, [rows, h], (&w.qkv, &g.qkv), true)?)
    };
    if ninfer && !fused_gating {
        e.embedding_norm(norm, &g.norm, rows, h)?;
    }
    if e.gdn_input_projections(w, g, rows)? {
        return Ok(false);
    }
    let fused_conv = ninfer && rows == 1 && e.gdn_conv_projection(w, g, history)?;
    if !fused_conv {
        let first = match normalized {
            Some(first) => first,
            None => e.prepare_projection_input(&w.qkv, g.norm.out, &g.qkv, rows)?,
        };
        let fused_quant = e.fused_quant_admits(rows, h)?;
        let shared_fp8 =
            first.filter(|_| fused_quant || e.kernels.fp8_quantize_schedule.reuses_inputs());
        let pair = [(&w.qkv, &g.qkv), (&w.z, &g.z)];
        if !e.verify_fiverow(&pair, g.norm.out, rows)?
            && !e.verify_fp8_pair(pair, g.norm.out, rows)?
            && !e.fp8_prefill_pair(pair, g.norm.out, rows, first)?
        {
            // The GDN norm always keeps its BF16 rows (`keep_bf16`), so sliced-K may read them
            // even when fused quantization also handed in codes.
            if !e.fp8_prefill_sliced(&w.qkv, g.norm.out, &g.qkv, rows)? {
                e.projection_with_input(&w.qkv, g.norm.out, &g.qkv, rows, first)?;
            }
            if !e.fp8_prefill_sliced(&w.z, g.norm.out, &g.z, rows)? {
                e.projection_with_input(&w.z, g.norm.out, &g.z, rows, shared_fp8)?;
            }
        }
    }
    Ok(fused_conv)
}

/// Mirror of `resident_gdn::Layer::execute` without MLP, observers or recording.
pub(super) fn gdn(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &GdnWeights,
    s: &Slots,
    shapes: &Shapes,
    state: &ResidentState<'_>,
    rows: usize,
    paired_ab: Option<&PairedAb<'_, '_>>,
) -> Result<()> {
    let g = &s.gdn;
    let k = e.kernels;
    let (h, qkv, inner) = (shapes.hidden, shapes.gdn_qkv(), shapes.gdn_inner());
    let (kh, vh, width) = (
        shapes.gdn_key_heads,
        shapes.gdn_value_heads,
        shapes.gdn_head_width,
    );
    let history = state.pointer(&w.history, qkv * 6)?;
    let recurrent = state.pointer(&w.recurrent, vh * width * width * 4)?;
    let rows_u32 = to_u32(rows)?;
    let prefill = k.gdn_prefill_schedule.select(rows);
    let live_ninfer = !prefill.is_chunked()
        && !prefill.is_ninfer()
        && k.gdn_decode_schedule.uses_ninfer(rows, width);
    let record = e
        .record
        .map(|(record, ordinal)| (record, ordinal, record.mode(live_ninfer)));
    let v2 = record.filter(|&(record, _, mode)| record.v2_applies(mode, rows));
    if let Some((record, ordinal, mode)) = record.filter(|_| v2.is_none()) {
        record.save_pre(e, ordinal, [history, recurrent], mode)?;
    }
    let ninfer = k.gdn_fusion_schedule().is_ninfer()
        && (rows == 1 || super::gdn_fusion_schedule::verify_rows(rows)?);
    let fused_gating = ninfer && e.gdn_norm_gating(w, s, shapes, rows)?;
    let fused_conv = gdn_input_projections(e, (w, s), (h, rows), history, (ninfer, fused_gating))?;
    gdn_record::GdnRecord::recovery_projected(e, (g.qkv.values, rows, fused_conv))?;
    let ninfer_gating = !fused_gating
        && w.f32_params
        && s.gdn_gating.is_some()
        && k.gdn_gating_schedule.applies(shapes, rows);
    match (
        fused_gating || ninfer_gating,
        paired_ab.filter(|_| rows == 1),
    ) {
        (true, _) => {}
        (false, Some(paired)) => paired.enqueue(
            e,
            [g.norm.out, w.a, w.b, g.a[0], g.b[0], g.a[1], g.b[1]],
            rows,
        )?,
        (false, None) => {
            e.bf16_linear([g.norm.out, w.a], g.a, rows, [vh, h])?;
            e.bf16_linear([g.norm.out, w.b], g.b, rows, [vh, h])?;
        }
    }
    let prefill_conv = !fused_conv
        && v2.is_none()
        && e.conv_prefill(
            [g.qkv.values, w.conv, history, g.conv[0], g.conv[1]],
            rows,
            qkv,
        )?;
    if let Some((record, ordinal, mode)) = v2 {
        record.conv_for_forward(e, w, g, (ordinal, mode), history, rows)?;
    } else if e.canonical_gdn_input(rows) {
        e.canonical_conv(
            [
                g.qkv.raw,
                w.conv,
                history,
                g.conv[0],
                g.qkv.values,
                g.conv[1],
            ],
            rows,
            qkv,
            record.is_some(),
        )?;
    } else if prefill_conv {
        e.copy(history, g.conv[0], qkv * 6)?;
    } else if !fused_conv {
        let conv = Args::new()
            .ptrs(&[g.qkv.values, w.conv, history])
            .ptrs(&g.conv)
            .u32(rows_u32)
            .u32(to_u32(qkv)?);
        e.launch(
            &k.causal_conv4,
            [to_u32((rows * qkv).div_ceil(256))?, 1, 1],
            [256, 1, 1],
            conv,
        )?;
        e.copy(history, g.conv[0], qkv * 6)?;
    }
    let dims = |args: Args| {
        Ok::<_, anyhow::Error>(
            args.u32(rows_u32)
                .u32(to_u32(kh)?)
                .u32(to_u32(vh)?)
                .u32(to_u32(width)?),
        )
    };
    let small = e.small().filter(|_| matches!(width, 128 | 256));
    let fused_prepare = prefill.is_ninfer()
        && record.is_none()
        && k.gdn_chunked_ninfer
            .as_ref()
            .is_some_and(gdn_chunked_ninfer::Kernels::fused);
    if !fused_prepare {
        e.launch(
            small.map_or(&k.gdn_qk_norm, |k| &k.gdn),
            [
                to_u32(if small.is_some() {
                    (rows * kh).div_ceil(8)
                } else {
                    rows * kh
                })?,
                1,
                1,
            ],
            [256, 1, 1],
            dims(Args::new().ptrs(&[g.conv[1], g.q, g.k]))?,
        )?;
    }
    if ninfer_gating {
        gdn_gating_ninfer::enqueue(e, s, [w.a, w.b, w.a_log, w.dt_bias], w.f32_params, rows)?;
    } else if !fused_gating {
        let gates = Args::new()
            .ptrs(&[g.a[0], g.b[0], w.a_log, w.dt_bias])
            .ptrs(&g.gates)
            .u32(rows_u32)
            .u32(to_u32(vh)?);
        e.launch(
            if w.f32_params {
                &k.gdn_gates_f32_params
            } else {
                &k.gdn_gates
            },
            [to_u32((rows * vh).div_ceil(256))?, 1, 1],
            [256, 1, 1],
            gates,
        )?;
    }
    if let Some((record, ordinal, mode)) = record.filter(|_| v2.is_none()) {
        record.record_layer(e, (ordinal, mode), g, rows)?;
    }
    if prefill.is_chunked() {
        let io = gdn_chunked::Io {
            slots: s,
            state: recurrent,
            rows,
        };
        gdn_chunked::enqueue(e, shapes, &io)?;
    } else if prefill.is_ninfer() {
        let io = gdn_chunked_ninfer::Io {
            slots: s,
            state: recurrent,
            rows,
            fused_prepare,
        };
        gdn_chunked_ninfer::enqueue(e, shapes, &io)?;
    } else {
        let recurrence = Args::new()
            .ptrs(&[g.q, g.k, g.conv[1], g.gates[0], g.gates[2]])
            .ptr(recurrent)
            .ptrs(&g.recurrent);
        if live_ninfer {
            let tiles = to_u32(width / gdn_decode_schedule::NINFER_BLOCK_DV)?;
            let shape = [[to_u32(vh)?, 1, tiles], gdn_decode_schedule::NINFER_BLOCK];
            match record {
                Some((record, ordinal, gdn_record::Mode::Fused)) if v2.is_some() => {
                    let target = (shape, state, w.recurrent.as_str());
                    record.launch_fused_v2(e, ordinal, dims(recurrence)?, target)?;
                }
                Some((record, ordinal, gdn_record::Mode::Fused)) => {
                    record.launch_fused(e, ordinal, dims(recurrence)?, shape)?;
                }
                Some((_, _, gdn_record::Mode::Scratch)) | None => {
                    let ninfer = k
                        .gdn_recurrent_ninfer
                        .as_ref()
                        .context("gdn_recurrent_ninfer handle was not resolved")?;
                    e.launch(ninfer, shape[0], shape[1], dims(recurrence)?)?;
                }
            }
        } else {
            e.launch(
                &k.gdn_recurrent,
                [to_u32(vh)?, 1, 1],
                [to_u32(width)?, 1, 1],
                dims(recurrence)?,
            )?;
        }
    }
    gdn_gated_output(e, w, s, shapes, rows)?;
    if e.gdn_output_add(&w.out, g.gated[0], [s.hidden, s.post_sum], rows)?
        || e.fp8_linear_add(&w.out, g.gated[0], [s.hidden, s.post_sum], rows)?
    {
        return e.post_norm(s, [w.post_norm, g.post_raw], rows, h);
    }
    e.projection(&w.out, g.gated[0], &g.out, rows)?;
    debug_assert_eq!(inner, w.out.width);
    e.residual_norm(
        [s.hidden, g.out.values, w.post_norm],
        [s.post_sum, s.post_x, g.post_raw],
        rows,
        h,
    )
}

fn gdn_gated_output(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &GdnWeights,
    s: &Slots,
    shapes: &Shapes,
    rows: usize,
) -> Result<()> {
    let g = &s.gdn;
    let groups = to_u32(rows * shapes.gdn_value_heads)?;
    let gated = Args::new()
        .ptrs(&[g.recurrent[0], g.z.values, w.gated_norm])
        .ptrs(&g.gated)
        .u32(groups)
        .u32(to_u32(shapes.gdn_head_width)?)
        .f32(EPSILON);
    if !e.gated_norm_prefill(
        [g.recurrent[0], g.z.values, w.gated_norm, g.gated[0]],
        [rows, rows * shapes.gdn_value_heads, shapes.gdn_head_width],
        EPSILON,
    )? {
        e.launch(
            &e.kernels.gdn_gated_rms_norm,
            [groups, 1, 1],
            [256, 1, 1],
            gated,
        )?;
    }
    Ok(())
}

/// Mirror of `resident_attention::Layer::forward_observed` without MLP or observers.
pub(super) fn attention(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &AttentionWeights,
    s: &Slots,
    shapes: &Shapes,
    state: &ResidentState<'_>,
    step: &Step,
    schedules: AttentionSchedules<'_, '_, '_>,
) -> Result<()> {
    let a = &s.attention;
    let k = e.kernels;
    let rows = step.rows;
    let (h, qh, kvh, aw) = (
        shapes.hidden,
        shapes.query_heads,
        shapes.kv_heads,
        shapes.attention_width,
    );
    anyhow::ensure!(
        schedules.staged.is_none() || e.position.is_none(),
        "staged-fp64 attention has no qualified graph position variant"
    );
    let staged = schedules.staged.filter(|_| rows == 1);
    if let Some(staged) = staged {
        staged.plan(step)?;
    }
    let unrolled = k.causal_attention_unrolled.as_ref();
    anyhow::ensure!(
        unrolled.is_none() || e.position.is_none(),
        "unrolled-fp64 attention has no qualified graph position variant"
    );
    let warp = k.causal_attention_warp.as_ref().filter(|_| rows == 1);
    if warp.is_some() {
        anyhow::ensure!(
            e.position.is_none(),
            "warp-fp64 attention has no qualified graph position variant"
        );
        crate::kernels::attention_warp_plan::validate([
            to_u32(rows)?,
            to_u32(qh)?,
            to_u32(kvh)?,
            to_u32(aw)?,
            to_u32(step.past)?,
            to_u32(step.capacity)?,
        ])?;
    }
    let direct = schedules.kv_direct.filter(|d| d.admits(rows));
    let prompt_direct = schedules.prompt.filter(|p| p.fp8_direct(rows));
    anyhow::ensure!(
        schedules.kv_fp8.is_none() || e.position.is_none() || direct.is_some(),
        "FP8 KV graph replay requires the direct path (MESH_SPECIALIZE_KV_FP8_DIRECT=on, 1..=8 rows)"
    );
    let kv_fp8 = schedules
        .kv_fp8
        .map(|kv| kv.bind(state, w, step))
        .transpose()?;
    let (key_state, value_state) = if let Some(binding) = &kv_fp8 {
        (binding.key_scratch(), binding.value_scratch())
    } else {
        let cache_bytes = step.capacity * kvh * aw * 2;
        (
            state.pointer(&w.key_state, cache_bytes)?,
            state.pointer(&w.value_state, cache_bytes)?,
        )
    };
    let norm = [s.hidden, s.row_ids, w.norm];
    // Only the fused norm/quantize path may omit the BF16 plane, and only when every
    // consumer reads the shared FP8 codes instead (all-FP8 Q/K/V at prefill rows).
    let retained_for_sliced = super::attention_projections::retain_for_sliced(e, w, a, rows)?;
    let keep = retained_for_sliced
        || ![&w.q, &w.k, &w.v]
            .iter()
            .all(|p| matches!(p.arithmetic, super::weights::Arithmetic::Fp8));
    let first = e.norm_projection_input(norm, &a.norm, [rows, h], (&w.q, &a.q), keep)?;
    super::attention_projections::enqueue(e, w, a, rows, first, retained_for_sliced)?;
    prepare_qk(e, (w, a), (shapes, step))?;
    let (past, capacity) = (to_u32(step.past)?, to_u32(step.capacity)?);
    let kv = [a.k_prepared[0], a.v.values, key_state, value_state];
    let append = Args::new()
        .ptrs(&kv)
        .u32(to_u32(rows)?)
        .u32(to_u32(kvh)?)
        .u32(to_u32(aw)?);
    let append = past_argument(append, e.position.map(|p| p.past), past).u32(capacity);
    let direct = direct.zip(kv_fp8.as_ref());
    if let Some(vf16) = schedules.vf16 {
        vf16.append(e, kv, [rows, kvh, aw], step)?;
    } else if let Some((direct, binding)) = direct {
        direct.append(e, binding, [a.k_prepared[0], a.v.values], step)?;
    } else if !e.kv_fp8_fused_encode(
        kv_fp8.as_ref().filter(|_| prompt_direct.is_some()),
        [a.k_prepared[0], a.v.values],
        step,
    )? {
        e.launch(
            e.position.map_or(&k.attention_kv_append, |p| &p.append),
            [to_u32((rows * kvh * aw).div_ceil(256))?, 1, 1],
            [256, 1, 1],
            append,
        )?;
        if let Some(binding) = &kv_fp8 {
            e.kv_fp8_store(binding, step, prompt_direct.is_some())?;
        }
    }
    if let Some((direct, binding)) = direct {
        direct.attend(
            e,
            binding,
            [a.q_prepared[0], a.output[0], a.output[1]],
            step,
        )?;
    } else if let Some((prompt, binding)) = prompt_direct.zip(kv_fp8.as_ref()) {
        prompt.enqueue_fp8(
            e,
            binding,
            [a.q_prepared[0], a.output[0], a.output[1]],
            step,
        )?;
    } else if let Some(staged) = staged {
        staged.enqueue(
            e,
            [
                a.q_prepared[0],
                key_state,
                value_state,
                a.output[0],
                a.output[1],
            ],
            step,
        )?;
    } else if let Some(split) = schedules.split.filter(|_| rows <= 8) {
        split.enqueue(
            e,
            [
                a.q_prepared[0],
                key_state,
                value_state,
                a.output[0],
                a.output[1],
            ],
            step,
        )?;
    } else if let Some(prompt) = schedules.prompt.filter(|p| p.admits(rows)) {
        prompt.enqueue(
            e,
            [
                a.q_prepared[0],
                key_state,
                value_state,
                a.output[0],
                a.output[1],
            ],
            step,
        )?;
    } else {
        // UnrolledFp64 retains the control geometry for every row count.
        let scale = 1.0_f32 / (aw as f32).sqrt();
        let attend = Args::new()
            .ptrs(&[a.q_prepared[0], key_state, value_state])
            .ptrs(&a.output)
            .u32(to_u32(rows)?)
            .u32(to_u32(qh)?)
            .u32(to_u32(kvh)?)
            .u32(to_u32(aw)?);
        let attend = past_argument(attend, e.position.map(|p| p.past), past)
            .u32(capacity)
            .f32(scale);
        let (function, grid, block) = if let Some(warp) = warp {
            (
                warp,
                crate::kernels::attention_warp_plan::GRID,
                crate::kernels::attention_warp_plan::BLOCK,
            )
        } else {
            (
                unrolled
                    .unwrap_or_else(|| e.position.map_or(&k.causal_attention, |p| &p.attention)),
                [to_u32(rows * qh)?, 1, 1],
                [256, 1, 1],
            )
        };
        e.launch(function, grid, block, attend)?;
    }
    let count = to_u32(rows * shapes.query_width())?;
    let gate = Args::new()
        .ptrs(&[a.output[0], a.q_prepared[3]])
        .ptrs(&a.gated)
        .u32(count);
    if !e.fused_gate(
        [a.output[0], a.q_prepared[3], a.gated[0]],
        usize::try_from(count)?,
    )? {
        e.launch(
            &k.attention_gate,
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            gate,
        )?;
    }
    if e.verify_attention_add(&w.out, a.gated[0], [s.hidden, s.post_sum], rows)?
        || e.fp8_linear_add(&w.out, a.gated[0], [s.hidden, s.post_sum], rows)?
    {
        return e.post_norm(s, [w.post_norm, a.post_raw], rows, h);
    }
    e.projection(&w.out, a.gated[0], &a.out, rows)?;
    e.residual_norm(
        [s.hidden, a.out.values, w.post_norm],
        [s.post_sum, s.post_x, a.post_raw],
        rows,
        h,
    )
}

/// Q/K normalization and RoPE, shared by every attention cache representation.
fn prepare_qk(
    e: &Enqueue<'_, '_, '_, '_>,
    (w, a): (&AttentionWeights, &AttentionSlots),
    (shapes, step): (&Shapes, &Step),
) -> Result<()> {
    if e.fused_prepare((w, a), (shapes, step))? {
        return Ok(());
    }
    for (input, weight, outputs, heads, with_gate) in [
        (a.q.values, w.q_norm, a.q_prepared, shapes.query_heads, 1),
        (a.k.values, w.k_norm, a.k_prepared, shapes.kv_heads, 0),
    ] {
        let prepare = Args::new()
            .ptrs(&[input, weight, step.cos, step.sin])
            .ptrs(&outputs)
            .u32(to_u32(step.rows)?)
            .u32(to_u32(heads)?)
            .u32(to_u32(shapes.attention_width)?)
            .u32(to_u32(shapes.rotary_dim)?)
            .u32(with_gate)
            .f32(EPSILON);
        let (function, prepare) = match e.position {
            Some(position) => (&position.prepare, prepare.ptr(position.past)),
            None => (&e.kernels.attention_qk_prepare, prepare),
        };
        e.launch(
            function,
            [to_u32(step.rows * heads)?, 1, 1],
            [256, 1, 1],
            prepare,
        )?;
    }
    Ok(())
}

/// Mirror of `resident_mlp::Mlp::run` followed by the block's residual add.
pub(super) fn mlp(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &MlpWeights,
    s: &Slots,
    shapes: &Shapes,
    rows: usize,
) -> Result<()> {
    let m = if w.nvfp4 { &s.mlp_nvfp4 } else { &s.mlp_fp8 };
    let fused = w.nvfp4
        && (e.nvfp4_swiglu_a16(w, s.post_x, m, rows)?
            || e.nvfp4_swiglu_verify(w, s.post_x, m, rows)?
            || e.nvfp4_swiglu_prefill(w, s.post_x, m, rows)?);
    if !w.nvfp4
        && (e.verify_fp8_swiglu(w, s.post_x, m, rows)?
            || e.fp8_swiglu_prefill(w, s.post_x, m, rows)?)
    {
        if e.fp8_linear_add(&w.down, m.activation[0], [s.post_sum, s.hidden], rows)? {
            return Ok(());
        }
        e.projection(&w.down, m.activation[0], &m.down, rows)?;
        return e.residual_add_or_defer(s, m.down.values, rows, shapes.hidden);
    }
    if fused {
        if !e.canonical
            && e.verify_down_add(&w.down, m.activation[0], [s.post_sum, s.hidden], rows)?
        {
            return Ok(());
        }
        if e.nvfp4_linear_add_decode(&w.down, m.activation[0], [s.post_sum, s.hidden], rows)? {
            return Ok(());
        }
        if e.nvfp4_linear_add_prefill(
            &w.down,
            m.activation[0],
            &m.down,
            [s.post_sum, s.hidden],
            rows,
        )? {
            return Ok(());
        }
        e.projection(&w.down, m.activation[0], &m.down, rows)?;
        return e.residual_add(s.post_sum, m.down.values, s.hidden, rows * shapes.hidden);
    }
    anyhow::ensure!(
        !e.fquant_ready.get(),
        "fused prefill quantize omitted post.x but no fused SwiGLU consumed its codes"
    );
    let shared_fp8 = e.prepare_projection_input(&w.gate, s.post_x, &m.gate, rows)?;
    let pair = [(&w.gate, &m.gate), (&w.up, &m.up)];
    if !e.verify_fp8_pair(pair, s.post_x, rows)?
        && !e.fp8_prefill_pair(pair, s.post_x, rows, shared_fp8)?
        && !e.fp8_a16_pair(pair, s.post_x, rows)?
    {
        e.projection_with_input(&w.gate, s.post_x, &m.gate, rows, shared_fp8)?;
        e.projection_with_input(&w.up, s.post_x, &m.up, rows, shared_fp8)?;
    }
    // H-1 plans the SiLU side planes only for forwards no fused SwiGLU covers.
    anyhow::ensure!(
        rows * shapes.intermediate * 4 <= m.silu_bytes,
        "unfused SwiGLU at {rows} rows exceeds the planned activation planes"
    );
    e.silu_product(
        m.gate.values,
        m.up.values,
        m.activation,
        rows * shapes.intermediate,
    )?;
    if e.fp8_linear_add(&w.down, m.activation[0], [s.post_sum, s.hidden], rows)? {
        return Ok(());
    }
    e.projection(&w.down, m.activation[0], &m.down, rows)?;
    if w.nvfp4 {
        return e.residual_add(s.post_sum, m.down.values, s.hidden, rows * shapes.hidden);
    }
    e.residual_add_or_defer(s, m.down.values, rows, shapes.hidden)
}

/// Final norm of the last row (gathered through the persistent row-ID table,
/// replacing the legacy one-row device copy), FP8 head, and device greedy.
pub(super) fn head(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &ModelWeights,
    s: &Slots,
    shapes: &Shapes,
    rows: usize,
) -> Result<()> {
    head_row(e, w, s, shapes, [rows - 1, 0])
}

/// Verify head, record `r` at `result + 16 * r`. Under the `batched` head
/// schedule every row is normed in one launch, projected by one
/// `fp8_a16_head_mma_rows` launch into row `r` of `head.values`, then
/// selected with one tile grid and one finish grid for all rows. The opt-out
/// selects each row separately; an unbatched head runs each decode head in turn.
pub(super) fn head_rows(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &ModelWeights,
    s: &Slots,
    shapes: &Shapes,
    rows: usize,
) -> Result<()> {
    anyhow::ensure!(
        (1..=VERIFY_ROWS).contains(&rows),
        "verify head rows must be in 1..={VERIFY_ROWS}"
    );
    if !e.kernels.head_batched() {
        return (0..rows).try_for_each(|row| head_row(e, w, s, shapes, [row, row]));
    }
    e.embedding_norm(
        [s.hidden, s.row_ids, w.final_norm],
        &s.head_norm,
        rows,
        shapes.hidden,
    )?;
    e.head_projection(&w.head, s.head_norm.out, &s.head, rows)?;
    if rows > 1
        && let Some(kernels) = &e.kernels.greedy_rows
    {
        return e.greedy(
            [&kernels[0], &kernels[1]],
            [s.head.values, s.partials, s.result],
            [shapes.vocabulary, rows],
        );
    }
    (0..rows).try_for_each(|row| {
        let values = offset(s.head.values, row, shapes.vocabulary * 2)?;
        let result = offset(s.result, row, SELECTION_BYTES)?;
        e.greedy(
            [&e.kernels.greedy_tiles, &e.kernels.greedy_finish],
            [values, s.partials, result],
            [shapes.vocabulary, 1],
        )
    })
}

fn offset(base: u64, index: usize, bytes: usize) -> Result<u64> {
    index
        .checked_mul(bytes)
        .and_then(|delta| u64::try_from(delta).ok())
        .and_then(|delta| base.checked_add(delta))
        .context("head slot address overflow")
}

/// One `[hidden row, result record]` head: norm, projection, device greedy.
pub(super) fn head_row(
    e: &Enqueue<'_, '_, '_, '_>,
    w: &ModelWeights,
    s: &Slots,
    shapes: &Shapes,
    [row, record]: [usize; 2],
) -> Result<()> {
    let row_id = offset(s.row_ids, row, 4)?;
    let result = offset(s.result, record, SELECTION_BYTES)?;
    e.embedding_norm(
        [s.hidden, row_id, w.final_norm],
        &s.head_norm,
        1,
        shapes.hidden,
    )?;
    e.head_projection(&w.head, s.head_norm.out, &s.head, 1)?;
    e.greedy(
        [&e.kernels.greedy_tiles, &e.kernels.greedy_finish],
        [s.head.values, s.partials, result],
        [shapes.vocabulary, 1],
    )
}
