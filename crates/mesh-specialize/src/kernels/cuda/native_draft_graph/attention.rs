//! Native split-decode attention with device positions and unchanged arithmetic.
use super::program::{
    Arg::{Float as F, Pointer as P, Word as W},
    Program,
};
use crate::kernels::kv_v_format::{CacheAccess, Reader, Writer};
use crate::kernels::{
    attention_v2_plan::Plan,
    cuda::{
        driver::Context, resident_native_mtp_forward::GraphBindings, resident_state::ResidentState,
    },
};
use anyhow::Result;

use crate::kernels::{
    kv_dtype::{grouped, grouped_warp},
    mtp_draft_fp8_kv as layout,
};

pub(super) fn build<'ctx>(
    p: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    b: &GraphBindings<'_, '_>,
    state: &ResidentState<'_>,
) -> Result<()> {
    let views = b.native.views();
    let qkv = p.allocate(ctx, "qkv", 14_336 * 2)?;
    let binding = b.native.q8(&views.query_gate)?;
    p.bind(
        "native_mtp_q8_projection_qkv_c4",
        [896, 1, 1],
        256,
        vec![
            P(binding.codes_pointer()?),
            P(binding.scale_bits_pointer()?),
            P(p.pointer("input_norm")?),
            P(qkv),
            W(1),
        ],
    )?;
    let query_gate = p.allocate(ctx, "query_gate", 12_288 * 2)?;
    let key = p.allocate(ctx, "key", 1024 * 2)?;
    let value = p.allocate(ctx, "value", 1024 * 2)?;
    if super::packed_small_ops() {
        p.bind(
            "mtp_small_split",
            [7, 1, 1],
            256,
            vec![P(qkv), P(query_gate), P(key), P(value)],
        )?;
    } else {
        split_scalar(p, qkv, query_gate, key, value)?;
    }
    prepare(p, ctx, b, query_gate, true)?;
    prepare(p, ctx, b, key, false)?;
    core(p, ctx, b.capacity, state)
}

fn split_scalar(
    p: &mut Program<'_, '_>,
    qkv: u64,
    query_gate: u64,
    key: u64,
    value: u64,
) -> Result<()> {
    p.bind(
        "native_mtp_gather_columns",
        [48, 1, 1],
        256,
        vec![
            P(qkv),
            P(query_gate),
            W(12288),
            W(12288),
            W(14336),
            W(0),
            W(7168),
            W(6144),
        ],
    )?;
    for (output, first) in [(key, 6144), (value, 13312)] {
        p.bind(
            "native_mtp_gather_columns",
            [4, 1, 1],
            256,
            vec![
                P(qkv),
                P(output),
                W(1024),
                W(1024),
                W(14336),
                W(first),
                W(0),
                W(1024),
            ],
        )?;
    }
    Ok(())
}

fn prepare<'ctx>(
    p: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    b: &GraphBindings<'_, '_>,
    input: u64,
    query: bool,
) -> Result<()> {
    let (heads, names, view) = if query {
        (
            24,
            ["query", "query_normalized", "query_raw", "gate"],
            &b.native.views().norms.query,
        )
    } else {
        (
            4,
            ["prepared_key", "key_normalized", "key_raw", "key_gate"],
            &b.native.views().norms.key,
        )
    };
    let bytes = usize::try_from(heads)? * 256 * 2;
    let output = p.allocate(ctx, names[0], bytes)?;
    let normalized = p.allocate(ctx, names[1], bytes)?;
    let raw = p.allocate(ctx, names[2], bytes * 2)?;
    let gate = p.allocate(ctx, names[3], bytes)?;
    p.bind(
        "attention_qk_prepare_position",
        [heads, 1, 1],
        256,
        vec![
            P(input),
            P(b.native.norm(view)?.pointer()?),
            P(b.cos.pointer()),
            P(b.sin.pointer()),
            P(output),
            P(normalized),
            P(raw),
            P(gate),
            W(1),
            W(heads),
            W(256),
            W(64),
            W(u32::from(query)),
            F(1e-6),
            P(p.pointer("past")?),
        ],
    )
}

fn core_fp8<'ctx>(
    p: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    capacity: usize,
    state: &ResidentState<'_>,
    plan: &Plan,
) -> Result<()> {
    let planes = super::super::resident_attention_draft_fp8::planes(state, capacity, 4, 256)?;
    let capacity = u32::try_from(capacity)?;
    let past = p.pointer("past")?;
    let [kc, vc] = planes.codes;
    let [ks, vs] = planes.scales;
    let [kt, vt] = planes.status;
    p.bind(
        grouped::APPEND[1],
        [8, 1, 1],
        grouped::APPEND_THREADS,
        vec![
            P(p.pointer("prepared_key")?),
            P(p.pointer("value")?),
            P(kc),
            P(vc),
            P(ks),
            P(vs),
            P(kt),
            P(vt),
            W(1),
            W(4),
            P(past),
            W(capacity),
        ],
    )?;
    let workspace = p.allocate(ctx, "split", plan.workspace_bytes)?;
    let slots = u32::try_from(plan.split_slots)?;
    let existing = grouped::KERNELS[grouped::kernel_index(1, true)];
    p.bind_shared(
        grouped_warp::entry(grouped_warp::selected()?, 1, true, existing),
        (
            plan.partial_grid,
            grouped::THREADS,
            grouped::shared_bytes(1),
        ),
        vec![
            P(p.pointer("query")?),
            P(kc),
            P(vc),
            P(ks),
            P(vs),
            P(workspace),
            P(past),
            W(1),
            W(24),
            W(4),
            W(256),
            W(capacity),
            W(slots),
            F(0.0625),
        ],
    )?;
    finish(p, ctx, plan, workspace)
}

fn finish<'ctx>(
    p: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    plan: &Plan,
    workspace: u64,
) -> Result<()> {
    let slots = u32::try_from(plan.split_slots)?;
    let output = p.allocate(ctx, "attended", 6144 * 2)?;
    let raw = p.allocate(ctx, "attention_raw", 6144 * 4)?;
    // `MESH_SPECIALIZE_ATTENTION_REDUCE` (default v2, bit-identical to v1; prefill-wave2 FP8 section).
    p.bind(
        crate::kernels::candidate_checks::attention_split_reduce::kernel()?,
        plan.reduce_grid,
        256,
        vec![P(workspace), P(output), P(raw), W(1), W(slots)],
    )?;
    let gated = p.allocate(ctx, "gated", 6144 * 2)?;
    p.bind(
        "native_mtp_attention_gate",
        [24, 1, 1],
        256,
        vec![P(output), P(p.pointer("gate")?), P(gated), W(6144)],
    )
}

fn core<'ctx>(
    p: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    capacity: usize,
    state: &ResidentState<'_>,
) -> Result<()> {
    let mut plan = Plan::new(1, 0, capacity, capacity)?;
    if state.layout().region(layout::K_SCALE).is_ok() {
        return core_fp8(p, ctx, capacity, state, &plan);
    }
    // BF16 draft KV only: FP8 returned above. The graph is native MTP with one row.
    let mode = crate::kernels::mtp_ops::attention()?;
    let bf16_v = mode != crate::kernels::mtp_ops::Mode::Off
        && state.cache_entry(CacheAccess::Read(Reader::SplitDecodeBf16Position))?
            == "attention_split_decode_bf16_position";
    let candidate = crate::kernels::mtp_ops::attention_selected(mode, true, bf16_v)?;
    crate::kernels::mtp_ops::record_attention(candidate);
    if candidate {
        plan.split_slots = crate::kernels::verify_attention_mma::slots(capacity);
        plan.partial_grid[1] = u32::try_from(plan.split_slots)?;
        plan.workspace_bytes = 24 * plan.split_slots * 258 * 4;
    }
    let capacity = u32::try_from(capacity)?;
    let bytes = usize::try_from(capacity)? * 1024 * 2;
    let k = state.pointer("mtp.attention.k", bytes)?;
    let v = state.pointer("mtp.attention.v", bytes)?;
    let past = p.pointer("past")?;
    p.bind(
        state.cache_entry(CacheAccess::Write(Writer::AppendBf16Position))?,
        [4, 1, 1],
        256,
        vec![
            P(p.pointer("prepared_key")?),
            P(p.pointer("value")?),
            P(k),
            P(v),
            W(1),
            W(4),
            W(256),
            P(past),
            W(capacity),
        ],
    )?;
    let workspace = p.allocate(ctx, "split", plan.workspace_bytes)?;
    let slots = u32::try_from(plan.split_slots)?;
    p.bind(
        if candidate {
            "attention_split_fine_bf16_mma_position"
        } else {
            state.cache_entry(CacheAccess::Read(Reader::SplitDecodeBf16Position))?
        },
        plan.partial_grid,
        if candidate { 128 } else { 192 },
        vec![
            P(p.pointer("query")?),
            P(k),
            P(v),
            P(workspace),
            P(past),
            W(1),
            W(24),
            W(4),
            W(256),
            W(capacity),
            W(slots),
            F(0.0625),
        ],
    )?;
    let output = p.allocate(ctx, "attended", 6144 * 2)?;
    let raw = p.allocate(ctx, "attention_raw", 6144 * 4)?;
    p.bind(
        crate::kernels::mtp_ops::merge_entry(candidate)?,
        plan.reduce_grid,
        256,
        vec![P(workspace), P(output), P(raw), W(1), W(slots)],
    )?;
    let gated = p.allocate(ctx, "gated", 6144 * 2)?;
    p.bind(
        "native_mtp_attention_gate",
        [24, 1, 1],
        256,
        vec![P(output), P(p.pointer("gate")?), P(gated), W(6144)],
    )
}
