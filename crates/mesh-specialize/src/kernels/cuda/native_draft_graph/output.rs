//! Output projection, MLP and proposal selection, using eager PTX entries.
use super::{
    program::{
        Arg::{Float as F, Pointer as P, Word as W},
        Program,
    },
    stem::norm,
};
use crate::kernels::cuda::{driver::Context, resident_native_mtp_forward::GraphBindings};
use anyhow::Result;

pub(super) fn build<'ctx>(
    p: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    b: &GraphBindings<'_, '_>,
) -> Result<()> {
    let views = b.native.views();
    let projected = p.allocate(ctx, "projected", 5120 * 2)?;
    let binding = b.native.q8(&views.attention_output)?;
    p.bind(
        "native_mtp_q8_projection_attention_output_c4",
        [320, 1, 1],
        256,
        vec![
            P(binding.codes_pointer()?),
            P(binding.scale_bits_pointer()?),
            P(p.pointer("gated")?),
            P(projected),
            W(1),
        ],
    )?;
    let residual = p.allocate(ctx, "post_residual", 5120 * 2)?;
    let normalized = p.allocate(ctx, "post_norm", 5120 * 2)?;
    let control = crate::kernels::mtp_ops::norm_entry(true, 1, 5120, true)?;
    let (norm_entry, raw) = if super::packed_small_ops() && control == "mtp_residual_norm_wide" {
        ("mtp_small_residual_norm", 0)
    } else {
        (control, p.pointer("norm_raw")?)
    };
    p.bind(
        norm_entry,
        [1, 1, 1],
        256,
        vec![
            P(p.pointer("fc")?),
            P(projected),
            P(b.native.norm(&views.norms.post_attention)?.pointer()?),
            P(residual),
            P(normalized),
            P(raw),
            W(5120),
            F(1e-6),
        ],
    )?;
    let gate_up = p.allocate(ctx, "gate_up", 34816 * 2)?;
    let binding = b.native.q8(&views.mlp_gate)?;
    p.bind(
        "native_mtp_q8_projection_mlp_c4",
        [2176, 1, 1],
        128,
        vec![
            P(binding.codes_pointer()?),
            P(binding.scale_bits_pointer()?),
            P(normalized),
            P(gate_up),
            W(1),
        ],
    )?;
    let activated = p.allocate(ctx, "activated", 17408 * 2)?;
    let (kernel, grid, block) = if super::packed_small_ops() {
        ("mtp_small_swiglu", 17, 128)
    } else {
        ("native_mtp_silu_mul_paired", 68, 256)
    };
    p.bind(
        kernel,
        [grid, 1, 1],
        block,
        vec![P(gate_up), P(activated), W(17408), W(17408)],
    )?;
    let down = p.allocate(ctx, "down", 5120 * 2)?;
    let binding = b.native.q8(&views.mlp_down)?;
    p.bind(
        "native_mtp_q8_projection_mlp_down_c4",
        [320, 1, 1],
        256,
        vec![
            P(binding.codes_pointer()?),
            P(binding.scale_bits_pointer()?),
            P(activated),
            P(down),
            W(1),
        ],
    )?;
    let sum = p.allocate(ctx, "sum", 5120 * 2)?;
    let (kernel, grid) = if super::packed_small_ops() {
        ("mtp_small_residual", 3)
    } else {
        ("residual_add_bf16", 20)
    };
    p.bind(
        kernel,
        [grid, 1, 1],
        256,
        vec![P(residual), P(down), P(sum), W(5120)],
    )?;
    norm(
        p,
        sum,
        b.native.identity_row_map().pointer(),
        b.native.norm(&views.norms.final_norm)?.pointer()?,
        [
            p.pointer("norm_residual")?,
            p.pointer("hidden")?,
            p.pointer("norm_raw")?,
        ],
    )?;
    proposal(p, ctx, b)
}

fn proposal<'ctx>(
    p: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    b: &GraphBindings<'_, '_>,
) -> Result<()> {
    let binding = b.native.q4(&b.native.views().proposal_head)?;
    let raw = p.allocate(ctx, "logits_raw", 131072 * 4)?;
    let logits = p.allocate(ctx, "logits", 131072 * 2)?;
    p.bind(
        "native_mtp_q4_head_gemv",
        [32768, 1, 1],
        128,
        vec![
            P(p.pointer("hidden")?),
            P(binding.parent().pointer()?),
            P(b.native.head_row_map(131072)?.pointer()),
            P(raw),
            P(logits),
            W(131072),
            W(5120),
            W(5120),
            W(u32::try_from(binding.view().scale_bits.offset)?),
        ],
    )?;
    let partials = p.allocate(ctx, "greedy_partials", 128 * 16)?;
    p.bind(
        "greedy_bf16_tiles",
        [128, 1, 1],
        128,
        vec![P(logits), P(partials), W(131072)],
    )?;
    let record = p.pointer("record")?;
    if crate::kernels::mtp_ops::decode_bookkeeping()? {
        return p.bind(
            "native_mtp_greedy_finish",
            [1, 1, 1],
            128,
            vec![
                P(partials),
                P(record),
                P(b.map.pointer()),
                P(p.pointer("result_id")?),
                P(p.pointer("result_flag")?),
                W(131072),
            ],
        );
    }
    p.bind(
        "greedy_bf16_finish",
        [1, 1, 1],
        128,
        vec![P(partials), P(record), W(128)],
    )?;
    p.bind(
        "native_mtp_proposal_token",
        [1, 1, 1],
        1,
        vec![
            P(record),
            P(b.map.pointer()),
            P(p.pointer("result_id")?),
            P(p.pointer("result_flag")?),
            W(131072),
        ],
    )
}
