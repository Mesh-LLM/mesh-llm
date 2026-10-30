//! Rows-one embedding, normalization and Q8 stem, matching eager argument order.
use super::{
    HIDDEN,
    program::{
        Arg::{Float as F, Pointer as P, Word as W},
        Program,
    },
};
use crate::kernels::cuda::{
    driver::Context, resident_embedding::bind_table, resident_native_mtp_forward::GraphBindings,
};
use anyhow::Result;

pub(super) fn norm(
    program: &mut Program<'_, '_>,
    input: u64,
    ids: u64,
    gamma: u64,
    output: [u64; 3],
) -> Result<()> {
    program.bind(
        crate::kernels::mtp_ops::norm_entry(true, 1, 5120, false)?,
        [1, 1, 1],
        256,
        vec![
            P(input),
            P(ids),
            P(gamma),
            P(output[0]),
            P(output[1]),
            P(output[2]),
            W(5120),
            F(1e-6),
        ],
    )
}

pub(super) fn build<'ctx>(
    program: &mut Program<'_, 'ctx>,
    ctx: &'ctx Context,
    bindings: &GraphBindings<'_, '_>,
    table_name: &str,
) -> Result<()> {
    let native = bindings.native;
    let views = native.views();
    let ids = native.identity_row_map().pointer();
    let (table, scale) = bind_table(bindings.target, table_name, 248_320, HIDDEN)?;
    let token = program.pointer("token")?;
    let (table, row) = match scale {
        Some(scale) => {
            let gathered = program.allocate(ctx, "gathered", HIDDEN * 2)?;
            program.bind(
                "fp8_embedding_gather",
                [1, 1, 1],
                256,
                vec![P(table), P(scale), P(token), P(gathered), W(5120)],
            )?;
            (gathered, ids)
        }
        None => (table, token),
    };
    let scratch = program.allocate(ctx, "norm_residual", HIDDEN * 2)?;
    let raw = program.allocate(ctx, "norm_raw", HIDDEN * 4)?;
    let embedding = program.allocate(ctx, "embedding", HIDDEN * 2)?;
    norm(
        program,
        table,
        row,
        native.embedding_norm()?.pointer()?,
        [scratch, embedding, raw],
    )?;
    let hidden = program.allocate(ctx, "hidden_norm", HIDDEN * 2)?;
    norm(
        program,
        program.pointer("input")?,
        ids,
        native.norm(&views.norms.hidden)?.pointer()?,
        [scratch, hidden, raw],
    )?;
    let concat = program.allocate(ctx, "concat", HIDDEN * 4)?;
    program.bind(
        "native_mtp_concat_rows",
        [40, 1, 1],
        256,
        vec![P(embedding), P(hidden), P(concat), W(10240), W(5120)],
    )?;
    let fc = program.allocate(ctx, "fc", HIDDEN * 2)?;
    let binding = native.q8(&views.fc)?;
    program.bind(
        "native_mtp_q8_sliced_k_fc_c4",
        [320, 1, 1],
        256,
        vec![
            P(binding.codes_pointer()?),
            P(binding.scale_bits_pointer()?),
            P(concat),
            P(fc),
            W(1),
        ],
    )?;
    let normalized = program.allocate(ctx, "input_norm", HIDDEN * 2)?;
    norm(
        program,
        fc,
        ids,
        native.norm(&views.norms.input)?.pointer()?,
        [scratch, normalized, raw],
    )
}
