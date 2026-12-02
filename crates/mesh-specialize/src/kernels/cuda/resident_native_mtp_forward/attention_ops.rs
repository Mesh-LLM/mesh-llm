use super::activation::{Columns, gather_columns};
use super::{HEAD_WIDTH, KV_HEADS, Model, QUERY_HEADS, ROPE_ROW_BYTES};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    native_draft_graph::packed_small_ops,
    resident_attention_prepare::Tables,
};
use anyhow::{Context as _, Result, ensure};

const QKV_ROWS: usize = 14_336;
const QUERY_START: usize = 0;
const KEY_START: usize = 6_144;
const GATE_START: usize = 7_168;
const VALUE_START: usize = 13_312;
const QUERY_BYTES: usize = QUERY_HEADS * HEAD_WIDTH * 4;
const KEY_VALUE_BYTES: usize = KV_HEADS * HEAD_WIDTH * 2;

pub(super) struct QueryKeyValue<'a> {
    pub(super) query: super::super::resident_attention_prepare::Output<'a>,
    pub(super) key: super::super::resident_attention_prepare::Output<'a>,
    pub(super) value: Buffer<'a>,
}

pub(super) fn prepare<'a>(
    context: &'a Context,
    module: &crate::kernels::cuda::driver::Module<'_>,
    model: &Model<'_, '_>,
    qkv: &Buffer<'_>,
    rows: usize,
    past: usize,
) -> Result<QueryKeyValue<'a>> {
    let (query_gate, key, value) = if rows == 1 && packed_small_ops() {
        let [query_gate, key, value] = split_packed(context, module, qkv)?;
        (query_gate, key, Some(value))
    } else {
        (
            query_then_gate(context, module, qkv, rows)?,
            select_rows(context, module, qkv, rows, KEY_START)?,
            None,
        )
    };
    let prepared_query = model.query_prepare.run(
        context,
        module,
        &query_gate,
        tables(model, rows, past)?,
        rows,
    )?;
    let prepared_key = prepare_key(context, module, model, &key, rows, past)?;
    Ok(QueryKeyValue {
        query: prepared_query,
        key: prepared_key,
        value: match value {
            Some(value) => value,
            None => select_rows(context, module, qkv, rows, VALUE_START)?,
        },
    })
}

fn split_packed<'a>(
    context: &'a Context,
    module: &Module<'_>,
    input: &Buffer<'_>,
) -> Result<[Buffer<'a>; 3]> {
    ensure!(
        module.belongs_to(context) && input.belongs_to(context) && input.len() == QKV_ROWS * 2,
        "native MTP packed QKV split has wrong context or extents"
    );
    let query_gate = Buffer::new(context, QUERY_BYTES)?;
    let key = Buffer::new(context, KEY_VALUE_BYTES)?;
    let value = Buffer::new(context, KEY_VALUE_BYTES)?;
    let mut pointers = [
        input.pointer(),
        query_gate.pointer(),
        key.pointer(),
        value.pointer(),
    ];
    let mut args = pointers
        .each_mut()
        .map(|pointer| std::ptr::from_mut(pointer).cast());
    let function = module.function("mtp_small_split")?;
    // SAFETY: The validated single QKV row and three fresh aligned output planes
    // match the fixed launch extents; every owner remains live through the drain.
    let launch = unsafe { function.launch([7, 1, 1], [256, 1, 1], 0, &mut args) };
    if let Err(error) = launch {
        let drain = context.synchronize();
        return Err(error.context(format!(
            "packed QKV split launch failed; synchronized drain: {drain:?}"
        )));
    }
    context.synchronize_unless_pooled()?;
    Ok([query_gate, key, value])
}

/// Key norm and RoPE of compact `[rows, KV_HEADS * HEAD_WIDTH]` key rows at
/// positions `past..past + rows`: the key half of `prepare`, for KV-only prefill.
pub(super) fn prepare_key<'a>(
    context: &'a Context,
    module: &crate::kernels::cuda::driver::Module<'_>,
    model: &Model<'_, '_>,
    key: &Buffer<'_>,
    rows: usize,
    past: usize,
) -> Result<super::super::resident_attention_prepare::Output<'a>> {
    model
        .key_prepare
        .run(context, module, key, tables(model, rows, past)?, rows)
}

/// Resident RoPE rows for positions `past..past + rows`.
fn tables<'t, 'ctx>(
    model: &'t Model<'_, 'ctx>,
    rows: usize,
    past: usize,
) -> Result<Tables<'t, 'ctx>> {
    let end = past
        .checked_add(rows)
        .context("native RoPE position overflow")?;
    ensure!(
        end <= model.capacity,
        "native RoPE positions exceed draft capacity"
    );
    Ok(Tables {
        cos: &model.rope_cos,
        sin: &model.rope_sin,
        offset: past * ROPE_ROW_BYTES,
    })
}

fn query_then_gate<'a>(
    context: &'a Context,
    module: &crate::kernels::cuda::driver::Module<'_>,
    qkv: &Buffer<'_>,
    rows: usize,
) -> Result<Buffer<'a>> {
    let half = QUERY_BYTES / 4;
    gather_columns(
        context,
        module,
        qkv,
        rows,
        &Columns {
            input_stride: QKV_ROWS,
            first: QUERY_START,
            second: GATE_START,
            split: half,
            width: half * 2,
        },
    )
    .context("gather native query and gate rows")
}

fn select_rows<'a>(
    context: &'a Context,
    module: &crate::kernels::cuda::driver::Module<'_>,
    input: &Buffer<'_>,
    rows: usize,
    first_row: usize,
) -> Result<Buffer<'a>> {
    let width = KEY_VALUE_BYTES / 2;
    gather_columns(
        context,
        module,
        input,
        rows,
        &Columns {
            input_stride: QKV_ROWS,
            first: first_row,
            second: 0,
            split: width,
            width,
        },
    )
    .context("gather native projection rows")
}

#[cfg(test)]
mod tests {
    use super::{GATE_START, KEY_START, QKV_ROWS, QUERY_BYTES, VALUE_START};
    #[test]
    fn physical_qkv_ranges_stay_distinct_and_ordered() {
        assert_eq!(KEY_START, 6_144);
        assert_eq!(GATE_START, 7_168);
        assert_eq!(VALUE_START, 13_312);
        assert_eq!(VALUE_START + 1_024, QKV_ROWS);
        assert_eq!(QUERY_BYTES, 24_576);
    }
}
