use crate::kernels::cuda::driver::{Buffer, Context, Module};
use anyhow::{Context as _, Result, ensure};

mod launch_args;

pub(super) fn run<'a>(
    context: &'a Context,
    module: &Module<'_>,
    entry: &str,
    left: &Buffer<'_>,
    right: &Buffer<'_>,
) -> Result<Buffer<'a>> {
    ensure!(
        module.belongs_to(context)
            && left.belongs_to(context)
            && right.belongs_to(context)
            && left.len() == right.len()
            && left.len().is_multiple_of(2),
        "native MTP activation inputs have wrong context or extents"
    );
    let count = left.len() / 2;
    ensure!(
        (1..=67_108_864).contains(&count),
        "native MTP activation count is out of range"
    );
    let output = Buffer::new(context, left.len())?;
    let mut pointers = [left.pointer(), right.pointer(), output.pointer()];
    let mut count_arg = u32::try_from(count).context("native MTP activation count exceeds u32")?;
    let mut arguments = launch_args::activation(&mut pointers, &mut count_arg);
    // SAFETY: The entry-specific contract takes three exact BF16 arrays and one
    // count; input/output buffers stay live through the synchronized launch.
    let launch = unsafe {
        module.function(entry)?.launch(
            [count_arg.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &mut arguments,
        )
    };
    let drain = if launch.is_ok() {
        context.synchronize_unless_pooled()
    } else {
        context.synchronize()
    };
    if let Err(error) = launch {
        return Err(error.context(format!(
            "native MTP activation launch failed; synchronized drain: {drain:?}"
        )));
    }
    drain.context("native MTP activation synchronized drain failed")?;
    Ok(output)
}

pub(super) fn attention_gate<'a>(
    context: &'a Context,
    module: &Module<'_>,
    attention: &Buffer<'_>,
    gate: &Buffer<'_>,
) -> Result<Buffer<'a>> {
    run(
        context,
        module,
        "native_mtp_attention_gate",
        attention,
        gate,
    )
}

pub(super) fn silu_mul<'a>(
    context: &'a Context,
    module: &Module<'_>,
    gate: &Buffer<'_>,
    up: &Buffer<'_>,
) -> Result<Buffer<'a>> {
    run(context, module, "native_mtp_silu_mul", gate, up)
}

/// SiLU(gate) * up straight from the fused `[gate | up]` projection rows.
pub(super) fn silu_mul_paired<'a>(
    context: &'a Context,
    module: &Module<'_>,
    combined: &Buffer<'_>,
    rows: usize,
    width: usize,
) -> Result<Buffer<'a>> {
    let count = rows
        .checked_mul(width)
        .context("native MTP paired activation count overflow")?;
    ensure!(
        module.belongs_to(context)
            && combined.belongs_to(context)
            && (1..=67_108_864).contains(&count)
            && width > 0
            && combined.len() == count * 4,
        "native MTP paired activation inputs have wrong context or extents"
    );
    let output = Buffer::new(context, count * 2)?;
    let mut pointers = [combined.pointer(), output.pointer()];
    let mut count_arg = u32::try_from(count).context("native MTP activation count exceeds u32")?;
    let mut width_arg = u32::try_from(width).context("native MTP activation width exceeds u32")?;
    let mut arguments = launch_args::paired(&mut pointers, &mut count_arg, &mut width_arg);
    let (entry, grid, block) = if rows == 1
        && width == 17408
        && crate::kernels::cuda::native_draft_graph::packed_small_ops()
    {
        ("mtp_small_swiglu", 17, 128)
    } else {
        ("native_mtp_silu_mul_paired", count_arg.div_ceil(256), 256)
    };
    // SAFETY: `native_mtp_silu_mul_paired` takes one fused BF16 input of
    // `rows * 2 * width`, one BF16 output of `rows * width`, count and width;
    // both buffers stay live through the stream-ordered launch and drain.
    let launch = unsafe {
        module
            .function(entry)?
            .launch([grid, 1, 1], [block, 1, 1], 0, &mut arguments)
    };
    let drain = if launch.is_ok() {
        context.synchronize_unless_pooled()
    } else {
        context.synchronize()
    };
    if let Err(error) = launch {
        return Err(error.context(format!(
            "native MTP paired activation launch failed; synchronized drain: {drain:?}"
        )));
    }
    drain.context("native MTP paired activation synchronized drain failed")?;
    Ok(output)
}

/// Column ranges gathered by [`gather_columns`], in BF16 elements.
#[derive(Clone, Copy)]
pub(super) struct Columns {
    pub(super) input_stride: usize,
    pub(super) first: usize,
    pub(super) second: usize,
    pub(super) split: usize,
    pub(super) width: usize,
}

/// One stream-ordered launch replacing per-row device-to-device slice copies.
pub(super) fn gather_columns<'a>(
    context: &'a Context,
    module: &Module<'_>,
    input: &Buffer<'_>,
    rows: usize,
    columns: &Columns,
) -> Result<Buffer<'a>> {
    let Columns {
        input_stride,
        first,
        second,
        split,
        width,
    } = *columns;
    let count = rows
        .checked_mul(width)
        .context("native MTP gather count overflow")?;
    let first_end = first.checked_add(split.min(width));
    let second_end = second.checked_add(width.saturating_sub(split));
    ensure!(
        module.belongs_to(context)
            && input.belongs_to(context)
            && (1..=67_108_864).contains(&count)
            && split <= width
            && first_end.is_some_and(|end| end <= input_stride)
            && second_end.is_some_and(|end| end <= input_stride)
            && rows
                .checked_mul(input_stride)
                .and_then(|n| n.checked_mul(2))
                == Some(input.len()),
        "native MTP gather inputs have wrong context or extents"
    );
    let output = Buffer::new(context, count * 2)?;
    let mut pointers = [input.pointer(), output.pointer()];
    let mut words = [0_u32; 6];
    for (slot, value) in words
        .iter_mut()
        .zip([count, width, input_stride, first, second, split])
    {
        *slot = u32::try_from(value).context("native MTP gather argument exceeds u32")?;
    }
    let mut arguments = launch_args::gather(&mut pointers, &mut words);
    // SAFETY: `native_mtp_gather_columns` takes a BF16 input of
    // `rows * input_stride`, a BF16 output of `rows * width` and six u32 words;
    // the column ranges were checked above and both buffers outlive the drain.
    let launch = unsafe {
        module.function("native_mtp_gather_columns")?.launch(
            [words[0].div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
            &mut arguments,
        )
    };
    let drain = if launch.is_ok() {
        context.synchronize_unless_pooled()
    } else {
        context.synchronize()
    };
    if let Err(error) = launch {
        return Err(error.context(format!(
            "native MTP gather launch failed; synchronized drain: {drain:?}"
        )));
    }
    drain.context("native MTP gather synchronized drain failed")?;
    Ok(output)
}

/// One stream-ordered launch joining `left[r] | right[r]` for every row.
pub(super) fn concat_rows<'a>(
    context: &'a Context,
    module: &Module<'_>,
    left: &Buffer<'_>,
    right: &Buffer<'_>,
    rows: usize,
    width: usize,
) -> Result<Buffer<'a>> {
    let half = rows
        .checked_mul(width)
        .context("native MTP concat extent overflow")?;
    let count = half
        .checked_mul(2)
        .context("native MTP concat extent overflow")?;
    ensure!(
        module.belongs_to(context)
            && left.belongs_to(context)
            && right.belongs_to(context)
            && (1..=67_108_864).contains(&count)
            && left.len() == half * 2
            && right.len() == half * 2,
        "native MTP concat inputs have wrong context or extents"
    );
    let output = Buffer::new(context, count * 2)?;
    let mut pointers = [left.pointer(), right.pointer(), output.pointer()];
    let mut words = [
        u32::try_from(count).context("native MTP concat count exceeds u32")?,
        u32::try_from(width).context("native MTP concat width exceeds u32")?,
    ];
    let mut arguments = launch_args::concat(&mut pointers, &mut words);
    let (entry, grid) = if rows == 1
        && width == 5120
        && crate::kernels::cuda::native_draft_graph::packed_small_ops()
    {
        ("mtp_small_concat", 5)
    } else {
        ("native_mtp_concat_rows", words[0].div_ceil(256))
    };
    // SAFETY: `native_mtp_concat_rows` takes two BF16 inputs of `rows * width`,
    // a BF16 output of `2 * rows * width` and two u32 words; extents were
    // checked above and all buffers outlive the drain.
    let launch = unsafe {
        module
            .function(entry)?
            .launch([grid, 1, 1], [256, 1, 1], 0, &mut arguments)
    };
    let drain = if launch.is_ok() {
        context.synchronize_unless_pooled()
    } else {
        context.synchronize()
    };
    if let Err(error) = launch {
        return Err(error.context(format!(
            "native MTP concat launch failed; synchronized drain: {drain:?}"
        )));
    }
    drain.context("native MTP concat synchronized drain failed")?;
    Ok(output)
}
