use super::super::super::{
    gdn_record::Mode,
    ops::{Args, Enqueue},
};
use super::{
    StreamForward, complete,
    same_fixture::{self, Fixture, checks::Results},
    same_retention::{Retention, Writes},
    same_scratch::{self, Output, Scratch},
};
use crate::kernels::cuda::driver::Function;
use anyhow::{Context as _, Result, ensure};

fn recurrence_args(
    scratch: &Scratch<'_>,
    output: &Output<'_>,
    row: usize,
    rows: usize,
) -> Result<Args> {
    let offsets = same_fixture::row_offsets(row, rows)?;
    let pointers = scratch
        .inputs
        .iter()
        .zip(offsets)
        .map(|(owner, offset)| {
            owner
                .pointer()
                .checked_add(u64::try_from(offset)?)
                .context("row address overflow")
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Args::new()
        .ptrs(&pointers)
        .ptr(output.state.pointer())
        .ptr(output.bf16.pointer() + u64::try_from(row * 12288)?)
        .ptr(output.fp32.pointer() + u64::try_from(row * 24576)?)
        .u32(u32::try_from(rows)?)
        .u32(16)
        .u32(48)
        .u32(128))
}

fn launch(
    stream: &StreamForward<'_, '_, '_>,
    function: &Function<'_, '_>,
    launch: (Args, bool),
) -> Result<()> {
    let active = stream.stream.enter()?;
    // SAFETY: Callers retain validated disjoint Scratch owners and handles through this unconditional drain.
    let enqueue = unsafe { Enqueue::new(&active, &stream.kernels) };
    let (args, fold) = launch;
    let enqueued = if fold {
        enqueue.launch(function, [48, 1, 1], [128, 1, 1], args)
    } else {
        enqueue.launch(function, [48, 1, 8], [32, 4, 1], args)
    };
    let drained = active.synchronize();
    drop(active);
    complete(enqueued, drained)
}

pub(super) fn run(stream: &StreamForward<'_, '_, '_>, fixture: &Fixture) -> Result<Results> {
    ensure!(
        stream.record.as_ref().context("missing record")?.mode(true) == Mode::Fused,
        "same-operand control requires selected FMA recording"
    );
    let ordinary = stream
        .kernels
        .gdn_recurrent_ninfer
        .as_ref()
        .context("missing recurrence")?;
    let recorded = stream.module.function("gdn_recurrent_ninfer_record")?;
    let fold = stream.module.function("gdn_fold_batched_fma")?;
    let scratch = Scratch::new(stream.context, fixture)?;
    scratch.validate_disjoint()?;
    let mut retention = Retention::new(&scratch);
    launch(
        stream,
        ordinary,
        (recurrence_args(&scratch, &scratch.ordinary, 0, 2)?, false),
    )?;
    retention.check(&scratch, output_writes(&scratch.ordinary, 0..2))?;
    let ordinary_result = scratch.ordinary.read(2)?;
    ordinary_result.check(2)?;
    launch(
        stream,
        ordinary,
        (recurrence_args(&scratch, &scratch.partition, 0, 1)?, false),
    )?;
    retention.check(&scratch, output_writes(&scratch.partition, 0..1))?;
    let first = scratch.partition.read(1)?;
    first.check(1)?;
    launch(
        stream,
        ordinary,
        (recurrence_args(&scratch, &scratch.partition, 1, 1)?, false),
    )?;
    retention.check(&scratch, output_writes(&scratch.partition, 1..2))?;
    let partition = scratch.partition.read(2)?;
    partition.check(2)?;
    let args = recurrence_args(&scratch, &scratch.recorded, 0, 2)?
        .ptrs(&[scratch.prestate.pointer(), scratch.delta.pointer()]);
    launch(stream, &recorded, (args, false))?;
    let mut writes = output_writes(&scratch.recorded, 0..2);
    writes.ranges.extend([
        (&scratch.prestate, 0..same_fixture::STATE, 4),
        (&scratch.delta, 0..2 * 24576, 4),
    ]);
    retention.check(&scratch, writes)?;
    let recorded = scratch.recorded.read(2)?;
    recorded.check(2)?;
    let prestate = same_scratch::read(&scratch.prestate, same_fixture::STATE)?;
    let delta = same_scratch::read(&scratch.delta, 2 * 24576)?;
    same_fixture::finite(&prestate, 4)?;
    same_fixture::finite(&delta, 4)?;
    for (index, table) in scratch.tables.iter().enumerate() {
        let args = Args::new()
            .ptr(table.pointer())
            .u32(1)
            .u32(u32::try_from(index + 1)?)
            .u32(16)
            .u32(48)
            .u32(128);
        launch(stream, &fold, (args, true))?;
        retention.check(
            &scratch,
            Writes {
                ranges: vec![
                    (&scratch.folds[index].0, 0..same_fixture::STATE, 4),
                    (&scratch.folds[index].1, 0..same_fixture::HISTORY, 2),
                ],
            },
        )?;
    }
    let read_fold = |index: usize| -> Result<_> {
        Ok((
            same_scratch::read(&scratch.folds[index].0, same_fixture::STATE)?,
            same_scratch::read(&scratch.folds[index].1, same_fixture::HISTORY)?,
        ))
    };
    Ok(Results {
        ordinary: ordinary_result,
        first,
        partition,
        recorded,
        prestate,
        delta,
        folds: [read_fold(0)?, read_fold(1)?],
    })
}

fn output_writes<'a, 'ctx>(
    output: &'a Output<'ctx>,
    rows: std::ops::Range<usize>,
) -> Writes<'a, 'ctx> {
    Writes {
        ranges: vec![
            (&output.state, 0..same_fixture::STATE, 4),
            (&output.bf16, rows.start * 12288..rows.end * 12288, 2),
            (&output.fp32, rows.start * 24576..rows.end * 24576, 4),
        ],
    }
}
