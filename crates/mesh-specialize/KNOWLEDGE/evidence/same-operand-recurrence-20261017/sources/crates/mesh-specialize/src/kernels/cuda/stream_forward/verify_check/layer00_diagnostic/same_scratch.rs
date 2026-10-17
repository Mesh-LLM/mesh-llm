use super::same_fixture::{self, Fixture, HISTORY, INPUT_ROWS, STATE};
use crate::kernels::cuda::driver::{Buffer, Context};
use anyhow::{Result, ensure};

pub(super) struct Owned<'ctx> {
    device: Buffer<'ctx>,
    pub(super) expected: Vec<u8>,
}

impl<'ctx> std::ops::Deref for Owned<'ctx> {
    type Target = Buffer<'ctx>;
    fn deref(&self) -> &Self::Target {
        &self.device
    }
}

pub(super) struct Output<'ctx> {
    pub(super) state: Owned<'ctx>,
    pub(super) bf16: Owned<'ctx>,
    pub(super) fp32: Owned<'ctx>,
}

pub(super) fn buffer<'ctx>(
    context: &'ctx Context,
    bytes: &[u8],
    capacity: usize,
) -> Result<Owned<'ctx>> {
    ensure!(bytes.len() <= capacity, "scratch capacity too small");
    let buffer = Buffer::new(context, capacity)?;
    ensure!(
        buffer.pointer().is_multiple_of(256),
        "unaligned scratch owner"
    );
    let padded = same_fixture::boundary::initialized(bytes, capacity)?;
    buffer.upload(&padded)?;
    Ok(Owned {
        device: buffer,
        expected: padded,
    })
}

pub(super) fn read(buffer: &Buffer<'_>, bytes: usize) -> Result<Vec<u8>> {
    let mut result = vec![0; bytes];
    buffer.download(&mut result)?;
    Ok(result)
}

impl<'ctx> Output<'ctx> {
    pub(super) fn new(context: &'ctx Context, state: &[u8]) -> Result<Self> {
        Ok(Self {
            state: buffer(context, state, STATE)?,
            bf16: buffer(context, &[], 2 * 12288)?,
            fp32: buffer(context, &[], 2 * 24576)?,
        })
    }

    pub(super) fn read(&self, rows: usize) -> Result<same_fixture::checks::Recurrence> {
        Ok(same_fixture::checks::Recurrence {
            state: read(&self.state, STATE)?,
            bf16: read(&self.bf16, rows * 12288)?,
            fp32: read(&self.fp32, rows * 24576)?,
        })
    }
}

pub(super) struct Scratch<'ctx> {
    pub(super) inputs: Vec<Owned<'ctx>>,
    pub(super) ordinary: Output<'ctx>,
    pub(super) partition: Output<'ctx>,
    pub(super) recorded: Output<'ctx>,
    pub(super) prestate: Owned<'ctx>,
    pub(super) delta: Owned<'ctx>,
    pub(super) prehistory: Owned<'ctx>,
    pub(super) projected: Owned<'ctx>,
    pub(super) folds: [(Owned<'ctx>, Owned<'ctx>); 2],
    pub(super) tables: [Owned<'ctx>; 2],
}

impl<'ctx> Scratch<'ctx> {
    pub(super) fn new(context: &'ctx Context, fixture: &Fixture) -> Result<Self> {
        fixture.check()?;
        let inputs = fixture
            .inputs
            .iter()
            .zip(INPUT_ROWS)
            .map(|(bytes, stride)| buffer(context, bytes, 5 * stride))
            .collect::<Result<Vec<_>>>()?;
        let ordinary = Output::new(context, &fixture.state)?;
        let partition = Output::new(context, &fixture.state)?;
        let recorded = Output::new(context, &fixture.state)?;
        let prestate = buffer(context, &[], STATE)?;
        let delta = buffer(context, &[], 5 * 24576)?;
        let prehistory = buffer(context, &fixture.history, HISTORY)?;
        let projected = buffer(context, &fixture.prepared_history[20480..], 5 * 20480)?;
        let folds = [
            (buffer(context, &[], STATE)?, buffer(context, &[], HISTORY)?),
            (buffer(context, &[], STATE)?, buffer(context, &[], HISTORY)?),
        ];
        let make_table = |destination: &(Owned<'ctx>, Owned<'ctx>)| -> Result<Owned<'ctx>> {
            let fields = [
                &inputs[1],
                &inputs[4],
                &delta,
                &prestate,
                &destination.0,
                &prehistory,
                &projected,
                &destination.1,
            ];
            let ranges: Vec<_> = fields
                .iter()
                .map(|owner| (owner.pointer(), owner.len()))
                .collect();
            buffer(context, &same_fixture::table(&ranges)?, 64)
        };
        let tables = [make_table(&folds[0])?, make_table(&folds[1])?];
        Ok(Self {
            inputs,
            ordinary,
            partition,
            recorded,
            prestate,
            delta,
            prehistory,
            projected,
            folds,
            tables,
        })
    }

    pub(super) fn validate_disjoint(&self) -> Result<()> {
        let owners = self.owners();
        for (index, owner) in owners.iter().enumerate() {
            let end = owner
                .pointer()
                .checked_add(u64::try_from(owner.len())?)
                .ok_or_else(|| anyhow::anyhow!("owner extent overflow"))?;
            for other in &owners[..index] {
                let other_end = other
                    .pointer()
                    .checked_add(u64::try_from(other.len())?)
                    .ok_or_else(|| anyhow::anyhow!("owner extent overflow"))?;
                ensure!(
                    end <= other.pointer() || other_end <= owner.pointer(),
                    "scratch owners alias"
                );
            }
        }
        Ok(())
    }

    pub(super) fn owners(&self) -> Vec<&Owned<'ctx>> {
        let mut owners: Vec<_> = self.inputs.iter().collect();
        for output in [&self.ordinary, &self.partition, &self.recorded] {
            owners.extend([&output.state, &output.bf16, &output.fp32]);
        }
        owners.extend([
            &self.prestate,
            &self.delta,
            &self.prehistory,
            &self.projected,
        ]);
        for (state, history) in &self.folds {
            owners.extend([state, history]);
        }
        owners.extend(self.tables.iter());
        owners
    }
}
