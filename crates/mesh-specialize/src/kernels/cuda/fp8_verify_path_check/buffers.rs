use super::super::driver::{Buffer, Context};
use crate::kernels::fp8_verify_path_fixture::{
    Fixture, SLOTS, destination_poison, validate_decoded, validate_status, words,
};
use anyhow::{Result, ensure};

const GUARD: usize = 64;
const FILL: u8 = 0xa5;

pub(super) fn guarded_upload<'ctx>(ctx: &'ctx Context, data: &[u8]) -> Result<Buffer<'ctx>> {
    let buffer = Buffer::new(ctx, data.len() + GUARD)?;
    buffer.upload(data)?;
    buffer.upload_at(data.len(), &[FILL; GUARD])?;
    Ok(buffer)
}

fn scratch(ctx: &Context, bytes: usize) -> Result<Buffer<'_>> {
    guarded_upload(ctx, &destination_poison(bytes))
}

fn rearm(buffer: &Buffer<'_>) -> Result<()> {
    buffer.upload(&destination_poison(buffer.len() - GUARD))
}

pub(super) fn read(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut data = vec![0; buffer.len()];
    buffer.download(&mut data)?;
    ensure!(
        data[data.len() - GUARD..]
            .iter()
            .all(|value| *value == FILL),
        "trailing guard changed"
    );
    data.truncate(data.len() - GUARD);
    Ok(data)
}

pub(super) fn halves(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect()
}

pub(super) fn floats(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

pub(super) struct Output<'ctx> {
    pub partial: Buffer<'ctx>,
    pub bits: Buffer<'ctx>,
    pub raw: Buffer<'ctx>,
}

impl<'ctx> Output<'ctx> {
    pub fn rearm(&self) -> Result<()> {
        for buffer in [&self.partial, &self.bits, &self.raw] {
            rearm(buffer)?;
        }
        Ok(())
    }

    fn new(ctx: &'ctx Context, rows: usize) -> Result<Self> {
        Ok(Self {
            partial: scratch(ctx, rows * 24 * SLOTS * 258 * 4)?,
            bits: scratch(ctx, rows * 24 * 256 * 2)?,
            raw: scratch(ctx, rows * 24 * 256 * 4)?,
        })
    }
}

pub(super) struct Buffers<'ctx> {
    pub inputs: [Buffer<'ctx>; 5],
    pub decoded: [Buffer<'ctx>; 2],
    pub status: [Buffer<'ctx>; 2],
    pub outputs: [Output<'ctx>; 2],
}

impl<'ctx> Buffers<'ctx> {
    pub fn new(ctx: &'ctx Context, fixture: &Fixture) -> Result<Self> {
        let [q, k, v, ks, vs] = fixture.planes();
        let decoded_poison = words(&vec![0x7fc1; fixture.shape.capacity * 4 * 256]);
        let result = Self {
            inputs: [
                guarded_upload(ctx, &q)?,
                guarded_upload(ctx, &k)?,
                guarded_upload(ctx, &v)?,
                guarded_upload(ctx, &ks)?,
                guarded_upload(ctx, &vs)?,
            ],
            decoded: [
                guarded_upload(ctx, &decoded_poison)?,
                guarded_upload(ctx, &decoded_poison)?,
            ],
            status: [
                scratch(ctx, fixture.live_rows() * 4)?,
                scratch(ctx, fixture.live_rows() * 4)?,
            ],
            outputs: [
                Output::new(ctx, fixture.shape.rows)?,
                Output::new(ctx, fixture.shape.rows)?,
            ],
        };
        ensure!(
            result.inputs[0].pointer().is_multiple_of(16)
                && result
                    .decoded
                    .iter()
                    .all(|buffer| buffer.pointer().is_multiple_of(16)),
            "BF16 alignment"
        );
        Ok(result)
    }

    pub fn unchanged(&self, fixture: &Fixture) -> Result<()> {
        for (buffer, expected) in self.inputs.iter().zip(fixture.planes()) {
            ensure!(read(buffer)? == expected, "compressed input or Q changed");
        }
        Ok(())
    }

    pub fn decoded_check(
        &self,
        expected: &crate::attention_split_fp8_v2_reference::Staged,
    ) -> Result<()> {
        for (buffer, expected) in self.decoded.iter().zip([&expected.k, &expected.v]) {
            validate_decoded(&read(buffer)?, expected)?;
        }
        for buffer in &self.status {
            validate_status(&read(buffer)?)?;
        }
        Ok(())
    }

    pub fn rearm_decode(&self, fixture: &Fixture) -> Result<()> {
        for buffer in &self.decoded {
            buffer.upload(&destination_poison(fixture.live_rows() * 256 * 2))?;
        }
        for buffer in &self.status {
            rearm(buffer)?;
        }
        Ok(())
    }

    pub fn ingress(&self, fixture: &Fixture) -> Result<()> {
        for (buffer, data) in self.inputs.iter().zip(fixture.planes()) {
            buffer.upload(&data)?;
        }
        Ok(())
    }
}
