use super::{SLOTS, fixture::Fixture};
use super::super::driver::{Buffer, Context};
use anyhow::{Result, ensure};

const GUARD: usize = 64;
const CANARY: u8 = 0x5a;

pub(super) struct Buffers<'ctx> {
    pub inputs: Vec<Buffer<'ctx>>,
    pub partial: Buffer<'ctx>,
    pub output: Buffer<'ctx>,
    pub raw: Buffer<'ctx>,
    pub position: Buffer<'ctx>,
}

impl<'ctx> Buffers<'ctx> {
    pub(super) fn new(context: &'ctx Context, fixture: &Fixture) -> Result<Self> {
        let inputs = fixture.input_bytes().iter()
            .map(|bytes| Buffer::new(context, bytes.len() + GUARD)).collect::<Result<Vec<_>>>()?;
        let elements = fixture.spec.rows * 24 * 256;
        Ok(Self { inputs, partial: Buffer::new(context, fixture.spec.rows * 24 * SLOTS * 258 * 4 + GUARD)?,
            output: Buffer::new(context, elements * 2 + GUARD)?,
            raw: Buffer::new(context, elements * 4 + GUARD)?,
            position: Buffer::new(context, 4 + GUARD)? })
    }

    pub(super) fn ingress(&self, fixture: &Fixture, poison: u8) -> Result<()> {
        for (buffer, bytes) in self.inputs.iter().zip(fixture.input_bytes()) {
            let mut initialized = bytes;
            initialized.extend([CANARY; GUARD]);
            let _completion = super::execution::Completion(buffer.context());
            buffer.upload(&initialized)?;
        }
        let mut position = u32::try_from(fixture.past)?.to_le_bytes().to_vec();
        position.extend([CANARY; GUARD]);
        let _position_completion = super::execution::Completion(self.position.context());
        self.position.upload(&position)?;
        for buffer in [&self.partial, &self.output, &self.raw] {
            let mut initialized = vec![poison; buffer.len() - GUARD];
            initialized.extend([CANARY; GUARD]);
            let _completion = super::execution::Completion(buffer.context());
            buffer.upload(&initialized)?;
        }
        Ok(())
    }

    pub(super) fn unchanged(&self, fixture: &Fixture) -> Result<bool> {
        let mut unchanged = true;
        for (buffer, expected) in self.inputs.iter().zip(fixture.input_bytes()) {
            unchanged &= read(buffer)? == expected;
        }
        unchanged &= read(&self.position)? == u32::try_from(fixture.past)?.to_le_bytes();
        Ok(unchanged)
    }
}

pub(super) fn read(buffer: &Buffer<'_>) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.len()];
    let _completion = super::execution::Completion(buffer.context());
    buffer.download(&mut bytes)?;
    ensure!(bytes[bytes.len() - GUARD..].iter().all(|byte| *byte == CANARY),
        "candidate attention trailing guard changed");
    bytes.truncate(bytes.len() - GUARD);
    Ok(bytes)
}

pub(super) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|word| f32::from_le_bytes(*word)).collect()
}
