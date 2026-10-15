use super::{Candidate, SLOTS, buffers::Buffers, fixture::Fixture};
use super::super::driver::{Function, graph::Stream};
use anyhow::{Result, ensure};
use std::{ffi::c_void, ptr};

pub(super) struct Launch<'a, 'module, 'ctx> {
    pub eager: &'a Function<'module, 'ctx>,
    pub position: &'a Function<'module, 'ctx>,
    pub reduce: &'a Function<'module, 'ctx>,
    pub buffers: &'a Buffers<'ctx>,
    pub stream: &'a Stream<'ctx>,
}

impl Launch<'_, '_, '_> {
    pub(super) fn pair(&self, fixture: &Fixture, device_position: bool) -> Result<()> {
        let buffers = self.buffers;
        ensure!(buffers.inputs[0].pointer() % 16 == 0, "Q alignment");
        match fixture.spec.candidate {
            Candidate::M1 => ensure!(buffers.inputs[1].pointer() % 16 == 0
                && buffers.inputs[2].pointer() % 16 == 0, "BF16 KV alignment"),
            Candidate::Fp8 => {}
        }
        let mut pointers: Vec<u64> = buffers.inputs.iter().map(|buffer| buffer.pointer()).collect();
        pointers.push(buffers.partial.pointer());
        if device_position {
            pointers.push(buffers.position.pointer());
        }
        let mut dimensions = vec![u32::try_from(fixture.spec.rows)?, 24, 4, 256];
        if !device_position {
            dimensions.push(u32::try_from(fixture.past)?);
        }
        dimensions.extend([u32::try_from(super::CAPACITY)?, u32::try_from(SLOTS)?]);
        let mut scale = 0.0625_f32;
        let mut args: Vec<*mut c_void> = pointers.iter_mut().map(|value| ptr::from_mut(value).cast()).collect();
        args.extend(dimensions.iter_mut().map(|value| ptr::from_mut(value).cast()));
        args.push(ptr::from_mut(&mut scale).cast());
        let function = if device_position { self.position } else { self.eager };
        // SAFETY: Exact BF16/FP8 ABI, disjoint same-context capacity-wide planes,
        // aligned arguments and live owners retained by execution's completion guard.
        unsafe { function.launch_on_stream(self.stream, [4, u32::try_from(SLOTS)?, 1],
            [192, 1, 1], 0, &mut args)?; }
        self.reduction(fixture.spec.rows)
    }

    fn reduction(&self, rows: usize) -> Result<()> {
        let mut pointers = [self.buffers.partial.pointer(), self.buffers.output.pointer(),
            self.buffers.raw.pointer()];
        let mut dimensions = [u32::try_from(rows)?, u32::try_from(SLOTS)?];
        let mut args: Vec<*mut c_void> = pointers.iter_mut().map(|value| ptr::from_mut(value).cast()).collect();
        args.extend(dimensions.iter_mut().map(|value| ptr::from_mut(value).cast()));
        // SAFETY: Same stream orders partial before the unchanged reducer; all
        // referenced allocations and the module remain live through graph completion.
        unsafe { self.reduce.launch_on_stream(self.stream, [u32::try_from(rows * 24)?, 1, 1],
            [256, 1, 1], 0, &mut args) }
    }
}
