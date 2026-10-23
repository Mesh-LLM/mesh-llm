//! Fixed request slots let CUDA capture all recursive copies without node updates.
use super::program::Program;
use super::{DraftGraph, GraphExec, HIDDEN};
use crate::kernels::cuda::driver::graph::Stream;
use anyhow::{Result, ensure};

pub(super) struct CapturedSuffix<'ctx> {
    executable: GraphExec<'ctx>,
    addresses: Vec<[u64; 4]>,
}

impl DraftGraph<'_, '_, '_> {
    pub(super) fn replay(&mut self, addresses: &[[u64; 4]]) -> Result<()> {
        // [step 0], [step 1], and [step 0, step 1] are distinct fixed topologies.
        let index = if addresses.len() == 2 { 2 } else { self.step };
        if self.executables[index].is_none() {
            let capture = self.stream.begin_capture()?;
            for (offset, address) in addresses.iter().enumerate() {
                enqueue_step(
                    &mut self.program,
                    &self.stream,
                    self.step + offset,
                    *address,
                )?;
            }
            // SAFETY: The program/model/session and request chain slots are retained
            // through graph destruction. No transient seed buffer is captured.
            let executable = unsafe { capture.finish()?.instantiate()? };
            self.executables[index] = Some(CapturedSuffix {
                executable,
                addresses: addresses.to_vec(),
            });
            self.captures += 1;
        }
        let captured = self.executables[index]
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("draft suffix capture missing"))?;
        ensure!(
            captured.addresses == addresses,
            "draft graph chain binding changed"
        );
        // SAFETY: Addresses are checked against the original request binding. The
        // route guard drains the entire context on failure; read_chain completes
        // success before caller-owned buffers can be released or reused.
        unsafe { captured.executable.launch(&self.stream) }
    }
}

fn enqueue_step(
    program: &mut Program<'_, '_>,
    stream: &Stream<'_>,
    step: usize,
    address: [u64; 4],
) -> Result<()> {
    let active = stream.enter()?;
    // SAFETY: All copy ranges are disjoint checked chain lanes or graph-owned
    // buffers. Capture orders copies and kernels on one stream. The next
    // step reads the predecessor only after its result copies have finished.
    unsafe {
        active.copy_device(program.pointer("token")?, address[0], 4)?;
        active.copy_device(
            program.pointer("past")?,
            program.pointer("positions")? + u64::try_from(step * 4)?,
            4,
        )?;
        if step > 0 {
            active.copy_device(
                program.pointer("input")?,
                program.pointer("hidden")?,
                HIDDEN * 2,
            )?;
        }
        program.enqueue(stream)?;
        for (destination, source, bytes) in [
            (address[1], "record", 16),
            (address[2], "result_id", 4),
            (address[3], "result_flag", 4),
        ] {
            active.copy_device(destination, program.pointer(source)?, bytes)?;
        }
    }
    Ok(())
}
