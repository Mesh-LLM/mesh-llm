//! Actual synchronous stream work behind the serial reserve/submit/resolve contract.
pub(super) use super::pending_forward::EagerBackend;
use super::{StreamForward, StreamOutput};
use crate::{
    engine::executor::{Decision, SerialBackend},
    kernels::cuda::{driver::Context, resident_model::Session},
};
use anyhow::{Result, ensure};
use std::task::Poll;

pub(super) struct Work<'ctx> {
    pub(super) tokens: Vec<u32>,
    pub(super) session: Session<'ctx>,
}

pub(super) struct Backend<'a, 'm, 'w, 'ctx> {
    pub(super) stream: &'a StreamForward<'m, 'w, 'ctx>,
    pub(super) context: &'ctx Context,
}

impl<'ctx> SerialBackend for Backend<'_, '_, '_, 'ctx> {
    type Work = Work<'ctx>;
    type Handle = Option<StreamOutput>;
    type Output = StreamOutput;
    type Receipt = Decision;
    type Error = anyhow::Error;

    fn submit(&mut self, work: &mut Self::Work) -> Result<Self::Handle> {
        self.stream
            .forward(&work.tokens, &mut work.session, false)
            .map(Some)
    }

    fn poll(
        &mut self,
        _work: &mut Self::Work,
        handle: &mut Self::Handle,
    ) -> Result<Poll<Self::Output>> {
        Ok(Poll::Ready(handle.take().ok_or_else(|| {
            anyhow::anyhow!("completed stream output already taken")
        })?))
    }

    fn finish(
        &mut self,
        work: &mut Self::Work,
        _handle: &mut Self::Handle,
        output: &mut Self::Output,
        decision: Decision,
    ) -> Result<Self::Receipt> {
        ensure!(
            !work.session.cursor.is_poisoned() && work.session.cursor.past() == output.past,
            "executor result differs from the actual completed session"
        );
        if decision == Decision::Discard {
            self.stream.retire_boundary_readers()?;
        }
        Ok(decision)
    }

    fn drain(&mut self) -> Result<()> {
        self.stream.retire_boundary_readers()?;
        self.context.synchronize()
    }
}
