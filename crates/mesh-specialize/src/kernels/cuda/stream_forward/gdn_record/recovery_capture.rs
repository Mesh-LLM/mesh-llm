use super::super::{StreamForward, complete, ops::Enqueue, program::GdnSlots};
use super::{GdnRecord, Mode};
use crate::kernels::stream_verify_check::recovery_lease::Completion;
use crate::kernels::{
    cuda::{driver::Buffer, resident_model::Session},
    stream_verify_check::recovery_capture_contract::{
        Layer, Layout, Phase, Sequence, Span, Width, projected,
    },
};
use anyhow::{Context as _, Result, ensure};
use std::cell::{Cell, RefCell};

mod binding;
mod record;
use binding::bind;

pub(crate) fn drain(stream: &StreamForward<'_, '_, '_>) -> Result<()> {
    let streamed = stream.drain();
    let context = stream.context.synchronize();
    if !crate::kernels::stream_verify_check::recovery_lease::can_release(
        streamed.is_ok(),
        context.is_ok(),
    ) {
        tracing::error!(stream_error = ?streamed, context_error = ?context,
            "recovery drains both failed; exiting without releasing CUDA owners");
        std::process::exit(70);
    }
    complete(streamed, context)
}

pub(crate) struct Capture<'ctx> {
    pub(crate) buffer: Buffer<'ctx>,
    pub(crate) layout: Layout,
    pub(crate) layers: Vec<Layer>,
    poison: Buffer<'ctx>,
    sources: [Span; 8],
    projected: projected::Source,
    sequence: RefCell<Sequence>,
    failure_layer: Cell<usize>,
}

impl Capture<'_> {
    fn copy(&self, enqueue: &Enqueue<'_, '_, '_, '_>, ordinal: usize, field: usize) -> Result<()> {
        let layer = self
            .layers
            .get(ordinal)
            .context("capture layer out of range")?;
        let source = match field {
            0 => layer.recurrent,
            1 | 7 => layer.history,
            2..=6 => self.sources[field - 2],
            8 | 9 => self.sources[field - 3],
            10 => self.projected.projected,
            _ => anyhow::bail!("unknown capture field"),
        };
        let offset = ordinal * self.layout.stride + self.layout.offsets[field];
        let destination = self
            .buffer
            .pointer()
            .checked_add(u64::try_from(offset)?)
            .context("capture destination overflow")?;
        enqueue.copy(destination, source.start, self.layout.width.sizes()[field])
    }

    pub(super) fn projected(
        &self,
        enqueue: &Enqueue<'_, '_, '_, '_>,
        observed: (usize, u64, usize, bool),
    ) -> Result<()> {
        let (ordinal, address, rows, fused_conv) = observed;
        self.failure_layer.set(self.sequence.borrow().ordinal());
        self.projected.validate((address, rows, fused_conv))?;
        match self.layout.width {
            Width::Two => Ok(()),
            Width::Five => {
                self.sequence
                    .borrow_mut()
                    .accept(ordinal, Phase::Projected)?;
                self.copy(enqueue, ordinal, 10)
            }
        }
    }

    pub(super) fn pre(
        &self,
        enqueue: &Enqueue<'_, '_, '_, '_>,
        observed: (usize, [u64; 2], Mode),
    ) -> Result<()> {
        let (ordinal, pointers, mode) = observed;
        self.failure_layer.set(self.sequence.borrow().ordinal());
        let layer = self.layers.get(ordinal).context("capture layer missing")?;
        ensure!(
            pointers == [layer.history.start, layer.recurrent.start] && mode == Mode::Fused,
            "capture observed wrong state or recurrence mode"
        );
        self.sequence.borrow_mut().accept(ordinal, Phase::Pre)?;
        self.copy(enqueue, ordinal, 0)?;
        self.copy(enqueue, ordinal, 1)
    }

    pub(super) fn inputs(
        &self,
        enqueue: &Enqueue<'_, '_, '_, '_>,
        observed: (usize, &GdnSlots, usize),
    ) -> Result<()> {
        let (ordinal, slots, rows) = observed;
        self.failure_layer.set(self.sequence.borrow().ordinal());
        ensure!(
            rows == self.layout.width.rows()
                && [
                    slots.q,
                    slots.k,
                    slots.conv[1],
                    slots.gates[0],
                    slots.gates[2],
                    slots.recurrent[0],
                    slots.recurrent[1],
                    slots.qkv.values
                ] == self.sources.map(|span| span.start),
            "capture live slot descriptor mismatch"
        );
        self.sequence.borrow_mut().accept(ordinal, Phase::Inputs)?;
        for field in 2..=7 {
            self.copy(enqueue, ordinal, field)?;
        }
        Ok(())
    }

    pub(super) fn readout(&self, enqueue: &Enqueue<'_, '_, '_, '_>, ordinal: usize) -> Result<()> {
        self.failure_layer.set(self.sequence.borrow().ordinal());
        self.sequence.borrow_mut().accept(ordinal, Phase::Readout)?;
        self.copy(enqueue, ordinal, 8)?;
        self.copy(enqueue, ordinal, 9)
    }

    pub(super) fn poison_readout(
        &self,
        enqueue: &Enqueue<'_, '_, '_, '_>,
        shape: [[u32; 3]; 2],
    ) -> Result<()> {
        ensure!(
            shape == [[48, 1, 8], [32, 4, 1]],
            "capture selected recurrence launch shape mismatch"
        );
        for source in &self.sources[5..7] {
            enqueue.copy(source.start, self.poison.pointer(), source.bytes)?;
        }
        Ok(())
    }

    pub(crate) fn layer(&self, ordinal: usize) -> Result<Vec<u8>> {
        self.sequence.borrow().complete()?;
        let bytes = self.raw_layer(ordinal)?;
        self.layout.check_layer(&bytes)?;
        Ok(bytes)
    }

    pub(crate) fn raw_layer(&self, ordinal: usize) -> Result<Vec<u8>> {
        ensure!(ordinal < self.layers.len(), "capture read layer missing");
        let mut bytes = vec![0; self.layout.stride];
        self.buffer
            .download_at(ordinal * self.layout.stride, &mut bytes)?;
        Ok(bytes)
    }

    pub(crate) fn failure_ordinal(&self) -> usize {
        self.failure_layer.get()
    }
}

pub(crate) struct Lease<'a, 'm, 'w, 'ctx> {
    stream: &'a StreamForward<'m, 'w, 'ctx>,
    session: &'a mut Session<'ctx>,
    record: &'a GdnRecord<'m, 'ctx>,
    completion: Completion,
}

impl<'a, 'm, 'w, 'ctx> Lease<'a, 'm, 'w, 'ctx> {
    pub(crate) fn new(
        stream: &'a StreamForward<'m, 'w, 'ctx>,
        session: &'a mut Session<'ctx>,
        width: Width,
    ) -> Result<Self> {
        let record = stream
            .record
            .as_ref()
            .context("capture needs existing GDN record")?;
        ensure!(
            record.capture.borrow().is_none(),
            "capture lease already active"
        );
        let capture = bind(stream, session, width)?;
        *record.capture.borrow_mut() = Some(capture);
        Ok(Self {
            stream,
            session,
            record,
            completion: Completion::default(),
        })
    }

    pub(crate) fn forward(&mut self, tokens: &[u32]) -> Result<super::super::verify::VerifyOutput> {
        let result = self.stream.forward_verify_recorded(tokens, self.session);
        let stream_drain = drain(self.stream);
        crate::kernels::stream_verify_check::recovery_lease::drained(result, (stream_drain, Ok(())))
    }

    pub(crate) fn finish<T>(mut self, operation: Result<T>) -> Result<(Result<T>, Capture<'ctx>)> {
        let result = self.completion.finish(operation, drain(self.stream));
        let capture = self
            .record
            .capture
            .borrow_mut()
            .take()
            .context("capture lease disappeared");
        match capture {
            Ok(capture) => Ok((result, capture)),
            Err(retention) => match result {
                Ok(_) => Err(retention),
                Err(primary) => {
                    Err(primary.context(format!("capture retention failed: {retention:#}")))
                }
            },
        }
    }
}

impl Drop for Lease<'_, '_, '_, '_> {
    fn drop(&mut self) {
        if self.completion.closed {
            return;
        }
        let stream_drain = drain(self.stream);
        if let Err(error) = crate::kernels::stream_verify_check::recovery_lease::release(
            &self.record.capture,
            stream_drain,
        ) {
            tracing::error!(%error, "recovery capture cleanup drain failed");
        }
    }
}
