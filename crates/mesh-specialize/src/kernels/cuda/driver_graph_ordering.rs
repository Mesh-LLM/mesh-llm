//! Device-side ordering between an owned stream and the legacy default stream.
use super::{Stream, ensure_no_capture};
use crate::kernels::cuda::driver::{Context, CuResult, Event, check_cuda, load_symbol};
use anyhow::{Result, ensure};
use std::{ffi::c_void, ptr};

type CuStreamWaitEventFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u32) -> CuResult;

/// Request-owned events; neither handoff waits for GPU completion on the host.
pub(in crate::kernels::cuda) struct LegacyOrdering<'ctx> {
    ready: Event<'ctx>,
    finished: Event<'ctx>,
    wait: CuStreamWaitEventFn,
}

impl<'ctx> LegacyOrdering<'ctx> {
    pub(in crate::kernels::cuda) fn new(context: &'ctx Context) -> Result<Self> {
        // Resolve only for this opt-in owner, not when loading the default driver.
        let wait = load_symbol(&context.api._library, b"cuStreamWaitEvent\0")?;
        Ok(Self {
            ready: Event::new(context)?,
            finished: Event::new(context)?,
            wait,
        })
    }

    /// Order earlier legacy work, including uploads, before future stream work.
    pub(in crate::kernels::cuda) fn wait_for_legacy(&self, stream: &Stream<'_>) -> Result<()> {
        self.validate(stream)?;
        self.ready.record()?;
        let _current = stream.context.activate()?;
        // SAFETY: The event and stream are live in the checked context. Zero flags
        // enqueue a dependency on the most recent record without retaining host data.
        check_cuda(
            unsafe { (self.wait)(stream.raw, self.ready.raw, 0) },
            "cuStreamWaitEvent (legacy to graph)",
        )
    }

    /// Order future legacy work (notably blocking D2H) after this stream's work.
    /// This is not a host completion boundary: owners must survive the read/drain.
    pub(in crate::kernels::cuda) fn release_to_legacy(&self, stream: &Stream<'_>) -> Result<()> {
        self.validate(stream)?;
        self.finished.record_on(stream.raw)?;
        let _current = stream.context.activate()?;
        // SAFETY: The event belongs to the current context; null selects its legacy
        // stream. The wait snapshots this record even if the event is reused later.
        check_cuda(
            unsafe { (self.wait)(ptr::null_mut(), self.finished.raw, 0) },
            "cuStreamWaitEvent (graph to legacy)",
        )
    }

    fn validate(&self, stream: &Stream<'_>) -> Result<()> {
        ensure_no_capture("order the legacy and graph streams")?;
        ensure!(
            stream.belongs_to(self.ready.context),
            "CUDA stream ordering requires the event's context"
        );
        Ok(())
    }
}
