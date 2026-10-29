use crate::kernels::request_timing::{
    CompletedGroup, CompletionPolicy, RequestTiming, RequestTimingReport, TimingContract,
    monotonic_now_ns,
};
use anyhow::Result;

pub(super) struct RequestClock {
    timing: RequestTiming,
    ordinal: usize,
}

impl RequestClock {
    pub(super) fn new() -> Self {
        Self {
            timing: RequestTiming::new(TimingContract::RawIdsCallReturnV2, monotonic_now_ns()),
            ordinal: 0,
        }
    }

    pub(super) fn publish(&mut self, retained: usize, terminal: bool) -> Result<()> {
        self.timing.record_ready_group(
            CompletedGroup {
                ordinal: self.ordinal,
                cumulative_retained_outputs: retained,
                terminal,
                completion_policy: CompletionPolicy::HostObserved,
            },
            monotonic_now_ns(),
        )?;
        self.ordinal += 1;
        Ok(())
    }

    pub(super) fn readers_complete(&mut self) -> Result<()> {
        self.timing.record_readers_complete(monotonic_now_ns())?;
        Ok(())
    }

    pub(super) fn owners_released(&mut self) -> Result<()> {
        self.timing.record_owners_released(monotonic_now_ns())?;
        Ok(())
    }

    pub(super) fn returned(mut self) -> Result<RequestTimingReport> {
        self.timing.record_result_return(monotonic_now_ns())?;
        Ok(self.timing.finish()?)
    }
}
