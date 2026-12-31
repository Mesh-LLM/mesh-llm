//! A planned split swap may pause admissions, but it never forces an unload.
use super::{InstanceLifecycleRecord, InstanceLifecycleState, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DrainOwner {
    Unload,
    Cutover,
}

impl InstanceLifecycleRecord {
    pub(in crate::runtime) fn begin_cutover_drain(&mut self, deadline: Instant) -> bool {
        if Instant::now() >= deadline
            || self.state != InstanceLifecycleState::Serving
            || self
                .transition_to(InstanceLifecycleState::Draining)
                .is_err()
        {
            return false;
        }
        self.drain_owner = Some(DrainOwner::Cutover);
        self.drain_deadline = Some(deadline);
        true
    }

    pub(in crate::runtime) fn owns_cutover_drain(&self, deadline: Instant) -> bool {
        self.state == InstanceLifecycleState::Draining
            && self.drain_owner == Some(DrainOwner::Cutover)
            && self.drain_deadline == Some(deadline)
    }

    /// This is the sole reversible drain. Keep the existing tracker so that
    /// a long-running request is still counted by the next drain.
    pub(in crate::runtime) fn cancel_cutover_drain(&mut self, deadline: Instant) {
        if self.owns_cutover_drain(deadline) {
            self.drain_owner = None;
            self.drain_deadline = None;
            self.record_transition(
                InstanceLifecycleState::Draining,
                InstanceLifecycleState::Serving,
            );
        }
    }
}
