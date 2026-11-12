//! Shared gated enqueue ordering. Completion placement does not block the body.

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(in super::super) enum GatePlacement {
    BeforeBody,
    BeforeCompletion,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    H2d,
    Body,
    Head,
    Export,
    Gate,
    Event,
}

impl Stage {
    pub(super) fn trace_name(self) -> &'static str {
        match self {
            Self::H2d => "h2d",
            Self::Body => "body",
            Self::Head => "head",
            Self::Export => "export",
            Self::Gate => "host_gate",
            Self::Event => "record_event",
        }
    }
}

/// Never gates pageable H2D. Stop at the original error; the backend retains all
/// flight owners, including partial gate/event submissions, until its drain.
pub(super) fn enqueue<E>(
    placement: GatePlacement,
    mut operation: impl FnMut(Stage) -> Result<(), E>,
) -> Result<(), E> {
    use Stage::{Body, Event, Export, Gate, H2d, Head};
    let stages = match placement {
        GatePlacement::BeforeBody => [H2d, Gate, Body, Head, Export, Event],
        GatePlacement::BeforeCompletion => [H2d, Body, Head, Export, Gate, Event],
    };
    for stage in stages {
        operation(stage)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        context_budget::{CapacityError, ContextBudget, Lease},
        executor::{Decision, Error, Event, SerialBackend, SerialExecutor},
    };
    use std::{
        cell::RefCell,
        num::NonZeroUsize,
        rc::{Rc, Weak},
        task::Poll,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Fault {
        ModelAfterGate(Stage),
        Native(Stage),
        Drain,
    }

    #[derive(Default)]
    struct Queue {
        stages: Vec<Stage>,
        closed: bool,
        reject_model_after_gate: bool,
        failure: Option<Stage>,
        event_recorded: bool,
        drain_failure: bool,
        reader: Option<Weak<[u32; 1]>>,
        retired_values: Vec<u32>,
    }

    impl Queue {
        fn enqueue(&mut self, stage: Stage) -> Result<(), Fault> {
            self.stages.push(stage);
            if self.closed
                && self.reject_model_after_gate
                && matches!(stage, Stage::Body | Stage::Head | Stage::Export)
            {
                return Err(Fault::ModelAfterGate(stage));
            }
            if stage == Stage::Gate {
                // A failed native enqueue may still have partial work to drain.
                self.closed = true;
            }
            if self.failure == Some(stage) {
                return Err(Fault::Native(stage));
            }
            if stage == Stage::Event {
                self.event_recorded = true;
            }
            Ok(())
        }

        fn retire(&mut self) -> u32 {
            assert!(!self.closed);
            let values = self.reader.take().unwrap().upgrade().unwrap();
            let value = values[0];
            self.retired_values.push(value);
            value
        }
    }

    struct Work {
        _lease: Lease,
        values: Rc<[u32; 1]>,
    }

    struct Backend {
        queue: Rc<RefCell<Queue>>,
    }

    impl SerialBackend for Backend {
        type Work = Work;
        type Handle = ();
        type Output = u32;
        type Receipt = Decision;
        type Error = Fault;

        fn submit(&mut self, work: &mut Work) -> Result<(), Fault> {
            self.queue.borrow_mut().reader = Some(Rc::downgrade(&work.values));
            enqueue(GatePlacement::BeforeCompletion, |stage| {
                self.queue.borrow_mut().enqueue(stage)
            })
        }

        fn poll(&mut self, _: &mut Work, _: &mut ()) -> Result<Poll<u32>, Fault> {
            let mut queue = self.queue.borrow_mut();
            if queue.closed || !queue.event_recorded {
                return Ok(Poll::Pending);
            }
            Ok(Poll::Ready(queue.retire()))
        }

        fn finish(
            &mut self,
            _: &mut Work,
            _: &mut (),
            output: &mut u32,
            decision: Decision,
        ) -> Result<Decision, Fault> {
            let queue = self.queue.borrow();
            assert!(queue.reader.is_none());
            assert_eq!(queue.retired_values.last(), Some(&*output));
            Ok(decision)
        }

        fn drain(&mut self) -> Result<(), Fault> {
            let mut queue = self.queue.borrow_mut();
            queue.closed = false;
            if queue.drain_failure {
                return Err(Fault::Drain);
            }
            if queue.reader.is_some() {
                queue.retire();
            }
            Ok(())
        }
    }

    struct Fixture {
        executor: SerialExecutor<Backend>,
        queue: Rc<RefCell<Queue>>,
        budget: ContextBudget,
    }

    impl Fixture {
        fn new(failure: Option<Stage>) -> Self {
            let queue = Rc::new(RefCell::new(Queue {
                reject_model_after_gate: true,
                failure,
                ..Queue::default()
            }));
            Self {
                executor: SerialExecutor::new(Backend {
                    queue: Rc::clone(&queue),
                }),
                queue,
                budget: ContextBudget::new(NonZeroUsize::new(1).unwrap()),
            }
        }

        fn work(&self) -> Work {
            Work {
                _lease: self.budget.try_reserve(1).unwrap(),
                values: Rc::new([17]),
            }
        }
    }

    #[test]
    fn terminal_gate_submits_all_model_work_before_closing_the_queue() {
        let mut queue = Queue {
            reject_model_after_gate: true,
            ..Queue::default()
        };
        enqueue(GatePlacement::BeforeCompletion, |stage| {
            queue.enqueue(stage)
        })
        .unwrap();
        assert_eq!(
            queue.stages,
            [
                Stage::H2d,
                Stage::Body,
                Stage::Head,
                Stage::Export,
                Stage::Gate,
                Stage::Event,
            ]
        );
        assert!(queue.closed);
        assert!(queue.event_recorded);
    }

    #[test]
    fn prebody_gate_remains_intentional_and_fails_the_terminal_progress_model() {
        let mut original = Queue::default();
        enqueue(GatePlacement::BeforeBody, |stage| original.enqueue(stage)).unwrap();
        assert_eq!(
            original.stages,
            [
                Stage::H2d,
                Stage::Gate,
                Stage::Body,
                Stage::Head,
                Stage::Export,
                Stage::Event,
            ]
        );
        assert!(original.closed);
        assert!(original.event_recorded);
        let mut constrained = Queue {
            reject_model_after_gate: true,
            ..Queue::default()
        };
        assert_eq!(
            enqueue(GatePlacement::BeforeBody, |stage| constrained
                .enqueue(stage)),
            Err(Fault::ModelAfterGate(Stage::Body))
        );
        assert!(!constrained.event_recorded);
        assert_eq!(constrained.stages, [Stage::H2d, Stage::Gate, Stage::Body]);
    }

    fn assert_failed_enqueue_retains_owners(failed_stage: Stage) {
        let mut fixture = Fixture::new(Some(failed_stage));
        let work = fixture.work();
        let reader = Rc::downgrade(&work.values);
        let ticket = fixture.executor.reserve().unwrap();
        let (error, returned_work) = fixture.executor.submit(&ticket, work).err().unwrap();
        assert_eq!(error, Error::Backend(Fault::Native(failed_stage)));
        assert!(returned_work.is_none());
        assert!(fixture.executor.has_pending_work());
        assert!(fixture.executor.is_poisoned());
        assert!(reader.upgrade().is_some());
        assert_eq!(fixture.budget.used_bytes(), 1);
        assert!(matches!(
            fixture.budget.try_reserve(1),
            Err(CapacityError::Exhausted {
                requested: 1,
                available: 0
            })
        ));
        {
            let mut queue = fixture.queue.borrow_mut();
            assert!(queue.closed);
            assert!(!queue.event_recorded);
            assert_eq!(queue.stages.last(), Some(&failed_stage));
            queue.drain_failure = true;
        }
        assert_drain_retains_then_retires(&mut fixture, &reader);
    }

    fn assert_drain_retains_then_retires(fixture: &mut Fixture, reader: &Weak<[u32; 1]>) {
        assert_eq!(fixture.executor.drain(), Err(Error::Backend(Fault::Drain)));
        assert!(fixture.executor.is_closed());
        assert!(fixture.executor.has_pending_work());
        assert!(reader.upgrade().is_some());
        assert_eq!(fixture.budget.used_bytes(), 1);
        fixture.queue.borrow_mut().drain_failure = false;
        fixture.executor.drain().unwrap();
        assert!(!fixture.executor.has_pending_work());
        assert!(reader.upgrade().is_none());
        assert_eq!(fixture.queue.borrow().retired_values, [17]);
        assert_eq!(fixture.budget.used_bytes(), 0);
    }

    #[test]
    fn gate_error_retains_readers_and_quota_until_successful_drain() {
        assert_failed_enqueue_retains_owners(Stage::Gate);
    }

    #[test]
    fn event_error_retains_readers_and_quota_until_successful_drain() {
        assert_failed_enqueue_retains_owners(Stage::Event);
    }

    #[test]
    fn cancellation_keeps_quota_and_busy_until_terminal_event_retirement() {
        let mut fixture = Fixture::new(None);
        let work = fixture.work();
        let reader = Rc::downgrade(&work.values);
        let ticket = fixture.executor.reserve().unwrap();
        assert!(fixture.executor.submit(&ticket, work).is_ok());
        assert!(matches!(fixture.executor.reserve(), Err(Error::Busy)));
        assert!(fixture.executor.poll(&ticket).unwrap().is_pending());
        fixture.executor.cancel(&ticket).unwrap();
        assert!(fixture.executor.poll(&ticket).unwrap().is_pending());
        assert!(matches!(fixture.executor.reserve(), Err(Error::Busy)));
        assert!(reader.upgrade().is_some());
        assert_eq!(fixture.budget.used_bytes(), 1);
        assert!(matches!(
            fixture.budget.try_reserve(1),
            Err(CapacityError::Exhausted {
                requested: 1,
                available: 0
            })
        ));
        fixture.queue.borrow_mut().closed = false;
        assert_eq!(
            fixture.executor.poll(&ticket).unwrap(),
            Poll::Ready(Event::Discarded(ticket.clone()))
        );
        assert!(reader.upgrade().is_none());
        assert_eq!(fixture.queue.borrow().retired_values, [17]);
        assert_eq!(fixture.budget.used_bytes(), 0);
        assert!(matches!(
            fixture.executor.poll(&ticket),
            Err(Error::StaleTicket)
        ));
        fixture.executor.drain().unwrap();
    }

    #[test]
    fn successful_commit_transfers_the_charge_instead_of_refunding_it() {
        let mut fixture = Fixture::new(None);
        let work = fixture.work();
        let reader = Rc::downgrade(&work.values);
        let ticket = fixture.executor.reserve().unwrap();
        assert!(fixture.executor.submit(&ticket, work).is_ok());
        assert!(fixture.executor.poll(&ticket).unwrap().is_pending());
        fixture.queue.borrow_mut().closed = false;
        assert_eq!(
            fixture.executor.poll(&ticket).unwrap(),
            Poll::Ready(Event::Ready(ticket.clone()))
        );
        assert_eq!(fixture.budget.used_bytes(), 1);
        let committed = fixture.executor.commit(&ticket).unwrap();
        assert_eq!(committed.output, 17);
        assert_eq!(committed.receipt, Decision::Commit);
        assert!(reader.upgrade().is_some());
        assert_eq!(fixture.budget.used_bytes(), 1);
        fixture.executor.drain().unwrap();
        assert_eq!(fixture.budget.used_bytes(), 1);
        drop(committed);
        assert!(reader.upgrade().is_none());
        assert_eq!(fixture.budget.used_bytes(), 0);
    }
}
