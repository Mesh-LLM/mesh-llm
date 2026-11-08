use super::*;
use std::{cell::RefCell, rc::Rc};

#[derive(Default)]
struct Reduction {
    reductions: Rc<RefCell<Vec<u32>>>,
    decisions: Rc<RefCell<Vec<crate::engine::executor::Decision>>>,
}

impl SerialBackend for Reduction {
    type Work = Work;
    type Handle = ();
    type Output = u32;
    type Receipt = ();
    type Error = std::convert::Infallible;

    fn submit(&mut self, _: &mut Work) -> Result<(), Self::Error> {
        Ok(())
    }
    fn poll(&mut self, work: &mut Work, _: &mut ()) -> Result<Poll<u32>, Self::Error> {
        let sum = work.tokens.iter().sum();
        self.reductions.borrow_mut().push(sum);
        Ok(Poll::Ready(sum))
    }
    fn finish(
        &mut self,
        _: &mut Work,
        _: &mut (),
        _: &mut u32,
        decision: crate::engine::executor::Decision,
    ) -> Result<(), Self::Error> {
        self.decisions.borrow_mut().push(decision);
        Ok(())
    }
    fn drain(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Reports Pending `pending` times, then Ready, like the retiring sequence backend.
struct Split {
    pending: usize,
}

impl SerialBackend for Split {
    type Work = ();
    type Handle = ();
    type Output = ();
    type Receipt = ();
    type Error = std::convert::Infallible;

    fn submit(&mut self, (): &mut ()) -> Result<(), Self::Error> {
        Ok(())
    }
    fn poll(&mut self, (): &mut (), (): &mut ()) -> Result<Poll<()>, Self::Error> {
        if self.pending == 0 {
            return Ok(Poll::Ready(()));
        }
        self.pending -= 1;
        Ok(Poll::Pending)
    }
    fn finish(
        &mut self,
        (): &mut (),
        (): &mut (),
        (): &mut (),
        _: crate::engine::executor::Decision,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    fn drain(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

fn polls(pending: usize) -> Result<usize> {
    let mut executor = SerialExecutor::new(Split { pending });
    let ticket = executor.reserve().unwrap();
    executor.submit(&ticket, ()).unwrap();
    poll_ready(&mut executor, &ticket)
}

#[test]
fn poll_ready_counts_the_retirement_pending_window() {
    // Given/When: a backend that is Pending for 0, 1, or 2 polls.
    // Then: the retirement window (one Pending) is observed; more is an error.
    assert_eq!(polls(0).unwrap(), 0);
    assert_eq!(polls(1).unwrap(), 1);
    assert!(polls(2).is_err());
}

#[test]
fn controls_observe_real_policy_and_discarded_reduction() {
    // Given: the same executor and scheduler as the GPU sequence, with CPU work.
    let backend = Reduction::default();
    let reductions = Rc::clone(&backend.reductions);
    let decisions = Rc::clone(&backend.decisions);
    let mut executor = SerialExecutor::new(backend);
    let mut scheduler = Scheduler::new(nz(1).unwrap(), nz(1).unwrap(), nz(1).unwrap());
    // When: capacity, cancellation, retirement and drain run through the API.
    let report = controls(&mut scheduler, &mut executor, &[3, 5, 7], Instant::now()).unwrap();
    // Then: cancellation suppresses publication, not execution, before refund.
    assert_eq!(*reductions.borrow(), vec![15]);
    assert_eq!(
        *decisions.borrow(),
        vec![crate::engine::executor::Decision::Discard]
    );
    for key in [
        "queue_full_rejected",
        "executor_busy_rejected",
        "admission_blocked_at_capacity",
        "cancel_discarded",
        "waiter_admitted_after_retire",
        "drain_closed",
    ] {
        assert_eq!(report[key], true, "{key}");
    }
    assert_eq!(report["charged_before_retire"], 1);
    assert_eq!(report["charged_after_drain"], 0);
}
