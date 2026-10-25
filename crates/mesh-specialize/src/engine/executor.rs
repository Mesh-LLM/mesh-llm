//! One-slot execution ownership, independent of device and sequence restoration.
//!
//! Backend success is the completion authority. Cancellation suppresses publication,
//! not physical execution. Drop drains even after a backend panic/error; failure to
//! prove reader completion aborts rather than freeing owners (including borrows).

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    rc::Rc,
    task::Poll,
};

/// Opaque executor epoch and slot-zero generation. Clones are not new reservations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ticket {
    epoch: Rc<Epoch>,
    generation: u64,
}

#[derive(Debug)]
struct Epoch;

impl PartialEq for Epoch {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for Epoch {}

/// A terminal decision about publication, not rollback of model state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Commit,
    Discard,
}

/// Real serial execution hooks. Implementations may borrow longer-lived resources.
///
/// Work must own or exclusively lease every request resource. `submit` must record
/// partial launches in backend-owned state before returning an error or unwinding.
/// Work/handles may move; asynchronous readers must target stable owned allocations,
/// never addresses inside these movable values. Retained leases must cover readers.
/// No method may release an owner while a physical reader still uses it.
/// `poll` returns Ready only after this handle's readers finish, with its typed
/// output. `finish` resolves the completed handle without starting new readers.
/// `drain` must complete ALL readers, including partial failed submissions, and
/// discard unresolved backend control state. It must remain callable after errors
/// or panics. Calls must be bounded by the adapter's operation/deadline policy;
/// this module never spins, sleeps, or invents a timeout completion.
pub trait SerialBackend {
    type Work;
    type Handle;
    type Output;
    type Receipt;
    type Error;

    fn submit(&mut self, work: &mut Self::Work) -> Result<Self::Handle, Self::Error>;
    fn poll(
        &mut self,
        work: &mut Self::Work,
        handle: &mut Self::Handle,
    ) -> Result<Poll<Self::Output>, Self::Error>;
    fn finish(
        &mut self,
        work: &mut Self::Work,
        handle: &mut Self::Handle,
        output: &mut Self::Output,
        decision: Decision,
    ) -> Result<Self::Receipt, Self::Error>;
    fn drain(&mut self) -> Result<(), Self::Error>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error<E> {
    Closed,
    Poisoned,
    Busy,
    StaleTicket,
    WrongState,
    Cancelled,
    GenerationExhausted,
    Backend(E),
}

/// None means the executor retained submitted work, including partial failure.
pub type SubmissionFailure<B> = (
    Error<<B as SerialBackend>::Error>,
    Option<<B as SerialBackend>::Work>,
);

/// Ready notifications borrow no output; only commit transfers output and owners.
#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    Ready(Ticket),
    Discarded(Ticket),
}

/// Owners and typed output are returned only after successful backend finish.
pub struct Committed<B: SerialBackend> {
    pub work: B::Work,
    pub output: B::Output,
    pub receipt: B::Receipt,
}

struct Active<B: SerialBackend> {
    work: B::Work,
    // None is possible after a partial submit error; only drain is then legal.
    handle: Option<B::Handle>,
    output: Option<B::Output>,
    cancelled: bool,
}

enum Slot<B: SerialBackend> {
    Reserved,
    Submitted(Active<B>),
}

/// Capacity is exactly one, including reservations and ready-but-uncommitted work.
/// Rc epoch identity also keeps this executor on its creating thread.
pub struct SerialExecutor<B: SerialBackend> {
    backend: B,
    epoch: Rc<Epoch>,
    generation: u64,
    slot: Option<Slot<B>>,
    closed: bool,
    poisoned: bool,
    drained: bool,
}

impl<B: SerialBackend> SerialExecutor<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            epoch: Rc::new(Epoch),
            generation: 0,
            slot: None,
            closed: false,
            poisoned: false,
            drained: false,
        }
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn has_pending_work(&self) -> bool {
        self.slot.is_some()
    }

    /// Reserve slot zero. Abandoned reservations must be discarded or drained.
    pub fn reserve(&mut self) -> Result<Ticket, Error<B::Error>> {
        self.usable()?;
        if self.slot.is_some() {
            return Err(Error::Busy);
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::GenerationExhausted)?;
        self.slot = Some(Slot::Reserved);
        Ok(Ticket {
            epoch: Rc::clone(&self.epoch),
            generation: self.generation,
        })
    }

    /// Takes ownership before invoking the backend, including on partial failure.
    /// Rejected (not submitted) work is returned alongside the validation error.
    pub fn submit(&mut self, ticket: &Ticket, work: B::Work) -> Result<(), SubmissionFailure<B>> {
        if let Err(error) = self.validate(ticket) {
            return Err((error, Some(work)));
        }
        if !matches!(self.slot, Some(Slot::Reserved)) {
            return Err((Error::WrongState, Some(work)));
        }
        self.slot = Some(Slot::Submitted(Active {
            work,
            handle: None,
            output: None,
            cancelled: false,
        }));
        self.poisoned = true;
        if let Some(Slot::Submitted(active)) = &mut self.slot {
            match self.backend.submit(&mut active.work) {
                Ok(handle) => active.handle = Some(handle),
                Err(error) => return Err((Error::Backend(error), None)),
            }
        }
        self.poisoned = false;
        Ok(())
    }

    /// One nonblocking backend observation. Ready is repeatable until resolved.
    pub fn poll(&mut self, ticket: &Ticket) -> Result<Poll<Event>, Error<B::Error>> {
        self.validate(ticket)?;
        let Some(Slot::Submitted(active)) = &mut self.slot else {
            return Err(Error::WrongState);
        };
        if active.output.is_none() {
            let handle = active.handle.as_mut().ok_or(Error::WrongState)?;
            self.poisoned = true;
            match self.backend.poll(&mut active.work, handle) {
                Ok(Poll::Pending) => {
                    self.poisoned = false;
                    return Ok(Poll::Pending);
                }
                Ok(Poll::Ready(output)) => active.output = Some(output),
                Err(error) => return Err(Error::Backend(error)),
            }
            self.poisoned = false;
        }
        if active.cancelled {
            self.finish(Decision::Discard)?;
            self.slot = None;
            Ok(Poll::Ready(Event::Discarded(ticket.clone())))
        } else {
            Ok(Poll::Ready(Event::Ready(ticket.clone())))
        }
    }

    /// Cancel publication. In-flight owners remain until poll proves completion.
    pub fn cancel(&mut self, ticket: &Ticket) -> Result<(), Error<B::Error>> {
        self.discard(ticket)
    }

    /// Reserved work is released immediately; submitted work requires completion.
    pub fn discard(&mut self, ticket: &Ticket) -> Result<(), Error<B::Error>> {
        self.validate(ticket)?;
        match &mut self.slot {
            Some(Slot::Reserved) => self.slot = None,
            Some(Slot::Submitted(active)) => {
                active.cancelled = true;
                if active.output.is_some() {
                    self.finish(Decision::Discard)?;
                    self.slot = None;
                }
            }
            None => return Err(Error::StaleTicket),
        }
        Ok(())
    }

    pub fn commit(&mut self, ticket: &Ticket) -> Result<Committed<B>, Error<B::Error>> {
        self.validate(ticket)?;
        let Some(Slot::Submitted(active)) = &self.slot else {
            return Err(Error::WrongState);
        };
        if active.cancelled {
            return Err(Error::Cancelled);
        }
        let receipt = self.finish(Decision::Commit)?;
        match self.slot.take() {
            Some(Slot::Submitted(Active {
                work,
                output: Some(output),
                ..
            })) => Ok(Committed {
                work,
                output,
                receipt,
            }),
            Some(Slot::Reserved | Slot::Submitted(Active { output: None, .. })) | None => {
                Err(Error::WrongState)
            }
        }
    }

    /// Permanently closes admission, then drains before releasing any slot owners.
    /// A failed drain retains everything; a later successful drain permits cleanup,
    /// but never clears poison or reopens this executor.
    pub fn drain(&mut self) -> Result<(), Error<B::Error>> {
        self.closed = true;
        if self.drained {
            return Ok(());
        }
        let was_poisoned = self.poisoned;
        self.poisoned = true;
        self.backend.drain().map_err(Error::Backend)?;
        self.poisoned = was_poisoned;
        self.drained = true;
        self.slot = None;
        Ok(())
    }

    fn finish(&mut self, decision: Decision) -> Result<B::Receipt, Error<B::Error>> {
        let Some(Slot::Submitted(active)) = &mut self.slot else {
            return Err(Error::WrongState);
        };
        let handle = active.handle.as_mut().ok_or(Error::WrongState)?;
        let output = active.output.as_mut().ok_or(Error::WrongState)?;
        self.poisoned = true;
        let receipt = self
            .backend
            .finish(&mut active.work, handle, output, decision)
            .map_err(Error::Backend)?;
        self.poisoned = false;
        Ok(receipt)
    }

    fn usable(&self) -> Result<(), Error<B::Error>> {
        if self.poisoned {
            Err(Error::Poisoned)
        } else if self.closed {
            Err(Error::Closed)
        } else {
            Ok(())
        }
    }

    fn validate(&self, ticket: &Ticket) -> Result<(), Error<B::Error>> {
        self.usable()?;
        if !Rc::ptr_eq(&self.epoch, &ticket.epoch)
            || self.generation != ticket.generation
            || self.slot.is_none()
        {
            return Err(Error::StaleTicket);
        }
        Ok(())
    }
}

impl<B: SerialBackend> Drop for SerialExecutor<B> {
    fn drop(&mut self) {
        if !matches!(catch_unwind(AssertUnwindSafe(|| self.drain())), Ok(Ok(()))) {
            // Leaking this object cannot protect resources borrowed from its caller.
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::{Cell, RefCell},
        collections::VecDeque,
        rc::Weak,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Fault {
        Submit,
        Poll,
        Finish,
        Drain,
        PanicSubmit,
    }

    #[derive(Default)]
    struct Control {
        fault: Cell<Option<Fault>>,
        subscriptions: RefCell<VecDeque<Rc<Cell<bool>>>>,
        effects: RefCell<Vec<i32>>,
        decisions: RefCell<Vec<Decision>>,
        drains: Cell<usize>,
        drops: Cell<usize>,
        readers: Cell<usize>,
    }

    impl Control {
        fn trigger(&self) {
            self.subscriptions
                .borrow_mut()
                .pop_front()
                .unwrap()
                .set(true);
        }
    }

    struct Work {
        values: Rc<Vec<i32>>,
        control: Rc<Control>,
    }

    impl Drop for Work {
        fn drop(&mut self) {
            assert_eq!(
                self.control.readers.get(),
                0,
                "owner released with live reader"
            );
            self.control.drops.set(self.control.drops.get() + 1);
        }
    }

    // A real deferred in-memory reduction: subscribe during submit, then execute
    // once on an explicit event or drain. Tests cannot manufacture its output.
    struct Backend {
        control: Rc<Control>,
        pending: Option<Weak<Vec<i32>>>,
    }

    impl Backend {
        fn execute(&mut self) -> i32 {
            let values = self.pending.take().unwrap().upgrade().unwrap();
            let value = values.iter().sum();
            self.control.effects.borrow_mut().push(value);
            self.control.readers.set(0);
            value
        }
    }

    impl SerialBackend for Backend {
        type Work = Work;
        type Handle = Rc<Cell<bool>>;
        type Output = i32;
        type Receipt = usize;
        type Error = Fault;

        fn submit(&mut self, work: &mut Work) -> Result<Self::Handle, Fault> {
            self.pending = Some(Rc::downgrade(&work.values));
            self.control.readers.set(1);
            let event = Rc::new(Cell::new(false));
            self.control
                .subscriptions
                .borrow_mut()
                .push_back(Rc::clone(&event));
            assert_ne!(self.control.fault.get(), Some(Fault::PanicSubmit));
            if self.control.fault.get() == Some(Fault::Submit) {
                return Err(Fault::Submit);
            }
            Ok(event)
        }

        fn poll(&mut self, _: &mut Work, event: &mut Self::Handle) -> Result<Poll<i32>, Fault> {
            if self.control.fault.get() == Some(Fault::Poll) {
                return Err(Fault::Poll);
            }
            Ok(if event.get() {
                Poll::Ready(self.execute())
            } else {
                Poll::Pending
            })
        }

        fn finish(
            &mut self,
            _: &mut Work,
            _: &mut Self::Handle,
            output: &mut i32,
            decision: Decision,
        ) -> Result<usize, Fault> {
            assert_eq!(self.control.readers.get(), 0);
            assert_eq!(self.control.effects.borrow().last(), Some(&*output));
            if self.control.fault.get() == Some(Fault::Finish) {
                return Err(Fault::Finish);
            }
            self.control.decisions.borrow_mut().push(decision);
            Ok(self.control.decisions.borrow().len())
        }

        fn drain(&mut self) -> Result<(), Fault> {
            self.control.drains.set(self.control.drains.get() + 1);
            if self.control.fault.get() == Some(Fault::Drain) {
                return Err(Fault::Drain);
            }
            if self.pending.is_some() {
                self.execute();
            }
            self.control.subscriptions.borrow_mut().clear();
            Ok(())
        }
    }

    fn setup() -> (SerialExecutor<Backend>, Rc<Control>) {
        let control = Rc::new(Control::default());
        (
            SerialExecutor::new(Backend {
                control: Rc::clone(&control),
                pending: None,
            }),
            control,
        )
    }

    fn submit(executor: &mut SerialExecutor<Backend>, control: &Rc<Control>) -> Ticket {
        let ticket = executor.reserve().unwrap();
        assert!(
            executor
                .submit(
                    &ticket,
                    Work {
                        values: Rc::new(vec![3, -7, 19]),
                        control: Rc::clone(control)
                    }
                )
                .is_ok()
        );
        ticket
    }

    #[test]
    fn committed_output_requires_real_event_and_finish() {
        // Given: owned work and a subscription installed before the trigger.
        let (mut executor, control) = setup();
        let ticket = submit(&mut executor, &control);
        assert_eq!(executor.reserve(), Err(Error::Busy));
        assert!(matches!(executor.commit(&ticket), Err(Error::WrongState)));
        assert_eq!(executor.poll(&ticket), Ok(Poll::Pending));
        assert_eq!(control.drops.get(), 0);
        // When: exact completion is triggered and committed.
        control.trigger();
        assert_eq!(
            executor.poll(&ticket),
            Ok(Poll::Ready(Event::Ready(ticket.clone())))
        );
        assert_eq!(
            executor.poll(&ticket),
            Ok(Poll::Ready(Event::Ready(ticket.clone())))
        );
        let committed = executor.commit(&ticket).unwrap();
        // Then: the actual reduction, finish effect and owner transfer are visible.
        assert_eq!((committed.output, committed.receipt), (15, 1));
        assert_eq!(*control.effects.borrow(), vec![15]);
        assert_eq!(*control.decisions.borrow(), vec![Decision::Commit]);
        assert_eq!(control.drops.get(), 0);
        drop(committed.work);
        assert_eq!(control.drops.get(), 1);
        assert!(matches!(executor.commit(&ticket), Err(Error::StaleTicket)));
    }

    #[test]
    fn cancellation_waits_for_exact_completion_before_discard() {
        // Given.
        let (mut executor, control) = setup();
        let ticket = submit(&mut executor, &control);
        // When.
        executor.cancel(&ticket).unwrap();
        assert!(matches!(executor.commit(&ticket), Err(Error::Cancelled)));
        assert_eq!(executor.poll(&ticket), Ok(Poll::Pending));
        assert_eq!(executor.reserve(), Err(Error::Busy));
        assert_eq!(control.drops.get(), 0);
        control.trigger();
        // Then.
        assert_eq!(
            executor.poll(&ticket),
            Ok(Poll::Ready(Event::Discarded(ticket.clone())))
        );
        assert_eq!(*control.effects.borrow(), vec![15]);
        assert_eq!(*control.decisions.borrow(), vec![Decision::Discard]);
        assert_eq!(control.drops.get(), 1);
        assert!(matches!(executor.commit(&ticket), Err(Error::StaleTicket)));
    }

    #[test]
    fn ready_discard_releases_only_after_finish() {
        // Given.
        let (mut executor, control) = setup();
        let ticket = submit(&mut executor, &control);
        control.trigger();
        assert!(executor.poll(&ticket).unwrap().is_ready());
        // When.
        executor.discard(&ticket).unwrap();
        // Then.
        assert_eq!(control.drops.get(), 1);
        assert_eq!(*control.decisions.borrow(), vec![Decision::Discard]);
    }

    #[test]
    fn reservation_reuse_and_cross_instance_tickets_are_rejected() {
        // Given.
        let (mut executor, _) = setup();
        let (mut other, _) = setup();
        let old = executor.reserve().unwrap();
        let foreign = other.reserve().unwrap();
        assert_ne!(old, foreign);
        assert_eq!(executor.discard(&foreign), Err(Error::StaleTicket));
        // When.
        executor.discard(&old).unwrap();
        let current = executor.reserve().unwrap();
        // Then.
        assert_ne!(old, current);
        assert_eq!(executor.discard(&old), Err(Error::StaleTicket));
        assert_eq!(executor.discard(&foreign), Err(Error::StaleTicket));
        executor.discard(&current).unwrap();
        executor.generation = u64::MAX;
        assert_eq!(executor.reserve(), Err(Error::GenerationExhausted));
    }

    #[test]
    fn consumed_event_cannot_complete_the_next_generation() {
        // Given: the first generation has completed and retired.
        let (mut executor, control) = setup();
        let old = submit(&mut executor, &control);
        control.trigger();
        assert!(executor.poll(&old).unwrap().is_ready());
        executor.discard(&old).unwrap();
        // When: a new generation subscribes, without a new trigger.
        let next = submit(&mut executor, &control);
        // Then: neither the old ticket nor old readiness can retire new work.
        assert_eq!(executor.poll(&old), Err(Error::StaleTicket));
        assert_eq!(executor.poll(&next), Ok(Poll::Pending));
        assert_eq!(control.drops.get(), 1);
    }

    #[test]
    fn failed_submit_poll_and_finish_retain_owners_until_drain() {
        for fault in [Fault::Submit, Fault::Poll, Fault::Finish] {
            // Given.
            let (mut executor, control) = setup();
            let ticket = executor.reserve().unwrap();
            control.fault.set(Some(fault));
            // When.
            let result = executor.submit(
                &ticket,
                Work {
                    values: Rc::new(vec![21, -6]),
                    control: Rc::clone(&control),
                },
            );
            match fault {
                Fault::Submit => {
                    assert!(matches!(result, Err((Error::Backend(Fault::Submit), None))))
                }
                Fault::Poll => {
                    assert!(result.is_ok());
                    assert_eq!(executor.poll(&ticket), Err(Error::Backend(fault)));
                }
                Fault::Finish => {
                    assert!(result.is_ok());
                    control.trigger();
                    assert!(executor.poll(&ticket).unwrap().is_ready());
                    assert!(matches!(
                        executor.commit(&ticket),
                        Err(Error::Backend(Fault::Finish))
                    ));
                }
                Fault::Drain | Fault::PanicSubmit => unreachable!(),
            }
            // Then.
            assert!(executor.is_poisoned());
            assert_eq!(executor.reserve(), Err(Error::Poisoned));
            assert_eq!(control.drops.get(), 0);
            control.fault.set(None);
            executor.drain().unwrap();
            assert_eq!(*control.effects.borrow(), vec![15]);
            assert_eq!(control.drops.get(), 1);
            assert!(executor.is_poisoned());
        }
    }

    #[test]
    fn drain_closes_and_completes_actual_pending_work_before_release() {
        // Given.
        let (mut executor, control) = setup();
        submit(&mut executor, &control);
        // When.
        executor.drain().unwrap();
        executor.drain().unwrap();
        // Then.
        assert!(executor.is_closed());
        assert!(!executor.has_pending_work());
        assert_eq!(executor.reserve(), Err(Error::Closed));
        assert_eq!(*control.effects.borrow(), vec![15]);
        assert_eq!((control.drains.get(), control.drops.get()), (1, 1));
    }

    #[test]
    fn failed_drain_retains_owners_and_never_reopens() {
        // Given.
        let (mut executor, control) = setup();
        submit(&mut executor, &control);
        control.fault.set(Some(Fault::Drain));
        // When.
        assert_eq!(executor.drain(), Err(Error::Backend(Fault::Drain)));
        // Then.
        assert_eq!((control.readers.get(), control.drops.get()), (1, 0));
        assert!(executor.has_pending_work());
        assert!(executor.is_closed());
        assert!(executor.is_poisoned());
        control.fault.set(None);
        executor.drain().unwrap();
        assert_eq!(control.drops.get(), 1);
        assert_eq!(executor.reserve(), Err(Error::Poisoned));
    }

    #[test]
    fn drop_drains_after_partial_submission_panic() {
        // Given.
        let (mut executor, control) = setup();
        control.fault.set(Some(Fault::PanicSubmit));
        // When.
        assert!(catch_unwind(AssertUnwindSafe(|| submit(&mut executor, &control))).is_err());
        assert!(executor.is_poisoned());
        assert_eq!(control.drops.get(), 0);
        drop(executor);
        // Then.
        assert_eq!(*control.effects.borrow(), vec![15]);
        assert_eq!((control.drains.get(), control.drops.get()), (1, 1));
    }

    #[cfg(unix)]
    #[test]
    fn failed_final_drain_aborts_before_dropping_borrowed_owners() {
        use std::os::unix::process::ExitStatusExt;
        const CHILD: &str = "MESH_SPECIALIZE_TEST_FATAL_DRAIN";
        if std::env::var_os(CHILD).is_some() {
            let (mut executor, control) = setup();
            submit(&mut executor, &control);
            control.fault.set(Some(Fault::Drain));
            drop(executor);
            unreachable!("failed final drain must abort");
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "engine::executor::tests::failed_final_drain_aborts_before_dropping_borrowed_owners"])
            .env(CHILD, "1")
            .current_dir(tempfile::tempdir().unwrap().path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status().unwrap();
        assert_eq!(status.signal(), Some(6));
    }
}
