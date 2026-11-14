//! Exclusive eager target submission. Owners outlive the recorded stream event.
use super::executor::Work;
use super::{
    Head, StreamForward, StreamOutput, decode_graph, graph_drain, layers::Step, verify_graph,
};
use crate::{
    engine::{
        executor::{Decision, SerialBackend},
        session::OwnedTransaction,
    },
    kernels::cuda::driver::{
        Event,
        host_gate::{GateFlight, HostGate, ReleaseHandle, Watchdog, WatchdogReport},
        pending_host_trace,
    },
};
use anyhow::{Context as _, Result, ensure};
use std::{cell::RefCell, rc::Rc, task::Poll, time::Duration};

#[path = "pending_enqueue_order.rs"]
mod enqueue_order;
pub(super) use enqueue_order::GatePlacement;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Retained(u64),
    Recorded(u64),
    Ready(u64),
    Failed,
    Closed,
}

struct Retirement {
    generation: u64,
    phase: Phase,
}

impl Retirement {
    fn new() -> Self {
        Self {
            generation: 0,
            phase: Phase::Idle,
        }
    }

    fn retain(&mut self) -> Result<u64> {
        ensure!(
            self.phase == Phase::Idle,
            "eager forward lease is busy or closed"
        );
        self.generation = self
            .generation
            .checked_add(1)
            .context("eager generation exhausted")?;
        self.phase = Phase::Retained(self.generation);
        Ok(self.generation)
    }

    fn record(&mut self, generation: u64) -> Result<()> {
        ensure!(
            self.phase == Phase::Retained(generation),
            "stale eager event record"
        );
        self.phase = Phase::Recorded(generation);
        Ok(())
    }

    fn observe(&mut self, generation: u64, result: Poll<()>) -> Result<bool> {
        ensure!(
            self.phase == Phase::Recorded(generation),
            "stale eager completion query"
        );
        if result.is_ready() {
            self.phase = Phase::Ready(generation);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn resolve(&mut self, generation: u64) -> Result<()> {
        ensure!(
            self.phase == Phase::Ready(generation),
            "eager readers have not retired"
        );
        self.phase = Phase::Idle;
        Ok(())
    }
}

/// Only synchronization authority is shared; this grants no arena/session access.
pub(super) struct Wait<'ctx> {
    event: Rc<Event<'ctx>>,
    retirement: Rc<RefCell<Retirement>>,
    gate: Rc<RefCell<Option<ReleaseHandle>>>,
    reports: Rc<RefCell<Vec<WatchdogReport>>>,
}

impl Wait<'_> {
    pub(super) fn watchdog_reports(&self) -> Result<Vec<WatchdogReport>> {
        ensure!(
            self.gate.borrow().is_none(),
            "host watchdog has not retired"
        );
        let reports = self.reports.borrow();
        ensure!(
            reports
                .iter()
                .all(|r| r.armed && r.retired && r.joined && r.failure.is_none()),
            "host watchdog completion was not clean"
        );
        Ok(reports.clone())
    }

    pub(super) fn entered(&self) -> Result<()> {
        self.gate
            .borrow()
            .as_ref()
            .context("missing eager host gate")?
            .wait_entered(Duration::from_secs(5))
            .context("eager entered: wait for host callback")
    }

    pub(super) fn release(&self) {
        if let Some(gate) = self.gate.borrow().as_ref() {
            gate.release();
        }
    }

    /// Explicit blocking boundary, separate from submit and the nonblocking query.
    pub(super) fn complete(&self) -> Result<()> {
        ensure!(
            matches!(
                self.retirement.borrow().phase,
                Phase::Recorded(_) | Phase::Ready(_)
            ),
            "no recorded eager event to wait for"
        );
        if let Some(gate) = self.gate.borrow().as_ref() {
            gate.check_watchdog()
                .context("eager complete: before release/event wait")?;
        }
        self.release();
        if let Err(error) = self.event.synchronize() {
            self.retirement.borrow_mut().phase = Phase::Failed;
            return Err(error).context("eager complete: event synchronize");
        }
        if let Some(gate) = self.gate.borrow().as_ref() {
            gate.check_watchdog()
                .context("eager complete: after event synchronize")?;
        }
        Ok(())
    }
}

struct Flight<'ctx> {
    // Stable allocation exists before H2D and survives errors/unwinds through drain.
    bytes: Box<[u8]>,
    transaction: OwnedTransaction,
    step: Step,
    generation: u64,
    gate: Option<(HostGate, GateFlight<'ctx>, Watchdog)>,
}

pub(super) struct EagerBackend<'a, 'm, 'w, 'ctx> {
    stream: &'a mut StreamForward<'m, 'w, 'ctx>,
    event: Rc<Event<'ctx>>,
    retirement: Rc<RefCell<Retirement>>,
    flight: Option<Flight<'ctx>>,
    gated: bool,
    gate_placement: GatePlacement,
    _host_trace: Option<pending_host_trace::Scope>,
    gate_control: Rc<RefCell<Option<ReleaseHandle>>>,
    reports: Rc<RefCell<Vec<WatchdogReport>>>,
}

pub(super) fn ensure_eager(stream: &StreamForward<'_, '_, '_>) -> Result<()> {
    ensure!(
        decode_graph::current()? == decode_graph::Mode::Off
            && verify_graph::current()? == decode_graph::Mode::Off
            && stream.decode_graph.is_none()
            && stream.verify_graph.is_none()
            && !stream.stream.is_capturing()
            && !stream.recording.get(),
        "eager-pending requires decode/verify graphs off and no recording/capture"
    );
    Ok(())
}

impl<'a, 'm, 'w, 'ctx> EagerBackend<'a, 'm, 'w, 'ctx> {
    pub(super) fn new(
        stream: &'a mut StreamForward<'m, 'w, 'ctx>,
        gated: bool,
    ) -> Result<(Self, Wait<'ctx>)> {
        Self::with_gate_placement(stream, gated, GatePlacement::BeforeBody)
    }

    /// Quota denial needs retained owners and a pending completion event, not a
    /// blocked model body. Other eager diagnostics keep the pre-body constructor.
    pub(super) fn new_for_quota(
        stream: &'a mut StreamForward<'m, 'w, 'ctx>,
        placement: GatePlacement,
    ) -> Result<(Self, Wait<'ctx>)> {
        ensure!(
            placement == GatePlacement::BeforeCompletion,
            "quota gate must precede the completion event"
        );
        Self::with_gate_placement(stream, true, placement)
    }

    fn with_gate_placement(
        stream: &'a mut StreamForward<'m, 'w, 'ctx>,
        gated: bool,
        gate_placement: GatePlacement,
    ) -> Result<(Self, Wait<'ctx>)> {
        ensure_eager(stream)?;
        let host_trace = pending_host_trace::Scope::from_env()?;
        let event = Rc::new(Event::new(stream.context)?);
        let retirement = Rc::new(RefCell::new(Retirement::new()));
        let gate_control = Rc::new(RefCell::new(None));
        let reports = Rc::new(RefCell::new(Vec::new()));
        let wait = Wait {
            event: Rc::clone(&event),
            retirement: Rc::clone(&retirement),
            gate: Rc::clone(&gate_control),
            reports: Rc::clone(&reports),
        };
        Ok((
            Self {
                stream,
                event,
                retirement,
                flight: None,
                gated,
                gate_placement,
                _host_trace: host_trace,
                gate_control,
                reports,
            },
            wait,
        ))
    }

    fn prepare(&self, work: &mut Work<'ctx>) -> Result<Flight<'ctx>> {
        let rows = work.tokens.len();
        ensure!(
            (1..=self.stream.max_rows).contains(&rows),
            "invalid eager row count"
        );
        ensure!(
            work.tokens
                .iter()
                .all(|&id| (id as usize) < self.stream.shapes.vocabulary),
            "eager token outside vocabulary"
        );
        ensure!(
            work.session.state.belongs_to(self.stream.context),
            "foreign eager session"
        );
        self.stream
            .v_format
            .ensure_same_storage(work.session.state.v_format())?;
        ensure!(
            work.session
                .cursor
                .past()
                .checked_add(rows)
                .is_some_and(|end| end <= self.stream.rope.positions),
            "eager RoPE extent exceeded"
        );
        let bytes = work
            .tokens
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        work.session.state.ensure_frontier(
            work.session.cursor.past(),
            rows,
            work.session.cursor.capacity(),
        )?;
        let transaction = work.session.cursor.begin_owned(rows)?;
        let step = Step {
            rows: transaction.rows(),
            past: transaction.past()?,
            capacity: transaction.capacity()?,
            cos: self.stream.rope.cos(transaction.past()?)?,
            sin: self.stream.rope.sin(transaction.past()?)?,
        };
        let generation = self.retirement.borrow_mut().retain()?;
        let gate = if self.gated {
            let (gate, release) = HostGate::new();
            // Independent host-only worker acknowledges ARMED before any callback enqueue.
            let watchdog = release.arm_watchdog(Duration::from_secs(30))?;
            *self.gate_control.borrow_mut() = Some(release);
            let flight = gate.prepare(self.stream.context)?;
            Some((gate, flight, watchdog))
        } else {
            None
        };
        Ok(Flight {
            bytes,
            transaction,
            step,
            generation,
            gate,
        })
    }

    fn enqueue_retained(&self, work: &Work<'ctx>) -> Result<()> {
        let flight = self
            .flight
            .as_ref()
            .context("missing retained eager flight")?;
        let step = &flight.step;
        let stream = &*self.stream;
        if let Some(split) = stream.split_attention.as_ref().filter(|_| step.rows <= 8) {
            split.plan(step)?;
        }
        if let Some(staged) = stream.staged_attention.as_ref().filter(|_| step.rows == 1) {
            staged.plan(step)?;
        }
        if let Some(prompt) = stream
            .prompt_attention
            .as_ref()
            .filter(|p| p.admits(step.rows))
        {
            prompt.plan(step)?;
        }
        if let Some(kv) = &stream.kv_fp8 {
            kv.validate_once(&work.session.state, stream.attention_weights(), step)?;
            if let Some(direct) = stream.kv_direct.as_ref().filter(|d| d.admits(step.rows)) {
                direct.plan(step)?;
                direct.validate_input(stream.slots.attention.q_prepared[0], step)?;
            }
        }
        let active = stream.stream.enter()?;
        if let Some((_, gate, _)) = &flight.gate {
            ensure!(
                flight.bytes.len() <= stream.max_rows * 4,
                "eager token upload extent exceeded"
            );
            enqueue_order::enqueue(self.gate_placement, |stage| -> Result<()> {
                pending_host_trace::call(stage.trace_name(), None, None, Some(step.rows), || {
                    match stage {
                        enqueue_order::Stage::H2d => {
                            // SAFETY: Stable flight bytes and exclusive owners
                            // survive completion or the fail-closed backend drain.
                            unsafe { active.copy_from_host(stream.slots.tokens, &flight.bytes) }
                        }
                        enqueue_order::Stage::Gate => stream.stream.host_gate(gate),
                        enqueue_order::Stage::Body => stream.enqueue_body(
                            &active,
                            &work.session.state,
                            step,
                            None,
                            false,
                            false,
                        ),
                        enqueue_order::Stage::Head => {
                            stream.enqueue_head(&active, step.rows, Head::Last)
                        }
                        enqueue_order::Stage::Export => {
                            stream.enqueue_verify_export(&active, Head::Last, step.rows)
                        }
                        enqueue_order::Stage::Event => stream.stream.record_event(&self.event),
                    }
                })?;
                if stage == enqueue_order::Stage::Body {
                    super::prefill_boundary_check::live::body_completed();
                }
                Ok(())
            })?;
        } else {
            stream.enqueue(
                &active,
                &flight.bytes,
                &work.session.state,
                step,
                Head::Last,
                None,
            )?;
            pending_host_trace::call("record_event", None, None, Some(step.rows), || {
                stream.stream.record_event(&self.event)
            })?;
        }
        self.retirement.borrow_mut().record(flight.generation)?;
        Ok(())
    }

    fn completed_output(&self, work: &Work<'ctx>) -> Result<StreamOutput> {
        let flight = self.flight.as_ref().context("missing eager flight")?;
        if let Some(kv) = &self.stream.kv_fp8 {
            kv.check_encode_status(
                &work.session.state,
                self.stream.attention_weights(),
                &flight.step,
            )?;
        }
        self.stream.check_vf16()?;
        Ok(StreamOutput {
            token: self.stream.read_selection()?,
            past: flight.transaction.end(),
            logits: None,
        })
    }
}

impl<'ctx> SerialBackend for EagerBackend<'_, '_, '_, 'ctx> {
    type Work = Work<'ctx>;
    type Handle = u64;
    type Output = StreamOutput;
    type Receipt = Decision;
    type Error = anyhow::Error;

    fn submit(&mut self, work: &mut Self::Work) -> Result<u64> {
        ensure!(self.flight.is_none(), "eager flight already retained");
        ensure_eager(self.stream)?;
        self.flight = Some(self.prepare(work)?);
        self.stream.completed_rows.set(0);
        self.stream.verify_exported.set(0);
        self.stream.recorded.set(None);
        if let Err(error) = self.enqueue_retained(work) {
            self.retirement.borrow_mut().phase = Phase::Failed;
            return Err(error);
        }
        Ok(self
            .flight
            .as_ref()
            .context("missing eager flight")?
            .generation)
    }

    fn poll(&mut self, work: &mut Self::Work, handle: &mut u64) -> Result<Poll<StreamOutput>> {
        let result = (|| {
            ensure!(
                self.flight
                    .as_ref()
                    .is_some_and(|f| f.generation == *handle),
                "stale eager forward handle"
            );
            if let Some(gate) = self.gate_control.borrow().as_ref() {
                gate.check_watchdog()?;
            }
            let ready = self.event.query()?;
            if !self.retirement.borrow_mut().observe(*handle, ready)? {
                return Ok(Poll::Pending);
            }
            let output = self.completed_output(work)?;
            if let Some(gate) = self.gate_control.borrow().as_ref() {
                gate.check_watchdog()?;
            }
            Ok(Poll::Ready(output))
        })();
        if result.is_err() {
            self.retirement.borrow_mut().phase = Phase::Failed;
        }
        result
    }

    fn finish(
        &mut self,
        work: &mut Self::Work,
        handle: &mut u64,
        output: &mut StreamOutput,
        decision: Decision,
    ) -> Result<Decision> {
        ensure!(
            self.retirement.borrow().phase == Phase::Ready(*handle),
            "eager work not retired"
        );
        let flight = self.flight.as_mut().context("missing eager flight")?;
        ensure!(
            flight.generation == *handle && output.past == flight.transaction.end(),
            "stale eager result"
        );
        if let Some((_, gate, watchdog)) = &mut flight.gate {
            ensure!(
                self.gate_control
                    .borrow()
                    .as_ref()
                    .is_some_and(ReleaseHandle::returned),
                "completion event preceded host callback return"
            );
            gate.release();
            gate.retire()?;
            self.reports.borrow_mut().push(watchdog.retired()?);
        }
        flight
            .transaction
            .resolve(&mut work.session.cursor, decision == Decision::Commit)?;
        self.retirement.borrow_mut().resolve(*handle)?;
        self.stream
            .completed_rows
            .set(if decision == Decision::Commit {
                flight.step.rows
            } else {
                0
            });
        self.flight = None;
        self.gate_control.borrow_mut().take();
        Ok(decision)
    }

    fn drain(&mut self) -> Result<()> {
        self.retirement.borrow_mut().phase = Phase::Closed;
        if let Some(release) = self.gate_control.borrow().as_ref() {
            release.release();
        }
        if let Some(flight) = &mut self.flight {
            if let Some((_, gate, watchdog)) = &mut flight.gate {
                watchdog.abort("backend_drain");
                gate.release();
            }
            graph_drain::drain(&self.stream.stream, self.stream.context)?;
            if let Some((_, gate, _)) = &mut flight.gate {
                gate.retire()?;
            }
            self.stream.completed_rows.set(0);
            self.flight = None;
        }
        self.gate_control.borrow_mut().take();
        Ok(())
    }
}

impl Drop for EagerBackend<'_, '_, '_, '_> {
    fn drop(&mut self) {
        // On both-boundary failure graph_drain exits without unwinding. Otherwise
        // even an error means fallback completed before Rust frees the owners.
        if let Err(error) = self.drain() {
            tracing::error!(%error, "eager forward drop required fallback completion");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_retirement_control_requires_record_completion_and_unique_generation() {
        let mut state = Retirement::new();
        let first = state.retain().unwrap();
        assert!(state.retain().is_err());
        assert!(state.resolve(first).is_err());
        assert!(state.observe(first, Poll::Ready(())).is_err());
        state.record(first).unwrap();
        assert!(!state.observe(first, Poll::Pending).unwrap());
        assert!(state.resolve(first).is_err());
        assert!(state.observe(first, Poll::Ready(())).unwrap());
        state.resolve(first).unwrap();
        assert!(state.resolve(first).is_err());
        let next = state.retain().unwrap();
        assert_ne!(first, next);
        assert!(state.record(first).is_err());
        state.record(next).unwrap();
        assert!(state.observe(first, Poll::Ready(())).is_err());
    }

    #[test]
    fn partial_enqueue_failure_and_drain_never_reopen_the_lease() {
        let mut state = Retirement::new();
        let generation = state.retain().unwrap();
        state.phase = Phase::Failed;
        assert!(state.record(generation).is_err());
        assert!(state.observe(generation, Poll::Ready(())).is_err());
        assert!(state.retain().is_err());
        state.phase = Phase::Closed;
        assert!(state.retain().is_err());
        assert!(state.resolve(generation).is_err());
    }
}
