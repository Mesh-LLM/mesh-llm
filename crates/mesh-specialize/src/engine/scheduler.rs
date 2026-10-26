//! Bounded membership, admission fairness, and retained-output accounting.
//!
//! No sessions, tensors, streams, or executor tickets live here. The caller maps
//! scheduler-local IDs to independent sessions and executor-owned work. Membership
//! is a snapshot, not a physical lease. Serialize policy calls with executor events.

use std::{collections::VecDeque, num::NonZeroUsize};

/// Stable scheduler-local identity, never a lane or queue offset. Never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(u64);

/// Admission metadata. Cost uses the caller's fixed reservation unit, e.g. bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestSpec {
    pub prompt_tokens: usize,
    pub output_budget: usize,
    pub reservation_cost: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidRequest,
    QueueFull,
    IdExhausted,
    UnknownRequest,
    WrongState,
    BudgetExceeded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
    Finished,
    Cancelled,
}

struct Queued {
    id: RequestId,
    spec: RequestSpec,
    bypasses: usize,
}

struct Active {
    id: RequestId,
    spec: RequestSpec,
    prefilled: usize,
    remaining: usize,
    phase: Phase,
    capture_pending: bool,
}

/// One bounded prompt chunk. Commit only after executor/session success.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefill {
    pub id: RequestId,
    pub start: usize,
    pub rows: usize,
}

/// License for at most this many retained generated tokens, including stop IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decode {
    pub id: RequestId,
    pub generated_tokens_remaining: usize,
}

/// Finite queue, resident count, and logical reservation ledger. Physical owners
/// remain outside this type, even after cancellation or budget exhaustion.
pub struct Scheduler {
    concurrency: NonZeroUsize,
    queue_limit: NonZeroUsize,
    capacity: NonZeroUsize,
    charged: usize,
    next_id: u64,
    queued: VecDeque<Queued>,
    active: Vec<Active>,
    scan: VecDeque<RequestId>,
    scan_requested: bool,
    prefill_after: Option<RequestId>,
}

impl Scheduler {
    pub fn new(
        concurrency: NonZeroUsize,
        queue_limit: NonZeroUsize,
        capacity: NonZeroUsize,
    ) -> Self {
        Self {
            concurrency,
            queue_limit,
            capacity,
            charged: 0,
            next_id: 0,
            queued: VecDeque::new(),
            active: Vec::new(),
            scan: VecDeque::new(),
            scan_requested: false,
            prefill_after: None,
        }
    }

    /// Reject requests that could never fit alone. No ID is consumed on rejection.
    pub fn enqueue(&mut self, spec: RequestSpec) -> Result<RequestId, Error> {
        if spec.prompt_tokens == 0
            || spec.output_budget == 0
            || spec.reservation_cost == 0
            || spec.reservation_cost > self.capacity.get()
            || spec
                .prompt_tokens
                .checked_add(spec.output_budget - 1)
                .is_none()
        {
            return Err(Error::InvalidRequest);
        }
        if self.queued.len() == self.queue_limit.get() {
            return Err(Error::QueueFull);
        }
        let next = self.next_id.checked_add(1).ok_or(Error::IdExhausted)?;
        let id = RequestId(next);
        self.queued.push_back(Queued {
            id,
            spec,
            bypasses: 0,
        });
        self.next_id = next;
        self.begin_admission_scan();
        Ok(id)
    }

    /// Explicit queue/resource event. Ordinary decode/prefill calls never restart
    /// failed checks. Coalesced events start a new snapshot after the current
    /// finite pass finishes, so repeated enqueues cannot starve its later tickets.
    pub fn begin_admission_scan(&mut self) {
        self.scan_requested = true;
    }

    /// Notify an external capacity change, not ordinary scratch return. This does
    /// not refund any resident charge; only `retire` does that.
    pub fn capacity_changed(&mut self) {
        self.begin_admission_scan();
    }

    pub fn admission_scan_pending(&self) -> bool {
        self.scan_requested || !self.scan.is_empty()
    }

    /// Check at most `concurrency` tickets in one call. False must leave no
    /// physical reservation; true means the caller secured the request's session
    /// reservation. The closure may borrow an executor/session registry but must
    /// not launch work or unwind after reserving. It is never stored here.
    ///
    /// Each eligible ID is checked once per event pass, even when every check
    /// fails. A successful younger admission charges every older queued request
    /// one bypass; the first exhausted allowance fences off all younger IDs.
    pub fn admit(
        &mut self,
        mut reserve: impl FnMut(RequestId, &RequestSpec) -> bool,
    ) -> Vec<RequestId> {
        if self.scan_requested && self.scan.is_empty() {
            self.scan = self.queued.iter().map(|request| request.id).collect();
            self.scan_requested = false;
        }
        let mut admitted = Vec::new();
        for _ in 0..self.concurrency.get() {
            if self.active.len() == self.concurrency.get() {
                break;
            }
            let Some(id) = self.scan.pop_front() else {
                break;
            };
            let Some(index) = self.queued.iter().position(|request| request.id == id) else {
                continue;
            };
            if self
                .queued
                .iter()
                .take(index)
                .any(|request| request.bypasses >= self.concurrency.get())
            {
                continue;
            }
            let spec = self.queued[index].spec;
            if spec.reservation_cost > self.capacity.get() - self.charged || !reserve(id, &spec) {
                continue;
            }
            // This index is present and exclusive under &mut self; no caller can
            // mutate the queue while the callback executes.
            for older in self.queued.iter_mut().take(index) {
                older.bypasses += 1;
            }
            self.queued.retain(|request| request.id != id);
            self.charged += spec.reservation_cost;
            self.active.push(Active {
                id,
                spec,
                prefilled: 0,
                remaining: spec.output_budget,
                phase: Phase::Prefill,
                capture_pending: false,
            });
            admitted.push(id);
        }
        admitted
    }

    /// Rotate by stable ID only after a chunk actually commits. A pending capture
    /// excludes both prompt and decode membership.
    pub fn next_prefill(&self, chunk_rows: NonZeroUsize) -> Option<Prefill> {
        let eligible = || {
            self.active
                .iter()
                .filter(|request| request.phase == Phase::Prefill && !request.capture_pending)
        };
        let request = eligible()
            .filter(|request| Some(request.id) > self.prefill_after)
            .min_by_key(|request| request.id)
            .or_else(|| eligible().min_by_key(|request| request.id))?;
        Some(Prefill {
            id: request.id,
            start: request.prefilled,
            rows: chunk_rows
                .get()
                .min(request.spec.prompt_tokens - request.prefilled),
        })
    }

    /// Record exactly the completed chunk, never a planned or failed launch.
    pub fn prefill_committed(&mut self, chunk: Prefill) -> Result<(), Error> {
        let request = self.active_mut(chunk.id)?;
        if request.phase != Phase::Prefill
            || request.capture_pending
            || chunk.rows == 0
            || chunk.start != request.prefilled
            || chunk.rows > request.spec.prompt_tokens - request.prefilled
        {
            return Err(Error::WrongState);
        }
        request.prefilled += chunk.rows;
        if request.prefilled == request.spec.prompt_tokens {
            request.phase = Phase::Decode;
        }
        self.prefill_after = Some(chunk.id);
        Ok(())
    }

    pub fn decode_membership(&self) -> Vec<Decode> {
        self.active
            .iter()
            .filter(|request| {
                request.phase == Phase::Decode && !request.capture_pending && request.remaining > 0
            })
            .map(|request| Decode {
                id: request.id,
                generated_tokens_remaining: request.remaining,
            })
            .collect()
    }

    /// Call after executor commit with the actual retained token slice, including
    /// a retained EOS/stop token and excluding rejected speculative suffixes.
    /// The first output from final prefill must also pass through this method.
    /// `terminal` suppresses future membership even when a stop precedes the limit.
    pub fn output_committed<T>(
        &mut self,
        id: RequestId,
        retained: &[T],
        terminal: bool,
    ) -> Result<(), Error> {
        let request = self.active_mut(id)?;
        if request.phase != Phase::Decode || request.capture_pending {
            return Err(Error::WrongState);
        }
        if retained.len() > request.remaining {
            return Err(Error::BudgetExceeded);
        }
        request.remaining -= retained.len();
        if terminal || request.remaining == 0 {
            request.phase = Phase::Finished;
        }
        Ok(())
    }

    /// Capture completion clears this gate; setting it has an immediate effect on
    /// membership. It never frees a session or changes its committed cursor.
    pub fn set_capture_pending(&mut self, id: RequestId, pending: bool) -> Result<(), Error> {
        self.active_mut(id)?.capture_pending = pending;
        Ok(())
    }

    /// Queued cancellation removes admission tickets. Resident cancellation only
    /// suppresses membership/publication; the caller also cancels executor work.
    pub fn cancel(&mut self, id: RequestId) -> Result<(), Error> {
        if self.queued.iter().any(|request| request.id == id) {
            self.queued.retain(|request| request.id != id);
            self.scan.retain(|ticket| *ticket != id);
            self.begin_admission_scan();
        } else {
            self.active_mut(id)?.phase = Phase::Cancelled;
        }
        Ok(())
    }

    /// Call ONLY after executor completion/discard/drain and physical reservation
    /// release. Also usable for an admission rolled back before any submission.
    /// This is the explicit capacity refund, not an in-flight cancellation hook.
    /// Returns the exact released logical cost and starts a fresh admission pass.
    pub fn retire(&mut self, id: RequestId) -> Result<usize, Error> {
        let index = self
            .active
            .iter()
            .position(|request| request.id == id)
            .ok_or(Error::UnknownRequest)?;
        let request = self.active.remove(index);
        self.charged -= request.spec.reservation_cost;
        self.begin_admission_scan();
        Ok(request.spec.reservation_cost)
    }

    pub fn charged_capacity(&self) -> usize {
        self.charged
    }

    fn active_mut(&mut self, id: RequestId) -> Result<&mut Active, Error> {
        self.active
            .iter_mut()
            .find(|request| request.id == id)
            .ok_or(Error::UnknownRequest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn policy(concurrency: usize, capacity: usize) -> Scheduler {
        Scheduler::new(nz(concurrency), nz(16), nz(capacity))
    }

    fn spec(cost: usize) -> RequestSpec {
        RequestSpec {
            prompt_tokens: 4,
            output_budget: 5,
            reservation_cost: cost,
        }
    }

    fn ready(scheduler: &mut Scheduler, id: RequestId) {
        scheduler
            .prefill_committed(Prefill {
                id,
                start: 0,
                rows: 4,
            })
            .unwrap();
    }

    #[test]
    fn failed_checks_end_the_pass_without_consuming_bypasses() {
        // Given: a blocked oldest and more tickets than the per-call check bound.
        let mut scheduler = policy(2, 10);
        let ids: Vec<_> = (0..5)
            .map(|_| scheduler.enqueue(spec(1)).unwrap())
            .collect();
        let mut checked = Vec::new();
        // When: failures consume the finite pass, not fairness allowance.
        for _ in 0..3 {
            assert!(
                scheduler
                    .admit(|id, _| {
                        checked.push(id);
                        false
                    })
                    .is_empty()
            );
        }
        // Then: all candidates get a turn; ordinary calls cannot repeat failures.
        assert_eq!(checked, ids);
        assert!(!scheduler.admission_scan_pending());
        assert!(
            scheduler
                .admit(|_, _| panic!("failed pass restarted"))
                .is_empty()
        );
        scheduler.capacity_changed();
        assert_eq!(scheduler.admit(|id, _| id == ids[1]), vec![ids[1]]);
        assert_eq!(scheduler.queued.front().unwrap().bypasses, 1);
    }

    #[test]
    fn largest_request_blocks_younger_admissions_after_bounded_bypasses() {
        // Given: two tiny residents prevent the largest request from fitting.
        let mut scheduler = policy(2, 10);
        let residents: Vec<_> = (0..2)
            .map(|_| scheduler.enqueue(spec(1)).unwrap())
            .collect();
        assert_eq!(scheduler.admit(|_, _| true), residents);
        let large = scheduler.enqueue(spec(10)).unwrap();
        let young: Vec<_> = (0..4)
            .map(|_| scheduler.enqueue(spec(1)).unwrap())
            .collect();
        // When: two younger successes spend the largest request's full allowance.
        for (old, new) in residents.iter().zip(&young) {
            scheduler.retire(*old).unwrap();
            assert_eq!(scheduler.admit(|_, _| true), vec![*new]);
        }
        scheduler.retire(young[0]).unwrap();
        assert!(scheduler.admit(|_, _| true).is_empty());
        assert!(scheduler.admit(|_, _| true).is_empty());
        // Then: capacity can accumulate rather than being stolen indefinitely.
        scheduler.retire(young[1]).unwrap();
        // Finish the old pass before consuming the coalesced capacity event.
        assert!(scheduler.admit(|_, _| true).is_empty());
        assert_eq!(scheduler.admit(|_, _| true), vec![large]);
        assert_eq!(scheduler.charged_capacity(), 10);
    }

    #[test]
    fn cancellation_keeps_capacity_until_explicit_retirement() {
        // Given: active and queued identities survive removal of a queue neighbor.
        let mut scheduler = policy(1, 10);
        let active = scheduler.enqueue(spec(10)).unwrap();
        assert_eq!(scheduler.admit(|_, _| true), vec![active]);
        ready(&mut scheduler, active);
        let cancelled = scheduler.enqueue(spec(1)).unwrap();
        let survivor = scheduler.enqueue(spec(10)).unwrap();
        // When: cancellation suppresses both future admission and membership.
        scheduler.cancel(cancelled).unwrap();
        scheduler.cancel(active).unwrap();
        // Then: even cancelled residents occupy the bound until completion refund.
        assert!(scheduler.decode_membership().is_empty());
        assert!(scheduler.next_prefill(nz(2)).is_none());
        assert_eq!(
            scheduler.output_committed(active, &[1], false),
            Err(Error::WrongState)
        );
        assert_eq!(scheduler.charged_capacity(), 10);
        assert!(
            scheduler
                .admit(|_, _| panic!("in-flight capacity reused"))
                .is_empty()
        );
        assert_eq!(scheduler.retire(active), Ok(10));
        assert_eq!(scheduler.admit(|_, _| true), vec![survivor]);
        assert_eq!(scheduler.retire(active), Err(Error::UnknownRequest));
        assert_eq!(scheduler.cancel(cancelled), Err(Error::UnknownRequest));
    }

    #[test]
    fn completed_prefill_chunks_rotate_and_capture_excludes_membership() {
        // Given.
        let mut scheduler = policy(2, 10);
        let a = scheduler.enqueue(spec(1)).unwrap();
        let b = scheduler.enqueue(spec(1)).unwrap();
        assert_eq!(scheduler.admit(|_, _| true), vec![a, b]);
        // When: actual chunks, rather than selection calls, advance rotation.
        let first = scheduler.next_prefill(nz(2)).unwrap();
        assert_eq!(scheduler.next_prefill(nz(2)), Some(first));
        scheduler.prefill_committed(first).unwrap();
        let second = scheduler.next_prefill(nz(4)).unwrap();
        assert_eq!(second.id, b);
        scheduler.prefill_committed(second).unwrap();
        scheduler.set_capture_pending(a, true).unwrap();
        scheduler.set_capture_pending(b, true).unwrap();
        // Then.
        assert!(scheduler.next_prefill(nz(2)).is_none());
        assert!(scheduler.decode_membership().is_empty());
        scheduler.set_capture_pending(a, false).unwrap();
        assert_eq!(
            scheduler.next_prefill(nz(2)),
            Some(Prefill {
                id: a,
                start: 2,
                rows: 2
            })
        );
        scheduler.set_capture_pending(b, false).unwrap();
        assert_eq!(
            scheduler.decode_membership(),
            vec![Decode {
                id: b,
                generated_tokens_remaining: 5
            }]
        );
        assert_eq!(scheduler.prefill_committed(first), Err(Error::WrongState));
    }

    #[test]
    fn retained_outputs_including_stop_charge_actual_budget() {
        // Given: budget 5, including the first output from final prefill.
        let mut scheduler = policy(2, 10);
        let a = scheduler.enqueue(spec(1)).unwrap();
        let b = scheduler.enqueue(spec(1)).unwrap();
        assert_eq!(scheduler.admit(|_, _| true), vec![a, b]);
        ready(&mut scheduler, a);
        ready(&mut scheduler, b);
        // When: accepted output, not proposal count or round count, is committed.
        scheduler.output_committed(a, &[11], false).unwrap();
        scheduler.output_committed(b, &[12, 13, 14], false).unwrap();
        // Then: each session has its own license, and an overcommit is atomic.
        assert_eq!(
            scheduler.decode_membership(),
            vec![
                Decode {
                    id: a,
                    generated_tokens_remaining: 4
                },
                Decode {
                    id: b,
                    generated_tokens_remaining: 2
                },
            ]
        );
        assert_eq!(
            scheduler.output_committed(b, &[1, 2, 3], false),
            Err(Error::BudgetExceeded)
        );
        scheduler.output_committed(b, &[15, 99], true).unwrap();
        assert_eq!(scheduler.active_mut(b).unwrap().remaining, 0);
        scheduler.output_committed(a, &[99], true).unwrap();
        assert_eq!(scheduler.active_mut(a).unwrap().remaining, 3);
        assert!(scheduler.decode_membership().is_empty());
        assert_eq!(scheduler.charged_capacity(), 2);
        assert_eq!(
            scheduler.output_committed(a, &[1], false),
            Err(Error::WrongState)
        );
    }

    #[test]
    fn invalid_and_bounded_requests_do_not_consume_identity() {
        // Given.
        let mut scheduler = Scheduler::new(nz(1), nz(1), nz(10));
        // When.
        for invalid in [
            spec(11),
            spec(0),
            RequestSpec {
                prompt_tokens: 0,
                ..spec(1)
            },
            RequestSpec {
                output_budget: 0,
                ..spec(1)
            },
            RequestSpec {
                prompt_tokens: usize::MAX,
                output_budget: 2,
                ..spec(1)
            },
        ] {
            assert_eq!(scheduler.enqueue(invalid), Err(Error::InvalidRequest));
        }
        // Then.
        assert_eq!(scheduler.enqueue(spec(1)), Ok(RequestId(1)));
        assert_eq!(scheduler.enqueue(spec(1)), Err(Error::QueueFull));
        scheduler.cancel(RequestId(1)).unwrap();
        assert_eq!(scheduler.enqueue(spec(1)), Ok(RequestId(2)));
    }

    #[test]
    fn queue_events_cannot_restart_a_pass_before_later_tickets() {
        // Given: the tail fits, but the first two external reservation checks fail.
        let mut scheduler = policy(1, 10);
        let a = scheduler.enqueue(spec(1)).unwrap();
        let b = scheduler.enqueue(spec(1)).unwrap();
        let tail = scheduler.enqueue(spec(1)).unwrap();
        let mut checked = Vec::new();
        // When: every step also receives a queue event that would restart FIFO.
        for step in 0..3 {
            scheduler.enqueue(spec(1)).unwrap();
            let admitted = scheduler.admit(|id, _| {
                checked.push(id);
                id == tail
            });
            assert_eq!(admitted, if step == 2 { vec![tail] } else { vec![] });
        }
        // Then: a finite ticket snapshot still reaches the fitting tail.
        assert_eq!(checked, vec![a, b, tail]);
        assert_eq!(scheduler.active[0].id, tail);
    }

    #[test]
    fn prefill_rotation_uses_ticket_order_not_admission_order() {
        // Given: an older ticket is admitted after a younger one.
        let mut scheduler = policy(2, 10);
        let a = scheduler.enqueue(spec(1)).unwrap();
        let b = scheduler.enqueue(spec(1)).unwrap();
        assert_eq!(scheduler.admit(|id, _| id == b), vec![b]);
        scheduler.capacity_changed();
        assert_eq!(scheduler.admit(|_, _| true), vec![a]);
        // When.
        let first = scheduler.next_prefill(nz(1)).unwrap();
        scheduler.prefill_committed(first).unwrap();
        // Then: the lower-ID request cannot disappear behind insertion order.
        assert_eq!(first.id, a);
        assert_eq!(scheduler.next_prefill(nz(1)).unwrap().id, b);
    }

    #[test]
    fn cancelling_exhausted_fairness_fence_admits_waiting_tail() {
        // Given: two younger admissions exhaust the oldest ticket's allowance.
        let mut scheduler = policy(2, 10);
        let oldest = scheduler.enqueue(spec(10)).unwrap();
        let a = scheduler.enqueue(spec(1)).unwrap();
        let b = scheduler.enqueue(spec(1)).unwrap();
        let tail = scheduler.enqueue(spec(1)).unwrap();
        assert_eq!(scheduler.admit(|id, _| id != oldest), vec![a]);
        assert_eq!(scheduler.admit(|_, _| true), vec![b]);
        assert_eq!(scheduler.retire(a), Ok(1));
        assert!(
            scheduler
                .admit(|_, _| panic!("exhausted fairness fence bypassed"))
                .is_empty()
        );
        // When: cancelling the protected ticket removes its admission fence.
        scheduler.cancel(oldest).unwrap();
        // Then: the coalesced event reaches the tail without charging cancellation.
        let mut checked = Vec::new();
        assert_eq!(
            scheduler.admit(|id, _| {
                checked.push(id);
                true
            }),
            vec![tail]
        );
        assert_eq!(checked, vec![tail]);
        assert_eq!(scheduler.charged_capacity(), 2);
        assert!(!scheduler.admission_scan_pending());
    }

    #[test]
    fn cancelled_resident_refunds_only_its_cost_under_capacity_pressure() {
        // Given: a free resident slot cannot fit the waiting reservation.
        let mut scheduler = policy(3, 10);
        let cancelled = scheduler.enqueue(spec(6)).unwrap();
        let neighbor = scheduler.enqueue(spec(3)).unwrap();
        assert_eq!(scheduler.admit(|_, _| true), vec![cancelled, neighbor]);
        let waiting = scheduler.enqueue(spec(5)).unwrap();
        scheduler.set_capture_pending(cancelled, true).unwrap();
        scheduler.cancel(cancelled).unwrap();
        scheduler.capacity_changed();
        assert_eq!(scheduler.charged_capacity(), 9);
        assert!(
            scheduler
                .admit(|_, _| panic!("logical capacity exceeded before retirement"))
                .is_empty()
        );
        // When: physical release is acknowledged for just the cancelled resident.
        assert_eq!(scheduler.retire(cancelled), Ok(6));
        // Then: its exact refund admits the waiter and preserves its neighbor.
        assert_eq!(scheduler.charged_capacity(), 3);
        assert_eq!(scheduler.retire(cancelled), Err(Error::UnknownRequest));
        assert_eq!(scheduler.charged_capacity(), 3);
        assert_eq!(scheduler.admit(|_, _| true), vec![waiting]);
        assert_eq!(scheduler.charged_capacity(), 8);
        assert_eq!(scheduler.retire(neighbor), Ok(3));
        assert_eq!(scheduler.charged_capacity(), 5);
        assert_eq!(scheduler.retire(waiting), Ok(5));
        assert_eq!(scheduler.charged_capacity(), 0);
    }

    #[test]
    fn final_prefill_output_exhaustion_keeps_resident_slot_until_retirement() {
        // Given: the first final-prefill output is the entire output allowance.
        let mut scheduler = policy(1, 10);
        let active = scheduler
            .enqueue(RequestSpec {
                output_budget: 1,
                ..spec(6)
            })
            .unwrap();
        assert_eq!(scheduler.admit(|_, _| true), vec![active]);
        ready(&mut scheduler, active);
        let waiting = scheduler.enqueue(spec(4)).unwrap();
        // When: output exhausts the budget without an explicit stop signal.
        scheduler.output_committed(active, &[11], false).unwrap();
        // Then: membership ends, but neither reservation nor resident slot is free.
        assert!(scheduler.decode_membership().is_empty());
        assert!(scheduler.next_prefill(nz(1)).is_none());
        assert_eq!(scheduler.charged_capacity(), 6);
        assert_eq!(
            scheduler.output_committed(active, &[12], false),
            Err(Error::WrongState)
        );
        scheduler.capacity_changed();
        assert!(
            scheduler
                .admit(|_, _| panic!("finished resident slot reused before retirement"))
                .is_empty()
        );
        assert_eq!(scheduler.retire(active), Ok(6));
        assert_eq!(scheduler.charged_capacity(), 0);
        assert_eq!(scheduler.admit(|_, _| true), vec![waiting]);
        assert_eq!(scheduler.charged_capacity(), 4);
    }
}
