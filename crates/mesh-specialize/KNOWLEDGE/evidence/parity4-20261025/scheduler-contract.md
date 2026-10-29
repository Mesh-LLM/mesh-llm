# Bounded request scheduling contract, 2026-10-25

Status: parent registered the callable policy and ran its eight deterministic
tests successfully. Host and cross-Linux warning-denying Clippy passed. A real
CUDA adapter now rotates independent target sessions through the serial executor,
charges selected output tokens, compares against cold requests, and retires actual
owners before refunding reservations. BF16 eager hardware passed twenty actual
forwards, alternating prefill owners, three selected outputs per request, queued
cancellation, exact cold-owner IDs, and two post-release refunds. The remaining
KV/graph partitions are queued. This does not establish CUDA batching or complete
NInfer runtime parity.

## Inspected contracts

The retained reference root is
`/tmp/ninfer-parity-ulw.eusdSw/runtime-tmp/ninfer-runtime/`.
The existing `reference-contract.json` records reference revision
`2c94555b8a74c3feff25df8a50b767c22961e559`. That metadata is the attribution,
not a fresh checkout or binary identity verification in this task.

- `engine/scheduler.h:66-100` builds decode membership from ready, non-capture
  requests with nonzero generation budgets. `:129-146` selects and rotates
  prefill lanes. `:148-219` contains explicit admission scans, stable ticket
  tracking, and successful-admission-only bypass accounting. Physical stores
  own reservations, as the header's opening comment specifies.
- `engine/generation_budget.h` subtracts committed tokens from remaining budget.
  `engine/engine_execution.inl:183-218` commits accepted tokens only for
  non-cancelled rows and then transitions terminal requests out of membership.
- Actual Rust `src/engine/executor.rs:157-304` reserves, submits, polls, commits,
  discards, and drains physical work. Cancellation retains submitted owners
  until completion. Its capacity is one execution unit, not the number of
  resident sessions that a scheduler may interleave.
- Actual Rust `src/engine/session.rs:62-151` validates bounded cursor transactions;
  commit advances the cursor and abandoned transactions poison it.
- `src/engine/prefill_chunks.rs` documents that the first generated output comes
  from final prefill. It must still consume output budget, although it does not
  require another prompt row.

The retained runtime subtree contains no test files. Searches for scheduler,
bypass, and livelock tests there found none. The nearest inspected Rust tests
are `executor::tests::committed_output_requires_real_event_and_finish`,
`cancellation_waits_for_exact_completion_before_discard`, and session tests
`successful_transactions_advance_only_when_committed` and
`dropping_an_uncommitted_transaction_poisons_the_cursor`. They are ownership
and cursor evidence, not scheduling or multi-session hardware evidence.

## Implemented policy and bounds

`src/engine/scheduler.rs` stores only metadata. `RequestId` is a private-field,
monotonically allocated scheduler-local ticket. IDs never depend on queue position
or lane and are not reused after cancellation or retirement. A parent with more
than one scheduler must keep its registry scoped to the corresponding scheduler.
Requests carry prompt length, output budget, and caller-defined reservation cost.
Zero fields, prompt/output cursor overflow, and cost larger than total capacity
are rejected before consuming an ID. Queue size and active count are separately
bounded by nonzero constructor limits. Costs use one fixed caller-selected unit,
such as bytes, and are not assumed to equal prompt tokens.

An admission event snapshots the finite queue. Each `admit` invocation removes
at most concurrency tickets from that pass and admits at most the free resident
count. Local capacity failure or a false reservation callback consumes a scan
ticket but no bypass allowance. The callback is invoked only for candidates that
fit the logical capacity and fairness fence. It must return true only after
securing a real reservation, false without retaining one, and must not unwind
after securing it. Backend errors and partial allocations must be resolved in
the caller before it reports an outcome. The callback is neither stored nor
given ownership of GPU resources by the policy.

Each younger success increments every older queued request's bypass counter.
After concurrency successes bypass a request, no younger request can enter until
that request is admitted or cancelled. This protects even the largest queued
request. Existing active requests keep executing and retiring; new small jobs
cannot indefinitely consume their returned capacity. No speculative reservation,
eviction, restoration, or preemption is simulated.

Unlike the pinned candidate-vector API, which can recheck its head while visiting
younger tickets, this callable pass checks each snapshot ID at most once. Events
received during an unfinished pass are coalesced until it finishes. This avoids
restarting at a failed head on every arrival. Ordinary prefill/decode calls never
request another scan. Explicit queue changes, `capacity_changed`, and `retire`
start or request a new pass. `capacity_changed` changes no logical charge.

Liveness is conditional on the parent continuing finite passes, real reservation
availability eventually changing, and admitted work eventually retiring. An
external reservation failure forever cannot promise eventual admission. Within
those conditions, each pass is finite, every eligible snapshot ID gets a check,
and each queued ID can suffer at most concurrency successful younger admissions.
Repeated external events cannot indefinitely reset an unfinished pass. Once a
large protected request fits and its reservation succeeds, its ticket is reached.

Prefill selection rotates in stable-ID order after committed chunks only, not
after merely selecting work. Decode membership carries each request's remaining
budget, never a round count or configured original limit. `output_committed`
subtracts the actual retained slice length, including a retained stop token,
excluding rejected proposals, and including output from final prefill. Over-budget
commits fail before mutation. A terminal stop or exhaustion removes membership
but retains the capacity charge. Capture-pending excludes prefill and decode.

Queued cancellation removes both queue membership and scan tickets. Active
cancellation removes future membership and rejects output publication, but does
not refund cost or free a resident slot. Only explicit `retire`, called after
physical release or safe pre-submission rollback, returns the exact charge and
requests new admission. The policy cannot independently prove a GPU completion;
the executor remains that authority. Calling retirement early violates the API.

## Parent integration contract

1. Register each returned ID beside its concrete CUDA session. Resolve candidate
   metadata into real memory/session reservations inside `admit`'s callback.
2. Choose a prefill chunk or decode member, revalidate against cancellation and
   capture events, and submit the concrete work through `SerialExecutor`. Do not
   treat a membership snapshot as permission for simultaneous executor submissions.
3. After exact executor completion and commit, record cursor/chunk completion and
   actual retained output IDs. If capture follows final prefill, commit its first
   output before setting capture-pending. Clear the capture gate when complete.
   Budget returned by the policy is an upper bound; an output/control processor
   must further restrict model-token licensing if it reserves control tokens.
4. On cancellation, cancel publication in both scheduler and executor. Finish
   discard/drain and release all session reservations before `retire`. On success
   or failure, release physical reservations before the same retirement call.

These APIs can interleave several independent sessions through the existing
serial executor without holding any GPU resources in this module. There is no
adapter, live loop, control-token processor, replay recovery, or batching kernel
in this deliverable. Those boundaries must be integrated and verified by the
parent before claiming live parity.

## Counterexamples and authored tests

| Counterexample | Test |
| --- | --- |
| Every failed probe spends bypass allowance, or an ordinary round restarts failures forever | `failed_checks_end_the_pass_without_consuming_bypasses` |
| Tiny jobs repeatedly steal retirement capacity from the largest request | `largest_request_blocks_younger_admissions_after_bounded_bypasses` |
| Cancellation refunds in-flight memory or queue removal changes another identity | `cancellation_keeps_capacity_until_explicit_retirement` |
| Selecting a chunk advances rotation before success, or capture joins execution | `completed_prefill_chunks_rotate_and_capture_excludes_membership` |
| One round decrements one token despite several retained outputs, or stop IDs are free | `retained_outputs_including_stop_charge_actual_budget` |
| An impossible request blocks admission forever, or rejection consumes IDs | `invalid_and_bounded_requests_do_not_consume_identity` |
| Repeated arrivals reset the scan before reaching a fitting tail | `queue_events_cannot_restart_a_pass_before_later_tickets` |
| Out-of-order admission makes ticket-order rotation skip a resident | `prefill_rotation_uses_ticket_order_not_admission_order` |

Tests are synchronous state transitions over the actual policy. They use no
sleeps, clocks, polling loops, fake GPU completions, or asynchronous subscriptions.
The inspected executor tests install their completion subscription before their
explicit trigger; this module adds no asynchronous event source needing one.
All eight tests are authored, not executed. Source audit inspected admission
fences, ledger conservation, cancellation, output accounting, and scan progress.
Workspace Clippy limits are 200 lines per function and cognitive complexity 20;
functions are deliberately small, but Clippy compliance remains unverified.
