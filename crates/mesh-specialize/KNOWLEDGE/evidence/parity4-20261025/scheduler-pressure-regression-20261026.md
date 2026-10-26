# Scheduler pressure regression coverage, 2026-10-26

Status: three deterministic policy tests added and parent-validated. All eleven
scheduler tests passed with zero failures, followed by package check and
warning-denying Clippy, all with exit zero. No production behavior changed and
no failing production invariant was demonstrated. All eight inherited scheduler
tests remain present. The subsequent native integrated suite passed all 1,816
engine tests with check and warning-denying Clippy; its source-binding receipt is
`fc-c8-pipeline-integrated-native-gates.json`. Broad live-pressure qualification
remains open.

## Scope and evidence

Read `AGENTS.md`, `KNOWLEDGE/README.md`, `PLAN.md`, the full scheduler source,
`scheduler-contract.md`, and `live-scheduler-prefix-four-partition-proof.json`.
The live caller in
`src/kernels/cuda/stream_forward/prefill_boundary_check/scheduler.rs` charges the
first final-prefill output, commits later outputs with `terminal = false`, drops
physical owners, then calls `retire`. The new tests exercise the metadata policy
directly, without claiming executor completion or physical memory release.

The existing four-partition receipt reports twenty actual forwards per partition,
two independent owners, alternating prefill, queued cancellation, and two refunds.
It explicitly leaves broad pressure/admission/fairness scenarios open. These
tests address bounded policy cases, not that full live-validation gap. They do
not qualify GPU batching, performance, safety, or complete NInfer equivalence.

## New regression cases

- `cancelling_exhausted_fairness_fence_admits_waiting_tail` uses concurrency 2
  and capacity 10. Two one-unit younger successes bypass a blocked ten-unit
  oldest ticket. After retiring one younger owner, the tail must remain fenced
  without invoking its reservation callback. Cancelling the oldest ticket must
  let the requested scan reach only the tail, with total charge 2 and no pending
  scan. This covers removal of an exhausted fairness fence, beyond the inherited
  basic queued-cancellation and bypass-limit tests.
- `cancelled_resident_refunds_only_its_cost_under_capacity_pressure` uses
  concurrency 3 and capacity 10, with resident costs 6 and 3 and a waiting cost 5.
  Cancellation during capture-pending and a capacity notification must leave
  charge 9. A free resident slot must not invoke reservation for a request that
  cannot fit the logical ledger. Explicit retirement refunds exactly 6, a second
  retirement fails without changing charge 3, and the waiting request then raises
  charge to 8. Remaining refunds produce 5 then 0. This distinguishes logical
  capacity pressure from the inherited concurrency-1 cancellation case.
- `final_prefill_output_exhaustion_keeps_resident_slot_until_retirement` uses
  concurrency 1, capacity 10, resident cost 6, waiting cost 4, and output budget 1.
  The first final-prefill output with `terminal = false` must end membership and
  reject further publication. Charge stays 6, and even a waiter fitting the spare
  capacity cannot reserve the occupied resident slot. Explicit retirement reduces
  charge to 0 before the waiter is admitted at charge 4. The inherited output test
  exhausted its budget with `terminal = true`, which did not isolate automatic
  budget exhaustion.

All cases use fixed synchronous transitions, exact IDs, ledger values, membership,
and errors. There are no sleeps, polling loops, prose assertions, services, or GPU
fixtures. Tests follow the existing module's `policy`, `spec`, `ready`, and `nz`
helpers. Each new test is below the documented 200-line Clippy function limit,
and `scheduler.rs` remains below 1,000 lines. Clippy itself is UNRUN.

## Parent validation

Intended focused command from the repository root, UNRUN here:

```sh
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo test -p mesh-specialize --lib engine::scheduler::tests
```

The worker ran no commands because the parent owns the serial validation slot.
The parent subsequently ran the focused command: all eleven tests passed, zero
failed, with 1,143 unrelated tests filtered out. Package check and package
warning-denying Clippy also passed. The parent applied package formatting and
the language server reported no diagnostics. The retained combined command log
is `scheduler-pressure-parent-gates.log` under the task temporary root.
No GPU or service action was performed by these policy checks. The subsequent
native integrated regression passed, while physical-release integration and
broad real-request pressure remain distinct gates. GPU, driver, clocks and
performance are not measured here.

Durable rule: membership suppression, admission fairness, logical reservation
refund, and resident-slot release are separate scheduler obligations. Only
explicit retirement refunds a resident, even after cancellation or output
exhaustion; cancelling a queued fairness fence must allow admission progress.
