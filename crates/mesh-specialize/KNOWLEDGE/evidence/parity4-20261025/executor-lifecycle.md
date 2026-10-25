# Serial executor lifecycle, 2026-10-25

Status: registered implementation, ten deterministic tests, host/native tests,
and host/cross-Linux warning-denying Clippy pass. Real CUDA commit/cancel/replay
passed both KV formats with eager/graph settings. These bounded proofs do not
establish full scheduler or NInfer runtime parity. See
`runtime-hardware-checkpoint.json` for the tested binary/PTX and actual receipts.

## Reference and existing contracts inspected

- `/tmp/ninfer-parity-ulw.eusdSw/runtime-tmp/ninfer-runtime/executor/executor.h`:
  reservation, submission, resolution, polling, and drain; drain completes physical
  readers before releasing control owners.
- The adjacent `execution_pool.h`: executor-owned reservations, slot generations,
  and submitted-slot retirement.
- `/tmp/ninfer-parity-ulw.eusdSw/runtime-tmp/ninfer-runtime/engine/scheduler.h`:
  scheduler owns membership/fairness, not physical reservations. The requested
  `executor/scheduler.h` does not exist; this is the actual scheduler location.
- `src/engine/session.rs`: `Cursor::begin` leases a cursor transaction; commit
  advances it, while an abandoned transaction poisons it.
- `src/kernels/cuda/resident_model.rs`: `Session` owns state and cursor.
- `src/kernels/cuda/stream_forward.rs:186` and `:593-666`: `StreamOutput` carries
  token, past, and optional logits; execution synchronizes and commits the cursor
  before returning that output.
- `src/kernels/cuda/resident_native_mtp_forward/device_tokens/completion.rs`
  and `completion/guard.rs`: `ChainCompletion` drains on early exit;
  context-wide synchronization covers draft and target readers, and failed or
  panicking cleanup exits rather than unwinding resource owners.

## Implemented boundary

`src/engine/executor.rs` owns one reserved/submitted slot. Its backend is a real
callable `SerialBackend` with associated Work, Handle, Output, Receipt, and Error
types and required submit, poll, finish, and drain methods. No fake default
implementation can silently skip execution or cleanup.

The lifecycle is Reserve -> Submit -> Ready -> Commit/Discard. Submission installs
the actual work in the slot before entering backend code. A ready output remains
owned beside its work and handle until resolution. Commit calls backend finish,
then returns work, output, and receipt. Discard calls finish only after physical
completion; cancellation during execution only marks the intent and blocks commit.
The next poll must observe that handle's real completion before finishing discard.

Tickets carry an opaque Rc allocation identity as their epoch plus a checked u64
generation for implicit slot zero. Epoch identity cannot collide while a stale
ticket remains alive, even across executor destruction and recreation. Every
reservation advances generation; overflow rejects admission rather than wrapping.
Copies cannot create another reservation. The occupied slot includes ready results,
so no hidden queue can grow. Rc also prevents moving the executor between threads.

Every backend call sets poison before invocation and clears it only on success.
Submit/poll/finish errors or unwinds therefore leave owners retained and admission,
polling, commit, and discard disabled. Only drain remains available. Drain closes
admission before invoking actual backend drain, including with only a reservation
or an empty slot; it releases slot owners only after success. Failed drain retains
everything. A successful retry permits cleanup but cannot reopen or unpoison the
executor. Repeated successful drain is idempotent.

Drop calls drain and catches its unwind. An error or panic during that final drain
aborts the process before field destructors. A leak-only policy was rejected:
leaking an object containing borrowed CUDA owners does not keep the caller's
context, stream, or other borrowed storage alive. This is deliberately fatal,
consistent with the existing fail-closed ChainCompletion contract, though the
generic executor uses abort rather than exit(70).

The generic trait cannot prove a backend's physical-device assertions. Backend
implementations must retain partial launch state before error/unwind, keep request
owners intact until completion, use stable owned allocations rather than addresses
inside movable Work/Handle values, and ensure drain covers all readers. The API
uses no unsafe code and imposes no 'static requirement. Capacity and each executor
operation are bounded; backend operation duration/deadlines remain the adapter's
contract, not a fabricated timeout-completion guarantee.

## Authored tests and audit

The in-memory backend performs a deferred sum over an actual owned Rc<Vec<i32>>.
The backend stores only a Weak reference, so premature work destruction makes
execution fail. Work drop also asserts there are no active readers and increments
a drop counter. Submit registers a per-handle event in an explicit queue before
the test triggers it; poll does real computation only after that event, and drain
computes outstanding work even without an event. Finish records commit/discard
and checks the computed output. Omitting backend hooks cannot satisfy these tests.

Nine tests cover actual typed output/owner transfer, pending capacity, premature
commit rejection, duplicate resolution, in-flight cancellation, ready discard,
same-generation foreign epochs, stale generations and overflow, old completion
isolation after slot reuse, submit/poll/finish faults, actual drain effects,
failed-drain retention, and partial-submit unwind followed by Drop cleanup.
No sleeps, polling loops, threads, CUDA, or serialization are present.

Source audit checked that ownership precedes submit, no error path takes the slot,
finish cannot precede a stored ready output, cancellation cannot commit, drain
precedes slot release, and poison survives cleanup. All functions are below the
workspace's 200-line limit by inspection. Compiler/Clippy diagnostics were not
requested because they may invoke Cargo; compilation and tests remain parent gates.
Parent ran the nine deterministic ownership tests successfully, then added an
isolated subprocess regression proving unsuccessful final drain terminates with
SIGABRT before owner destruction. All ten tests and host/cross-Linux Clippy pass.
The CUDA backend now submits actual synchronized target forwards, resolves their
typed outputs, and retires graph readers on discard/drain. The real checker
compares committed output/logits across cancellation and fresh owners. Its native
hardware proof passed all four KV/graph partitions with nine actual forwards per
partition. Generic tests remain insufficient for scheduler or full request-parity
claims.

## Exact parent integration hooks

1. Register `engine::executor` in the parent's module surface.
2. Implement `SerialBackend` in the existing CUDA ownership scope. Work should
   own tokens and the request Session/leases; the backend owns or borrows the
   existing `StreamForward` and context. Output can be the existing `StreamOutput`.
   Keep CUDA and sequence restoration out of this generic file.
3. Submit must invoke actual forwarding, recording any partial launch before
   failure. For the current synchronous forward, store its already-synchronized
   typed result in Handle; poll can then take it as Ready. Do not use a readiness
   boolean without executing forwarding. An eventual asynchronous adapter must
   query the exact completion event for its handle.
4. Finish governs publication or discard of the completed typed result. Existing
   StreamForward already commits Cursor internally. Do not commit it a second
   time, and do not claim executor discard restores device state or rewinds past.
   A cancellation requiring rollback must use the parent's sequence/restoration
   mechanism or destroy that completed session.
5. Drain must invoke the real context-wide completion boundary covering both
   target and draft readers, including a partial failed submit. A target-only
   stream wait is insufficient for a chain. Reuse the current ChainCompletion /
   `drain_chain_context` policy where appropriate; never substitute clearing flags.

Caller order is `reserve`, `submit(&ticket, work)`, `poll(&ticket)`, then
`commit(&ticket)` or `discard(&ticket)`; `cancel` is deferred discard for in-flight
work. Submission failure returns `(Error, Some(work))` if no backend call occurred,
or `(Error::Backend(_), None)` when the executor retained the work. Preserve owners
and call `drain` on backend failure. Successful commit returns the Work for session
reuse and the actual typed Output for publication.

Parent validation remains registration plus serial focused tests and warning-denying
checks, then real CUDA cancellation/drain/error ownership proof. Generic executor
tests do not establish live request, scheduler, restoration, or NInfer runtime parity.
