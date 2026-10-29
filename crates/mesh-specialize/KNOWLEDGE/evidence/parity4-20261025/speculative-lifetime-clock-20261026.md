# Speculative request lifetime clocks, 2026-10-26

Parent checkpoint: Linux package check and warning-denying Clippy passed, as did
the existing fifteen host timing tests. The macOS `graph_drain` and
`pending_request` filters matched zero tests because those owners live under the
Linux CUDA module; those zero-match exits are not test evidence. The complete
native suite subsequently passed all 1,816 engine tests, including all three
pending-owner tests, and 193 runner tests. Native check, warning-denying Clippy,
the supported tools build and all 931 source-binding checks passed.
`real-weight-clock-native-gates.json` binds the logs and immutable bundle.
Real fresh/reuse clock ordering, state identity and acceptance checks are queued
as one shared Carrack batch with real-weight FC qualification. Hardware remains
unrun.

Status: source change ready for parent validation. No Cargo, rustfmt, build,
PTX, tests, SSH, GPU, services, or git commands were executed. Revision identity
was not queried. Existing parent changes in the scoped sources were preserved.
No new combined7pair measurement or hardware qualification is claimed.

## Boundaries established from source

`resident_model_bench/speculation.rs::run` calls `Speculator::decode_timed`
for raw-ID warmup and measured repetitions. That wrapper installs RequestClock,
calls the ordinary decode path, takes the clock even on decode failure, and only
records result return for a successful typed result. RequestClock previously
forwarded publication and return alone, so RequestTiming's optional lifetime
fields could never be populated by this path.

`decode.rs::speculate` installs State in either the native Pending request or
host_state before draft initialization. State owns target session, draft session,
and DraftCache, including the chain and last-hidden owner where applicable.
The whole-prompt hidden export remains separately owned by base. Round-local
scratch is completed before its own scope ends. In native chain modes,
Pending::finish calls drain_chain_context, whose fail-closed whole-context drain
covers target folds, legacy draft work, and independent draft graph replays.
Host-token mode keeps the existing target drain; draft proposals are host-read
before returning, and multi-row last-hidden extraction uses synchronous device
copy. No new synchronization was added.

After successful completion, the existing decode timer stops and DraftGraph is
dropped. DraftGraph::drop drains the context before its executable fields and
intermediate buffers drop. Only then does the new finish_request_owners helper
run. This helper records readers_complete_ns using the real monotonic clock.
The timestamp observes completed device work, not destruction of all persistent
graph caches.

For fresh raw-timed requests, the helper first invalidates the target decode and
verify graph executables while State still exists. Their invalidate methods clear
bindings and executable owners without allocating or waiting. This is the
retirement part of retire_boundary_readers, applied after the final completion
already established above; calling that API here would add redundant stream and
context synchronization. Graph containers, ingress, position data, arena,
weights, record/export buffers, and counters remain owned by StreamForward.

For reuse-enabled requests, target graph executables remain cached against the
retained state. reuse.rs::retain_request transfers target, draft, chain/cache,
and whole-prompt hidden export into Engines::reuse after completion. The helper
does not stamp owners_released_ns for this branch. Those owners remain alive
beyond this request's result return, so null is intentional and truthful.

For fresh requests, the helper explicitly drops State and the whole-prompt hidden
export after graph retirement and reader completion, then records
owners_released_ns. The Pending wrapper is already finished and empty when it
later drops. Buffer::drop may park allocations in the persistent context pool;
this stamp means request Rust ownership was released, not that CUDA memory was
freed or that a persistent pool was destroyed. Existing driver destructors log
cleanup errors rather than returning them; this change does not strengthen that
driver contract or claim successful physical destruction after a logged error.

Failure paths still return no successful RequestTimingReport. No error path is
converted to a completed request, and no timestamp is copied from publication or
result return. Legacy calls have no active clock and keep their graph-cache
policy. Their existing owner drops are now explicit at the same post-timer
completion boundary.

## Changed paths

- `src/kernels/cuda/stream_forward/speculation/request_clock.rs`: forward the
  reader-complete and request-owner-release events to RequestTiming.
- `src/kernels/cuda/stream_forward/speculation/decode.rs`: extract the narrow
  post-drain owner helper, retire fresh timed target graph readers, and stamp
  actual completion and release. Source remains below 1,000 lines; the existing
  speculate function loses its inline retention branch rather than growing it.
- This evidence note. `speculation/bench.rs` required no additional change.

## Validation expectations and commands UNRUN

LSP definition/reference lookups returned no definition/references; the document
symbol request failed with `null is not an object (evaluating 'symbols.length')`.
The ownership trace therefore uses directly read definitions and literal caller
searches. Diagnostics were not requested because Rust diagnostics may invoke
Cargo, which the parent reserved.

Existing deterministic tests live in request_timing/tests.rs and
prefill_boundary_check/decode_tests.rs, outside this worker's allowed edit paths.
No duplicate clock-only test was added in RequestClock: such a test would not
exercise CUDA ownership or distinguish early release from a correct stamp.
Relevant existing tests cover delayed final drain inside the primary interval,
optional release, timestamp order/duplicates, and Pending completion before
owner release on success, error, early failure, and unwind.

Parent serial commands, all UNRUN here:

```sh
cargo fmt -p mesh-specialize --check
just with-lld cargo check -p mesh-specialize
just with-lld cargo clippy -p mesh-specialize --all-targets -- -D warnings
just with-lld cargo test -p mesh-specialize --lib request_timing
just with-lld cargo test -p mesh-specialize --lib pending_request
```

Parent hardware expectation: replay its sealed combined7pair request with
raw-ids-v2, mtp1/mtp4, fresh/reuse, eager/target graphs, and supported native draft
graph settings. Fresh successful receipts must satisfy last publication <=
readers_complete_ns <= owners_released_ns <= result_return_ns. Reused successful
receipts must have readers_complete_ns <= result_return_ns and
owners_released_ns null. Cover EOS-first, EOS inside a group, output budget one,
target-only tail, host/device token modes, and repeated requests. IDs, cursors,
retained counts, and acceptance accounting must remain unchanged. Fresh timed
graph caches are intentionally retired before state release; retained requests
must still reuse graphs. No latency, sanitizer, or parity result is inferred
from source inspection or the existing deterministic tests.
