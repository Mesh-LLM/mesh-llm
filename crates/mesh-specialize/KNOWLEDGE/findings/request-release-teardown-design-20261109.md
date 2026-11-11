# Successful request release and resource-scope teardown

Status (2026-11-11): Rust implemented, CPU-gated, and GPU-verified on the three supported cells (see GPU result). The design below is implemented as an opt-in
lifetime receipt. A 2026-11-11 snapshot (`c3-lifetime-receipt-source-20261111-v1.tar`, sha256
`a6bb5d08ecea2f2b8b80fef7e9ad4b5fb4804107185f71cf88b0b24c7b4d3288`, HEAD 0daf4c09b plus the C3 files) passed
the Linux CPU gates on Carrack: fmt, check, clippy -D warnings (crate and xtask), `cargo test -p mesh-specialize
--lib` 2048 passed / 2 ignored, xtask 274 passed, no-console-print, xtask build, PTX and ptxas. It includes 24
`driver_lifecycle` tests. The C3 `context-cache-ownership / lifetime` plan now consumes this receipt on our side.

## GPU result (2026-11-11, Carrack RTX 5090, driver 620.70.06)

Root `evidence/c3-lifetime-receipt-galaxy-20261111-v2` (v1 failed on CLI argument order; kept). Bundle
`final-bundle-ff42444399`, pg19-512 prompt, 16 output tokens, raw-ids-v2, one repetition.

| Cell | rc | Receipt | Post-drop counts (acquired/released) |
|---|---|---|---|
| bf16 stream | 0 | passed, live 0, 0 errors | context 1/1, buffer 249/249, module 1/1, stream 1/1, graph 2/2, graph executable 2/2 |
| bf16 graph | 0 | passed, live 0, 0 errors | context 1/1, buffer 250/250, module 1/1, stream 1/1, graph 2/2, graph executable 2/2 |
| fp8 stream | 0 | passed, live 0, 0 errors | context 1/1, buffer 255/255, module 1/1, stream 1/1, graph 2/2, graph executable 2/2 |
| fp8 graph | 1 | failed (correctly) | context 1/1, buffer 254/254, module 1/1, stream 1/1 |

The fp8 graph cell is unsupported, not a teardown fault: the bench rejects it ("graph execution requires
MESH_SPECIALIZE_KV_DTYPE=bf16; FP8 KV storage has no graph capture/replay variant"). The receipt records that error and
fails, while the ledger still balances. That error path proves a failed request never yields a passing receipt.
The stream cells exercise graphs because the default decode graph is on (2 captures, 2 instantiations, 14 replays),
and each was destroyed. `technique-raw-assemble` with the plan's derives gives live_state_objects 0 and
retained_state_owner 0 for the three supported cells (1 for fp8 graph, as expected). The C3 plan's ours side now
consumes this receipt (procedure updated; xtask technique tests 25/25).

## Implementation (2026-11-11)

- Ledger: `cuda/driver_lifecycle.rs` (`Observer`, `Ownership`, `Snapshot::releases_balanced`, `live_total`,
  context-destroy results). Hooks at real driver results: context and buffer (`driver.rs`), module load/unload,
  event, stream, graph, executable graph (including partial handles from failed create, capture or instantiate),
  VMM physical create/release, map/unmap, virtual reserve/free (`driver_vmm.rs`, abort contract kept), and
  current-context restoration failures. Pool park/take is not a release. Without an observer every hook is a no-op.
- Receipt: `cuda/driver_lifecycle/receipt.rs`, schema `lifetime-receipt-v1`, opt-in
  `MESH_SPECIALIZE_LIFETIME_RECEIPT=<absolute path whose parent exists and which does not exist yet>`.
  `resident_model_bench::run_with_lifetime_receipt` owns the `Observer` outside every CUDA owner, runs the
  unchanged `run` inside `Observer::scope`, then writes the receipt with `create_new` (never overwrites) whether
  `run` succeeded or failed. The benchmark report gains only `lifetime_receipt: {path, passed}`.
- Admission (startup, fail closed): speculation off, prefix reuse off, MTP session reuse off,
  `MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2`, exactly one repetition, more than one output token, stream or graph
  execution (not legacy). Both KV formats and dense or paged storage are admitted.
- Checkpoints, recorded in `resident_model_bench/raw_request.rs` at the real boundaries: observed live count before
  the request; a live state-owner token (`ResidentState::lifetime_token`, an `Rc<()>` weak witness) and nonzero
  logical state bytes after prefill; output count and cursor after decode; reader retirement result; and owner
  expiry after the session drop and synchronize.
- `passed` requires: no operation error; every checkpoint; context and buffer classes exercised; balanced releases
  over every exercised class with no cleanup, duplicate, unknown or overflow anomaly; every context destroy
  returned 0; and post-drop `live_total == 0`. Unexercised classes are listed, not certified. The receipt also
  names the unobserved families: driver-internal JIT and graph allocations, allocator rounding and opaque context
  memory, and anything created outside this crate.

Limits: the warmup and timed repetitions run inside the scope, so the receipt covers the whole runner lifetime,
not one request in isolation. The request-level owner-expiry checkpoint applies to the measured repetition only.
Host tests drive the ledger and receipt directly; only a GPU run proves the production hooks fire.

## Original design status (2026-11-09)


Status: bounded design only. No Rust implementation, execution receipt, lifetime
qualification, or C3 completion. Source inspected on 2026-11-09 in the local
`ninfer-direct-runtime` checkout. Revision was not queried because Git was excluded.
GPU, driver, toolchain, clocks, and model execution: not measured. No SSH, GPU,
Cargo, Git command, or delegation ran. Only this finding and its index link changed.

## Decision and source evidence

The smallest existing production seam is `cuda/driver_memory.rs::Accounting`.
Its `allocate`, `free`, `park`, and `take` methods already receive real buffer
lifecycle transitions. It is stored directly in `driver.rs::Context`, so neither
it nor a borrowed snapshot accessor survives context destruction. Moving its
state behind a retained host observer would solve observer lifetime, but would
not establish resource-scope teardown. That needs instrumentation across multiple
driver owners and their constructor/error paths. Under the requested fallback,
no partial Rust witness is implemented.

Paths in this section are relative to `src/kernels/` unless stated otherwise.

| Source | Established by reading | Limit |
| --- | --- | --- |
| `cuda/resident_model_bench/raw_request.rs:40-86` | `execute` runs real prefill/decode, drops the decoder, synchronizes, retires request readers, drops the session, and synchronizes before recording owners released | Runner, weights, module, and context remain live; a timing marker is not an acquisition/release ledger |
| `cuda/stream_forward/bench.rs:240-278` | Ordinary prefill creates a real session; `retire_request_readers` checks executable readers | Zero readers does not count state owners or all driver resources |
| `cuda/resident_model_bench.rs:193-216` | Runner/model and then weights are dropped before `after_model_release` | Module/context and context pool remain alive at that sample |
| `cuda/driver_memory.rs:1-5,100-160` | Category and total requested-byte counters include pooled buffers | No acquisition counts, handle identity, cleanup errors, context-destroy result, or opaque driver allocations |
| `cuda/driver.rs:439-459,480-520,636-658` | Successful allocation/free updates accounting; pool parking moves categories without reducing total bytes; context drop drains parked pointers | Failed pool-drain activation skips explicit frees; failed frees leave bytes live; successful context destroy is not recorded in accounting |
| `cuda/driver.rs:715-730,895-910` | Module/event cleanup attempts exist | Results become warnings, and activation failures bypass the cleanup-result sink |
| `cuda/driver_graph.rs:325-344,359-398,427-443,458-508,541-556` | Stream, graph, executable, capture abort, and partial-instantiation cleanup are real resource paths | No retained acquisition/release ledger; partial handles must be included, not just successful Rust wrappers |
| `cuda/driver_current_context.rs:237-242` | Guard-drop restoration errors are warnings | A clean child-destroy result cannot certify successful restoration |
| `cuda/driver_vmm.rs:220-295,611-624` | Physical allocation, mapping, unmapping, release, and virtual reservation teardown have separate lifetimes | Byte accounting starts after map, not create; unmapped physical handles and virtual reservations need independent coverage; retirement failure aborts |
| `cuda/driver_boundary_trace.rs:1-45` | Existing thread-local opt-in capture records eager launch names | No resource acquisitions/releases; its drop discards retained trace state |

The exact-size pool contract in `cuda/driver_pool.rs` deliberately retains dropped
buffers. A successful request must not require total device bytes to return to
zero while the runner/context remain alive. Turning the pool off, draining it
early, clearing caches, or destroying graphs early would change the behavior
being observed.

The existing C3 plan at
`../evidence/parity4-20261025/technique-plans/context-cache-ownership.json`
compares failed-prefill `live_readers` / `retained_owner` with NInfer successful
request release and engine teardown. The accompanying
`ninfer-n3-raw-assembly.md:81-123` confirms this mismatch and describes NInfer's
non-vacuous nine-counter CUDA ledger and expired engine owner requirement.
Failed-prefill cleanup remains useful error-path evidence, but cannot satisfy
that domain. The plan and gates were deliberately left unchanged and open.

## Exact bounded implementation contract

Implement a diagnostic observer in a narrowly named Rust module, such as
`cuda/driver_lifecycle.rs`. An explicit diagnostic entry owns the observer before
creating the context and retains it until after the entire resource scope exits.
The observer owns only host accounting, never a CUDA context, module, graph,
stream, event, buffer, or runner. An optional retained host-state reference on
Context is enough; do not add CUDA work or a new dependency. Disabled operation
must retain the existing allocation, pooling, graph, synchronization, cleanup,
and selector behavior. No CLI, protocol, or configuration expansion is needed
for this internal diagnostic entry.

The existing byte accounting remains the production source for buffer-category
transitions. Add diagnostic acquisition/release counts and stable identities at
the actual driver success boundaries, including resources returned during failed
construction. Record operation/result and activation/restoration failures at the
owners below. A release decrements live ownership only after successful driver
release. Pool park/take transfers ownership between a wrapper and the context
pool; it is neither a physical free nor a fresh driver acquisition.

Required files and responsibilities:

1. `cuda/driver_memory.rs` and its adjacent tests retain observable requested-byte
   state beyond Context lifetime and distinguish category transfer from physical
   allocation/free. Preserve current high-water reset semantics. Add no blanket
   reset at context drop: that would manufacture a clean balance.
2. `cuda/driver.rs` instruments context, buffer, and event creation/destruction,
   explicit pool drain, skipped cleanup, and the cleanup-result sink.
   `cuda/driver_module_load.rs` instruments module acquisition, including any
   returned handle on error; module unload is recorded in `driver.rs`.
3. `cuda/driver_graph.rs` instruments streams, capture-returned graphs, executable
   graphs, abort cleanup, and partial handles from failed capture/instantiation.
   `cuda/driver_graph_update.rs` must be checked for any additional raw-handle
   acquisition/release path before declaring graph coverage complete.
4. `cuda/driver_current_context.rs` retains activation/pop/restoration failures.
   Do not silently count skipped destruction as release or rely on tracing being
   installed by the caller.
5. `cuda/driver_vmm.rs` records physical create/release, map/unmap, and virtual
   reserve/free independently, including create-success/map-failure. Preserve its
   abort-on-unproven-retirement contract. An aborted process produces incomplete
   evidence, never a passing teardown receipt.
6. `cuda/resident_model_bench/raw_request.rs` exposes observations at its existing
   successful request boundaries without adding synchronization. A separate
   diagnostic scope around the production runner construction/request path in
   `cuda/resident_model_bench.rs` must return a typed operation result and a
   post-drop receipt outside all CUDA owners. Errors must reach that outer scope
   too; a `?` before receipt collection cannot hide cleanup failures. Keep the
   normal benchmark report/timing path unchanged.

First coverage is ordinary non-speculative requests with prefix reuse disabled,
covering eager and graph execution, both KV formats, and contiguous/paged storage
where each is admitted. Explicitly reject unsupported diagnostic combinations.
MTP session reuse, prefix-retained state, concurrent requests, and unobserved
driver resource families remain excluded until their ownership is instrumented.
Do not generalize this scope to all runtime resources or C3 parity.

Keep these checkpoints distinct:

- Before the request, retain runner-owned baselines and a fresh request identity.
- After successful prefill, prove the request acquired a nonzero state owner and
  nonzero requested storage. Record completed output count and cursor correctness
  after decode. A failure receipt cannot enter the successful-request branch.
- At the existing release boundary, require that the exact request's state owner
  expired and executable readers retired. Track an actual session-owned lifetime
  token if no existing state-owner observer is available; a token alone cannot
  certify driver release. Report remaining runner/prefix/pool ownership separately.
  Category-zero alone is insufficient because another owner can share a category.
- After dropping runner, model, weights, module, and context, read the external
  observer. Require nonzero acquisition evidence for every resource class claimed
  as exercised, balanced successful releases, no unknown release, no observation
  loss, and no cleanup/activation/restoration error. Unexercised classes are
  reported as such, not certified by zero equals zero.

Context destruction is a separate observed result. A successful destroy may
implicitly reclaim context-owned buffers whose explicit free failed. Preserve
the explicit-free failure and outstanding balance, even then. Do not turn that
sequence into a clean explicit-release witness. A failed context destroy, missing
checkpoint, malformed receipt, recorder overflow, or output-write failure prevents
a passing result. No retries or compensating cleanup are added by observation.

The claim is limited to successful request state-owner release and the observed
Rust-owned CUDA resource calls in the named scope. Requested payload bytes are
not allocator-rounded memory, device memory usage, JIT reservations, graph-internal
storage, or proof of all opaque CUDA allocations. Context destruction success
does not expose how much opaque memory the driver reclaimed.

## Tests and evidence still required

No tests ran and no tests were added for this design-only result. Before any
implementation is accepted, add focused host tests alongside the accounting and
observer owner. Exercise retained observation after owner drop, nonzero real
accounting transitions, park/take/drain balance, free failure retaining ownership,
unknown/double release, context-destroy failure, dropped observations, and error
precedence. A deliberately omitted acquisition or release must fail the checker.
Pure ledger tests do not prove production hooks ran.

Then run serially through the repository's Just wrapper:

```text
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo test -p mesh-specialize --all-features
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo check -p mesh-specialize --all-features
MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo clippy -p mesh-specialize --all-targets --all-features -- -D warnings
just with-lld cargo fmt -p mesh-specialize --check
MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print
```

After parent review, require Linux feature compilation and real-model diagnostic
receipts for the admitted eager/graph, KV, and storage combinations. Verify actual
graph replays and VMM acquisitions where claimed; output_tokens must exceed one.
Run affected memcheck/synccheck/racecheck cases with retained exit statuses and
complete output. Exercise allocation, capture/instantiate, and cleanup failure
paths without turning any failure into successful-request evidence. Use Miri for
the host observer/ledger tests; it cannot validate real CUDA FFI.

Record exact source/product/PTX/model identities, effective selectors, successful
request output/cursor checks, each checkpoint, operation errors, native exit,
and receipt completeness. Compare the disabled diagnostic with the current
production path without changing pool or graph settings. These are future tests,
not commands run in this task. Revising C3 raw assembly to consume this scoped
receipt is a separate integration step and must preserve the successful-release,
post-scope, non-vacuity, and no-hidden-errors requirements.

Durable rule: a scope-end marker, expired Rust token, zero reader count, or live
context memory sample cannot substitute for an externally retained resource
ledger tied to real acquisition/release results.
