# Scheduler and prefix sequence implementation

Baseline: local HEAD `3fdac5aefddd459f4218c8c178c34379c1b04e24`.
Build copy: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-schedprefix`.
Target: `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-schedprefix`.
No index operations or commits. No GPU commands or GPU0 lock acquisition by the helper.

## API and execution

`xtask specialize qwen-request-sequence --artifact PATH --sequence JSON --ptx PTX
--device N --output NEW_JSON` loads weights once, retains one prefix cache across
the ordered prompts, and submits each request through `Scheduler` and
`SerialExecutor`. Each restore creates an independent target session, preserving
the existing immutable-checkpoint ownership contract. It does not retain a dirty
post-generation session as a prompt checkpoint.

The JSON request has exactly these fields:

```json
{
  "prompts": [[1, 2, 3], [1, 2, 3, 4], [5, 6, 7], [1, 2, 3]],
  "output_tokens": 2,
  "capacity": 4096,
  "cache_entries": 1,
  "cache_bytes": 4294967296
}
```

This short example documents syntax, not a suffix-reuse performance fixture.
For the supplied 2048-row runner, use an actual 2048-token seed, then that seed
plus a new suffix, an unrelated prompt, and the seed again. A prefix can continue
only at a cold-execution chunk boundary; a same-prompt full hit is also valid.
Use `cache_entries:1` to force LRU eviction on distinct checkpoint insertion.
Byte capacity must fit a real checkpoint or the request fails rather than
silently turning off the cache. The fixture is supplied by the parent; the helper
does not invent model-quality inputs or expected generated IDs.

Per-request output includes submitted, admitted, and retired host offsets from
one monotonic sequence origin; queue wait; TTFT; first-kernel name, event-record
host offset from backend capture entry, and CUDA event duration; actual reused
and computed prompt counters; cache counter deltas; identity restore outcome;
and generated IDs. TTFT includes cache capture work before the API returns the
first selection. The CUDA event pair surrounds the first actual kernel and
synchronizes that kernel, so this is an instrumented diagnostic, not an
unperturbed throughput benchmark. It is not an absolute GPU timestamp.

The default request path does not invoke sequence instrumentation or allocate
events. The existing launch profiler's opt-in collector supports first-only
capture, reusing its existing inactive fast path. RoPE table ownership was moved
unchanged into `rope_tables.rs` to keep the touched stream file below 1000 lines.
Five existing attention trial entry points were moved unchanged into
`attention_trials.rs` and re-exported, keeping `kernels.rs` below the same limit.
The existing model benchmark entry point moved beside `ModelBenchRequest` and
retains its public re-export.

The sequence executes queue-full rejection, executor busy rejection, blocked
admission at resident capacity, publication cancellation, exact retirement refund,
waiter admission, and permanent drain closure. A separate real CUDA proof in the
same run rotates two independent owners through one-token prefill chunks and
compares their generated IDs with independent cold owners. These are raw observed
outcomes, not pre-filled pass flags in the comparison oracle.

The real CUDA backend is synchronous. Cancellation therefore exercises completed
but unpublished work, not a mid-kernel interrupt. Asynchronous in-flight retirement
remains explicitly incomplete. Existing host executor tests cover deferred reader
completion, but they are not substituted for GPU observations.

## NInfer reference semantics

Pinned read-only source: `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b`, revision
`2c94555b8a74c3feff25df8a50b767c22961e559`.

- `src/runtime/executor/execution_pool.h:63`: `try_reserve` increments slot
  generation. `retire:88` requires a submitted frame. Stale generations are
  rejected at `:142`. The Rust executor retains its independent epoch/generation
  ownership implementation.
- `src/models/common/qwen/prefix_identity.cpp:10`:
  `recovery_prefix_matches` checks domain and frontier digest, then exact token
  and position prefix equality. A positive reuse counter alone does not observe
  all these checks or their rejection paths.
- `src/runtime/engine/context_cache/capture_policy.cpp:8`:
  `intermediate_capture` is conditional on interval, frontier, saved boundary,
  next capture, and nearby semantic boundaries. A shared textual prefix does not
  guarantee a stored reusable checkpoint.
- `include/ninfer/engine.h`: `submit` establishes queue membership; `wait`
  consumes results; unconsumed handle destruction cancels. Public scheduling and
  first-token observers are defined in `include/ninfer/types.h:674` onward.

The reference adapter accepts optional `--sequence JSON` using the same `prompts`
array. It retains one Engine and runs every prompt in order for each repetition.
`--tokens` remains a required compatibility argument but is unused in this mode.
The adapter records each prompt's IDs, existing reuse/prefill/timing statistics,
first-token callback, scheduling observations, and a cancellation request's
actual finish reason. It does not modify the pinned NInfer source or claim a
first-kernel event it cannot observe.

## Comparison and limitations

The reducer now accepts an explicit `incomplete_reason` with an empty `cases`
array. It saves `result:incomplete` and returns nonzero; it never turns absent
observations into matched, superior, or an inferred zero. Nonempty cases cannot
be hidden behind an incomplete reason. Existing numeric comparisons are unchanged.

The runner produces both requested technique rows, but marks their full checks
incomplete because the pinned public adapter does not observe admission rejection,
eviction, identity rejection, or in-flight retirement. The raw sequence data is
retained for independent review. No cross-engine parity or performance claim is
made. Fully qualifying these rows needs additional NInfer internal observations
and a predeclared matched cost oracle; they are not synthesized from source facts.

## Commands

Apply from the baseline repository root:

```bash
patch -p1 < .omo/notes/sched-prefix.patch
```

CPU gates, only in the assigned Carrack copy:

```bash
bash /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-schedprefix/tmp/sched-prefix-gates.sh
```

Parent-only GPU comparison:

```bash
bash .omo/notes/sched-prefix-run.sh MODEL.ninfer KERNELS.ptx sequence.json parity-bindings.json
```

The runner takes `/tmp/mesh-specialize-gpu0.lock` before other work, creates a new
`/data/parity4-evidence-20261025/sched-prefix-XXXXXXXX` directory, runs both sides,
then invokes `technique-runtime-report` for `scheduler-executor` and `prefix-reuse`.
Exit 2 means both incomplete reports were retained, not that the rows passed.
`parity-bindings.json` is the existing four-key `report`, `manifest`, `samples`,
`quality` object, with absolute paths and actual SHA256 values. It does not need
fabricated replacement parity files.

## Gate evidence

All gates exited 0 on Carrack, under `/tmp/mesh-specialize-build.lock`:

- `cargo fmt --all --check`.
- `just with-lld cargo test -p mesh-specialize --lib`: 1826 passed, 0 failed,
  1 pre-existing ignored test.
- Focused xtask tests: 1 sequence parser test and 12 runtime reducer tests passed.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`.
- `just with-lld cargo build -p xtask --bin xtask`.
- Reference adapter build. Binary SHA256:
  `9ff665b60e1f66d02e51c15b31b26140d01749ed3e14209ce9b71722f9b3c3a5`.
- `bash -n` for both delivered scripts and adapter builder.

Logs: `.omo/notes/sched-prefix-gate-logs/`, copied from
the isolated helper's `tmp/gates-*` directories. The summary records the final
directory. Cargo emits pre-existing workspace
manifest warnings and the linker wrapper's mold-unavailable notice; no Rust
Clippy warning was permitted. Local LSP lacks the pinned C++ headers and returned
stale Rust diagnostics, so the remote compiler and warning-denying Clippy are the
authoritative checks. No GPU or sanitizer execution was performed.
