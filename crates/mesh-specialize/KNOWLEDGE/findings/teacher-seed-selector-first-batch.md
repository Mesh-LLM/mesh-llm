# Independent teacher seed selector, first batch

Status: qualified on Carrack on 2026-10-14. Teacher seed remains opt-in
(`MESH_SPECIALIZE_MTP_TEACHER_SEED=off` by default); default-path completion
fail-stop repair is accepted as a safety fix.

## Preserved baseline and scope

The input was the parent-owned dirty teacher overlay from continuation item 14.
The parent's startup receipt owns its exact input hashes. The continuation ledger
names checkpoint `20315d79ba8bc74f1f7d35049638247335ff9e03`; that checkpoint alone does
not identify the dirty overlay. No existing tests were removed. No driver, pool,
norm, Q8 kernel, registry, Cargo, xtask, PLAN, or shared knowledge index was edited.

The parent's old pinned-overlay qualification is independent evidence. It cannot
qualify this new selector, the restored default suffix route, or the cleanup changes.

## Selection contract

`MESH_SPECIALIZE_MTP_TEACHER_SEED=off|on` is process-fixed and defaults to `off`.
`MESH_SPECIALIZE_MTP_DEVICE_TOKENS` still defaults to `on`.

| Device tokens | Teacher seed | Native mode |
| --- | --- | --- |
| absent or on | absent or off | HostSeedDeviceSuffix |
| absent or on | on | DeviceSeed |
| off | off or on | Host |

Device tokens off takes precedence over a valid teacher-seed setting. Invalid
teacher values, including non-Unicode environment values, fail even with device
tokens off. `Model::new` resolves the selector before constructing device operands
or issuing native draft work. Legacy drafts select Host without consulting either
native switch. Both native chain modes still require device proposal selection.

The stream speculation check reports the effective `draft_token_mode` as `host`,
`host-seed-device-suffix`, or `device-seed`. Its timing description distinguishes
the two readback schedules. The unowned benchmark report and shared environment
registry were not changed.

## Source findings

The old dirty path used the existence of a `TokenChain` to select device teacher
seeding. That made default-on recursive device tokens enable the unfinished teacher
optimization. An exhaustive `TokenMode` and three cache variants now separate these
decisions without switching recursive device tokens off.

HostSeedDeviceSuffix keeps the genuine prefill/teacher proposal on the host.
Count 1 returns that cached ID without a recursive launch or proposal read.
For larger counts, a distinct `ProducedPrefix::start_suffix` requires an empty
chain and plans input None, output slot 0. `forward_suffix_start` passes the actual
cached seed to the ordinary embedding path. Later forwards use the previous suffix
slot ID and hidden row. The read validates exactly count-1 records once, prepends
the host seed, and the ordinary draft cursor rewinds to its round base.

DeviceSeed retains the genuine prefill/teacher slot 0 and seed-inclusive validation.
Progress records whether a prefix began with a teacher seed or a recursive suffix.
A one-record suffix is not an unread terminal teacher. Successful validation resets
the origin and produced count; rejected, truncated, or stale-prefix reads do not
authorize reuse. Dropping an incomplete route poisons the chain and clears both
the model output route and embedding input route.

Both native modes retain target, draft, chain, and cached hidden state under the
existing whole-context request guard. Recursive scratch rows now remain owned
through readback and cursor rewind. An error or unwind drains the whole context
before those rows drop. Proposal-selection errors drain while proposal logits and
the copied head input remain owned. Prefill/teacher cache extraction and normalized
inputs have local error guards because the outer request guard runs after local
temporaries unwind. Successful work adds no hot-loop context drain. Existing
legacy-stream pool ordering still governs unchanged lower-level kernel temporaries.
Failed whole-context completion retains the prototype's exit-without-unwind policy.

## Regression coverage prepared

There are 22 new pure tests across the selector, suffix orchestrator, progress,
route reset, completion guard, and terminal schedule. They cover all selector
combinations, malformed values, actual host-seed propagation, counts 1 through 4,
exactly one suffix read, interrupted operations, malformed suffix extent, shortened
reuse, failed-route poisoning, no terminal suffix seed, and cleanup on error/unwind.
All preexisting seed-inclusive validation, progress, prefill, and request-owner
tests remain in place.

The suffix tests execute the same `propose` routine used by the native adapter,
with a narrow recording adapter instead of CUDA. Route tests exercise the same
installation/reset guard used by `ChainRoutes`. They are not hardware evidence.

## Validation and remaining gates

Tools used here: `read`, `rg` through Bash, `apply_patch`, and `lsp_diagnostics`.
The worker was explicitly denied Cargo, SSH, GPU, Git mutation, and delegation.
No test command, formatter, build, Miri run, or GPU invocation was run.

Every changed Rust file was submitted to `lsp_diagnostics`. Rust-analyzer returned
`unlinked-file` for the CUDA modules in this macOS workspace. This provides no
Rust type-check or clean-diagnostics claim. GPU architecture, driver, clocks, and
device toolchain for this change are not measured.

The parent must use its build slot for formatting, Linux/native compilation,
warning-denying Clippy, and the native tests. Useful test filters are
`device_tokens`, `decode::suffix`, and `speculation::decode::tests`. Then run fresh
processes with DEVICE_TOKENS fixed on and TEACHER_SEED absent/off/on, plus the Host
control and invalid-selector startup case. Include depths 1/4, short output tails,
EOS, serial/batched teacher and prefill, graph/eager target modes, repeated requests,
and error cleanup. Transfer tracing must distinguish count-1 suffix reads from
count seed-inclusive reads and verify no count-one suffix launch/read.

Long quality, all sanitizer cases, transfer traces, matched performance, and
peak memory remain open. No speedup or arithmetic-equivalence claim is made.

## Edited files

Paths below are relative to `src/kernels/cuda/` unless stated otherwise.

- `resident_native_mtp_forward.rs`
- `resident_native_mtp_forward/device_tokens.rs`
- `resident_native_mtp_forward/device_tokens/mode.rs`, new
- `resident_native_mtp_forward/device_tokens/progress.rs`
- `resident_native_mtp_forward/device_tokens/progress/suffix_tests.rs`, new
- `resident_native_mtp_forward/device_tokens/routing.rs`
- `resident_native_mtp_forward/device_tokens/routing/reset.rs`, new
- `resident_native_mtp_forward/device_tokens/completion.rs`
- `resident_native_mtp_forward/execution/proposal.rs`
- `resident_speculation/draft_adapter.rs`
- `stream_forward/speculation.rs`
- `stream_forward/speculation/decode.rs`
- `stream_forward/speculation/decode/draft_prefill.rs`
- `stream_forward/speculation/decode/suffix.rs`, new
- `stream_forward/speculation/decode/suffix/tests.rs`, new
- `KNOWLEDGE/findings/teacher-seed-selector-first-batch.md`, this new finding

New modules stay below 150 lines. Existing larger modules were kept intact to
preserve the reserved dirty bundle and avoid an unrelated refactor. The largest
edited file remains `decode.rs`, below the crate's 1,000-line ceiling.

---

## Completion failure repair, 2026-10-13

Status: bounded source repair and CPU regression tests prepared. This repair worker
ran only source inspection, LSP diagnostics, and owned-file rustfmt. Compilation,
test execution, Miri, GPU runs, and sanitizer qualification remain parent-owned
and were NOT RUN here. Earlier sections describe the original selector batch;
they are not validation evidence for this repair.

### Defect and repaired contract

The original `ChainCompletion::drop` called its drain without a panic boundary.
Both that guard and `drain_chain_context` formatted and traced a failed drain
before `exit(70)`. A drain panic, error formatter panic, or tracing subscriber
panic could escape instead of terminating, allowing uncertain CUDA storage to
drop. This is a potential asynchronous use-after-free, not evidence of a kernel
barrier defect.

The production guard now lives in `completion/guard.rs`. Its `drain_or_exit`
matches `catch_unwind(AssertUnwindSafe(drain))` directly. Only `Ok(Ok(()))`
returns; `Ok(Err(_))` and `Err(_)` call `std::process::exit(70)` immediately.
There is no formatting, tracing, callback, or diagnostic before termination.
The error and caught panic payload remain in the match scrutinee until exit,
so their destructors cannot interrupt termination. The unwind-safety assertion
does not authorize reuse after panic: that branch never resumes execution.

`drain_chain_context` still has its existing `Result<()>` signature and invokes
the real `Context::synchronize` inside this same boundary. It returns `Ok(())`
only after that whole-context call succeeds. It cannot return `Err` or propagate
an ordinary Rust unwind when completion fails. There is no target-stream-only
fallback. The unchanged `ChainRoutes::drop` and request `Pending::finish` callers
therefore cannot reach their own fallible error logs on a failed chain drain.
Direct helper tests avoid an outer `ChainCompletion` catch, so that guard cannot
mask a broken helper during testing.

Successful `complete()` still disarms without invoking the callback. Existing
readback, cursor rewind, progress, cache, route reset, and request ownership
semantics are unchanged. No hot-loop synchronization was added. The recursive
device-token default remains on, and teacher seeding remains separately off by
default. This repair does not change any driver, pool, Q8, or queued-norm code.

### Panic-hook and ownership limits

Rust invokes the installed panic hook before unwinding into `catch_unwind`.
A returning hook allows this guard to catch the panic and exit 70. A hook that
panics, calls abort, or an aborting panic runtime terminates before the catch can
run; those cases need not exit 70, but do not perform ordinary stack unwinding
or storage destruction. Unix child tests explicitly require signal termination
for panicking and aborting hooks, rather than treating it as exit 70.

No global hook is replaced by production code. A hook is arbitrary process code:
this boundary cannot prevent a hook from explicitly freeing unrelated storage,
exiting with its own code, or hanging. Likewise `process::exit` does not run Rust
stack destructors, but does not suppress platform exit handlers. Such handlers
must not destroy live CUDA owners. A drain callback must borrow retained owners,
as the current callers do; storage owned inside the callback can unwind before
the catch. The repair guarantees the failure policy for the existing borrowed
completion callbacks and externally retained request/scratch owners, not arbitrary
callback-owned resource lifetimes or concurrent process teardown.

### Prepared regression cases

The two existing scratch/readback/error and recursive-unwind tests were moved
intact into `completion/guard/tests.rs`. Four additional ordinary tests cover
preserved request errors after a successful cleanup, absent callback state,
completed-guard disarm with captured-owner release, and successful callback
completion before returning.

`completion/guard/fatal_tests.rs` drives the actual production guard and the exact
failure-policy helper called by `drain_chain_context`. Four parent tests each
spawn four children, covering normal drop, drop during request unwind, direct
context completion, and context completion during unwind. Each exercises `Err`,
panic, an error whose diagnostic/destructor is fatal, and a panic payload whose
destructor is fatal. Every case requires exit 70. `FatalStorage::drop` exits 71;
diagnostic formatting exits 72; error-payload destruction exits 73. None of those
codes is accepted. Returning or ordinary unwinding from the faulty boundary
would reach the storage destructor. The Unix hook test adds four children and
requires non-success signal termination before that destructor.

The child entry is ignored during ordinary test discovery and explicitly selected
with `--exact ... --ignored --test-threads=1` by its parents. Selection removes
the crate-name prefix from `module_path!()`, matching libtest's names in both the
Linux tree and an alternate host test module. Each child writes its selected
case/fault into a unique temporary marker on entering the drain; the parent checks
the marker and exit status. A zero-test child run or a failure before the intended
callback cannot silently pass. Environment selectors exist only in test code and
are supplied through `Command::env`, never global environment mutation.

### Parent module and test instructions

Linux needs no module wiring change. The existing `device_tokens::completion`
module loads `completion/guard.rs`, which loads both test children. With the
parent's serial build slot, run from the repository root:

```bash
cargo test -p mesh-specialize --lib device_tokens::completion::guard -- --list
cargo test -p mesh-specialize --lib device_tokens::completion::guard -- --test-threads=1
```

On macOS the enclosing CUDA tree is excluded. To execute the same production
guard without CUDA, the parent may add this test-only declaration to its owned
`crates/mesh-specialize/src/lib.rs`, alongside the independent Q8 test declaration:

```rust
#[cfg(all(test, not(target_os = "linux")))]
#[path = "kernels/cuda/resident_native_mtp_forward/device_tokens/completion/guard.rs"]
mod teacher_chain_completion_tests;
```

Then use `teacher_chain_completion_tests` instead of
`device_tokens::completion::guard` in those two commands. `anyhow` and `tempfile`
are already unconditional dependencies; no dependency or feature additions are
needed. The internal guard is crate-visible to support this import, while the
existing CUDA re-export remains restricted. This worker did not edit `lib.rs`.

On Linux/macOS, listing should identify 12 tests; normal execution should report
11 passed and one ignored child fixture, with 20 child executions inside the
five fatal-policy parent tests. Do not run the ignored fixture alone without its
parent-provided environment. These are expected counts, NOT execution receipts.
Use the existing unwind test profile; the explicit panic cases require exit 70,
not a normalized nonzero status. Only the separate hook cases accept a signal.
Also retain the existing `decode::tests`, suffix, and `graph_drain::tests` gates,
then run parent-owned compilation and warning-denying Clippy.

The pure tests prove only host completion policy if they pass. They neither call
CUDA nor establish `cuCtxSynchronize` behavior. Fresh GPU identity, error cleanup,
transfer tracing, and sanitizer qualification for the actual teacher overlay are
still required. The earlier pinned-overlay sanitizer rc=11 with a zero-error
summary remains a failed/incomplete attempt, not a PASS and not a diagnosed
barrier bug. No arithmetic, quality, performance, or GPU safety claim is made.

### Repair files and source checks

Only these Rust paths changed under
`src/kernels/cuda/resident_native_mtp_forward/device_tokens/`:

- `completion.rs`, the CUDA context adapter and existing guard re-export.
- `completion/guard.rs`, the actual completion guard and fatal policy.
- `completion/guard/tests.rs`, scratch ownership and disarm regressions.
- `completion/guard/fatal_tests.rs`, subprocess failure-policy regressions.

This section is the only findings-file append. Owned-file
`rustfmt --edition 2024` and `rustfmt --check --edition 2024` exited successfully.
The four source files contain 8, 28, 86, and 127 pure code lines respectively,
excluding attributes, blank lines, and comments. Each stays below 250.

All four were submitted to LSP. The initial results were `unlinked-file`; the
final pass returned no diagnostics for the adapter, guard, and ordinary tests,
but still reported `unlinked-file` for fatal tests. This is not compilation proof.
The source review found no new unsafe block, type escape, fallback, input parsing,
hot-path allocation, or dependency. The guard, context adapter, and two test
modules each retain one responsibility. No Cargo, GPU, SSH, Git mutation,
dependency installation, or delegation was performed.

## Qualification 2026-10-14

The Carrack qualification used xtask `acab92e5…` and PTX `f1b02ffb…`, built
from staged tree `18d16bf43274918db01e1ae2004e3609c4b68bfe`. The selector is
`MESH_SPECIALIZE_MTP_TEACHER_SEED=off|on`, default `off`. Unit tests reported
24 passed, 0 failed, and 1 ignored.

Identity passed 8/8 cells: MTP1 and MTP4, BF16 and FP8, with pg19-512 and
wiki-2k, each comparing 256 IDs. Synccheck passed graph and eager at cap 4096
with 0 errors. Racecheck passed graph and eager at cap 1024 with 0 hazards and
no OOM, using `--kernel-name regex=native_mtp|proposal|accept|verify` (25 PTX
entries matched). That filtered scope does not establish full-model race freedom.

Timing used 7 AB/BA pairs and 56 valid samples. Gate verdict parity held in all
4 cells (`GATE_EXIT 0`); the runner mapped parity to `timing_gate FAIL`, so the
console exited 1. MTP4 decode ON/OFF ratios were 1.000767 at 512 and 1.000393
at 2048, marked `improvement_supported`, but both cells had parity. No material
gain is claimed. Acceptance was identical OFF/ON. Services were restored and
health returned 200.

Decision: do not promote teacher seed. Keep it opt-in, default off. Accept the
default-path completion repair separately: `ChainCompletion` drains before
retained owners release, exits 70 on drain failure, and is armed for every
`TokenMode::uses_chain`, including default `HostSeedDeviceSuffix`. Five fatal
child-process tests passed.

Receipts are in `evidence/teacher-seed-20261014/`. The failed initial launch is
retained; its `PATH` lacked `/usr/local/cuda/bin`. The archive omits `.pgid` and
`.bin` files and input token text dumps.
