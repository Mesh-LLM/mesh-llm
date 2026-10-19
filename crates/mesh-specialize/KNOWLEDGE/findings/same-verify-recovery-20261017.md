# Same-verify recovery gate, 2026-10-17

Status: approved diagnostic with one bounded all-layer device observation, not
general recovery qualification. Integration HEAD: `4d85d3c2f94c0534d0294bb740ba4aadb3e51d71`.
Historical implementation checkpoint started at
`44812b6570920be5d019f7457e421686bc470c81`, before any SSH, GPU, model, PTX,
external oracle, or arithmetic run. The earlier NOTRUN statements below describe
that checkpoint; the 2026-10-18 observation updates only its stated bounds.

## Contract

The new `same_verify_recovery` section attaches after construction of the legacy
summary and the unchanged layer00 diagnostic. Every old case expression,
`all_passed`, `native_mtp_admitted=false`, argument parser, and CLI failure
decision remains unchanged. A passing new section cannot erase serial-M1 FAIL.

Only the frozen 106 token story, depth1, actual accepted0 input `[760,9663]`,
unpoisoned base106/capacity108, BF16 eager execution, selected width128 recurrence,
fused record, and batched FMA fold are admitted. Admission checks effective bound
objects, schedules, storage, all64 layer kinds, exact named128 state regions,
and geometry. Explicit fused M2 preparation is rejected. No fallback is added.

The capture owns a fixed guarded device allocation. Only `save_pre`,
`record_layer`, and `launch_fused` have optional check-owned hooks. Disabled hooks
do not allocate, copy, launch, or wait. Descriptors bind before execution.
No opaque launch-argument introspection, callback registry, or observer framework
was added. Production layers, execution, verification, device code, and fold
arithmetic are unchanged. The existing fold precondition moved verbatim to a
host-testable module; existing callers and tests use that same implementation.

Independent physical-index/ordinal/name/session/extent checks require a disjoint
48-layer bijection. A 144-boundary sequence rejects missing, repeated, reordered,
or wrong-state captures. Pre-capture copies S0/H0 independently even though fused
production recording does not copy S0 in `save_pre`. Input capture copies Q/K,
full BF16 convolved QKV, beta, decay, and persistent post-preparation history.
Readout capture copies both actual encodings immediately after fused recurrence.
Nonfinite write poison and 256-byte guards/padding detect partial writes.
Readout poison checks disjointness from still-live inputs, Z, hidden, and row IDs.

The late production projected-QKV copy remains byte-for-byte unchanged. Its
expectation is the final two rows of post-preparation persistent history, never
another late read of projected QKV. Histories derive from independent H0 and
those projected rows. Independent recurrence expectations consume only captured
Q/K/full-conv/beta/decay/S0, never production deltas.

U, R, and C execute the same full N2 input from the same unchanged base. Whole
initialized hidden is captured before another forward, as are recorded prefix
exports. Persistent regions, cursor/poison, tokens, exports, and defined record
payloads must agree. Padding and unused record capacity remain poisoned.
One layer at a time checks prefix0 identity, final live state/history, readouts,
independent delta, and record inputs. Genuine production folds cover prefix1,
then regenerated full N2 prefix2 with identical endpoint and record payload.
The192 required state/history comparisons have ordered identities and separate
attempted/pass/fail/NOTRUN counts. The first mismatch stops later comparisons.

All16 attention layers retain committed KV bytes against full-width U and base
prefixes. Uncommitted KV bytes remain identical to pre-fold full-width state.
Fold cursor, consumption, hidden isolation, and stale/wrong-session rejection
without mutation are checked. This is retention/isolation only, not independent
attention, logit, model-quality, general-edge, safety, or performance evidence.

## Ownership and bounds

Capture storage is164,192,256 bytes including the49,152-byte poison source,
below201,326,592 bytes. Independent S0 is150,994,944 bytes, exactly144 MiB.
Each guarded layer is3,419,648 bytes. No duplicate all-layer host snapshot exists.

Existing production record plus batched table is170,105,856 bytes, separately
accounted. Each base/fork persistent session at capacity108 is161,021,952 bytes.
The gate keeps at most two extra sessions concurrently,322,043,904 extra bytes.
Legacy reference and snapshot owners are dropped before gate entry. R is dropped
before C; the first C is dropped before the regenerated C. Existing stream arena,
weights, export buffers, and allocator pool reservations are not claimed as
capture storage or measured device peak.

Independent host evaluation retains one layer, three reference prefix states,
one reference working state during evaluation, and bounded record/comparison
buffers. Working numeric/byte payload is below64 MiB by these fixed extents.
The first failing layer retains capture, actual state/history, and available
record words as hex, with a32 MiB raw-byte cap. Passing arrays are not retained
and the report explicitly makes no independently replayable all-layer claim.

Lease/source-session/record owners remain live through unconditional stream and
context drains. The normal forward drops ActiveStream before returning to host
reads. Operation and drain errors retain their concrete causes. If both completion
boundaries fail, the diagnostic exits70 without unwinding, following the existing
graph-harness policy, rather than freeing possibly live CUDA allocations. No JSON
completion report is promised for that fatal cleanup path. The shared decision
and release helpers have host tests; real CUDA fault injection remains NOTRUN.

## Historical host validation

Cargo commands ran serially through `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`.
Host is arm64 macOS. Compiler/reference assumptions retain the selected reference's
existing bounded qualification; no new global FP qualification follows.

| Check | Result |
| --- | --- |
| `cargo test --offline -p mesh-specialize --all-features --lib recovery_` | exit0,36 actual shared-helper tests |
| `cargo test --offline -p mesh-specialize --all-features --lib -- --quiet` | exit0,841 tests |
| `cargo test --offline -p xtask stream_verify -- --quiet` | exit0,3 parser tests |
| `cargo check --offline -p mesh-specialize -p xtask --all-targets --all-features` | exit0 |
| matching host `cargo clippy ... -- -D warnings` | exit0 |
| Linux `cargo check --offline -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --lib` | exit0,4 known kv_v_format warnings |
| Linux default-feature `cargo check ... --tests` | exit0,known from_environment warning |
| Linux all-feature `cargo check ... --tests` | exit101,existing validation driver imports missing crate::kernels |
| Linux all-feature library Clippy with `-D warnings` | exit101,13 untouched baseline errors |
| targeted normal `rustfmt --edition 2024 --check --config skip_children=true` | exit0 |
| `just no-console-print` | exit1,preserved evidence runner println sites outside owned paths |

The13 Linux Clippy errors are four kv_v_format dead-code errors, manual_contains,
explicit_auto_deref, drain_collect, two type_complexity cases, collapsible_if,
manual_is_multiple_of, chunks_exact_to_as_chunks, and layers::gdn complexity.
They remain failures, not a green Linux validation claim. Initial new compile
errors and three test chunks_exact lints were corrected before final checks.

Diagnostics were requested for all touched Rust files. Linux-only modules are
unlinked on macOS. Rust-analyzer also reports impossible ordinary array/slice
indexing and slice-coercion errors in host-linked test/helper files despite actual
compiler/test/Clippy success. No clean-analyzer claim is made.

Manual terminal QA used the rebuilt `target/debug/xtask` in a temporary tmux
session. `qwen-stream-verify-check --help` retained its existing usage error;
an otherwise shaped invocation with depth2 rejected it with
`verify depth must be 1 or 4 (found 2)` before opening input/output files.
The tmux session was removed. GPU-dependent successful execution was prohibited
by this task and remains NOTRUN; host shared-helper execution is separate evidence.

Every new module is below250 pure lines under normal rustfmt. The two existing
large owners retain only narrow attachments; no broad refactor was performed.
The capture/report/reference-adapter modules have separate responsibilities and
typed fixed bounds. No new unsafe block, numeric cast, lint allowance, non-test
unwrap, reference arithmetic, selector default, or external compatibility path.

Real frozen-device U/R/C neutrality, all-layer prefix fidelity, late record-QKV
validity, device sanitizer/fault behavior, and complete failure artifacts remain
NOTRUN. Item24 and native recovery qualification remain open.

## Three source-review repairs

The parent review found three blockers in the initial implementation. This
section supersedes the initial error/cleanup/retention claims where they differ.
At this historical repair checkpoint, the repairs remained host-only and GPU
execution was NOTRUN pending independent review.

Observed token, export, cursor, base-isolation, record-consumption, and rejection
invariant failures now carry the private `ObservedFailure` marker. Finalization
reports these as FAIL, while admission, missing/malformed capture, and independent
reference errors remain INVALID. Required prefix comparisons validate the
expectation first and compare actual bytes before rejecting nonfinite actuals.
A NaN actual therefore counts as attempted+failed, not NOTRUN. Ordered192 coverage
and first-mismatch stopping remain intact. Finalization cannot replace the first
finished outcome. No tolerance or reference arithmetic changed.

`Trial::finish(operation)` and `Lease::finish(operation)` now propagate normal
completion errors. R closes before C; the first C closes before its replacement;
the final C and U close before report finalization. Each normal exit combines
operation and cleanup results while owners remain live. Explicit completion
disarms Drop, eliminating the old extra logging-only drain after successful
finish. Drop remains unwind/early-drop fallback. Both-failed stream/context
completion still exits70 without unwinding. One failed boundary followed by a
successful completion boundary is safe to release but still fails the gate.

The per-layer error boundary now encloses capture validation, independent
derivation, production-record validation, actual-state reads, and comparisons.
Record hashing uses the same retention path, including R before capture exists.
Raw accessors bypass finite/guard/padding/sequence validators for evidence reads.
Retention independently attempts available capture-with-guards, actual state,
actual history, and full production record-with-padding. Malformed/nonfinite raw
bytes are preserved. The32 MiB total raw cap still applies. Secondary read failures
appear as `retention_error`; they cannot replace the primary error or first
failure evidence. There is no new production hook or observer mechanism.

### Regression evidence

The initial red run used small shared seams preserving the reviewed old behavior
so the failures could execute on macOS without CUDA. These are host regressions,
not a reproduction of a GPU failure. The command was
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo test --offline -p mesh-specialize --all-features --lib repair_`.
It exited101 with6 failing tests and1 passing invalid-admission control.
Failures were INVALID instead of FAIL for behavioral/nonfinite actual results,
lost cleanup errors, replaced primary error, and overwritten first evidence.
The same seven tests passed after the repair, exit0. Additional tests cover
NaN history after a passing state, invalid reference suppression, early capture
guard/reference/record-padding failures, partial evidence, and the raw cap.
The successful-operation cleanup test completes all192 comparisons, injects a
drain failure, and requires FAIL. Both cleanup tests assert drain-before-release
ordering and preserve an earlier error through later successful drains.

Receipts are retained under the approved temporary `opencode/` directory as
`same-verify-repair-red.log`, `same-verify-repair-green-helpers.log`, and
`same-verify-repair-*.log`. The baseline archive and journal remain outside the
worktree. No temporary source instrumentation or live process was created.

### Repair validation

All Cargo commands below used the serial prefix
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`.

| Command after prefix | Exit and observed result |
| --- | --- |
| `cargo test --offline -p mesh-specialize --all-features --lib recovery_` | 0,51 passed,15 new repair tests |
| `cargo test --offline -p mesh-specialize --all-features --lib -- --quiet` | 0,856 passed |
| `cargo test --offline -p xtask stream_verify -- --quiet` | 0,3 passed |
| `cargo check --offline -p mesh-specialize -p xtask --all-targets --all-features` | 0 |
| `cargo clippy --offline -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings` | 0 |
| `cargo check --offline -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --lib` | 0,four known warnings |
| `cargo check --offline -p mesh-specialize --target x86_64-unknown-linux-gnu --tests` | 0,one known warning |
| `cargo check --offline -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --tests` | 101,unchanged validation-binary imports |
| `cargo clippy --offline -p mesh-specialize --all-features --lib --target x86_64-unknown-linux-gnu -- -D warnings` | 101,the same13 baseline errors |

`MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print` still exited1. The separate
Linux evidence package no longer contributes findings, but the older
`selected-recurrence-reference-20261017/originals/main.rs` still has three retained
print calls at lines78,266,284. Neither evidence package was edited.

Targeted default `rustfmt --edition 2024 --check --config skip_children=true`
passes. Changed/new Rust modules have22..186 pure lines. Diagnostics were requested
for every changed file. Initial responses included Linux-only unlinked-file hints
and ordinary indexing/coercion errors despite passing compiler/tests/host Clippy.
The final repeat returned no diagnostics on all14 Rust files. Linux-only coverage
still depends on cross-compilation, not the macOS analyzer. No Linux strict-green
claim follows.

The repair splits trajectory sequencing and failure retention into narrow owners.
It adds no unsafe block, cast, lint allowance, dependency, selector, model/device
arithmetic, production synchronization, or legacy result/CLI change. Fixed device
allocation and concurrent-session limits are unchanged. Real cleanup fault
injection and frozen-device recovery qualification remain NOTRUN.

## Bounded device observation, 2026-10-18

The reviewed diagnostic ran once on story106/depth1 with accepted0 input
`[760,9663]`, BF16 eager execution, capacity108,48 GDN layers and16 attention
layers. The new gate recorded PASS for192/192 required ordered state/history
comparisons,1806 total comparison records,48 captures and480 field descriptors.
This observes same-verify prefix fidelity for this input, not full item24/25
closure or a runtime fix. No arithmetic, selector, oracle, CLI, or default changed.

The workload and original strict checker both exited1. Legacy serial-M1 remains
FAIL with127/128 mismatched fold regions, `all_passed=false` and
`native_mtp_admitted=false`. Observation-check and orchestration exit0 mean
evidence/cleanup success only. They do not supersede those failures.

Evidence lives in `../evidence/same-verify-recovery-20261018/`. The omitted raw
report was110521558 bytes at
`/home/ndizazzo/dev/mesh/worktrees/same-verify-observation-20261018.PJdhdM/depth1-off.json`,
SHA256 `72a3e3156b8ade6538ec8a57782e991e88da43860b6c5fd148ac29f1d20e811b`.
The parent independently checked raw report and source/device hashes. The package
retains its derived gate and original bindings, not the passing raw arrays.
`independently_replayable_all_layers=false`; all-layer arithmetic is bound to the
reviewed source/reference execution, not independently re-executed from this
package. Model-quality, safety, native-admission and performance flags stay false.
First-failure retention and real cleanup fault injection were not exercised by
the successful device case. Sanitizer and broader recovery qualification remain open.

Fresh actual Linux76 unique tests passed. Clean-baseline and candidate all-target
checks and strict/library Clippy still exited101 with the same known failures.
The no-console-print guard exited1 for three old archived `main.rs` print calls,
as identified above. No guard bypass, exemption, or evidence deletion was used.
The parent also reexecuted the host10 repair and51 recovery tests. These are
bounded execution receipts, not a generic strict-green claim. This integration
only reruns the offline package verifier and its14 tamper cases; no Cargo, SSH,
GPU, service, or benchmark run is part of integration.

General source review `bg_6c5a49df`, session `ses_eb2e272aeffeYnO1MXhL60rz22`,
covered the three repaired blockers. Approval is diagnostic-only and retains
independent numerical/model-quality gates and every original legacy failure.

## Physical N5 diagnostic implementation, 2026-10-18

Historical local implementation checkpoint against `b8a58f629ed6a321edcbe53f572927c8747ba3ce`.
At that checkpoint GPU execution and qualification were NOTRUN. This extends only the check-owned
gate; the original serial-M1 checker, cases, top-level `all_passed`, CLI failure
decision, native-admission flag, device arithmetic, and late production raw-QKV
record copy remain unchanged. No inference fix or default change follows.

An explicit physical-width enum admits N2 and N5 only. N2 retains ten planes,
144 capture boundaries, capacity108 and192 required comparisons. N5 admits the
frozen story106/depth4 accepted0 case from the original report, not a newly
prepared greedy sequence. The retained
`stream-verify-graph-20261005/verify-vgb-off-20261005-k/depth4.json` case was read
and is tested through the actual admission helper: `[760,9663,9663,9663,9663]`.
That old report binds token inputs only, not current N5 fidelity or arithmetic.
The runtime gate checks its own original pending and greedy values, capacity111
matching RoPE, BF16 eager execution, effective selected recurrence, fused record,
batched FMA fold, and frozen norm/projection/gating preparation without fallback.

One optional call follows the complete QKV/Z projection block, before gating-dot
work. With no capture lease it performs no device allocation, copy, launch, wait,
or synchronization. The active N5 lease binds source address/extent, row count,
arena and context, rejects fused-M1 convolution before reading raw QKV, and copies
all five projected rows on the same enqueue stream into an owned guarded plane.
N5 requires Pre, Projected, Inputs, Readout exactly once for each of48 ordinals.
Readout poisoning checks still-live Q/K/full-conv/beta/decay/Z/hidden/row-ID
disjointness. The expired raw projection does not acquire a later liveness rule.

Independent expectations use captured S0/Q/K/full-conv/beta/decay and unchanged
selected-reference arithmetic. Histories use H0 and the early plane. Prepared
history must equal its final three rows, and all five late record rows must equal
the early rows. Finite altered p0/p1 cannot hide behind unchanged p2..p4.
Observed mismatches remain FAIL; invalid capture/reference remains INVALID.
Required nonfinite actuals count attempted+failed with the remainder NOTRUN.

U/R/C use the same immutable full-width input. R closes before C; every folded C
closes before replacement. Prefix1 folds C, and prefixes2..5 each regenerate the
same full N5 from base, recheck endpoint/hidden/exports/defined record payload,
then fold. The ordered requirement is480 state/history comparisons, prefix first,
then48 physical GDN ordinals, then state/history. All16 attention layers retain
base/committed/uncommitted full-width KV; cursor, poison, marker consumption,
wrong-session/stale rejection and hidden isolation remain checked.

Capture errors now return the drained capture owner alongside the operation
result so the first failing boundary can retain raw evidence before release.
Initialization errors also drain with allocations still owned. Trial/Lease
success-path cleanup is fallible; both-drains-failed exit70 remains unchanged.
Retention failures stay secondary. No generic callback or observer was added.

### Bounds

N5 plane bytes are `[3145728,61440,40960,40960,102400,480,960,61440,61440,122880,102400]`;
word widths are `[4,2,4,4,2,2,4,2,2,4,2]`. With256-byte guards/alignment,
`3744256 * 48 + 122880 = 179847168 < 201326592` bytes. N2 remains164192256 bytes
including49152 poison. The production record remains170105856 bytes.
Capacity111 session payload is161218560 bytes, two extra sessions322437120.

Independent six states, outputs and histories retain19550208 bytes per layer;
decoded inputs total3495328 bytes. Derivation inputs and the reference working
state drop on return before endpoint arrays expand. Endpoint numeric/byte payload
is about39966208 bytes, below43 MiB; bounded hidden/export buffers fit the64 MiB
working cap. First-failure raw retention remains capped at32 MiB. These are
payload/allocation estimates, not measured RSS or device peaks.

### Local validation and limitations

Cargo ran serially through `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`, offline.

| Command after prefix | Exit and result |
| --- | --- |
| `cargo test --offline -p mesh-specialize --all-features --lib recovery_` | 0,76 passed; baseline51 preserved |
| `cargo test --offline -p mesh-specialize --all-features --lib gdn_selected_recurrent_reference` | 0,21 passed |
| `cargo test --offline -p mesh-specialize --all-features --lib -- --quiet` | 0,881 passed |
| `cargo test --offline -p xtask stream_verify -- --quiet` | 0,3 passed |
| `cargo check --offline -p mesh-specialize -p xtask --all-targets --all-features` | 0 |
| matching host `cargo clippy ... -- -D warnings` | 0 on corrected retry |
| Linux all-feature library `cargo check` | 0,four baseline warnings |
| Linux default-feature `cargo check --tests` | 0,baseline from_environment warning |
| Linux all-feature `cargo check --tests` | 101,existing validator crate::kernels imports |
| Linux all-feature library strict Clippy | 101,the same13 baseline errors; gdn complexity remains21/20 |
| changed-file default Rust2024 fmt check and `git diff --check` | 0 |
| `MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print` | 1,exactly the three archived originals/main.rs println sites78,266,284 |

Receipts are under the approved temporary `opencode/` directory with the prefix
`five-row-`. The first strict host attempt after expanded tests exited101 on a
constant-only cap assertion; the test now calculates payload from actual reference
output and layout. The failed receipt is retained. An intermediate Linux check
reported a removed unused import; intermediate host tests reported fields not yet
exercised by N5 tests. The first hook form raised existing gdn complexity21 to22;
the final single-call form leaves it21. No baseline warning was exempted.

Diagnostics were requested on all24 changed Rust files. macOS rust-analyzer
reports unlinked Linux modules and spurious ordinary indexing/slice-coercion
errors despite compiler/test success. Analyzer-clean and Linux strict-green are
not claimed. In tmux, the rebuilt xtask retained help usage exit1 and rejected
depth2 with exit1 before file access. The temporary tmux session was closed.
The disabled CUDA hook cannot be instantiated in a host-only test without fake
driver objects; its zero-device-operation property is source-reviewed, not a
simulated device-count claim. Real capture, fault injection, N5 fidelity and all
GPU/sanitizer/performance/model/native qualification remain NOTRUN.

All check-owned source modules remain below250 pure lines under default rustfmt;
only the approved narrow attachments touch the existing larger production files.
No new unsafe block, pointer cast, dependency, lint exemption, reference arithmetic,
CLI, or production-record repair was introduced. No historical evidence changed.

## Trial first-failure retention repair, 2026-10-18

The N5 source review found a remaining evidence gap after the implementation
above. Trial completion returned errors but released its Session without retaining
raw bytes. This affected the captured Trial's final drain, recorded and
regenerated forward/finalization errors, and the outer full Trial. Lease cleanup
alone did not cover these exits. The review was blocked on this criterion;
the earlier implementation completion statement did not establish coverage here.

Trial now uses one check-owned `finish_trial` helper. It runs the existing
completion handling before error-only raw retention, while Session and optional
Capture owners still exist. Recorded, captured and regenerated owners close
before replacement; the outer caller retains the Capture until full Trial
completion and the existing final drain/base-isolation check finish. Fork
synchronization errors also use this helper, including available capture data.
There are no additional waits or raw readbacks on a successful path.

The production drain remains unchanged: it always attempts stream and context
completion, and exits70 without unwinding when both fail. A returning drain error
therefore still has one successful boundary permitting best-effort readback.
Retention attempts capture, state, history and record independently, preserving
unavailable-read errors as secondary metadata. The first existing evidence skips
later reads and cannot be replaced. Finalization evidence includes Session and
capture extents plus the available record marker, so regenerated/outer samples
do not imply that all owners are the same Session. Raw-byte caps remain unchanged.
Primary operation errors, cleanup causes, classification and comparison counts
still use the existing Completion/report implementation.

Six tests execute the actual shared helper used by Trial. The first red run had
three failures and two passing controls. After adding a no-return drain control
and testing the regenerated error with an unclassified driver-like error, a
second toggle retained three failures and three passing controls. Restoring the
error-only retention branch passed all six. The observed failing order was
`stream drain, context drain, owner release`; the repaired order includes
`raw retention` before release. Tests cover480 completed comparisons followed by
cleanup failure yielding FAIL, partial read failure preserving the primary error,
first-evidence immutability, and unchanged N2/N5 successful report fields.
The no-return control uses a caught host panic at the release-policy boundary,
not real CUDA faults or an observation of production exit70.

Receipts, exact commands, before/after source hashes, the red source archive and
repair-only patch are retained under the approved temporary directory:
`opencode/five-row-retention-repair.l2ZPTv/`. No failed receipt was removed.

All Cargo checks ran serially through
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`, offline:

| Check | Result |
| --- | --- |
| `cargo test -p mesh-specialize --all-features --lib trial_finalization` | red101,3 failed/3 passed; green0,6 passed |
| `cargo test -p mesh-specialize --all-features --lib recovery_` | 0,82 passed |
| `cargo test -p mesh-specialize --all-features --lib gdn_selected_recurrent_reference` | 0,21 passed |
| `cargo test -p mesh-specialize --all-features --lib -- --quiet` | 0,887 passed |
| `cargo test -p xtask stream_verify -- --quiet` | 0,3 passed |
| host mesh-specialize/xtask all-target/all-feature check and strict Clippy | both0 |
| Linux all-feature library and default-feature test typechecks | both0,known warnings |
| Linux all-feature tests | 101,unchanged validator crate::kernels imports |
| Linux all-feature library strict Clippy | 101,same13 baseline errors |
| changed-file default Rust2024 formatting and diff whitespace | both0 |
| `just no-console-print` | 1,exactly archived originals/main.rs sites78,266,284 |

LSP diagnostics ran on all seven changed Rust files. Three host-linked helper
files returned no diagnostics; four Linux-only files remain unlinked on macOS.
The new modules have22 and237 pure lines under default rustfmt. The test module
is in the200..250 warning band; split its owner fixture before further growth.
The repair adds no unsafe code, numeric cast, production log, dependency, selector,
arithmetic change or observer registry. Original strict-M1 cases, top-level
all_passed, CLI behavior and native-admission false remain unchanged. GPU execution,
real CUDA fault behavior and N5 qualification remain NOTRUN.

## Bounded physical N5 observation, 2026-10-18

The independently reviewed diagnostic ran once on frozen story106/depth4,
BF16 eager execution, base106/capacity111, with actual accepted0 input
`W=[760,9663,9663,9663,9663]`. The new gate recorded PASS for480 ordered required
state/history comparisons,3296 total comparisons,48 captures and528 fields.
Prefix1 folds the captured physical N5; before each prefix2..5 the same physical
N5 is regenerated from the unchanged base. No shorter-width preparation substitutes
for a full-width verify. The earlier NOTRUN statements are dated implementation
and repair checkpoints, not claims that this later observation was never run.

All five original legacy cases, `all_passed=false`, CLI failure and
`native_mtp_admitted=false` remain unchanged. Accepted0..4 fold mismatch counts
are127,126,127,127,0. The passing full-width fold does not make any legacy case
pass. Workload/legacy-check/new-observation/orchestration exits remain1/1/0/0.
Same-run legacy snapshot exactness is retained. The frozen prior N2 invocation
is provenance only, not an exact depth4 baseline.

Evidence is sealed in `../evidence/n5-verify-recovery-20261018/`. The omitted
111057856-byte raw report remains at
`/home/ndizazzo/dev/mesh/worktrees/n5-verify-observation-20261018.BsN9Ha/depth4-off.json`,
SHA256 `fb6896c55429a84c1a0dd5f23e0b789ff89ab40bc5431c54cf7ec50298f9d1ed`.
The parent independently checked the raw report, hashes, ordered480 requirements,
3296 comparisons and528 fields. Passing arrays were not retained, so independent
all-layer arithmetic replay remains NOTRUN. The package preserves historical
source/finding bindings without rebinding those originals to this updated finding.

Actual Linux107 distinct tests across113 executions passed. Candidate and fresh
baseline all-target checks and warning-denying/strict/library Clippy retain
matching exit101 failures. Global no-console-print remains exit1 for the three
OLD archived `selected-recurrence-reference-20261017/originals/main.rs` println
sites78,266,284. No failure is relabeled green or bypassed.

General review `bg_bdb31ffd`, session `ses_eb25ecc91ffemu4YE2w4xiz1KV`, and parent
review independently APPROVED this bounded diagnostic only. This does not qualify
numerical/model quality, safety, performance, general native admission, all item24,
graph mode, real CUDA faults, or first-failure retention on the passing device run.
No Rust byte, arithmetic, default, selector, oracle or CLI changes in integration.
Integration repeats only package integrity verification, all25 rejected tamper
mutations and Python syntax checks, including AST-extracted embedded REMOTE code.
The verifier checks integrity; it neither grants approval nor reruns arithmetic.

## 2026-10-19 pointer: gate PASS reached

The NOTRUN statements above (including line 137 "Item24 and native recovery
qualification remain open") predate a successful admission. On 2026-10-19 the
same-verify recovery gate reached `status: PASS` at depth 1 (192/192) and depth 4
(480/480) on revision `73a0f3425`, with all 48 per-layer
`layer{n}/record_projected_rows` receipts executing and passing. The two required
settings are `MESH_SPECIALIZE_DECODE_GRAPH=off` AND `MESH_SPECIALIZE_VERIFY_GRAPH=off`
plus the 106-token STORY fixture from `recovery/request.rs`. See
`same-verify-recovery-gate-pass-20261019.md`. This pointer does not alter the
historical record above and claims nothing beyond that gate.
