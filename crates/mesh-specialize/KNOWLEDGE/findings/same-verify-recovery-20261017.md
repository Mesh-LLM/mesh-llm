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
