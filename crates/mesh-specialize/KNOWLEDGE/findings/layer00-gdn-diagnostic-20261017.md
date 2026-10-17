# Isolated layer00 GDN diagnostic

Status: approved for bounded diagnostic integration only after the retained GPU
observation and independent review. Implementation started at parent-supplied
revision `fd58feffc`; the evidence snapshot binds HEAD `3d4019d07` and exact
candidate sources. No selector or device-code changes were made.

The existing `qwen-stream-verify-check` now attaches `layer00_diagnostic` after
its strict cases. Original cases, byte oracle, `all_passed`, and CLI failure
behavior remain unchanged. Diagnostic errors attach an explicit error report.
Host tests exercise the same attachment helper and prove that successful and
failed diagnostics cannot overwrite an existing strict failure.

## Execution and ownership

The diagnostic reuses the loaded stream, base session, pending token, and first
greedy token from the original check. It drains the stream before forking, drains
the context after forks, and checks all three forks' complete layer00 persistent
history/recurrent bytes and cursor against the base before any isolated call.

A runs pending at M1, then A2 runs g1 on the same disposable fork. A is captured
before A2. B runs [pending,g1] at M2 on a fresh fork. R repeats B with the existing
record bound at ordinal zero. No full Recorded marker is manufactured and no
cursor is advanced. These forks never enter full-model inference.

Each call uploads token IDs on the active stream, creates Enqueue with the same
kernel/workspace bindings as enqueue_body, calls entry and the first bound GDN
only, and stops before MLP. It synchronizes on enqueue success and error, drops
the active guard, then uses the existing complete helper. Owners and token bytes
remain live through that drain.

Readback covers only the whole-forward hidden slot, persistent BF16 history, and
persistent FP32 recurrent state. No expired intermediate or unwritten fused-M1
raw QKV is read. Dimensions and region names come from bound weights/shapes;
persistent extents must match those dimensions.

## Report interpretation

Required neutrality checks cover B/R carried input and complete persistent state,
plus unchanged disposable cursors. Arithmetic comparisons are observations only:
A2 versus B/R compares the same two-token final endpoint; A versus B is explicitly
ONE versus TWO recurrent steps, never an invented intermediate M2 output.
History mapping checks A=[old1,old2,p0], B/R=[old2,p0,p1], including retained old
rows and A.row2 versus B/R.row1.

History includes full BF16 words. Recurrent evidence contains full SHA256 and
byte count, independently counted differing bytes/words, first index/raw bits,
finite-only maximum absolute and symmetric relative error, nonfinite-pair count,
and at most five neighboring raw-word pairs. Nonfinite values are counted even
when their bit patterns match. Relative error uses max(abs(left),abs(right));
two finite zeros contribute zero. These measurements do not loosen recovery.

## Historical host-only validation

All Cargo commands ran serially, prefixed with
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`.

- `cargo test -p mesh-specialize --all-features --lib -- --quiet`: 750 passed.
- Five new host tests cover BF16/FP32 decoding, bounded differences, nonfinite
  handling, malformed extents/error attachment, history indices, and strict-failure
  preservation through the actual diagnostic helpers.
- `cargo check -p mesh-specialize -p xtask --all-targets --all-features`: passed.
- `cargo clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings`: passed.
- Linux `cargo check -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --lib`: passed with existing kv_v_format dead-code warnings.
- Linux `cargo check -p mesh-specialize --target x86_64-unknown-linux-gnu --tests`: passed with existing from_environment dead-code warning. This type-checks the Linux library tests; it does not execute or link Linux tests on macOS.
- Linux all-feature `--tests`: blocked by existing validation-binary driver.rs
  imports of crate::kernels, absent in that binary crate.
- Linux all-target/all-feature Clippy with warnings denied: blocked by untouched
  kv_v_format dead code, manual_contains, explicit_auto_deref, drain_collect,
  type_complexity, collapsible_if, manual_is_multiple_of,
  chunks_exact_to_as_chunks, layers::gdn cognitive complexity, and
  wide_project needless_range_loop. No allowances or unrelated fixes added.
- Changed-file rustfmt uses edition 2024. `just no-console-print`: passed.
- `cargo test -p xtask stream_verify -- --quiet`: three passed.
- rust-analyzer was attempted on every changed Rust file. The Linux-only files
  are unlinked on macOS; later helper diagnostics incorrectly reject ordinary
  slice/Value indexing despite successful Cargo check, tests, and Clippy. Treat
  compiler results above as authoritative, not a clean IDE diagnostic claim.

No GPU execution, sanitizer, performance, full-model correctness, or native-MTP
admission claim follows from those host tests or cross-target compilation. Miri
cannot execute the CUDA FFI path. The subsequent bounded GPU observation below
does not qualify sanitizers. The runtime's absent VERIFY_FUSED_GDN behavior remains
unchanged, including its discrepancy with parser/docs defaults.

## Retained GPU qualification, 2026-10-17

The [evidence package](../evidence/layer00-gdn-observation-20261017/README.md)
retains one frozen story106/depth1 BF16 eager fixture on GPU0 RTX5090, capacity108.
The strict workload and checker each exited1 with both original cases unchanged
and failing; `all_passed=false` and `native_mtp_admitted=false` remain intact.
Observation checker and orchestration each exited0. All disposable cursors stayed
at106. B/R persistent-state and both-row input byte neutrality are source/report-bound.

Independent review `bg_235febdd` approved this bounded diagnostic only. It checked
48 GPU and14 build receipt hashes,22893 source entries,23172 current preservation
hashes, exact source bindings, strict cases, history mappings, and restoration.
Retained full BF16 history independently reconstructs one A2/B differing word at
index23435, bits14612 versus14611. The reported786382 differing recurrent words
remain source/report-bound because raw recurrent arrays were not retained.

Retained Linux logs contain14 passing tests. Baseline and candidate all-target
check and strict Clippy each exited101; equivalence exits0 do not erase failures.
PTX is unchanged. These are historical receipts, not fresh integration runs.
The isolated sequential M1 versus batched/recorded M2 observation is before MLP.
It establishes neither the earliest differing operation nor a root cause or repair.
No native admission, sanitizer, quality, or performance claim follows.

Durable rule: inspect only allocations live at the observation boundary, preserve
the strict oracle, and label sequential versus batched arithmetic as observations.

## Recurrence operand extension, historical local implementation

Parent-supplied starting revision: `7393ebeb3`. Historical sources and GPU receipts
above remain unchanged. At this local checkpoint, no GPU, SSH, sanitizer, or Miri
execution had occurred for this extension. The actual qualification below
supersedes the GPU-pending status, not the historical validation record.
This is a diagnostic implementation, not a recovery fix.

The private selected path pauses after QK normalization and gating, immediately
before `layers::gdn` calls `record_layer`. Continuation records where requested,
runs the selected live recurrence, gated norm, output projection, residual, and
postnorm, and stops before MLP. Production layers, enqueue methods, device code,
selectors, defaults, CLI, strict cases, and `all_passed` are unchanged.

Admission requires hidden5120/keyheads16/valueheads48/width128, rows1/2, BF16
session storage, matching contexts and cursor capacity, FP8 bound projections,
FP32 gate parameters, selected live ninfer recurrence and its resolved handle,
ninfer fused M1 preparation, separate M2 projection/convolution plus ninfer
gating, and the selected gated norm. Alignment and operand arena ranges are
checked. Boolean operation admission is checked explicitly; another route
returns an error rather than falling back. `verify_rows(2)` is queried directly,
so the actual absent VERIFY_FUSED_GDN=false behavior is preserved. Explicit
verify fusion on is unsupported by this diagnostic extension.

Readback captures K FP32 `[rows,16,128]`, beta BF16 `[rows,48]`, decay FP32
`[rows,48]`, and only the V BF16 slice `[rows,48,128]`. Device source
`gdn_prepare.rs` and `gdn_recurrent_ninfer.rs` corroborate the QKV row ABI.
Each 20480-byte convolved row supplies V bytes8192..20480. Q remains live on
device and is not downloaded. Fused M1 raw QKV is never downloaded.

Uninterrupted A/A2/B/R remain independent controls. Paused A2 starts from a
separately drained uninterrupted first step whose full endpoint must equal A;
its fork's persistent bytes, cursor, poison, and carried hidden are checked.
Every paused final endpoint must byte-match its corresponding uninterrupted
history, recurrence, and carried hidden, with identical cursor and poison.
Any mismatch publishes `invalid_observation` plus bounded endpoint evidence and
suppresses all operand comparisons. A valid observation pairs A with B/R row0,
A2 with B/R row1, and B/R at both rows. Row1 explicitly has different
recurrence-entry state trajectories. Operand neighborhoods include raw bits and
row/head/component coordinates; no full recurrent arrays are emitted.

Preparation drains and synchronous host readbacks perturb scheduling. Readback
failure aborts continuation, without retry. All borrowed owners and token bytes
remain live through the unconditional drains using existing complete precedence.
No cursor commit or full Recorded marker is manufactured.

### Historical local validation

Cargo ran serially through `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`.

- Host all-feature library suite: exit0,756 tests passed. Six new actual-helper
  tests cover admission classes, exact V row/channel bits and stride ranges,
  malformed/overflow extents, exact FP32/BF16 comparisons, row pairing,
  nonfinite statistics, and suppression for each field of each paused endpoint.
- Final host `stream_verify_check` filter: exit0,22 executed tests, including
  the existing strict-failure attachment tests. These are not zero-selected
  Linux-only tests.
- Host mesh-specialize and xtask all-target/all-feature check: exit0.
- Host mesh-specialize and xtask all-target/all-feature strict Clippy: exit0.
  An initial new chunks_exact lint was corrected before the final pass.
- xtask `stream_verify` tests: exit0,3 passed.
- Linux all-feature library cross-check: exit0 with existing kv_v_format
  dead-code warnings. Linux default-feature test cross-check: exit0 with the
  existing from_environment warning. These compile tests, not execute them.
- Linux all-feature test cross-check: exit101, unchanged validation binary
  driver.rs imports crate::kernels, absent in that binary crate.
- Linux all-target/all-feature strict Clippy: exit101 on retained dead code,
  manual_contains, explicit_auto_deref, drain_collect, type_complexity,
  collapsible_if, manual_is_multiple_of, chunks_exact_to_as_chunks,
  layers::gdn cognitive complexity, and wide_project needless_range_loop.
  No unrelated warnings were silenced or repaired.
- Mechanical formatting repair extracts the existing `admit` responsibility
  into sibling `admission.rs`; both callers use `admission::admit`. Preparation,
  continuation, drains, endpoint suppression, and the strict oracle are unchanged.
  Default-width `rustfmt --edition 2024 --check --config skip_children=true`
  passes all seven owned Rust files, exit0. No width override or skip attribute.
  Pure lines, excluding blanks and lines starting with `//`, `#`, or `--`:
  diagnostic204, admission109, selected_path161, operands192, report143,
  tests146, host registration75. Counting Rust attributes as code instead gives
  diagnostic204, admission109, selected_path161, operands198, report143,
  tests152, host registration87; every diagnostic module remains below250.
  Repair validation through `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`:
  `cargo test -p mesh-specialize --all-features --lib stream_verify_check`
  exit0,22 passed including all six operand tests;
  `cargo check -p mesh-specialize -p xtask --all-targets --all-features` exit0;
  corresponding strict `cargo clippy ... -- -D warnings` exit0;
  `just no-console-print` exit0. Linux cross checks and known baseline failures
  were not rerun for this mechanical extraction; no SSH or GPU run was made.
- Final LSP diagnostics: no diagnostics returned on all six changed Rust files.
  Earlier Linux-only files were reported unlinked by the macOS analyzer;
  cross-target compiler results remain the Linux evidence.

At this checkpoint, pending acceptance was exactly one independently reviewed/built
frozen story106/depth1/BF16/eager capacity108 GPU run. It required every paused endpoint
equal, B/R neutrality retained, original strict cases unchanged and failing,
`all_passed=false`, and native admission false. Local tests do not establish
operand values on GPU, earliest divergence, root cause, recovery, quality,
performance, or sanitizer correctness.

### Actual recurrence operand qualification, 2026-10-17

The [immutable observation package](../evidence/recurrence-operands-observation-20261017/README.md)
retains one frozen story106/depth1/BF16/eager capacity108 run on GPU0 RTX5090.
Run directory R is
`/home/ndizazzo/dev/mesh/worktrees/recurrence-operands-observation-20261017.j4VTIB`.
All four paused endpoints A/A2/B/R equal their uninterrupted controls in complete
history, recurrent, and carried-hidden bytes, cursor106, and poison=false.
The report contains 24 operand comparisons with zero nonfinite pairs. B/R K, V,
beta, and decay are bit-exact at both rows. A/B and A/R row0 differ by
K2048/V1936/beta1/decay46 words; A2/B and A2/R row1 differ by
K2048/V1774/beta2/decay39 words. Row1 has different recurrence-entry state
trajectories, not an isolated-operation comparison.

Workload and strict checker each exited1; observation checker and orchestration
each exited0. Both original strict case objects remain unchanged and FAIL,
`all_passed=false`, and `native_mtp_admitted=false`. Linux logs retain29 actual
passing tests. Candidate and baseline all-target check and strict Clippy each
exited101; diagnostic-equivalence exits0 do not make those failures green.

Independent general review `bg_54dbb5a0`, session
`ses_eb4de0b26ffes6wkj5C4HqpJXD`, approved bounded diagnostic evidence only, with
no blockers. Full operand and recurrent arrays were not retained; numerical
summaries remain report/source-bound, not independently recomputed. The historical
B/evidence.sha256 self-entry mismatch remains preserved, not corrected.
This establishes neither the earliest differing operation nor root cause or
repair. No quality, sanitizer, performance, or admission claim follows.
Strict recovery remains unresolved; optimization item24 stays open.
