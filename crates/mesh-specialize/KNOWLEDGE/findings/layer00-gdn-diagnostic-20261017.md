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

## Same-operand recurrence control, historical local implementation 2026-10-17

Starting revision supplied by the parent: `cda6001d4`. Local, unstaged diagnostic
implementation only at this historical checkpoint. GPU was NOTRUN. No SSH, service actions, sanitizer runs, Git
index changes, commits, device-source imports, arithmetic changes, or promotion.

The existing paused B observation now owns full little-endian Q/K FP32,
convolved QKV BF16 with stride10240 words, beta BF16 and decay FP32 before any
record or recurrence. It also owns the complete base recurrent S0 and H0, and B's
live post-preparation persistent history `[old2,p0,p1]`. Raw projected p0/p1 come
only from that history's rows1/2. No fused-M1 raw-QKV allocation is downloaded.
All four existing paused endpoint guards and uninterrupted A/A2/B/R observations
remain intact. Scratch execution starts only after all guards pass.

Private modules own capture, fixture/layout checks, scratch allocations, launches,
and exact comparisons separately. The existing model/route admission remains
required; the extra control requires the selected fused FMA record mode. Every
scratch owner is a separate 256-byte-aligned Buffer. Full range overlap checks
cover inputs, recurrence states/outputs, record prestate/delta, histories, fold
destinations, and both tables. Five-row input/record capacities satisfy the fold
ABI even though only the captured first two rows are used. Padding is initialized
but never reported as captured model data.

ABI review against the existing device sources confirms twelve recurrence
arguments: Q, K, conv-QKV, beta, decay, state, BF16 output, FP32 output, rows,
keyheads, valueheads, width. Recording appends prestate and its own FP32 delta.
Both use grid `[48,1,8]`, block `[32,4,1]`. Separate S0-initialized owners run
ordinary M2, M1 row0 then M1 row1 of those identical captured M2 operands, and
recorded M2. O1 is downloaded before row1, including its full state and both
output encodings. No A2 preparation or synthetic delta enters this comparison.

Each single-layer fold table has exactly eight addresses in device ABI order:
K, decay, recorded delta, recorded prestate, destination state, H0, projected
p0/p1, destination history. `gdn_fold_batched_fma` uses grid `[48,1,1]` and block
`[128,1,1]`, independently for prefixes1/2. Expected histories are
`[old1,old2,p0]` and `[old2,p0,p1]`. Each launch drains unconditionally, retains
every referenced owner through drain, releases ActiveStream before readback,
and uses existing `complete()` error precedence.

The report retains lossless little-endian hex arrays, byte extents and SHA256 for
the fixture, O1/M2/partition/record outputs and complete recurrent states,
recorded prestate/delta, and both fold states/histories. This is bounded to one
layer and one two-row fixture, not a full-model snapshot facility. Numerical
comparison uses exact bytes without tolerance. Successful scratch M2 must first
reproduce both uninterrupted B/R complete recurrent endpoints. Nonfinite values,
bad extents, admission, guard, launch or drain errors suppress causal comparison.
Where execution cannot complete, no partial scratch result is claimed.

Expected scoped result is PASS only when full ordinary partition, recording,
and both fold prefixes close exactly. FAIL lists observed ordinary-partition,
record-only and/or fold-only failures. INVALID omits those causal booleans on
bad fixture/endpoints/errors. The causal fixture is `[pending,g1]`, not strict
accepted0's `[pending,wrong]`. No Session cursor commit or Recorded admission
marker is fabricated. Original strict cases, `all_passed` and native admission
remain unchanged and false in the retained failing recovery workload.

### Local validation

Cargo ran serially via `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`:

- Host mesh-specialize all-feature library tests: exit0, 764 passed. Eight new
  pure-helper tests exercise row offsets/full conv stride, table order/alignment/
  extents/aliasing/overflow, malformed fixture and result extents, prefix history,
  finite validation, incorrect state/BF16/FP32 output and record/fold comparisons,
  endpoint suppression, and lossless report roundtrip. Existing strict-failure
  and error-attachment tests remain green. Initial focused suite: exit0,29 passed
  before the final malformed-extent test was added.
- Host mesh-specialize/xtask all-target/all-feature check and warning-denying
  Clippy: exit0 each. xtask `stream_verify` tests: exit0,3 passed.
- Linux all-feature library type-check: exit0, four retained kv_v_format dead-code
  warnings. Linux default-feature test type-check: exit0, retained
  from_environment warning. These are compilation only, not Linux test execution.
- Linux all-feature tests: exit101, existing validation driver.rs imports
  crate::kernels absent from that binary. Linux all-target/all-feature strict
  Clippy: exit101, untouched dead code, manual_contains, explicit_auto_deref,
  drain_collect, type_complexity, collapsible_if, manual_is_multiple_of,
  chunks_exact_to_as_chunks, layers::gdn cognitive complexity, and wide_project
  needless_range_loop. No allowances or baseline repairs were added. An initial
  new visibility error and needless_question_mark lint were corrected.
- Normal edition2024 changed-file rustfmt applied without width overrides.
  `MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print`: exit0.
- LSP requested on every changed source: final responses report no diagnostics.
  Earlier responses marked Linux-only modules unlinked on macOS. Host Cargo
  excludes CUDA orchestration; Linux cross-checks supply its type evidence.
- Pure LOC excluding blank lines and lines beginning `//`, `#`, or `--`:
  layer00_diagnostic211, report149, same_capture74, same_checks111,
  same_fixture117, same_fixture_tests202, same_launch126, same_scratch148,
  host registration76. No module exceeds250; the existing diagnostic entry and
  new helper tests are in the200-250 warning band.

At this historical checkpoint, no GPU execution was authorized. Actual recurrence/fold equality,
GPU errors and resource behavior were NOTRUN. CUDA FFI cannot run under Miri;
no Miri or sanitizer correctness is claimed. This control does not establish
earliest preparation divergence, root cause, recovery, quality, performance,
full native execution or default admission. Strict recovery remains unresolved.

### Write coverage and operand retention repair, 2026-10-17

Review `bg_9fd63250` blocked the pre-repair source for missing write coverage
and immutable-operand verification. The preserved Linux bundle at
`/home/ndizazzo/dev/mesh/worktrees/same-operand-recurrence-20261017.sVj7Be`
is not the repaired candidate. GPU was NOTRUN at this historical repair checkpoint.

Write-only BF16/FP32 outputs, recorded prestate/delta, fold state and fold
history destinations now start with all-ones nonfinite poison. Ordinary,
partition and recorded recurrence read/write states still start with true S0.
All unused capacity also starts poisoned. Each required written extent must
be completely finite immediately after its launch drain. Partition row0 must
leave row1 poisoned; row1 must preserve row0 byte-for-byte. Delta rows2..4
remain unchanged poison. Fold state is write-only and must overwrite its poison.

Each scratch owner retains the exact complete uploaded bytes. A bounded private
retention helper reads every scratch allocation after each successful launch
drain, before the next consumer. Only that launch's declared output ranges may
change. It compares all other bytes exactly, including full Q/K/conv-QKV/beta/
decay capacities, tables, prehistory, projected rows and padding. After recording,
the expected prestate/delta becomes the saved actual record, and both folds must
leave it unchanged. Previous outputs and the first fold destination are checked
at subsequent boundaries, so later writes cannot mask earlier corruption.
Snapshots advance only after every allocation passes its boundary check.
Readback failures return INVALID through the existing diagnostic attachment;
they do not continue or manufacture PASS. Existing drain precedence and owner
lifetimes are unchanged. There are no extra production inference waits.

Seven pure boundary regressions use nonzero finite written values and detect
fully/partially omitted FP32 writes, omitted BF16 words, operand/table mutation,
record-source corruption, untouched tail mutation, and previous-row corruption.
They also accept complete finite writes with preserved padding. The initial four
tests ran against the old zero-fill/finite-only boundary behavior and all failed,
exit101; after repair the focused host suite passes37 tests, exit0. These tests
exercise the same byte initialization/transition helpers used by CUDA launches.

Serial validation through `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`:
host mesh-specialize/xtask all-target/all-feature check and strict Clippy exit0;
Linux all-feature library check exit0 with four existing kv_v_format warnings;
Linux default-feature test check exit0 with the existing from_environment warning.
Linux all-target strict Clippy exits101 on the retained baseline dead code and
lint failures listed above, with no new diagnostic lint reported. The known
all-feature validation-binary import failure remains unresolved, not reclassified.
`just no-console-print` exits0. Normal edition2024 rustfmt applied. LSP returned
no diagnostics on all six repaired Rust files. macOS still excludes Linux CUDA
orchestration; cross-checks type-check it but do not execute it.

Repair pure LOC: diagnostic entry212, same_boundary103, same_fixture118,
same_launch158, same_retention38, same_scratch158. Every module stays below250;
the entry and existing fixture tests202 remain in the warning band. Before adding
entry orchestration, extract paused observation ownership; split future fixture
test growth by layout versus closure behavior. Boundary byte checks and device
retention have separate ownership. JSON remains report-only; no new numeric cast,
allowance, enum fallback, logger, production hook or destructive verification.

Original endpoint guards, strict cases/all_passed/native admission, raw array
retention and exact equality criteria are unchanged. No SSH, GPU, service,
sanitizer, Git/index mutation or commit occurred. No recovery, root-cause,
quality, performance, soundness or admission claim follows from this repair.

### Actual same-operand qualification, 2026-10-17

The [same-operand evidence package](../evidence/same-operand-recurrence-20261017/README.md)
records one frozen story106/depth1/BF16 eager fixture on Carrack, capacity108.
Its same-prepared-input control is `[pending760,g1=9662]`, not the original
strict accepted0 case `[pending,wrong9663]`. All four paused endpoint guards passed.

Ordinary M2, sequential M1+M1, and recorded M2 have exactly equal complete
recurrent state and BF16/FP32 outputs. Prefix1 fold equals the ordinary first-row
state; prefix2 fold equals M2. Histories exactly match the expected prefix shifts
`[old1,old2,p0]` and `[old2,p0,p1]`.

The parent and independent general reviewer each decoded all26 raw arrays,
25,793,088 bytes, from the full54,350,651-byte report with SHA256
`fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e`.
The full report remains at
`/home/ndizazzo/dev/mesh/worktrees/same-operand-observation-20261017.2blOQe/depth1-off.json`.
Its lossless gzip is28,581,118 bytes, above the lean package limit, so neither
the full report nor its raw arrays is copied into the local package.

Both original full strict case objects remain unchanged and FAIL. Workload and
strict checker each exited1; diagnostic checker and orchestration each exited0.
`all_passed=false` and `native_mtp_admitted=false` remain unchanged. Retained Linux
receipts contain35 unique passing tests. Baseline and candidate all-target check
and strict Clippy failures remain retained, not reclassified as passing.

Independent general GPU review `bg_69e3bc13`, session
`ses_eb48429d1ffdmnXhOSnuipM5jg`, APPROVED this diagnostic-only scope with no
blockers. Snapshot, immutability, padding, and write-coverage checks remain
source-bound; intermediate owner arrays were not independently retained.
This is one fixed fixture, not general recurrence or fold correctness. It does
not establish root cause, earliest differing operation, sanitizer correctness,
quality, performance, native admission, or recovery. Strict recovery remains
unresolved. No implementation or unchanged Cargo validation was rerun for integration.

## Live normalization boundary, implementation 2026-10-17

Starting revision supplied by parent: `3fe949ec7`. At source handoff, GPU was
NOTRUN. These edits add one diagnostic observation, not a repair or an optimization candidate.
No SSH, GPU, service action, device/PTX edit, selector/default/CLI change, Git
index write, or commit occurred during that source-only phase. Original strict cases, `all_passed`, native
admission, recurrence observations, and same-operand controls remain unchanged.

The report adds `normalization_observation` beside `recurrence_operands`, using
the existing complete/error attachment encoding. Private `selected_path::prepare`
remains an uninterrupted wrapper. Its normalization and remaining preparation
now have separate private functions. The existing M1 fused norm/gating and M2
`norm_projection_input` calls retain their arguments, predicates and order.
The returned projection-input option passes unchanged into remaining preparation.
Production `layers.rs`, `gdn_fusion.rs`, enqueue operations and records are untouched.

Independent disposable A/A2/B/R sessions use the original pending/g1 IDs. A2
starts from a separately reproduced uninterrupted A endpoint, checked exactly
against A before forking. Each initial fork checks history, recurrent, cursor and
poison; A2 also checks carried hidden. Entry initializes the entire active hidden
extent. After selected normalization, an unconditional stream drain and guard
drop precede readback of only hidden and live BF16 `g.norm.out`, each
`[rows,5120]`, rows1/2. Admission and arena ranges precede execution. No fused-M1
raw QKV or expired normalization slot is read. All input storage and borrowed
owners outlive drains, including enqueue-error paths. Readback error returns an
explicit error without continuation or published operands.

Remaining preparation and the existing continuation run without arithmetic
changes and stop before MLP. No cursor commit or Recorded marker is created.
Every final history/recurrent/whole-active-hidden byte, cursor and poison must
equal its corresponding uninterrupted A/A2/B/R control. Incorrect endpoint or
trajectory extents return an error. Endpoint mismatch returns
`invalid_observation`, endpoint evidence only, suppressing all captures and
comparisons. Only complete equality publishes lossless BF16 words, little-endian
hex bytes, SHA256 and byte counts for both arrays. Existing numeric comparison
handles nonfinite representations without serializing nonfinite JSON numbers.
Pairs are A/B row0, B/R rows0/1, and A2/B row1. The last is explicitly a different
state trajectory, not an isolated arithmetic comparison. No earliest cause is
inferred from equality or difference, and pauses make no timing claim.

Changed source paths relative to `crates/mesh-specialize/`:

- `src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic.rs`
- `src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic/selected_path.rs`
- `src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic/normalization_capture.rs`
- `src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic/normalization_values.rs`
- `src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic/normalization_tests.rs`
- `src/kernels/stream_verify_check.rs`, actual non-Linux host-test registration.

### Local validation for this source change

Cargo commands ran serially with prefix
`MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld`, without network dependency fetches:

- `cargo test --offline -p mesh-specialize --all-features --lib stream_verify_check`:
  exit0, 42 passed. Five new actual-helper tests cover capture extents, distinct
  input/norm row pairing, all five fields at each of four endpoint mismatches,
  malformed endpoint/trajectory suppression, and lossless infinity/NaN bits.
  Existing strict-failure attachment, recurrence and same-operand tests passed.
- `cargo test --offline -p mesh-specialize --all-features --lib -- --quiet`:
  exit0, 776 passed. Existing fatal-child tests emit expected panic output.
- `cargo test --offline -p xtask stream_verify -- --quiet`: exit0, 3 passed.
- `cargo check --offline -p mesh-specialize -p xtask --all-targets --all-features`:
  exit0.
- `cargo clippy --offline -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings`:
  exit0.
- `cargo check --offline -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --lib`:
  exit0, four retained kv_v_format dead-code warnings.
- `cargo check --offline -p mesh-specialize --target x86_64-unknown-linux-gnu --tests`:
  exit0, retained from_environment warning. Cross-checks compile, not execute Linux.
- `cargo check --offline -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --tests`:
  exit101, retained validator driver.rs `crate::kernels` imports absent in that binary.
- `cargo clippy --offline -p mesh-specialize --all-features --all-targets --target x86_64-unknown-linux-gnu -- -D warnings`:
  exit101, retained dead code, manual_contains, explicit_auto_deref, drain_collect,
  type_complexity, collapsible_if, manual_is_multiple_of, chunks_exact_to_as_chunks,
  production layers::gdn cognitive complexity and wide_project needless_range_loop.
  No new normalization diagnostic lint was reported; no baseline repairs or allowances.
- Targeted `rustfmt --edition 2024 --check` on all six changed source files:
  exit0, repository defaults, no width override or skips. Formatting also applied
  with the same targeted paths. `MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print`:
  exit0.
- LSP requested on all changed Rust sources. Four returned no diagnostics;
  normalization_capture is unlinked under macOS cfg, and normalization_values
  reports spurious ordinary array-index E0608 errors despite successful host
  tests/check/Clippy and Linux typechecks. No clean Linux IDE claim is made.

Pure LOC excluding blanks and lines beginning `//`, `#`, or `--`: diagnostic217,
selected_path186, normalization_capture131, normalization_values90,
normalization_tests127, host registration77. Each owns one existing diagnostic,
selected arithmetic, normalization execution, capture reporting, tests or host
registration responsibility. The diagnostic entry is in the200-250 warning band;
future orchestration growth should move into its owning private module. No new
untyped runtime inputs, numeric casts, enum fallbacks, allowances, logger or generic
observer framework were added. Existing private multi-argument signatures remain
unchanged where required by this mechanical split.

CUDA FFI cannot execute under Miri; Miri and sanitizer validation remain NOTRUN.
GPU was NOTRUN at source handoff; the later frozen observation is recorded below.
Original strict recovery remains OPEN: accepted0 keep1 differs127 regions;
accepted1 two-row replay differs128 regions against sequential M1. One prior
same-M2-operand fixture closes only that fixture. Source-only validation established
no normalization equality/difference on GPU, earliest cause, corruption, repair,
quality, performance, or native admission.

### Bounded frozen GPU observation, 2026-10-17

The parent collected one frozen story106/depth1/BF16/eager/capacity108 observation
on Carrack GPU0. The sealed local package is
`../evidence/normalization-observation-20261017/`. All eight carried-input and
normalized BF16 arrays are finite. All four row pairs, A/B row0, B/R row0,
B/R row1, and A2/B row1, have bit-equal input and normalization values.
The A2/B row1 comparison uses different state trajectories and does not isolate
an arithmetic operation.

All four paused/uninterrupted endpoint comparisons report complete history,
recurrent state, and whole-active-hidden equality, cursor106, and poison=false.
Full endpoint bytes are not retained locally; equality is source/report-bound.
The complete remote report is 56,152,668 bytes, SHA256
`6cbd2e11084f8b6ccedc5ccff4f99946e6db55935e5bfbd752a4ff642b7b29cf`.
Its location and exclusions remain in the package inventory. Integration did not
access the remote report or execute inference or archived collection scripts.

Original strict case objects and prior recurrence diagnostics remain unchanged.
Strict recovery remains FAIL, `all_passed=false`, workload exit1, and strict
checker exit1. Observation exit0 and orchestration exit0 mean evidence collection,
not recovery success. The package retains 40 actual selected Linux tests passing,
candidate and baseline all-target check/strict Clippy exit101, and all failed
prelaunch and finalization receipts. Those failures are not strict green.
Historical source validation above was not rerun for integration.

Independent general review `bg_3a9e44b4`, session
`ses_eb440c0c2ffePTDlwRm0gG6zuu`, APPROVED this narrow diagnostic scope with no
blockers. Equality at this boundary does not exclude fused gating, projection,
or convolution differences. It establishes no earliest differing operation,
repair, safety, quality, performance, or native admission. All final-qualification
blockers remain open. This does not complete item24 or item25.

## G/W suffix-causality control, local implementation 2026-10-17

Starting HEAD `3864c75e1`, clean worktree. At source handoff this was an unstaged
diagnostic-only extension, with GPU NOTRUN. No GPU, SSH, network, production hook,
arithmetic, tolerance, oracle, selector, cursor-commit, or native-admission change
was made during that source-only phase. Actual qualification is recorded below.

The attachment calls the existing `Case { accepted: 0, depth: 1, pending }`
`verify_input` method with the actual reference tokens and vocabulary. Even a
depth-four strict invocation supplies a separate depth-one two-row W input.
Admission requires equal pending tokens and distinct suffix tokens. No token
IDs or duplicate wrong-token arithmetic enter the diagnostic.

The existing four G paused endpoint guards and old reports remain unchanged.
G's already computed Fixture/Results are retained without another scratch run.
Two independent base forks execute uninterrupted W M2, unrecorded and recorded.
A third base fork uses the existing live paused preparation/readback/continuation
path. Whole active hidden, history, recurrent, cursor, and poison must match
both uninterrupted endpoints. Cursor and poison must also remain at base.
All G and W endpoint arrays must be finite. Admission, readback, drain, scratch
ownership/write-coverage/retention, or endpoint errors return INVALID without
prefix comparisons. W reuses `same_launch::run` and `Results::classify`.

The causal comparison checks initial S0/H0, row-zero Q/K/full conv-QKV/beta/decay,
and projected p0 from prepared-history row1. Downstream checks include each
recorded prestate against its own S0, recorded delta row0, O1 state, ordinary
and recorded BF16/FP32 row-zero readouts, O1 readout closure, and prefix1 state
and history across fixtures and against each O1 and `[H0.row1,H0.row2,p0]`.
O1 consumes M2-prepared operands. It is not compared to production M1 state.
Row1 operands/delta/readouts, full M2 state, H2, and prefix2 are not cross-fixture
prefix-invariance criteria. The separate W same-operand closure report still
records its existing full partition/record/fold checks.

PASS means fixed-fixture prefix invariance only. FAIL identifies prepared-prefix
or downstream-prefix and lists exact failed checks. Both groups remain visible
when both differ. W retains complete lossless Fixture/Results arrays with byte
counts and SHA256; G's unchanged arrays remain under same_operand_control.
No result changes original strict cases, all_passed, or native_mtp_admitted.

Local serial commands used `MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo`
and `--offline`:

- `test -p mesh-specialize --all-features --lib stream_verify_check`: exit0,
  50 passed. Eight new actual-helper tests are suffix_row1_differences_preserve_prefix_invariance,
  suffix_prepared_prefix_mismatches_identify_stage,
  suffix_downstream_mismatches_identify_each_comparison,
  suffix_invalid_endpoint_suppresses_causal_fields,
  suffix_endpoint_checks_reject_each_field_of_either_control,
  suffix_admission_rejects_wrong_geometry_and_unchanged_suffix,
  suffix_nonfinite_result_invalidates_before_comparisons, and
  suffix_attachment_preserves_strict_failure_and_native_admission.
  Fixtures use distinct nonzero values. Existing tests are preserved.
- `test -p xtask stream_verify -- --quiet`: exit0, 3 passed.
- `test -p mesh-specialize --all-features --lib -- --quiet`: exit0, 784 passed;
  existing fatal-child tests emit expected panic output.
- `check -p mesh-specialize -p xtask --all-targets --all-features`: exit0.
- `clippy -p mesh-specialize -p xtask --all-targets --all-features -- -D warnings`:
  exit0. Host cfg excludes CUDA orchestration.
- Linux `check -p mesh-specialize --all-features --target x86_64-unknown-linux-gnu --lib`:
  exit0 with the same four existing kv_v_format warnings.
- Linux `check -p mesh-specialize --target x86_64-unknown-linux-gnu --tests`:
  exit0 with existing from_environment dead-code warning. Compilation only.
- Linux all-feature tests check: exit101, existing validation-binary driver.rs
  imports of crate::kernels. Linux all-target/all-feature warning-denying Clippy:
  exit101 on existing dead code and lint failures documented above, with no
  changed diagnostic lint. Neither failed gate is green.
- Targeted default edition2024 rustfmt and git diff --check pass.
  `MACOSX_DEPLOYMENT_TARGET=26.0 just no-console-print`: exit0.
  LSP requested on every changed source. Initial requests returned no diagnostics;
  final report/suffix_capture requests are unlinked under macOS cfg. suffix_checks
  reports spurious E0608 on ordinary slice/array indexing despite passing host
  tests/check/Clippy and Linux compilation; suffix_tests is clean. This is not
  clean Linux IDE or GPU validation.

Pure LOC excluding blanks and lines beginning `//`, `#`, or `--`: verify_check455,
diagnostic218, report161, same_capture78, same_fixture119, suffix_capture60,
suffix_checks119, suffix_tests187. The preexisting strict checker remains
oversized; only its minimal diagnostic attachment changed. The diagnostic entry
is in the200-250 warning band. New modules each own W execution, prefix comparison,
or helper tests. No generic capture framework, numeric casts, allowances, logger,
or new unsafe block was added. JSON remains diagnostic reporting only.

No recovery correctness, earliest-cause, fix, quality, performance, sanitizer,
Miri, or native admission claim follows from that source-only validation.

### Actual frozen G/W qualification, 2026-10-17

The [sealed suffix evidence package](../evidence/suffix-causality-observation-20261017/README.md)
retains one story106/depth1/BF16/eager/capacity108 fixture. G=[760,9662]; W is
the actual strict accepted0 input [760,9663]. Prepared row-zero operands,
recorded delta0, same-prepared O1 state/readouts, and fold1 state/history are
bit-invariant across G/W. All individual same-M2 partition, record, and fold
closures pass for both fixtures. O1 consumes M2-prepared operands, not ordinary
production M1 preparation. This qualifies only fixed-fixture prefix invariance.

The original strict workload and checker still exit1, `all_passed=false`, and
`native_mtp_admitted=false`. Both strict case objects and their original127/128
region mismatches are unchanged. The initial observation checker exited2 INVALID
solely because `/request/ptx_path` and `/model_source/startup_verification_seconds`
differed from the prior report. That failed receipt remains intact. Separate
CPU-only adjudication exited0; no GPU rerun occurred.

Independent general reviewer `bg_206069d3` approved this diagnostic-only scope
with no blockers. The parent independently decoded52 arrays,51,586,176 bytes,
checked every hash and finite value, compared37 exact byte assertions, and
reviewed32 reported criterion checks. These are distinct verification scopes.
The full109,867,547-byte report and all full arrays remain remote at
`/home/ndizazzo/dev/mesh/worktrees/suffix-causality-observation-20261017.MwlMc8/depth1-off.json`,
SHA256 `91228d5d9dcd3c9ed6ff97bb18bb8721775ffccad2314c5fcafbe08338b8ea8b`.
The lean local package verifier checks retained receipts and bindings; it does
not recompute omitted raw arrays. No full arrays were duplicated locally.

Retained Linux receipts contain47 actual selected tests passing. Candidate and
fresh baseline all-target check and strict Clippy each exited101 with matching
failures, not green gates. Integration reran only local package verification,
not Cargo, GPU execution, collection, or archived writing scripts.

No root cause or repair, numerical quality, sanitizer, performance, general
recurrence correctness, or native admission claim follows. Strict recovery and
optimization item24 remain open.
