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
