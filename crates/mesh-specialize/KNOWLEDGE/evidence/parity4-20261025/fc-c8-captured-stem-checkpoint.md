# Captured stem C8 pipeline check

The existing native-forward diagnostic produces T1/T5 concatenated FC input
buffers from native embeddings and normalized target hidden rows. Its four
cases distinguish frozen mixed target hidden from actual target-model hidden.
The new diagnostic-only hook, `MESH_SPECIALIZE_FC_PIPELINE_STEM_CHECK=on`, passes
those exact concatenated buffers to the retained-real-weight pipeline checker.
The default and explicit `off` omit the added check. Unknown selector values
reject. No inference selector or production FC dispatch changes.

The helper integration is implemented and source-reviewed. It reuses the same
retained-weight case runner with supplied captured bytes, comparing every BF16
output to current C8 with both poisons, repeats, excess windows, guards and
immutable input/physical-parent checks. Success retains input, output and parent
hashes, with captured-stem provenance. The outer fixture label still determines
whether the target hidden rows came from the actual target or the frozen test
fixture. Captured FC input does not turn frozen target hidden into real target
execution evidence.

The retained native-forward fixture is
`../native-forward-stem-20261002-a/target-batch-fixture-20260930.json`, SHA-256
`c5a18c194df1cde101455a3b0167097962c8c81c76e6502593c79e4044f7806f`.
The historical remote source path no longer exists; the archived local bytes
match the original receipt. No prompt or token sequence was reconstructed.

Formatting and diff checks passed. All 934 initial native snapshot Rust hashes
matched the local sources. The first native run passed 1817 engine tests, 194
runner tests, check, the supported tools build and all source-binding checks.
Clippy rejected a manual alignment modulo and a test module before later items.
Both were corrected without suppressions: alignment uses `is_multiple_of(16)`
and the test module is last. The original failed receipt and its seven hashed
logs are preserved. The corrected serial run passed all 1817 engine tests, 194
runner tests, check, warning-denying Clippy, the supported tools build and all
934 source-binding checks. Seven corrected output hashes were verified after
download. `captured-stem-native-gates.json` retains both runs and bundle hashes.
Both native suite logs retain the same 168 pre-existing manifest warnings as
the preceding integrated regression, with no new warning messages. Narrow
Rust formatting, shell syntax, ShellCheck and diff checks also passed.
`just no-console-print` still fails only on the three archived `println!` sites
at `selected-recurrence-reference-20261017/originals/main.rs:78,266,284`.
Those archived files are unchanged; no captured-stem source was reported.
The source-bound bundle is queued for the explicit off/on native-forward trial
under one GPU lease using `run-captured-stem-pipeline-batch.sh`. No hardware
result is claimed. Diagnostic sanitizers are not yet run. T1/T5 captured operands do not cover wide prefill
shapes or qualify independent FC arithmetic, model acceptance, quality or
performance. The pipeline remains inactive and unqualified.

Independent post-run admission uses `captured-stem-admission.jq`. It requires
non-null lowercase 64-digit hashes, complete T1/T5 geometry, all sixteen launches,
guard and input integrity, exact output hashes, unchanged off-arm receipts and
honest frozen/actual fixture labels. A complete synthetic receipt passed, while
eleven separate damaged receipts were rejected, including equal missing output
hashes and equal null parent hashes. These CPU fixture checks exercise admission
only; they are not device results. The already-queued runner remains immutable,
and its actual off/on reports must also pass this stricter parent adjudication.
`bash check-captured-stem-admission.sh` reproduced the positive and all eleven
negative results on local jq 1.7.1 and Carrack jq 1.8.2. Script and predicate
hashes match across both hosts. The script removes only its own unique scratch
directory on exit and performs no CUDA work.

The prepared `run-captured-stem-pipeline-safety.sh` requires the actual off/on
comparison checksum inventory and strict admission before acquiring GPU0. It
then runs memcheck, synccheck and racecheck against the pinned candidate entry
with all four captured/frozen stem cases and all numerical checks intact.
Each report must pass the same admission against the off control, and sanitizer
summaries must contain zero errors, hazards and warnings. Script syntax and
ShellCheck passed; the script is installed but not started before its prerequisite.
Kernel filtering makes this focused candidate safety, not affected-stack safety.
