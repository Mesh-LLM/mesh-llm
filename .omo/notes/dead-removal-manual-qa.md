# dead-removal manualQa

There is no ulw attempt dir (`agentToolkit.status().currentAttemptDir` is null), so
artifacts live in the caller's evidence dir `.omo/notes/`. Every surface is CLI- or
data-shaped: cargo gates, PTX entry lists and git patch application. GPU identity is not
run by this helper (GPU0 is off limits). It is delegated to `dead-run.sh` and is not
claimed here.

## surfaceEvidence

| Scenario | Criterion | Surface | Exact invocation | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | Proof greps re-run before each deletion | git grep in /tmp/zdead | audit table A greps for A1-A12 and simt1 (`git grep -n -w <name> -- crates tools ...`, `'"nvfp4_decode"'`, `'FP8_ATTN_W4\|fp8_gap_attn\|attention_w4'`), plus `python3 /tmp/dca/reach.py` | PASS (all empty / UNREACHED as the audit says; nothing skipped) | R1 |
| S2 | Steps 1-6 gates | Carrack cargo, fresh extract per step | `RT/helper-dead/run-steps.sh 0 1`, `2 3 4`, `5 final:6` -> `dead-gates.sh <N>` (fmt, mesh-specialize lib tests, xtask tests, clippy -D warnings, PTX) | PASS for steps 1-6 | R2, R3 |
| S3 | PTX entries: steps 1-2 identical to HEAD; steps 3-6 remove only the named entries | sorted `.visible .entry` lists | `diff stepP/entries.txt stepN/entries.txt; cmp stepP/probes.ptx stepN/probes.ptx` | PASS | R4 |
| S4 | Patches apply in order on the current HEAD | git apply | fresh `git archive e8d8d08e57` export, then `git apply --index dead-step1..6.patch` | PASS (cumulative result equals the gated tree except e8d8d08e57's own asm-inventory rows) | R5 |
| S5 | HEAD and final bundles | sha256 | `sha256sum -c SHA256SUMS` in `RT/helper-dead-head` and `RT/helper-dead-gates` | PASS (313 / 305 entries) | R3 |
| S6 | GPU run script | bash -n | `bash -n .omo/notes/dead-run.sh` locally and on Carrack (`RT/inputs/dead-run.sh`) | PASS (syntax only; GPU execution is the parent's) | R6 |

## adversarialCases

| Scenario | Criterion | Adversarial class | Expected | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | A7 | Hidden module edge (`#[path]`) | `resident_norm/queued_rows/completion*` kept (lib.rs:177) and lib tests unchanged at 1843 | PASS | R2 |
| X2 | A11/A12 | Orphaned helpers after an entry is deleted | No new dead-code warnings: all 7 nvptx warnings are already present at HEAD and identical in every step | PASS | R2 (`stepN/ptx.log`) |
| X3 | A12 | Behavior change on the default path | The selector defaulted off and `verify_attention_w4` returned false, so the plain projection is unchanged. Host proof: tests/clippy pass. GPU ID identity: delegated to dead-run.sh | PASS (host); GPU pending the parent queue | R2, R6 |
| X4 | All | Concurrent repo mutation | HEAD moved 60197e8029 -> e8d8d08e57 (docs only). Patches were rebased and re-applied cleanly | PASS | R5 |
| X5 | All | Build-lock contention | Another helper (pdlv) held the build lock. The gates waited on a blocking flock and never ran concurrently | PASS | R3 (`tmp/helper-dead-runs.out`) |
| X6 | KB | Evidence deletion | Findings only get appended notes; no evidence file was deleted (`git diff --diff-filter=D` touches only src/kernels/reference .rs files) | PASS | R5 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| R1 | report | Patch notes and per-step proof/skip record | `.omo/notes/dead-removal.md` |
| R2 | logs | Per-step gate logs (fmt/test/clippy/ptx) and status | `.omo/notes/dead-gate-logs/helper-dead/gates/step{0..6}/` |
| R3 | logs | Run log and bundle checksums | `.omo/notes/dead-gate-logs/tmp/helper-dead-runs.out`, `.omo/notes/dead-gate-logs/helper-dead-{head,gates}/` |
| R4 | data | PTX entry diffs | `.omo/notes/dead-gate-logs/ptx-entry-diffs.txt` |
| R5 | patch | Rebased patches (e8d8d08e57) and gated originals (60197e8029) | `.omo/notes/dead-step{1..6}.patch`, `.omo/notes/dead-gated-60197e8029/` |
| R6 | script | GPU identity script | `.omo/notes/dead-run.sh` |
