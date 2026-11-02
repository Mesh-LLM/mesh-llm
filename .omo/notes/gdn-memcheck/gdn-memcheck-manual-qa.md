# manualQa: gdn-memcheck (st_01a19058)

No ulw-loop plan exists (agentToolkit.status: ULW_LOOP_PLAN_MISSING). Artifacts are in the caller's
evidence directory `.omo/notes/gdn-memcheck/`. No GPU job was run. All scenarios are data analysis
of the retained receipts on Carrack, or static checks of the deliverables.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | dumps: whole state or a few bytes | CLI over receipts | `gdn-memcheck-cmp.py <case>` on 6 disc + pattn receipts | PASS | A1 |
| S2 | dumps: which side is wrong vs reference | CLI | `gdn-memcheck-bytes.py <case> <region> <b> model-fp8-synccheck` | PASS | A2 |
| S3 | FP8 K ±1 locality | CLI | `gdn-memcheck-rows.py <case> <b> <layers>` and L07 scale dump | PASS | A3, A4 |
| S4 | per-side classifier (embedded in the repro) | CLI | the classifier from the repro on 9 receipts | PASS | A5 |
| S5 | repro script lint | CLI | `bash -n`; `shellcheck gdn-memcheck-repro.sh` | PASS | A6 |
| S6 | atomics hypothesis (c) | grep | `grep -rln 'atom\.\|"red\.' kernels/nvptx` | PASS | A7 |
| S7 | prior repro baseline | file | 2026-10-30 summary (12/12 clean, unfiltered and filtered memcheck) | PASS | A8 |
| S8 | trial list incl. off-2/auto-2 | file | disc.txt copy | PASS | A9 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | (d) comparison before sync | ordering/race | the deviation persists in later boundaries (not a torn read) | PASS (it persists through b0..cont) | A1 |
| X2 | Run/Skip-specific cause | state divergence | both sides deviate independently in one process | PASS (auto-1, off-1, off-2) | A5 |
| X3 | FP8 encode rounding | numeric | scale differs, so the input row differs before encode | PASS | A4 |
| X4 | fix exactness | regression | no patch, so not_applicable: no code defect identified, nothing changed | not_applicable | - |
| X5 | GPU-run outcome of the repro | runtime | not executable by this helper (GPU0 off-limits); the parent must run it | blocked, needs a parent GPU run | A6 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | text | per-boundary region mismatch lists | .omo/notes/gdn-memcheck/run-skip-regions.txt |
| A2 | text | f32 per-head diffs, run/skip vs reference | .omo/notes/gdn-memcheck/gdnmc-bytes.out |
| A3 | text | FP8 K/V differing rows | .omo/notes/gdn-memcheck/gdnmc-rows.out |
| A4 | text | L07 K-only head-1 rows 307/309 scales | .omo/notes/gdn-memcheck/l07-k-only.txt |
| A5 | text | run/skip vs reference classification | .omo/notes/gdn-memcheck/classify-existing.txt |
| A6 | log | bash -n / shellcheck rc=0 | .omo/notes/gdn-memcheck/repro-shellcheck.log |
| A7 | text | only atom site is outside prefill | .omo/notes/gdn-memcheck/atomics-grep.txt |
| A8 | text | 2026-10-30 repro summary | .omo/notes/gdn-memcheck/gdn-glitch-repro-20261030-summary.txt |
| A9 | text | disc trials | .omo/notes/gdn-memcheck/disc.txt |
