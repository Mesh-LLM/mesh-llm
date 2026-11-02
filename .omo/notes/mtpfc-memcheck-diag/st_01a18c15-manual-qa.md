# manualQa: mtpfc memcheck diagnosis (st_01a18c15)

No ulw-loop plan exists (`ULW_LOOP_PLAN_MISSING`), so artifacts are in the
caller's evidence directory, `.omo/notes/mtpfc-memcheck-diag/`. This task was
CPU-only and GPU0 was not used. The GPU scenarios were scripted for the parent
to run, not executed.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) what is compared, at which point | data: boundary receipts | `ssh carrack python3 /tmp/omo-evidence.py` over 8 case-0000.json | PASS: run vs skip, compared first at boundary 0 (target chunk 0) | A1, A2 |
| S2 | (2) can MTP FC write target state | data: first trial, boundary-0 body_entries | same script, section 2 | PASS: no `native_mtp*` entry before the deviating snapshot | A1, A2 |
| S3 | (2) MMA store bounds vs C8 | CLI: host address replay | `ssh carrack python3 /tmp/omo-mma-bounds.py` | PASS: 0 out-of-extent stores, one writer per element, T=1/49/128/2047/2048 | A3, A4 |
| S4 | (2) PTX of target-body kernels unchanged | data: PTX entry diff, mtpfc vs vattn bundle | omo-evidence.py section 3, plus label normalization | PASS: label renumbering only | A2 |
| S5 | (3) GPU repro with FC off | CLI script lint | `bash -n; shellcheck .omo/notes/mtpfc-memcheck-repro.sh` | PASS (lint only; GPU run is for the parent) | A5, A6 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | (2) | partial-tile OOB store (rows 2048..2049, T%128≠0) | masked | PASS | A3, A4 |
| X2 | (2) | aliasing into target arena | separate buffer | PASS: fresh `Buffer::new` in launch.rs:267 | A7 |
| X3 | (2) | uninitialized read | zero-fill on inactive tokens | PASS by source; initcheck is scripted in S5, not run | A4, A5 |
| X4 | (3) | nondeterminism vs regression | outlier is not reproduced in the same process or in 15 other trials | PASS | A2 |
| X5 | (3) | graph-mode dependence | prefill body eager in both modes | PASS: auto-memcheck run b0 body equals off-memcheck run b0 body | A2 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | script | evidence extractor | .omo/notes/mtpfc-memcheck-diag/omo-evidence.py |
| A2 | log | extractor output | .omo/notes/mtpfc-memcheck-diag/omo-evidence.txt |
| A3 | script | MMA address replay | .omo/notes/mtpfc-memcheck-diag/mma-bounds.py |
| A4 | log | replay output | .omo/notes/mtpfc-memcheck-diag/mma-bounds.txt |
| A5 | script | parent GPU repro | .omo/notes/mtpfc-memcheck-repro.sh |
| A6 | log | lint receipt | .omo/notes/mtpfc-memcheck-diag/repro-script-lint.log |
| A7 | report | diagnosis | .omo/notes/mtpfc-memcheck-diag.md |
