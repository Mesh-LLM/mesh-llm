# manualQa: rebundle on e7f863fe14

No ulw plan or attempt dir exists. Evidence goes in the caller's notes dir:
`.omo/notes/rebundle-fixed-evidence/` (E). The RT paths are on Carrack.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | splitk applies to HEAD | CLI | `git apply --check -v ../tmp/splitk.patch` and `git apply`, run in `RT/helper-splitk2` | PASS | A1 |
| S2 | splitk gates fmt/test/clippy/build/ptx/ptxas | CLI | `bash RT/helper-splitk2-gates/splitk2-gates.sh` | PASS | A2, A3, A4, A5 |
| S3 | splitk bundle integrity and revision | CLI | `sha256sum -c SHA256SUMS`, run in the gates dir | PASS | A6 |
| S4 | splitk2-run.sh: bundle default, blocking lock, syntax | CLI | `bash -n`, `grep flock`, `diff splitk-run.sh splitk2-run.sh` | PASS | A7 |
| S5 | mtpops applies to HEAD | CLI | `git apply --check -v` and `git apply` in `RT/helper-mtpops3` | PASS | A1 |
| S6 | mtpops gates incl. resources and SASS | CLI | `bash RT/helper-mtpops3-gates/build.sh` | PASS | A8, A9, A10, A11 |
| S7 | SASS barriers: 5 unpredicated BAR.SYNC per entry | data | `cuobjdump -sass -fun <entry>` + grep (inside build.sh) | PASS | A10 |
| S8 | mtpops3-run.sh: FP8-only, lock, EVIDENCE_ROOT, syntax | CLI | `bash -n`, `grep -c 'compute-sanitizer\|bf16\|MTPSAN'` = 0 | PASS | A7, A12 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | stale bundle | provenance | SOURCE_REVISION names e7f863fe14 and the patch sha that was actually applied | PASS | A6, A11 |
| X2 | non-blocking lock | concurrency | no `-w 0` in either run script; plain `flock 9` | PASS | A7 |
| X3 | hidden new spills | regression | changed entries show 0 spill; other ptxas spill warnings match mtpops2 | PASS | A5, A9 |
| X4 | GPU use by helper | policy | no CUDA run, no GPU lock taken; only `bash -n` on the run scripts | PASS | A7 |
| X5 | patch conflict mis-merge | merge | no hand-merge needed; no `.rej` or `.orig` files | PASS | A1 |
| X6 | GPU execution of new scripts | runtime | not_applicable: GPU0 is off limits to helpers, and the parent queues the runs | N/A | none |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | log | patch apply outcomes, recorded in the note | `.omo/notes/rebundle-fixed.md` |
| A2 | log | splitk console + status | `E/splitk2/console.log`, `E/splitk2/status.txt` |
| A3 | log | splitk test result | `E/splitk2/test-result.txt` |
| A4 | log | splitk clippy | `E/splitk2/clippy.log` |
| A5 | log | splitk ptxas + resources | `E/splitk2/ptxas.log`, `E/splitk2/candidate-resources.txt` |
| A6 | data | splitk SHA256SUMS + SOURCE_REVISION | `E/splitk2/SHA256SUMS`, `E/splitk2/SOURCE_REVISION` |
| A7 | log | run-script checks | `E/run-scripts-check.txt` |
| A8 | log | mtpops console + test | `E/mtpops3/console.log`, `E/mtpops3/test-result.txt` |
| A9 | log | mtpops ptxas + resources | `E/mtpops3/ptxas.log`, `E/mtpops3/candidate-resources.txt` |
| A10 | data | SASS barriers | `E/mtpops3/sass-barriers.txt` |
| A11 | data | mtpops SHA256SUMS + SOURCE_REVISION | `E/mtpops3/SHA256SUMS`, `E/mtpops3/SOURCE_REVISION` |
| A12 | script | mtpops3 run script | `.omo/notes/mtpops3-run.sh` |
