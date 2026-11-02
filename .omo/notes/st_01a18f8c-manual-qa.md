# manualQa: prefill attention analysis and candidate (task st_01a18f8c)

No ulw plan exists, because `agentToolkit.status().currentAttemptDir` is null. Evidence therefore
lives in the caller's notes directory, `.omo/notes/`. GPU stop line: no scenario touched GPU0 or
`/tmp/mesh-specialize-gpu0.lock`. GPU-dependent behavior is delegated to parent scripts and is
explicitly **not verified here**.

## surfaceEvidence

| id | criterion | surface | exact invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | Task 1: measured gap decomposition | nsys sqlite (data) | inline python over `CUPTI_ACTIVITY_KIND_KERNEL`, last 64 launches, ours/ninfer `fp8.sqlite`/`bf16.sqlite` | PASS | A1 |
| S2 | Task 1: SASS side-by-side | ptxas + cuobjdump (CLI) | `ptxas -arch=sm_120a -O3 -v probes-bounded.ptx`; `cuobjdump -sass -fun ...`; `sass_region.py` | PASS | A1, A2 |
| S3 | Task 2: ncu script well-formed, column names real | CLI (bash -n, shellcheck, ncu --import of an existing report) | `bash -n`; `shellcheck -S warning prefill-attn-ncu.sh`; `ncu --import down.ncu-rep --page raw --csv` | PASS (static only; profile itself NOT RUN, by design) | A3 |
| S4 | Task 3: new entry 0 spill / 0 stack | ptxas resource report | `gates.sh` step ptxas | PASS | A4 |
| S5 | Task 3: fmt --check | cargo | `just with-lld cargo fmt --all --check` | PASS | A4 |
| S6 | Task 3: lib tests | cargo | `just with-lld cargo test -p mesh-specialize --lib` (1859 passed) | PASS | A4 |
| S7 | Task 3: clippy -D warnings | cargo | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS | A4 |
| S8 | Task 3: release bundle | files | `RT/helper-pattn-gates/{xtask,probes.ptx,SOURCE_REVISION,SHA256SUMS}` | see A4 / final note | A4, A5 |
| S9 | Task 3: EXACT by construction | source diff | `diff` of v3 vs vio entry/helper bodies, plus vio vs v3 SASS mem-op counts | PASS | A2, A6 |
| S10 | Task 4: A/B + sanitizer scripts well-formed | CLI | `bash -n`; `shellcheck -S warning prefill-attn-{run,san}.sh` | PASS (static only; NOT RUN, by design) | A3 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | selector | invalid input (`""`, `ON`, `true`, `on `, `1`) | rejected | PASS (unit test `flag_is_default_off_and_rejects_invalid_values`) | A4 |
| X2 | selector | missing prerequisite (v3 off) | error, no launch | PASS (`ensure_prerequisites(false)` errs) | A4 |
| X3 | launch bounds | idempotence / isolation / malformed PTX | bound once, other entries untouched, unterminated entry errs | PASS (`launch_bounds_touch_only_the_candidate_entry_and_are_idempotent`, ptx_diagnostics suite) | A4 |
| X4 | vector access | misalignment at boundary shapes (rows 9/513, split 7, head 23, lane 31) | 16 B Q / 8 B work alignment | PASS (`vector_accesses_are_aligned_for_every_launch_shape`) | A4 |
| X5 | register pressure | spill regression | 0 spill/0 stack | PASS after fix; first build FAILED (80 B spill, 600 B stack), recorded | A4 (gates-run1) |
| X6 | numeric identity on device | byte-exact vs v3 under real data, fringe rows, empty partitions | identical bytes | NOT VERIFIED here (GPU); covered by `prefill-attn-vector-io-check` + `prefill-attn-san.sh` + `prefill-attn-run.sh` | A3 |
| X7 | concurrency/races | shared-memory hazards | none new (no barrier/smem change) | NOT VERIFIED here (GPU); racecheck in `prefill-attn-san.sh` | A3 |
| X8 | measurement | ncu run selects wrong kernels/launches silently | checker fails closed on name/count/grid | static review PASS; behavior NOT RUN | A3 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | note | analysis, fit, side-by-side tables | `.omo/notes/prefill-attn.md` |
| A2 | sass | SASS dumps and region scripts (Carrack) | `carrack:/tmp/pattn-sass/{ours_fp8,nf_fp8,ours_bf16,nf_bf16}.sass`, `/tmp/pattn-scratch/sass_*.py` |
| A3 | scripts | parent-run GPU scripts | `.omo/notes/prefill-attn-{ncu,run,san}.sh` |
| A4 | logs | gate logs (fmt/test/clippy/ptxas/sass-memops, run1 spill failure) | `.omo/notes/prefill-attn-gates/` |
| A5 | bundle | release bundle | `carrack:RT/helper-pattn-gates/` |
| A6 | patch | candidate against a8f0018ee2 | `.omo/notes/prefill-attn.patch` |
