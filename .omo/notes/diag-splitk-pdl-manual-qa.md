# manualQa: diag-splitk-pdl (task st_01a18e60)

No ulw plan exists (`agentToolkit.status().currentAttemptDir` = null), so artifacts live in the
caller's evidence dir `.omo/notes/`. This QA is CPU and data only. The GPU surfaces (model runs,
operator checks) are parent-only and were not run.

## surfaceEvidence

| Scenario | Criterion | Surface | Exact invocation | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | splitk failure evidence read | data (JSON on Carrack) | `ssh carrack ... cat bf16-8192-pair0-1-on.json; diff *-off.env *-on.env` | PASS: error `nonfinite logit at 0`, the env files differ only in SPLITK | A1 |
| S2 | splitk3 rebase compiles and tests | CLI | `bash RT/tmp/diag-gates.sh splitk3` | PASS (second attempt; the first failed at the test gate on the mainloop.rs `map` signature, then was fixed) | A2, A3 |
| S3 | aliasing hazard is real in the production template | CLI test | `cargo test -p mesh-specialize --lib` (`unprepared_full_forward_template_aliases_a_fused_output_with_live_q_codes ... ok`) | PASS | A3 |
| S4 | pdl failure evidence read | data | `ssh carrack ... cat exact-fp8.json` | PASS: legacy-forward `ensure_bf16` error, no comparison sections | A1 |
| S5 | pdl2 rebase gates | CLI | `bash RT/tmp/diag-gates.sh pdl2` | PASS | A4, A5 |
| S6 | run scripts well-formed | CLI | `bash -n splitk3-run.sh pdl2-run.sh; shellcheck pdl2-run.sh splitk3-run.sh` | PASS | A6, A7 |

## adversarialCases

| Scenario | Criterion | Class | Expected | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | splitk | stale-binary/base mismatch | Bundle hashes recorded and verified by the run script (`sha256sum -c`) | PASS | A2, A6 |
| X2 | splitk | concurrency/lock | GPU lock is a blocking `flock 9`, never `-w 0` | PASS | A6, A7 |
| X3 | pdl | uninstrumented-entry regression after rebase | The wide norms are listed in ENTRIES and carry a wait and a trigger in the PTX | PASS | A5 |
| X4 | both | GPU correctness | Not runnable by the helper (GPU0 off limits); the parent runs the scripts | not_applicable: the helper is forbidden from using the GPU | none |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | notes | Diagnosis with file:line evidence | `.omo/notes/diag-splitk-pdl.md` |
| A2 | gate status | splitk3 status/SHA256SUMS/SOURCE_REVISION/resources | `.omo/notes/diag-gate-logs/splitk3/` |
| A3 | test summary | splitk3 `test result` line | `.omo/notes/diag-gate-logs/splitk3/test-summary.txt` |
| A4 | gate status | pdl2 status/SHA256SUMS/resources | `.omo/notes/diag-gate-logs/pdl2/` |
| A5 | audit | PTX entries wait/trigger check | `.omo/notes/diag-gate-logs/pdl2/pdl-entries.txt` |
| A6 | script | split-K run script | `.omo/notes/splitk3-run.sh` |
| A7 | script | PDL run script | `.omo/notes/pdl2-run.sh` |
| A8 | patch | Rebased patches | `.omo/notes/splitk3.patch`, `.omo/notes/pdl2.patch` |
