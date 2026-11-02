# mtpops2 manual QA (rebase onto 88e269f4eb)

Scope: CPU-only build/assembler gates on Carrack. GPU0 is off limits for this helper. The GPU
operators, sanitizers and model pairs are packaged in `mtpops2-run.sh` and were NOT RUN. They are
not claimed here.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) patch applies to HEAD and contains only the mtpops delta | CLI | `git apply --check mtpops-rebased.patch` in a fresh `git archive 88e269f4eb`; list diff headers | PASS | A1, A2 |
| S2 | (1) MTP attention uses the committed fixed kernel | CLI | sha256 of `attention_split_mma.rs` at HEAD vs the gated tree; count of that file's diff headers in the patch (0) | PASS | A1 |
| S3 | (1) no predicated BAR.SYNC in MTP attention entries | CLI | `cuobjdump -sass -fun <entry> probes.cubin` for 5 entries, grep `BAR.` and `@P BAR.` | PASS | A3, A4, A5 |
| S4 | (2) both MTP selectors default off | CLI | `cargo test -p mesh-specialize --lib`, test `selectors_default_off_and_reject_unknown_values` | PASS | A1, A6 |
| S5 | (3) fmt | CLI | `cargo fmt --all --check` (empty log, exit 0) | PASS | A7, A12 |
| S6 | (3) lib tests | CLI | `just with-lld cargo test -p mesh-specialize --lib`: 1831 passed, 0 failed, 1 ignored | PASS | A6 |
| S7 | (3) clippy | CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS | A8 |
| S8 | (3) PTX bundle | CLI | release xtask + nvptx build per headbundle2.sh with maxnreg caps | PASS | A9, A10, A11 |
| S9 | (3) ptxas: 0 stack, 0 spills for MTP norm and attention entries | CLI | `ptxas -arch=sm_120a -v --warn-on-spills`, awk gate over 5 entries | PASS | A4, A10 |
| S10 | (4) run script | CLI | `bash -n mtpops2-run.sh`; diff vs mtpops-run.sh | PASS (syntax/static only; GPU execution NOT RUN) | A1, A13 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | (1) | stale dependency leak: old unfixed vattn kernel carried by the patch | the patch has no hunk for `attention_split_mma.rs`; the kernel is byte-identical to HEAD | PASS | A1 |
| X2 | (1) | divergent barrier via LLVM tail duplication | 0 predicated barriers in all 5 launched entries; offsets match the vattnfix bundle | PASS | A3 |
| X3 | (1) | patch context drift after rebase | applies with no fuzz; the KNOWLEDGE README row was re-anchored by hand | PASS | A1, A2 |
| X4 | (3) | register-pressure regression (spills) in reused kernels | 0/0/0 for all 5 entries; the other spilling kernels are unchanged (5) | PASS | A4, A10 |
| X5 | (4) | graph/env mismatch rejection in harness | the script sets DECODE/VERIFY_GRAPH to the case graph in a subshell with other MESH_SPECIALIZE_* unset | NOT RUN (GPU; parent must execute) | A13 |
| X6 | (4) | sanitizer false pass via wrong summary line | racecheck keys on `RACECHECK SUMMARY: 0 hazard`, other tools on `ERROR SUMMARY: 0`, and all need case passed and rc 0 | NOT RUN (GPU; static review only) | A13 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | log | apply check, touched files, kernel hash identity, defaults, bash -n | `.omo/notes/mtpops2-gates/rebase-checks.txt` |
| A2 | patch | rebased patch | `.omo/notes/mtpops-rebased.patch` |
| A3 | text | SASS barrier listing per entry | `.omo/notes/mtpops2-gates/sass-barriers.txt` |
| A4 | text | ptxas resource gate output | `.omo/notes/mtpops2-gates/candidate-resources.txt` |
| A5 | sass | full SASS dumps | `.omo/notes/mtpops2-gates/*.sass` |
| A6 | log | lib test log | `.omo/notes/mtpops2-gates/test.log` |
| A7 | log | fmt log (empty = clean) | `.omo/notes/mtpops2-gates/fmt.log` |
| A8 | log | clippy log | `.omo/notes/mtpops2-gates/clippy.log` |
| A9 | log | release xtask build | `.omo/notes/mtpops2-gates/build.log` |
| A10 | log | ptxas -v log | `.omo/notes/mtpops2-gates/ptxas.log` |
| A11 | hashes | bundle hashes | `.omo/notes/mtpops2-gates/SHA256SUMS` |
| A12 | log | gate driver transcript | `.omo/notes/mtpops2-gates/driver.log` |
| A13 | script | parent GPU runner | `.omo/notes/mtpops2-run.sh` |
