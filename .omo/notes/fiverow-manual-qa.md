## manualQa

### surfaceEvidence

| Scenario | Criterion | Surface | Exact invocation | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) per-call explanation | nsys sqlite, read-only | `bash fiverow-gates/launchcfg.sh` on Carrack | PASS | A1, A2 |
| S2 | (4) fmt | CLI | `cargo fmt --all --check`, plus device rustfmt, in `RT/helper-fiverow` | PASS | A3 |
| S3 | (4) lib tests | CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS | A4 |
| S4 | (4) clippy | CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS | A5 |
| S5 | (4) PTX build | CLI | headbundle2 NVPTX recipe and perl constraints, then `xtask specialize parity-ptx` | PASS | A6, A7 |
| S6 | (4) ptxas, no spills | CLI | `ptxas -arch=sm_120a -v prepared/transformed.ptx` | PASS | A8 |
| S7 | (4) applies on HEAD and on the 4-patch stack | CLI | `git apply --check fiverow.patch` in both trees | PASS | A9 |
| S8 | (3) operator bitwise check | GPU CLI | `fiverow-run.sh` operator step | NOT RUN: helpers may not use GPU0; queued for the parent | A10 |
| S9 | (5) seven alternating pairs | GPU CLI | `EVIDENCE_ROOT=/data/... bash fiverow-run.sh` | NOT RUN: helpers may not use GPU0; queued for the parent | A10 |

### adversarialCases

| Scenario | Criterion | Class | Expected | Verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | default off | invalid or unset selector | unset/off: no resolve, no dispatch. Junk values are rejected. | PASS (unit test `strict_default_off_selection`) | A4 |
| X2 | scope | off-scope shapes | only `[10240,6144]` and `[12288,1024,1024]` at T5/K5120 admitted | PASS (unit test `admission_is_only_...`) | A4 |
| X3 | memory safety | arena aliasing of early-written outputs | early segment outputs disjoint from everything live at the write step, for rows 2/5/16/512 | PASS (unit test) | A4 |
| X4 | plan robustness | missing plan buffer | error raised before any mutation | PASS (unit test) | A4 |
| X5 | resources | register pressure and spills | 0 stack, 0 spill | PASS | A8 |
| X6 | EXACT | a reduction-order change hidden behind matching tolerances | 0 word mismatches against w16s1 and the pair | NOT RUN: GPU (S8) | A10 |
| X7 | concurrency | two arms sharing GPU state | not applicable: the arms are separate processes serialized by the GPU lock | not_applicable | A10 |

### artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | script | sqlite launch-config query | `.omo/notes/fiverow-gates/launchcfg.sh` |
| A2 | data | grid/block/registers/shared and GPU info | `.omo/notes/fiverow-gates/launchcfg.txt` |
| A3 | log | fmt and status logs | `.omo/notes/fiverow-gates/{fmt,device-fmt,status}.log` |
| A4 | log | lib tests | `.omo/notes/fiverow-gates/test.log` |
| A5 | log | clippy | `.omo/notes/fiverow-gates/clippy.log` |
| A6 | log | PTX build | `.omo/notes/fiverow-gates/ptx.log` |
| A7 | data | prepared-PTX manifest | `.omo/notes/fiverow-gates/prepared/manifest.json` |
| A8 | log | ptxas output and candidate resources | `.omo/notes/fiverow-gates/{ptxas.log,candidate-resources.txt}` |
| A9 | log | apply checks | `.omo/notes/fiverow-gates/applycheck.txt` |
| A10 | script | parent GPU runner | `.omo/notes/fiverow-run.sh` |
