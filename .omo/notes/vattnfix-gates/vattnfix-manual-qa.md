# vattnfix manual QA matrix (host-side only; GPU0 reserved for parent)

## surfaceEvidence
| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | map 0x2d30 | SASS | `cuobjdump -sass -fun attention_split_fine_bf16_mma_position RT/helper-vattn-gates/probes.cubin` | PASS (`@!P4 BAR.SYNC` at 0x2d30, `@P4 BAR.SYNC` at 0x2870) | A1 |
| S2 | fixed barriers uniform | SASS | `cuobjdump -sass -fun <entry> helper-vattnfix-gates/probes.cubin` | PASS (5 unpredicated BAR.SYNC per entry) | A2, A3 |
| S3 | fmt | CLI | `cargo fmt --all --check` | PASS | A4 |
| S4 | lib tests | CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS 1830/0/1 ignored | A5 |
| S5 | clippy | CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS | A6 |
| S6 | PTX + ptxas | CLI | headbundle2 recipe; `ptxas -arch=sm_120a -v --warn-on-spills` | PASS 208 regs, 0 spill | A7, A8 |
| S7 | patch reproduces tree | CLI | `git archive HEAD | tar -x; patch -p1 < vattn-fixed.patch; diff -r` | PASS | A9 |

## adversarialCases
| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | barrier uniformity | divergent barrier under graph replay (synccheck) | 0 errors | NOT RUN: needs GPU0 (queued in vattnfix-run.sh) | A10 |
| X2 | unchanged arithmetic | old vs fixed generated IDs | identical | NOT RUN: needs GPU0 (queued in vattnfix-run.sh) | A10 |
| X3 | scratch store race | racecheck on consumer scratch writes | 0 hazards | NOT RUN: needs GPU0 (queued in vattnfix-run.sh) | A10 |

## artifactRefs
| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | sass | old position entry | .omo/notes/vattnfix-gates/old-attention_split_fine_bf16_mma_position.sass |
| A2 | sass | fixed position entry | .omo/notes/vattnfix-gates/attention_split_fine_bf16_mma_position.sass |
| A3 | sass | fixed by-value entry | .omo/notes/vattnfix-gates/attention_split_fine_bf16_mma.sass |
| A4 | log | fmt (empty = clean) | .omo/notes/vattnfix-gates/fmt.log |
| A5 | log | tests | .omo/notes/vattnfix-gates/test.log |
| A6 | log | clippy | .omo/notes/vattnfix-gates/clippy.log |
| A7 | log | ptx build | .omo/notes/vattnfix-gates/ptx.log |
| A8 | log | ptxas -v | .omo/notes/vattnfix-gates/ptxas.log |
| A9 | patch | full patch vs HEAD | .omo/notes/vattn-fixed.patch |
| A10 | script | parent GPU run | .omo/notes/vattnfix-run.sh |
