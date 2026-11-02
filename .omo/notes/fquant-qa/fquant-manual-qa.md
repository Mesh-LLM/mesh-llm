# manualQa: fused prefill quant (st_01a18b43)

No ulw-loop attempt directory exists (`agentToolkit.status()` returned an empty result), so artifacts live in the caller's evidence directory `.omo/notes/`. All of these surfaces are CLI or data shaped. GPU surfaces are off limits for this helper, so they are scoped to the parent and reported as NOT RUN, not PASS.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | fmt gate | Carrack CLI | `cargo fmt --all --check` in RT/helper-fquant (gate script) | PASS | A1, A2 |
| S2 | lib tests | Carrack CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS (1834/0/1 ignored) | A1, A3, A9 |
| S3 | clippy | Carrack CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS | A1, A4 |
| S4 | PTX + ptxas 0 stack/spills | Carrack CLI | headbundle2 PTX recipe, caps, `xtask specialize parity-ptx`, `ptxas -arch=sm_120a -v` | PASS (56 regs, 0/0/0) | A1, A5, A6 |
| S5 | applies on HEAD and HEAD + mtpops/mtpfc/gdn | local CLI | `git apply --check fquant.patch` on fresh `git archive HEAD` with each base combination | PASS, no exclusions | A7, A10 |
| S6 | selector default off, strict values | unit test + source | `defaults_off_and_rejects_unknown`, `prefill_fused_quant.rs:34` | PASS | A9, A11 |
| S7 | run script valid, predicates discriminate | local CLI | `bash -n fquant-run.sh`; jq predicates on synthetic good/bad JSON | PASS | A8 |
| S8 | operator check fused vs separate, rows 1/2047/2048/2049 | GPU0 xtask | `xtask specialize prefill-fused-quant-check` via fquant-run.sh | NOT RUN (GPU0 forbidden to helper; parent queue) | A12 |
| S9 | 7 off/on pairs, identity + prefill_seconds | GPU0 xtask | fquant-run.sh | NOT RUN (same) | A12 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | selector | invalid input | `""`, `true`, `ON`, `1` rejected | PASS | A9 |
| X2 | admission boundaries | boundary | rows 0,1,2,5,8,2049,4096, width 6144, decode, canonical all refused; 9 and 2048 admitted | PASS | A9 |
| X3 | admission | misalignment | misaligned BF16 or code pointers fall back to the separate path | PASS | A9 |
| X4 | arena | aliasing / lifetime | shared codes never overlap live norm input, projection outputs, post.sum, act at 9/16/512/2048 rows | PASS | A9 |
| X5 | operator checker | corruption detection | one flipped byte, guard overwrite, or a write to an omitted plane fails the check | PASS (host unit) | A9 |
| X6 | run script | false-pass guard | byte mismatch, missing NVFP4 selection, off-arm selections each fail jq | PASS | A8 |
| X7 | arithmetic | changed-arithmetic leak | reciprocal quantizer / rsqrt norm refuse fusion | PASS (admission code + finding) | A11, A13 |
| X8 | concurrency | race | not_applicable: CPU-only scope. Device racecheck is part of the parent GPU queue | not_applicable | - |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | log | gate status (fmt/test/clippy/build/ptx/ptx-export/ptxas = 0) | .omo/notes/fquant-gate-logs/status.txt |
| A2 | log | fmt output (empty = clean) plus status entry | .omo/notes/fquant-gate-logs/fmt.log |
| A3 | log | lib test log | .omo/notes/fquant-gate-logs/test.log |
| A4 | log | clippy log | .omo/notes/fquant-gate-logs/clippy.log |
| A5 | log | ptxas -v output | .omo/notes/fquant-gate-logs/ptxas.log |
| A6 | data | candidate resources line | .omo/notes/fquant-gate-logs/candidate-resources.txt |
| A7 | log | composition check | .omo/notes/fquant-gate-logs/compose-check.log |
| A8 | log | run-script syntax and predicate checks | .omo/notes/fquant-qa/run-script-predicates.log |
| A9 | log | candidate unit test lines | .omo/notes/fquant-qa/fquant-unit-tests.log |
| A10 | log | partial/final patch apply on HEAD | .omo/notes/fquant-qa/patch-apply.log |
| A11 | data | selector default source lines | .omo/notes/fquant-qa/selector-default.txt |
| A12 | script | parent GPU runner | .omo/notes/fquant-run.sh |
| A13 | doc | KNOWLEDGE finding (in patch) | .omo/notes/fquant-tree/crates/mesh-specialize/KNOWLEDGE/findings/prefill-fused-quant-20261030.md |
