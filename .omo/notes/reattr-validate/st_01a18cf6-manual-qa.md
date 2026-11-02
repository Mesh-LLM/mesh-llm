# manualQa: st_01a18cf6 (reattr prep)

No ulw-loop plan exists (agentToolkit status gives `currentAttemptDir` undefined). The evidence
directory is `.omo/notes/reattr-validate/`.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) HEAD bundle built | CLI on Carrack | `bash RT/helper-reattr-build.sh` (flock build lock, git archive e7f863fe14) | PASS: build=0 ptx=0, `sha256sum -c` OK, SOURCE_REVISION e7f863fe14 | A1, A5 |
| S2 | (1) xtask is HEAD, not readchain | CLI on Carrack | `grep zero_at device_tokens.rs` in both trees; `cmp` xtask/ptx vs helper-readchain-head-bundle | PASS: only the HEAD tree has the zeroing; xtask differs; PTX is identical (host-only commits) | A5 |
| S3 | (3) offline validation within 0.01 | CLI/data, local | `python3.13 .omo/notes/reattr.py validate <committed.md> --ours /tmp/verify-reattribution/ours --ninfer .../ninfer --out ...` | PASS: 294 values, max diff 5e-7, call counts equal, inventory identical | A2, A3, A4 |
| S4 | (3) same on Carrack originals | CLI/data, Carrack | same command against `/data/.../DxJYXx` and `/data/.../ninfer-nsys-node-...` | PASS: identical output | A6 |
| S5 | (2) run script well-formed and deployed | CLI | `bash -n` locally and remotely; sha256 local vs remote | PASS | A7 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | (2) EVIDENCE_ROOT required | missing input | exits non-zero before taking the GPU lock | PASS: unset gives rc=1; relative path gives rc=2 | A8 |
| X2 | (2)/(3) new HEAD kernels | renamed/new kernel entries | grouped-MMA partial, v2 merge and FC MMA map to the correct roles; an unknown draft kernel is UNMAPPED and gives exit 3 | PASS: roles correct; `fp8_a8_swiglu_prefill_tma_t128r256` as a draft kernel returns UNMAPPED | A9 |
| X3 | (3) window contamination | boundary | the automatic window excludes draft-prompt FC/KV and the seed proposal | PASS: auto windows equal the audited committed bounds | A3 |
| X4 | (2) GPU actually exercised | GPU run | not run by design: GPU0 is off limits to helpers and the parent queues the run | not_applicable: the task says prepare, do not run | n/a |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | log | bundle build status and SHA256SUMS | `.omo/notes/reattr-validate/bundle-build.out` |
| A2 | json | validation attribution JSON | `.omo/notes/reattr-validate/attribution.json` |
| A3 | text | validation result | `.omo/notes/reattr-validate/validation.txt` |
| A4 | md | validation attribution report | `.omo/notes/reattr-validate/attribution.md` |
| A5 | dir | HEAD bundle | `carrack:RT/helper-reattr-gates/` |
| A6 | text | Carrack-side validation | `.omo/notes/reattr-validate/validation-carrack.txt` |
| A7 | text | remote script hashes | `.omo/notes/reattr-validate/remote-copies.sha256` |
| A8 | text | EVIDENCE_ROOT adversarial run | `.omo/notes/reattr-validate/adv-evidence-root.txt` |
| A9 | text | new-kernel mapping probe | `.omo/notes/reattr-validate/adv-new-kernels.txt` |
