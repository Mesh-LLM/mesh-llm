# devprop manual QA (task st_01a18eaa), 2026-10-30

No ulw-loop plan is active (`agentToolkit.status().result.currentAttemptDir` is `null`), so
artifacts live in the caller's evidence dir, `.omo/notes/`. GPU0 is off limits to this helper,
so every GPU scenario was handed off rather than executed (see Blocked). No CPU-runnable
scenario was skipped.

## manualQa

### surfaceEvidence

| id | criterion | surface | exact invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) sync inventory, measured not inferred | CLI over profiled nsys sqlite (data-shaped) | `ssh carrack 'cd /data/parity4-evidence-20261025/reattr-head-e7f863fe14-20261030/ours; for f in bf16 fp8; do python3 /tmp/devprop-gapq.py $f.sqlite; done'` | PASS: 86/90 boundary gaps; median 75.9/75.6 us; DtoH -> HtoD 24 B -> cuGraphLaunch about 62 us -> first node; 3 capture gaps > 1 ms | A1, A2 |
| S2 | NInfer handoff citation | source read (read-only tree) | `ssh carrack "sed -n 1,100p src/ops/sequence/verify.cu; cat -n src/models/qwen3_5/program/decode.cpp; sed -n 30,80p src/models/qwen3_5/program/execution.cpp"` | PASS: device `prepare_verify_ids` (decode.cpp:116, verify.cu:16-35); host copy only when constrained (decode.cpp:120-124) | A3 |
| S3 | (4) fmt gate | Carrack CLI | `bash RT/helper-devprop-gates.sh fmt` (runs `just with-lld cargo fmt --all --check` in `RT/helper-devprop`) | PASS rc=0 | A4, A5 |
| S4 | (4) lib tests incl. (3) new host tests | Carrack CLI | `bash RT/helper-devprop-gates.sh test` (`just with-lld cargo test -p mesh-specialize --lib`) | PASS: 1852 passed, 0 failed, 1 ignored; 9 new tests listed `ok` | A4, A6 |
| S5 | (4) clippy -D warnings | Carrack CLI | `bash RT/helper-devprop-gates.sh clippy` | PASS rc=0, 0 lint diagnostics in src/kernels | A4, A7 |
| S6 | (4) release xtask + PTX bundle | Carrack CLI | `bash RT/helper-devprop-gates.sh bundle`; `(cd RT/helper-devprop-gates && sha256sum -c SHA256SUMS)` | PASS: build rc=0, ptx rc=0, checksums OK | A4, A8, A9, A10 |
| S7 | patch reproduces gated tree | Carrack CLI | `tar xzf devprop-head.tgz && git apply --check devprop.patch && git apply devprop.patch` (`/tmp/devprop-sync.sh`), sha256 `50feb5d9...e4e5` equal locally and on Carrack | PASS | A11, A10 |
| S8 | (5) run script well-formed | local CLI | `bash -n devprop-run.sh; shellcheck devprop-run.sh devprop-gates.sh` | PASS rc=0 / sc=0 | A12 |

### adversarialCases

| id | criterion | adversarial class | expected behavior | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | (2) default off | invalid/omitted config | unset -> `off`; `""`,`ON`,`true`,`1`,`on `, non-Unicode rejected; error cached | PASS (`device_proposal::tests::*` ok) | A6 |
| X2 | (2) exact IDs | read-before-ready ordering | host IDs unavailable before `resolve`; one read only; second resolve errors | PASS (`host_read_runs_once_and_only_when_resolved`) | A6 |
| X3 | (2) exact IDs | partial/failed device data | failed or short chain read never yields tokens | PASS (`failed_or_short_reads_never_resolve`) | A6 |
| X4 | (2) graph pointer safety | out-of-bounds row offsets | rows 2..=5 only; offsets 8,12,16; mismatched counts rejected | PASS (`device_rows_follow_the_pending_token_and_host_seed`) | A6 |
| X5 | (2) deferred draft | boundary counts | count 0/1/5 rejected before any draft op; 2..4 issue start + count-2 recursions and no read | PASS (`deferred_suffix_*`) | A6 |
| X6 | (2) IDs identical on GPU | concurrency / cross-stream ordering | off/on pairs identical, sanitizer clean | BLOCKED (GPU0 off limits; handed off as `devprop-run.sh`) | A12 |
| X7 | graph capture validity | capture invalidation | event wait and copies issued outside capture; captured graph unchanged | BLOCKED on GPU (`devprop-run.sh` step 1, graph auto) | A12 |
| X8 | network/auth/UI classes | n/a | not_applicable: in-process GPU runtime change; no network, auth, or UI surface | not_applicable | - |

### Blocked

GPU scenarios X6 and X7, plus throughput: missing prerequisite is GPU0 access, which is reserved
for the parent. Run `EVIDENCE_ROOT=/data/parity4-evidence-20261025/devprop-<stamp> bash
RT/inputs/devprop-run.sh`.

### artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | script | profile gap inventory (runtime-API x device join) | `.omo/notes/devprop-gap-inventory.py` |
| A2 | log | inventory output BF16 + FP8 | `.omo/notes/devprop-gap-inventory.txt` |
| A3 | doc | design, inventory, NInfer citations, expected gain | `.omo/notes/devprop.md` |
| A4 | log | gate status lines | `.omo/notes/devprop-gate-logs/status.log` |
| A5 | log | fmt | `.omo/notes/devprop-gate-logs/fmt.log` |
| A6 | log | lib tests | `.omo/notes/devprop-gate-logs/test.log` |
| A7 | log | clippy | `.omo/notes/devprop-gate-logs/clippy.log` |
| A8 | log | release build | `.omo/notes/devprop-gate-logs/build.log` |
| A9 | log | PTX build | `.omo/notes/devprop-gate-logs/ptx.log` |
| A10 | checksum | bundle SHA256SUMS + SOURCE_REVISION | `.omo/notes/devprop-gate-logs/{SHA256SUMS,SOURCE_REVISION}` |
| A11 | patch | candidate | `.omo/notes/devprop.patch` |
| A12 | script | parent GPU run (sanitizers + 7 pairs x 2 KV) | `.omo/notes/devprop-run.sh` |
