# manualQa: mtpatt-auto (st_01a18fc6)

No ulw attempt dir (`agentToolkit.status().result.currentAttemptDir` = null), so this is written to the caller's evidence dir `.omo/notes`.
GPU scenarios are parent-only by task rule ("no GPU runs"). They are queued in `mtpatt-auto-run.sh`, not run here, and are marked blocked below.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | 3 fmt | CLI (Carrack) | `cargo fmt --all --check` in `RT/helper-mtpatt-auto` | PASS (exit 0, empty output) | A1, A2 |
| S2 | 1, 3 tests | CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS, 1856 passed / 0 failed / 1 ignored, 3 new `mtp_ops::tests` ok | A1, A3 |
| S3 | 3 clippy | CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS (Finished, no lint) | A1, A4 |
| S4 | 3 bundle | CLI | `bash RT/tmp/mtpatt-auto-gates.sh` (release xtask + nvptx + 3 maxnreg caps), then `sha256sum -c SHA256SUMS` | PASS, all three OK | A1, A5, A6 |
| S5 | 2 FP8 routing | code reading | file:line chain in `mtpatt-auto.md` "FP8 path unaffected", each line re-read in the edited tree | PASS | A7 |
| S6 | 4 run script | CLI | `bash -n` (local + Carrack) and `shellcheck -S warning` | PASS | A8, A5 |
| S7 | built == patch | CLI | `git diff a8f0018ee2 -- crates/mesh-specialize/src` vs the shipped patch: `diff` empty, sha256 b24b8790...a125 | PASS | A9 |
| S8 | 4 GPU (a)(b)(c) | GPU | `systemd-run ... bash inputs/mtpatt-auto-run.sh` | BLOCKED: GPU0 is off limits for helpers; the parent must run it | A8 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
|---|---|---|---|---|---|
| X1 | 1 | invalid selector value (`yes`, `auto`, `""`, `ON`) | parse error, no default | PASS (host test) | A3 |
| X2 | 1 | `on` + eligible + non-BF16 V | strict error kept | PASS (host test `attention_selected(On,true,false).is_err()`) | A3 |
| X3 | 1, 2 | auto + non-BF16 V / ineligible shape | silent fallback, no error | PASS (host test) | A3 |
| X4 | 2 | FP8 draft layout reaching the selector | K_SCALE present, so it returns before the selector | PASS (host layout test + code reading) | A3, A7 |
| X5 | 2 | FP8 end-to-end startup with unset selector | starts, IDs == off | BLOCKED (GPU, script arm (b)) | A8 |
| X6 | 4 | unbounded racecheck memory | kernel filters + launch-count 200 + MemoryMax refusal | PASS (script reading, `bash -n`) / runtime BLOCKED | A8 |
| X7 | - | concurrency/timing | not_applicable: the selector is resolved once per process via OnceLock, and the counters are relaxed atomics read only for the report | n/a | - |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | log | gate driver output | .omo/notes/mtpatt-auto-gates/mtpatt-auto-gates.out |
| A2 | log | fmt (empty = clean) | .omo/notes/mtpatt-auto-gates/fmt.log |
| A3 | log | lib tests | .omo/notes/mtpatt-auto-gates/test.log |
| A4 | log | clippy | .omo/notes/mtpatt-auto-gates/clippy.log |
| A5 | text | bundle checksum verify + run-script syntax | .omo/notes/mtpatt-auto-gates/bundle-verify.txt |
| A6 | text | bundle SHA256SUMS | .omo/notes/mtpatt-auto-gates/SHA256SUMS |
| A7 | doc | design + file:line proof | .omo/notes/mtpatt-auto.md |
| A8 | script | parent GPU run | .omo/notes/mtpatt-auto-run.sh |
| A9 | patch | change vs a8f0018ee2 | .omo/notes/mtpatt-auto.patch |
