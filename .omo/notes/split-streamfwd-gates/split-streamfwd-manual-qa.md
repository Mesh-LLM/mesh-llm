# manualQa: split-streamfwd (task st_01a18f43)

There is no ulw-loop plan (`.omo/evidence/ulw` is absent), so the evidence lives in the caller's notes directory, `.omo/notes/split-streamfwd-gates/`.
RT = /home/ndizazzo/dev/mesh/worktrees/parity4-20261025 (Carrack). All cargo commands ran under `flock /tmp/mesh-specialize-build.lock`.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | stream_forward.rs <= ~950 lines | CLI | `wc -l` on helper-zsplit-head / helper-zsplit / helper-zsplit-devprop | PASS (1004 -> 853; 861 with devprop) | A1 |
| S2 | pure move | CLI | deleted lines of `git diff -U0` compared against the new module's impl body | PASS (only differences: serde_json import, pub(super) -> pub(in crate::kernels::cuda), which is the same scope) | A1, A2 |
| S3 | devprop applies on split | CLI | `git apply --check` and `git apply --3way --check` of devprop.patch on HEAD+split | PASS (clean, so no rebased patch) | A1 |
| S4 | fmt (split, split+devprop) | CLI | `just with-lld cargo fmt --all --check` | PASS rc=0 / rc=0 | A3, A4 |
| S5 | lib tests | CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS: 1843 / 1852 passed, 0 failed | A5, A6 |
| S6 | clippy | CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS rc=0 / rc=0 | A7, A8 |
| S7 | PTX unaffected | CLI | nvptx `cargo build --target nvptx64-nvidia-cuda -Zbuild-std=core --release` (sm_120a) on HEAD and HEAD+split, then `cmp` | PASS (byte-identical, sha256 ab81388e...) | A9, A10 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
|---|---|---|---|---|---|
| X1 | visibility | widened/narrowed API | external callers (request_sequence, check, chunked_bench, prefill_boundary_check) still compile | PASS (test and clippy builds are green) | A5, A7 |
| X2 | patch stacking | merge conflict | devprop hunks are outside the moved block | PASS (clean apply, devprop gates green) | A6, A8 |
| X3 | device code | unintended PTX change | identical PTX | PASS | A10 |
| X4 | concurrency / GPU | runtime behavior | not_applicable: this is a host-only source move with no runtime path change; GPU0 is off limits | not_applicable | - |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | doc | summary, line counts, apply results, commit message | .omo/notes/split-streamfwd.md |
| A2 | patch | split patch (relative to HEAD 10b58ef823) | .omo/notes/split-streamfwd.patch |
| A3 | log | fmt, split | .omo/notes/split-streamfwd-gates/zsplit-fmt.log |
| A4 | log | fmt, split+devprop | .omo/notes/split-streamfwd-gates/zsplit-devprop-fmt.log |
| A5 | log | tests, split | .omo/notes/split-streamfwd-gates/zsplit-test.log |
| A6 | log | tests, split+devprop | .omo/notes/split-streamfwd-gates/zsplit-devprop-test.log |
| A7 | log | clippy, split | .omo/notes/split-streamfwd-gates/zsplit-clippy.log |
| A8 | log | clippy, split+devprop | .omo/notes/split-streamfwd-gates/zsplit-devprop-clippy.log |
| A9 | log | nvptx builds | .omo/notes/split-streamfwd-gates/zsplit-head-ptx.log, zsplit-ptx.log |
| A10 | data | PTX sha256 + cmp result | .omo/notes/split-streamfwd-gates/ptx.sha256 |
| A11 | log | gate status summary | .omo/notes/split-streamfwd-gates/status.log |
