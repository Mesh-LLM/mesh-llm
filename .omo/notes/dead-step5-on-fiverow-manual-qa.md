# manualQa: dead-step5 regenerated on tmpfiverow (521f9ecbb8), 2026-10-31

There is no ulw plan (`agentToolkit.status().currentAttemptDir` is null), so the
artifacts are in the caller's evidence directory, `.omo/notes/`. All the surfaces are
CLI or data shaped (git, cargo and PTX text). No GPU was used.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | (1) step 5 reproduced on the five-row base | git, `/tmp/zd5b` @521f9ecbb8 | old patch applied by hand (`git apply -3 --include` for the kb, attention_projections and verify_schedule files; `git rm` of attention_w4.rs and gap_attention.rs; `mod gap_attention;` line removed; fiverow.rs clause removed; one kb sentence added in the fiverow finding); `git diff --cached HEAD > dead-step5-on-fiverow.patch` | PASS | A1, A9, A10 |
| S2 | (2) stack applies in order | git, fresh `/tmp/zd5c` @521f9ecbb8 | `git apply --check` then `git apply --index` for dead-step5-on-fiverow, then dead-step6, then devprop | PASS | A2 |
| S3 | (3) fmt | Carrack CLI | `cargo fmt --all --check` in tree-step5 | PASS | A3 |
| S4 | (3) lib tests | Carrack CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS (1845 passed, 0 failed, 1 ignored) | A4 |
| S5 | (3) clippy | Carrack CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS (exit 0) | A5 |
| S6 | (3) PTX entry diff | Carrack, sm_120a nvptx build on base and step5 | headbundle2 recipe (`cargo build --manifest-path .../kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release`, `RUSTFLAGS=-Ctarget-cpu=sm_120a`); `diff entries-base.txt entries-step5.txt` | PASS (311 to 310 entries; only `< fp8_gap_attn_t5_w4s1`) | A6 |
| S7 | (3) byte identity of the other functions | `ptx-func-compare.py --normalize` plus a whole-file normalized diff | masks only `BB<fn>_`, `__local_depot<fn>` and the anon CGU hash | PASS (317/317 common functions identical, preamble identical, one deleted hunk) | A7, A8 |
| S8 | (4) commit message written | file | `.omo/notes/dead-step5-on-fiverow.md` | PASS | A9 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | (2) | stale input: does the old patch still conflict? | the old dead-step5.patch fails on 521f9ecbb8, which is why it needed regenerating | PASS (4 files fail, exit 1) | A11 |
| X2 | (1) | dangling references after the deletion | no source or config code references W4; only kb history remains | PASS (matches only in asm-inventory and the fp8-attention-w4 finding) | A12 |
| X3 | (3) | raw versus normalized PTX: is the masking hiding real changes? | the raw diff runs too and is reported; the normalization masks only ordinal and hash tokens | PASS (raw: 168 functions differ only in masked tokens, so the normalized diff is empty for them) | A13, A7 |
| X4 | (1) | behaviour drift in the fiverow admission | only the `attention && attention_w4.requested` clause goes; it was false whenever the selector was off (its default) | PASS | A10, A4 |
| X5 | base integrity | base mutation | `/tmp/zd5` is still at 521f9ecbb8 with a clean status; tmpfiverow was not changed | PASS (`git -C /tmp/zd5 status --short` prints 0 lines) | A1 |
| X6 | (3) | new compiler warnings | the PTX warning set is identical on base and step5 | PASS (same 7 warnings that predate the change) | A14 |
| X7 | concurrency/GPU | GPU safety | no CUDA, no GPU lock, cargo under the build lock | PASS (`CUDA_VISIBLE_DEVICES=''`, flock in the script) | A15 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | patch | regenerated step 5, relative to 521f9ecbb8 (sha256 4ece670a8dcb...) | `.omo/notes/dead-step5-on-fiverow.patch` |
| A2 | log | apply check and stack apply, with patch hashes | `.omo/notes/dead-step5-on-fiverow-stack-check.txt` |
| A3 | log | fmt (empty means pass) plus the gate status lines | `.omo/notes/dead-step5-on-fiverow-gates/status.log` |
| A4 | log | lib test output and summary | `.omo/notes/dead-step5-on-fiverow-gates/test-mesh-specialize.log`, `test-results.txt` |
| A5 | log | clippy | `.omo/notes/dead-step5-on-fiverow-gates/clippy.log` |
| A6 | data | entry lists and their diff | `.omo/notes/dead-step5-on-fiverow-gates/entries-{base,step5}.txt`, `entry-diff.txt` |
| A7 | data | normalized per-function comparison | `.omo/notes/dead-step5-on-fiverow-gates/func-compare-normalized.txt` |
| A8 | data | normalized whole-file diff (one deleted hunk) | `.omo/notes/dead-step5-on-fiverow-gates/normalized-whole-file.diff` |
| A9 | doc | notes, commit message and PTX proof | `.omo/notes/dead-step5-on-fiverow.md` |
| A10 | diff | the behaviour hunks (fiverow.rs, attention_projections.rs) | `.omo/notes/dead-step5-on-fiverow-gates/behaviour-hunks.diff` |
| A11 | log | old-patch conflict | `.omo/notes/dead-step5-on-fiverow-gates/old-patch-check.txt` |
| A12 | log | leftover-reference grep | `.omo/notes/dead-step5-on-fiverow-gates/leftover-refs.txt` |
| A13 | data | raw (unnormalized) comparison | `.omo/notes/dead-step5-on-fiverow-gates/func-compare-raw.txt` |
| A14 | log | nvptx build logs | `.omo/notes/dead-step5-on-fiverow-gates/ptx-{base,step5}.log` |
| A15 | script | gate script and comparer | `.omo/notes/dead-step5-on-fiverow-gates.sh`, `.omo/notes/ptx-func-compare.py` |
