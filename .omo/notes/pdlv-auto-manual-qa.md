# pdlv-auto manual QA matrix (st_01a18fde)

No ulw plan exists (`.omo/evidence/ulw` is absent), so the caller's evidence dir `.omo/notes` is
used. No GPU scenario was run, because GPU0 is off limits. The runtime surface for this change
(the sanitizers, and the GPU-side report showing `verify_scope_applied`) is parent-only via
`pdlvsan-auto-run.sh`.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| S1 | Rebase onto a8f0018ee2; stream_forward hunk ported; draft finding kept | git/patch CLI | `patch -p1` (filtered) in `/tmp/zpdlv`; `cmp` of the draft finding against the unpatched archive on Carrack | PASS | A1, A2 |
| S2 | fmt | cargo CLI | `just with-lld cargo fmt --all --check` | PASS | A3 |
| S3 | lib tests incl. Auto parse/predicate | cargo CLI | `just with-lld cargo test -p mesh-specialize --lib` | PASS (1861/0/1) | A4 |
| S4 | clippy -D warnings | cargo CLI | `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings` | PASS | A5 |
| S5 | VERIFY_ENTRIES wait first / trigger last in PTX | PTX data | `pdl-order.py` plus the `verify_first_last` check in `pdlv-auto-gates.sh` | PASS (40, bad=[]) | A6 |
| S6 | Release bundle + SHA256SUMS | bundle CLI | `pdlv-auto-gates.sh` (build-bundle.sh recipe); `sha256sum -c SHA256SUMS` | PASS | A7, A8 |
| S7 | ptxas resources not regressed | ptxas data | `resource-compare.py head-ptxas.log ptxas.log` | PASS | A9 |
| S8 | Sanitizer run script copy with Auto + applied check | bash | `bash -n`, `shellcheck`, md5 of the shared script unchanged | PASS | A10 |
| S9 | stream_forward.rs <= 1000 lines | wc | `wc -l` on the Carrack tree | PASS (862) | A1 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| X1 | Auto parse | invalid input (`auto`, `AUTO`, non-Unicode) | rejected; only unset gives Auto | PASS | A4 (`selector_defaults_auto_and_rejects_misspellings`, `non_unicode_is_not_an_unset_selector`) |
| X2 | Auto silently off | missing prerequisite (device, cuLaunchKernelEx, PTX) | each missing piece gives `verify_applies` false; explicit modes stay true (strict at load) | PASS | A4 (`auto_selects_verify_only_where_valid_and_never_draft`) |
| X3 | Stale PTX | stale/partial binary | Auto: load OK and `verify_ptx_ready` false; verify/all: load error | PASS | A4 (`stale_kernel_is_rejected_even_with_an_instrumented_neighbor`) |
| X4 | Draft stays off by default | scope leak | `Auto.permits(draft, true)` false | PASS | A4 |
| X5 | Checker false pass | empty list / text-order artifact | entry count must be 40; a trigger must fall through to `ret` | PASS (the first run caught the text-order defect; fixed) | A6 |
| X6 | Concurrency/lock | shared build slot | every cargo call under `flock /tmp/mesh-specialize-build.lock` | PASS | A11 |
| X7 | GPU runtime cross-grid race | concurrency on device | not_applicable here: GPU forbidden for helpers; covered by parent `pdlvsan-auto-run.sh` | not_applicable | A10 |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| A1 | notes | rebase notes, design, gates | `.omo/notes/pdlv-auto.md` |
| A2 | patch | candidate vs a8f0018ee2 | `.omo/notes/pdlv-auto.patch` |
| A3 | log | fmt | `.omo/notes/pdlv-auto-gate-logs/fmt.log` |
| A4 | log | lib tests | `.omo/notes/pdlv-auto-gate-logs/test.log` |
| A5 | log | clippy | `.omo/notes/pdlv-auto-gate-logs/clippy.log` |
| A6 | log | PTX order + verify first/last | `.omo/notes/pdlv-auto-gate-logs/order.log` |
| A7 | checksum | bundle sums | `.omo/notes/pdlv-auto-gate-logs/SHA256SUMS` |
| A8 | log | sha256 -c | `.omo/notes/pdlv-auto-gate-logs/sha256-check.log` |
| A9 | log | resource compare | `.omo/notes/pdlv-auto-gate-logs/resources.log` |
| A10 | script | sanitizer run (Auto) | `.omo/notes/pdlvsan-auto-run.sh` (= `RT/inputs/pdlvsan-auto-run.sh`) |
| A11 | script+log | gate script and summary | `.omo/notes/pdlv-auto-gates.sh`, `.omo/notes/pdlv-auto-gate-logs/pdlv-auto-gates.out` |
