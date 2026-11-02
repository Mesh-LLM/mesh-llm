# manualQa: st_01a199b1

No ulw-loop plan is available (agentToolkit.status returned ULW_LOOP_PLAN_MISSING); artifacts are in the caller's established `.omo/notes/` evidence directory. `apply_patch` is unavailable, so the requested fallback patch was prepared but not applied. All checks below concern the original scripts or the patch dry run, not patched executable behavior.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| parser | exact parser order | source and existing failure logs | read `tools/xtask/src/specialize/model_bench.rs`, `/tmp/gdn-failed-memcheck.log`, `/tmp/gdn-failed-timing.log` | PASS: parser requires `--output NEW_FILE` followed optionally by `--capacity N`; both logs contain usage | parser, memcheck, timing-failure |
| patch | fallback patch applies | CLI | `patch --dry-run -p0 < .omo/notes/st_01a199b1-runner.patch` | PASS: all four files match; no changes applied | patch, patch-check |
| syntax | Bash 5 syntax | CLI | `for f in .omo/notes/gdn-sliced-sanitizers.sh .omo/notes/gdn-sliced-timing.sh .omo/notes/gdn-producer-smoke.sh .omo/notes/attention-sliced-qualify.sh; do /opt/homebrew/bin/bash -n "$f"; done` | PASS on original scripts only | syntax |
| shellcheck | ShellCheck | CLI | `shellcheck .omo/notes/gdn-sliced-sanitizers.sh .omo/notes/gdn-sliced-timing.sh .omo/notes/gdn-producer-smoke.sh .omo/notes/attention-sliced-qualify.sh` | PASS on original scripts only | shellcheck |
| safety | existing safety fixtures | CLI | `/opt/homebrew/bin/bash .omo/notes/attention-safety-contract-tests.sh` | PASS, 82 original-script fixture cases | safety |
| timing | existing timing fixtures | CLI | `/opt/homebrew/bin/bash .omo/notes/attention-timing-contract-tests.sh` | PASS, 59 original-script fixture cases | timing |
| fixed-runners | all five calls corrected and executed on CPU | runner invocation | not run | FAIL: `apply_patch` unavailable; scripts remain unchanged, so patched argument arrays and patched-script checks cannot be verified | patch |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| safety-fixtures | safety gate preservation | missing coverage, bad exits, bad or missing summaries, route mismatches | reject invalid safety evidence | PASS on original parser fixtures | safety |
| timing-fixtures | timing gate preservation | malformed reports, non-finite and zero measurements, divergent boundary IDs | reject invalid timing evidence | PASS on original parser fixtures | timing |
| wrong-order | benchmark invocation | reordered option | all five launch arrays match parser | FAIL: original launch arrays remain incorrect; patch application prerequisite missing | patch |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| parser | source | actual positional parser | `tools/xtask/src/specialize/model_bench.rs` |
| memcheck | log | observed usage error | `/tmp/gdn-failed-memcheck.log` |
| timing-failure | log | observed usage error | `/tmp/gdn-failed-timing.log` |
| patch | diff | complete unapplied four-file patch, five call sites | `.omo/notes/st_01a199b1-runner.patch` |
| patch-check | log | successful non-mutating dry-run | `.omo/notes/st_01a199b1-patch-check.log` |
| syntax | log | separate Bash 5 syntax checks | `.omo/notes/st_01a199b1-syntax-each.log` |
| shellcheck | log | ShellCheck output and exit | `.omo/notes/st_01a199b1-shellcheck.log` |
| safety | log | safety fixtures and exit | `.omo/notes/st_01a199b1-safety.log` |
| timing | log | timing fixtures and exit | `.omo/notes/st_01a199b1-timing.log` |
