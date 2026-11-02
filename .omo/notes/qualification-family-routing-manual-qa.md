# manualQa

Patch `.omo/notes/qualification-family-routing.apply_patch` was applied only to `/tmp/qualification-routing-qa.JssOFe`; the owned source files remain unchanged. `apply_patch` is unavailable. All fixture results are CPU-only and do not establish native coverage.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| patch | Four-file patch applicability | CLI | convert apply_patch sections to unified diffs and run `patch --dry-run --batch -p0` per section | PASS | patch, qa |
| lint | Bash 5 syntax and source-aware ShellCheck | CLI | `/opt/homebrew/bin/bash -n <temporary runner> <temporary tests> <temporary preflight>` and `shellcheck -x -P <temporary runner directory> <temporary runner> <temporary tests> <temporary preflight>` | PASS | patch, qa |
| routing | Partition precedence, frozen paths/digests, partial selection, compatibility, 406-row inventory | CLI | `/opt/homebrew/bin/bash /tmp/qualification-routing-qa.JssOFe/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/test-qualification.sh` | PASS, exit 0; `QUALIFICATION_SCRIPT_TESTS_PASS` | patch, fixture-evidence |
| preflight | Four partition lists and sidecars | CLI / Python embedded source | Run the extracted Python block from the patched preflight with four distinct temporary synthetic list/sidecar/reuse sets and matching bundle digests. | PASS; all four lists accepted | patch, qa |
| missing | Missing real inputs | CLI | `/opt/homebrew/bin/bash /tmp/qualification-routing-qa.JssOFe/.omo/notes/qualification-current-launch.sh` | PASS; exit 2, four family inputs reported, no launch printed | patch, qa |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| mutation | Frozen path/digest | changed list or caller override | Four changed lists rejected against frozen startup digests, not redirected | PASS | fixture-evidence, patch |
| mismatch | Partition-specific sidecar tags | wrong partition list | FP8_AUTO list mismatch rejected | PASS | qa, patch |
| partial | No unrelated input access | non-stack selection with nonexistent family path | No family file consulted or hashed | PASS | fixture-evidence, patch |
| native | Actual current traces and native racecheck | real coverage proof | No native coverage claim | FAIL: not run; missing current reviewed traces and sidecars; parent owns execution | qa |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| patch | apply_patch | Four-file routing change and CPU test additions | `.omo/notes/qualification-family-routing.apply_patch` |
| fixture-evidence | directory | Passing test suite artifacts; synthetic admission tests deliberately do not pass native checker | `/tmp/ninfer-parity-ulw.eusdSw/qualification-runner-tmp/script-tests.F7arRU` |
| qa | manual QA | Validation summary and commands | `.omo/notes/qualification-family-routing-manual-qa.md` |
