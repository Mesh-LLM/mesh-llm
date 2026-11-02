# manualQa: compact evidence status

The toolkit JS eval interface is unavailable. The caller's evidence directory is `.omo/notes/`. The patch is prepared, not applied. The parent's reported remote results were not independently inspected here; a remote compact run is unrun, not a blocker for the requested local patch.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | Syntax and lint | Local CLI | `bash -n .omo/notes/st_01a19a20-compact-candidate.sh`; `shellcheck .omo/notes/st_01a19a20-compact-candidate.sh` | PASS | A1, A2, A3 |
| S2 | Compact representation and unchanged default | Local CLI JSON | `python3 .omo/notes/st_01a19a20-compact-fixtures.py` | PASS: parses actual script output in pending, partial, and failed states, compares fields with full output, checks absence of file metadata and checks compact JSON is smaller. | A2, A3, A4 |
| S3 | Patch applicability | Local patch CLI | `patch --dry-run -p1 < .omo/notes/st_01a19a20-compact.patch` | PASS: patch applies to the current local script. | A1, A5 |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| A01 | No false completion | Pending roots and partial quality | Preserve statuses and counts exactly; don't fabricate verdicts. | PASS | A3, A4 |
| A02 | Error and receipt preservation | Failed report, nonzero exit and invalid receipt | Preserve failure verdict, exit code and invalid count. | PASS | A3, A4 |
| A03 | Argument validation | Unknown option | Exit 2. | PASS | A3, A4 |
| A04 | External interfaces | SSH, GPU, services | Not applicable: the task explicitly excludes them and the CLI only reads local files. | not_applicable: no such surface is used. | A2 |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | patch | Minimal unified patch against the applied script. | `.omo/notes/st_01a19a20-compact.patch` |
| A2 | script | Tested candidate including compact mode. | `.omo/notes/st_01a19a20-compact-candidate.sh` |
| A3 | log | Syntax, ShellCheck and fixture results. | `.omo/notes/st_01a19a20-compact-validation.log` |
| A4 | fixture | Three-state JSON comparison and argument scenario. | `.omo/notes/st_01a19a20-compact-fixtures.py` |
| A5 | script | Current script against which the patch was dry-run. | `.omo/notes/current-evidence-status.sh` |

Bash LSP is not installed. The full default output remains the original script output in all three fixtures; the candidate has not been run against remote evidence.
