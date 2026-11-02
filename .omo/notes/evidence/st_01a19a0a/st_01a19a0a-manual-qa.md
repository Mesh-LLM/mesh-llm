# manualQa

No ULW plan exists for this child (toolkit status returned `ULW_LOOP_PLAN_MISSING`); the caller did not specify an evidence directory. This task-specific directory is under the existing `.omo/notes/evidence` tree. This is local parser/static evidence, not a GPU or operator verdict.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | Shell syntax and ShellCheck | local CLI | `bash -n .omo/notes/current-extra-operators.sh`; `shellcheck .omo/notes/current-extra-operators.sh` | PASS | A1 |
| S2 | Structured `all_passed` and applicable guards | local CLI, real parser against 11 fixture files | `bash .omo/notes/current-extra-operators.sh --validate-report .omo/notes/evidence/st_01a19a0a/verified-<case>.json`; exact per-case invocations in A2 | PASS | A2 |
| S3 | Six actual frozen-bundle GPU checks | parent GPU queue | `RUNNER_E=<reviewed-overlay> RUNNER_SHA256=<reviewed-sha256> MANIFEST=<archived-manifest> bash .omo/notes/current-extra-operators.sh <RT> <NEW_OUT>` | FAIL: Not run. The caller explicitly reserves GPU/remote execution for the parent; the reviewed remote overlay, archived manifest, frozen bundle, and GPU queue are required. | A3 |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| A-S1 | Guard applicability | Written plane has `omitted_plane_untouched=false` | Accept when its paired guard is true and mismatch count zero. | PASS | A2 |
| A-S2 | Guard integrity | False `guards_intact` or `inputs_unchanged` | Reject. | PASS | A2 |
| A-S3 | Omitted-plane witness | Nonzero mismatch or missing paired witness | Reject. | PASS | A2 |
| A-S4 | Report admission | False/missing all_passed, malformed, empty, or multiple JSON documents | Reject. | PASS | A2 |
| A-S5 | Runtime batch retention | A check exits nonzero or writes a failed report | Run all six, retain original statuses, and return failure. | FAIL: Live runner execution is reserved for the parent; no synthetic GPU or command stub was run. | A3 |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | command log | Final syntax and ShellCheck output. | `.omo/notes/evidence/st_01a19a0a/syntax-verified.log` |
| A2 | command log | Exact parser fixture invocations, stdout, stderr and exit codes. Earlier failing logs remain alongside it. | `.omo/notes/evidence/st_01a19a0a/fixtures-verified.log` |
| A3 | source | Runner implementation, including required runtime inputs and six actual dispatches. | `.omo/notes/current-extra-operators.sh` |
| A4 | patch | Complete add-file apply_patch artifact; apply_patch executable was unavailable locally. | `.omo/notes/current-extra-operators.apply_patch` |
| A5 | checksum | Local SHA-256 of the runner and patch. | `.omo/notes/evidence/st_01a19a0a/artifact-sha256.txt` |

Shell language-server diagnostics were unavailable because `bash-language-server` is not installed. No package was installed. Local fixtures do not establish live bundle identity, source/build provenance, GPU behavior, service snapshots, 28-check row completion, or model timing.
