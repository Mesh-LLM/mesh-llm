# manualQa

Attempt lookup: `agentToolkit.status()` returned `ULW_LOOP_PLAN_MISSING`. The caller did not supply an evidence directory. These fallback artifacts are in the explicitly owned `.omo/notes/qualification-storage-measure*` namespace. This matrix does not claim Carrack validation.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| syntax | ShellCheck and shell syntax | CLI, patch body piped to validator | `python3 -c 'import pathlib; p=pathlib.Path(".omo/notes/qualification-storage-measure.apply_patch").read_text().splitlines(); print("\n".join(x[1:] for x in p[2:-1]) + "\n", end="")' \| bash -n` and same extraction piped to `shellcheck -s bash -` | PASS | validation, patch |
| patch | Complete patch applies without modifying tree | CLI | `python3 -c 'import pathlib; p=pathlib.Path(".omo/notes/qualification-storage-measure.apply_patch").read_text().splitlines(); print("--- /dev/null\n+++ .omo/notes/qualification-storage-measure.sh\n@@ -0,0 +1,%d @@" % (len(p)-3)); print("\n".join(p[2:-1]))' \| patch --dry-run -p0` | PASS | validation, patch |
| empty | Missing state and no finished cases reported incomplete | CLI | patch extraction as syntax scenario piped to `bash -s -- "$PWD/.omo/evidence/st_01a199b8"` | PASS | validation, patch |
| snapshots | Chunk/manifest and per-case accounting | CLI synthetic fixture | Not run: `apply_patch` is unavailable, and the task restricts synthetic fixtures to apply_patch files only. | FAIL: missing prerequisite | validation, patch |
| carrack | Real retention measurement | CLI on Carrack | Not run: delegated parent owns SSH and the existing evidence path was not provided. | FAIL: missing prerequisite | validation |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| args | Validate boundary | missing CLI argument | Usage and nonzero status | PASS | validation, patch |
| missing | Validate boundary | nonexistent path | Incomplete and nonzero status | PASS | validation, patch |
| links | Don't count hardlinks twice; reject path escapes | hardlinks and symlinks | Count each inode once and avoid traversal outside evidence | FAIL: fixture blocked by missing apply_patch | validation, patch |
| malformed | Validate snapshot boundaries | malformed, missing, or altered manifests/chunks | Report incomplete without trusting malformed references | FAIL: fixture blocked by missing apply_patch | validation, patch |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| patch | apply_patch | Complete proposed new shell script | `.omo/notes/qualification-storage-measure.apply_patch` |
| validation | log | Recorded commands, observed outputs, and limitations | `.omo/notes/qualification-storage-measure-validation.log` |
