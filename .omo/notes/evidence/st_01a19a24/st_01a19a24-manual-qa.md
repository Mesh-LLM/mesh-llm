# manualQa

Offline verification only. The toolkit reported no current attempt directory; this child uses `.omo/notes/evidence/st_01a19a24` as its evidence directory. Real Carrack inputs, GPU, and services were not accessed. A complete task-report fixture and the nine actual processes were not run; no runtime or task-quality PASS is claimed.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| syntax | bounded shell artifact, at most 230 lines | local CLI | `bash -n .omo/notes/current-task-smoke.sh && shellcheck .omo/notes/current-task-smoke.sh && wc -l .omo/notes/current-task-smoke.sh` | PASS: shell checks clean, 210 lines | validation, script |
| parser | strict JSON, embedded tokenizer bytes, vocabulary IDs, frozen profiles | local CLI, synthetic data | `PYTHONDONTWRITEBYTECODE=1 python3 .omo/notes/current-task-smoke-test.py` | PASS: targeted parser fixtures only | validation, test, script |
| compilation | parser fixture syntax | local CLI | `PYTHONPYCACHEPREFIX=/tmp/task-smoke-pycache python3 -m py_compile .omo/notes/current-task-smoke-test.py` | PASS | validation, test |
| live | nine real processes, reports, snapshots, checksums | parent-only GPU CLI | `RUNNER_E=<reviewed overlay> RUNNER_SHA256=<overlay digest> MANIFEST=<fresh archived manifest> bash .omo/notes/current-task-smoke.sh RT NEW_OUT` | FAIL: not run; parent-only GPU slot and real Carrack inputs unavailable on this workstation. This is not an actual invocation. | script |
| reports | real completed and malformed task reports, aggregate correctness | collector output | No invocation: the supplied assignment prohibits GPU execution and no faithful complete task reports were available locally. | FAIL: missing authentic reports; parser fixtures do not exercise report aggregation. | script |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| json | strict input parsing | duplicate keys, nonfinite number, multiple documents | reject all | PASS | validation, test |
| embedded | tokenizer binding | truncated or ambiguous artifact tokenizer object | reject both | PASS | validation, test |
| vocab | actual answer lookup | absent answer, boolean token ID | reject both | PASS | validation, test |
| profiles | environment provenance | wrong profile, duplicate variable, missing cache variable | reject all | PASS | validation, test |
| output | refuse existing output | existing path and symlink | reject before execution | FAIL: no executable scenario run; GPU entry point is parent-only. | script |
| report | original exits and identity | nonzero exit, wrong report prompt, PTX, executable, or adapter head | preserve evidence and refuse complete status | FAIL: no end-to-end report fixtures run. | script |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| script | shell source | Parent-only bounded collector | `.omo/notes/current-task-smoke.sh` |
| test | Python source | Synthetic positive and negative parser fixtures | `.omo/notes/current-task-smoke-test.py` |
| validation | CLI transcript | Final syntax, ShellCheck, line count, parser and compilation output | `.omo/notes/evidence/st_01a19a24/offline-validation.log` |
