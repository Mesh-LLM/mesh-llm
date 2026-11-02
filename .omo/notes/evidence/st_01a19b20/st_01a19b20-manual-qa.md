# manualQa

No ulw-loop plan exists; currentAttemptDir was unavailable. Artifacts use the task-specific caller evidence tree `.omo/notes/evidence/st_01a19b20/`. The reproduction extracts the real cleanup function and traps into a scratch Bash process; it is not a full GPU launcher execution.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| signal-baseline | original TERM discrepancy | Bash cleanup with controlled child | `python3 .omo/notes/evidence/st_01a19b20/signal-repro.py` | PASS: actual process terminated by TERM (-15), runner recorded 0; child readiness via pipe before TERM | signal-log, signal-harness |
| signal-fixed | TERM/INT status authoritative | Bash cleanup with controlled child and proposed traps | `python3 .omo/notes/evidence/st_01a19b20/signal-repro.py` | PASS: TERM process/runner 143, INT process/runner 130, postcheck 0 | signal-log, signal-harness, patch |
| postcheck-fixed | independent failed postcheck | Bash cleanup with modified input file | `python3 .omo/notes/evidence/st_01a19b20/signal-repro.py` | PASS: signal status preserved and postcheck 1 for TERM and INT | signal-log, signal-harness, patch |
| static | valid proposed shell | shell syntax and ShellCheck of temporary candidate | `python3 .omo/notes/evidence/st_01a19b20/signal-repro.py` | PASS: bash -n and shellcheck exit 0 | signal-log, signal-harness |
| coverage | existing coverage gate unchanged | Python CPU contract | `python3 .omo/notes/qk-coverage-contract-tests.py` | PASS: one test, eight subcases | coverage-log |
| full-device | full launcher device and actual tool boundary | GPU/remote launcher | not run | BLOCKED: explicitly prohibited GPU and SSH; local host lacks required CUDA environment; test uses extracted cleanup only. | signal-harness |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| postcheck-fixed | signal status vs failed integrity check | simultaneous signal and input hash mismatch | nonzero postcheck separately; retain 143 or 130 | PASS | signal-log, signal-harness |
| deferred-signal | foreground child wait | trapped signal while Bash waits | process and runner reflect signal once child ends | PASS | signal-log, signal-harness |
| long-child | interrupt latency | foreground child does not terminate promptly | immediate scoped child shutdown | NOT RUN: the reproduction releases its child after sending the signal; Bash may defer its trap until the bounded child exits. | signal-harness |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| signal-log | log | observed statuses and syntax/lint results | `.omo/notes/evidence/st_01a19b20/signal-repro.log` |
| signal-harness | script | bounded pipe-synchronized shell-process reproduction | `.omo/notes/evidence/st_01a19b20/signal-repro.py` |
| coverage-log | log | unchanged coverage test output | `.omo/notes/evidence/st_01a19b20/coverage-contract.log` |
| patch | patch | proposed launcher-only patch | `.omo/notes/evidence/st_01a19b20/qk-signal.patch` |
