# Local validation, 2026-10-17

## Admission repair status

The original 18-test result below predates the four admission repairs. Repaired
archive replay now passes 52/52 ours and 245/245 NInfer trials. Earlier QA admitted
38/52 ours and 105/245 NInfer trials; independent arithmetic checks found all
297 raw count/rate calculations valid. Those old admission counts are failure
evidence, not the result of this repair. Preserve both failed QA directories
named in README. The [bounded QA record](../committed-output-collector-qa-20261017/README.md)
retains 297 independent checks, 52 rejected controls, two rejected probes, ten
rejected mutations, graph/eager/EOS/FP8/8K coverage, and remote 31-test PASS.
All 3391 source hashes and 1461 failed-QA file hashes matched recorded before/after
manifests. The parent reports narrow admission-delta APPROVE in session
`ses_eb6f42a3cffekY9htoIFScOM4U`; no broader approval is claimed.
Integration reran 31 tests and explicit compilation of all seven collector/test
modules on Homebrew Python 3.15.0. Exact command/output receipts and unchanged
implementation hashes are in the sibling QA record's `local-validation.json`.
Remote QA used Python 3.14.7. No Python LSP or Python 3.10 run is claimed.
Diagnostic-only: supplied joins are not proved identity; queued maintenance and
NInfer synchronized-tail completion remain different. TTFT, full-request metrics,
and warmup qualification remain OPEN; cross-engine qualification remains false.

Read-only SSH inspected pinned NInfer
`d44ab58408aa389728cd8b1ee50179527e1f3e0d`, using `git show`, `git grep`, and
`git ls-tree`. Source references at that revision:

- `src/serve/request_log.cpp:111-124` names BF16 `bf16` and
  `Fp8E4M3Row256` as `fp8-e4m3-row256`.
- `src/serve/openai_chat_request.cpp:36-40,775-786` parses supplied optional
  sampling numbers as doubles. `src/serve/request.h:118-125` stores them as
  optional doubles.
- `src/serve/translate.cpp:38-44` explicitly converts top-p/min-p to float;
  `include/ninfer/types.h:202-220` stores overrides and resolved values as floats.
  `src/runtime/contract/sampling.cpp:37-54` resolves those values;
  `src/serve/request_log.cpp:161-168` serializes the resolved floats to JSON.
- `src/serve/openai_chat_response.cpp:192-207,346-385` emits remaining output,
  then an empty-delta finish, then usage with final timings when usage is enabled,
  followed by DONE. The inspected archived MTP1 trial has that exact tail order.
  The collector checks terminal timing relative to subsequent output and checks
  all reported finishes, without requiring a new fixed finish/usage position.

Before repairs, full discovery with the new regressions exited 1 with 30 tests,
9 failures and 5 errors. See TEST_RECORD for the defect breakdown. The repaired
code uses exact binary32 normalization, no sampling epsilon, and preserves all
rate formulas, gates, completion policies, token-ID and provenance limitations.

Final repair validation on Homebrew Python 3.15.0, from this directory:

```bash
/opt/homebrew/bin/python3 -m py_compile ours.py ninfer.py fixtures.py test_admission.py
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3 -m unittest discover -v
```

Both exited 0. All 31 tests passed in 0.134 seconds, including subprocess CLI
success for both engines and rejection of a missing report path. Python 3.10
itself was not run. Diagnostics were requested for all four changed Python
modules; basedpyright is unavailable and installation remains declined.

Changed Python module pure LOC: `ours.py` 83, `ninfer.py` 156, `fixtures.py` 76,
`test_admission.py` 106. The unchanged original regression module remains 222,
in the warning band; further additions belong in responsibility-specific files.
Admission modules retain their engine ownership. Tests use the existing strict
JSON boundary and frozen results; no new dependency, cast, unchecked exception,
sampling tolerance, logging, or framework was added. Every changed admission
has a regression observed failing before repair. No formula or qualification
flag changed. `cross_engine_qualified` remains false.

## Original local validation

Interpreter `/opt/homebrew/bin/python3`, Python 3.15.0. Source syntax targets
Python >=3.10; Python 3.10 itself was not executed.

From this directory:

```bash
/opt/homebrew/bin/python3 -m py_compile boundary.py ours.py ninfer.py collect.py fixtures.py test_collector.py
PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3 -m unittest -v test_collector
```

Both exited 0. All 18 tests passed in 0.134 seconds. Mutation loops cover
additional individual cases. LSP diagnostics were requested on all six modules;
basedpyright was unavailable and previously declined. No installation occurred.
No type-checker-clean claim is made.

## CLI observations

A local driver used `fixtures.py` to create temporary test receipts, then invoked
the real CLI through `subprocess.run`, capturing stdout, stderr, and exit codes.
These are artificial test fixtures, not measured inference or real archive QA.
`ROOT` below was `/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/tmpamg5183m`.

```bash
/opt/homebrew/bin/python3 collect.py --help
/opt/homebrew/bin/python3 collect.py ours --report "$ROOT/report.json" --expect "$ROOT/expect.json"
/opt/homebrew/bin/python3 collect.py ours --report "$ROOT/missing.json" --expect "$ROOT/expect.json"
/opt/homebrew/bin/python3 collect.py ninfer --trial "$ROOT/trial" --map "$ROOT/map" --request-log "$ROOT/log" --expect "$ROOT/ninfer-expect"
```

Help exited 0 and printed usage for `{ours,ninfer}`. Ours exited 0, empty stderr,
and printed this JSON. Only temporary path prefixes are shortened to `$ROOT`:

```json
{"actual_output_tokens":6,"binding":"supplied-artifact-and-prompt-bindings","capacity":40960,"commit_groups":6,"completion_policy":"host-commit-with-possibly-queued-maintenance","cross_engine_qualified":false,"engine":"ours","kv":"bf16","mode":"off","prompt_tokens":106,"recomputed_tokens_per_second":100.0,"requested_output_tokens":6,"schema":"accepted-output-observation-v1","sources":[{"path":"$ROOT/report.json","sha256":"0f779daeefebb7596d2d3392af5aa4ac49b3b666e843b13db837ebd666984b07"},{"path":"$ROOT/expect.json","sha256":"94cfe7c227d2881e765c5974021ebc627417096da377539325f96d6df849d92a"}],"throughput_eligible":true,"timing_source_contract":"accepted-output-commit-wall-v1","wall_seconds":0.05}
```

The missing-path invocation exited 1, stdout was empty, and stderr was:

```text
collect: [Errno 2] No such file or directory: '/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/tmpamg5183m/missing.json'
```

NInfer exited 0 with empty stderr. Its JSON had actual/requested count 6,
prompt count 106, mode `mtp1`, wall 0.05, recomputed rate 100.0, commit groups
null, completion policy `synchronized-commit-tail`, supplied request binding,
four source hashes, eligibility true, and cross-engine qualification false.

## Ownership and self-review

Pure LOC, excluding blanks and comment lines:

| File | LOC | Responsibility |
| --- | ---: | --- |
| `boundary.py` | 149 | Strict input boundary and normalized value types |
| `ours.py` | 82 | Resident receipt admission |
| `ninfer.py` | 142 | Pinned NInfer receipt admission |
| `collect.py` | 41 | CLI |
| `fixtures.py` | 76 | Compact explicit test fixtures |
| `test_collector.py` | 222 | Collector regressions |

All are below 250 pure LOC. The regression file is in the 200..250 warning
band; split future additions by engine. New modules retain semantic ownership,
use frozen result types, parse untrusted JSON at the collector boundary, and
introduce no `Any`, casts, plugin system, fallback schema, or dependencies.
No enum-dispatch chains, speculative exception handling, logging, or one-off
abstraction layers were added. Tests exercise admission and rejection behavior,
not prose. `Node` is the strict JSON boundary accessor, not a domain dictionary.

Also owned: `README.md`, `TEST_RECORD.md`, this file, and the two real-archive
expectation JSON examples. `py_compile` creates only local ignored bytecode in
this owned directory; the collector disables bytecode creation itself.

No git write, staging, commit, Cargo, GPU, inference, service, process control,
or existing-evidence changes were made. SSH was bounded and read-only. The
README contains representative replay commands for the inspected archives. No
real archive was passed through this collector at this original local-validation
checkpoint. The completed repaired archive QA is recorded above and separately;
the original checkpoint is retained here as history.
