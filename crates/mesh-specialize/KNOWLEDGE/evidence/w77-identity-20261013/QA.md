# W77 qualification QA

This increment checks token identity between revisions, not performance parity
with NInfer. `run.tar.gz` contains the original reports and receipts, frozen
inputs, build logs, orchestration scripts, and local fixture transcripts.
It does not contain the model, executable binaries, PTX, or source archives.
Their exact hashes and original paths are preserved in the manifest and
`source-provenance.txt`.

| Scenario | Invocation | Binary pass condition | Observed evidence in archive |
|---|---|---|---|
| Pinned build | `bash build.sh` on Carrack | Both exact revision builds exit 0; PTX bytes match | `build-result.txt`, `build.log`, role build logs, `source-provenance.txt` |
| Revision identity | `bash w77.sh manifest.json w77` on Carrack | All 10 pairs complete with 256 output IDs each; every paired ID matches; KV/MTP/capacity/provenance checks pass | `w77/result.json`: valid true, no reasons, 10 passing pairs; individual reports and run receipts |
| Failed and malformed execution | `bash test_w77_runner.sh` | Child failure, malformed report, mismatch, stale artifact, and final-check failure return nonzero; failed evidence remains | `runner-qa.log` |
| Strict checker boundaries | `python3 -m unittest test_w77_check` | Missing/type-invalid/status-invalid/identity-invalid inputs fail; all 17 tests pass | `checker-qa.log` |
| Inactive service regression | `bash test_w77_runner.sh` | Initially inactive units are neither stopped nor started; real checker accepts health 0 with genuine inactive-state boolean | `runner-qa.log`: inactive and real-inactive PASS |
| Interrupted descendants | `bash test_w77_runner.sh` | TERM returns 143, all three owned descendants are gone before service restoration | `runner-qa.log`: TERM receipt and gone-PID receipt |
| Controlled unfiltered graph synccheck | `bash san-repro.sh` on Carrack | Both pinned graph MTP4 runs exit 0 with zero sanitizer errors and valid 512-input/16-output reports | `synccheck/exits.txt`, individual logs/reports, `synccheck/result.txt` |
| Real teardown | Runner EXIT plus fresh parent inspection | Initially active user NInfer is active with health 200; no owned benchmark groups or tmux session remain | `w77/cleanup.json`, `w77/runner-result.json`, `w77-terminal.txt`, `teardown.txt` |

## Checker correction B1

The first review found that extra role fields could override the case's KV,
mode, or output count. The original manifest has no such fields, so the ten
recorded pairs remain valid. The corrected checker copies only revision and
executable/PTX identity from each role. Case requirements stay authoritative.
`run.tar.gz` is unchanged and contains the original checker and its 17-test log.
The separate `checker-B1.tar.gz` preserves the correction and replay evidence:

| Scenario | Invocation | Binary pass condition | Delta archive evidence |
|---|---|---|---|
| Conflicting role metadata | `python3 -m unittest test_w77_role_contract -v` | Pair and final CLI reject each KV/mode/output-count override | `role-contract-red.log`: six failures before the fix; `checker-delta-green.log`: all 23 tests pass after it |
| Runner regression | `bash test_w77_runner.sh` | Existing success/failure/TERM fixtures still pass with the corrected checker | `runner-delta-qa.log`, including gone-PID receipt |
| Original pair replay | `bash recheck-B1.sh` on Carrack | Fresh final check passes all ten pairs; original result bytes remain unchanged | `summary.json`, `result.json`, `recheck-receipt.txt`: rc 0 at 10:50:15 EDT, unchanged original SHA-256 |

This replay uses a fresh copy of the original reports and does not rerun
inference or change service state. `checker-sha256.txt` binds the replay to the
corrected checker included in the delta archive.

The older w76 graph synccheck exit 11 remains a retained, non-reproduced failure.
The clean pinned reruns do not establish its root cause. W77 uses equal derived
capacities, not a forced 40960 on both sides. Long-window quality, peak memory,
FP8 at 2K/32K, seven paired repetitions, and final NInfer parity remain open.

Syntax, `shellcheck --severity=warning`, and explicit Python module compilation
passed. Bash and basedpyright LSP servers are not installed and installation was
previously declined. No Rust source changed in this qualification increment.
