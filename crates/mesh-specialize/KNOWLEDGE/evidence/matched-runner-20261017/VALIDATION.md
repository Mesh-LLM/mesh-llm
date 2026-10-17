# Offline validation, 2026-10-16

Host galaxy, macOS. No Cargo, GPU work, service changes, or pushes.

```bash
tools=crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261017
PATH="/opt/homebrew/bin:$PATH" bash "$tools/validate.sh"
shellcheck -S warning "$tools"/*.sh
```

Exit 0 for both commands. `validate.sh` runs `bash -n` on every shell script,
`python3 -m py_compile` on every Python module, five unittest cases, three
shell lifecycle cases, and both archived report/gate replays. Bytecode goes
to the temporary validation directory, not the evidence directory.
System `/usr/bin/python3` is 3.9.6 and cannot parse the copied gate's `match`;
the successful run used Homebrew Python 3.15.0. Runtime requires Python >=3.10.

Replay inputs are committed synthetic CLI proof samples, not GPU measurements:
`../optimization-runner-20261013/cli-proof-B/{happy,failure}/{samples.jsonl,cells.txt}`.
The new stats path recomputes both reports rather than trusting saved reports.

```bash
tmp=$(mktemp -d)
for case in happy failure; do
  mkdir "$tmp/$case"
  cp "$tools/../optimization-runner-20261013/cli-proof-B/$case/"{samples.jsonl,cells.txt} "$tmp/$case/"
  bash "$tools/report.sh" "$tmp/$case" 7
done
```

Observed from the production report path:

| Replay | report + gate exit | gate verdict |
| --- | ---: | --- |
| happy | 0 | PASS |
| failure | 1 | FAIL |

Retained local replay output:
`/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/tmp.UBzSFFHFHG/{happy,failure}`.

Lifecycle fixtures use local shell stand-ins, never real system services:
initially-active service restored, original exit 7 retained; initially-inactive
services untouched, exit 7 retained; unhealthy restoration exits 99.
Python cases reject equal-count prompt-ID mismatch, submitted-body mismatch,
and an expected artifact-hash mismatch; verify full-prompt MTP4 warmup;
and assert happy/failure report exit propagation.

LSP diagnostic attempt reported basedpyright not installed, with installation
previously declined. No clean LSP/type-check claim is made. ShellCheck passed.
The copied stats baseline remains oversized to preserve auditable historical
formulas; prompt binding, artifact binding, lifecycle, and gate code are separate.

At this initial offline-validation checkpoint, live process isolation, CUDA
startup, long-context throughput, service recovery, and the full matrix were
unrun. The later correction and matrix recovery below supersede that status;
see AUDIT.md for the remaining methodological limits.

## Item26-b correction validation, 2026-10-17

At local HEAD `24e430f36`, the expanded seven-case unittest suite exited 1 before
the fix, with two failures: a real-shape matching `request_body` was rejected,
and a missing `request_body` was accepted through `request.body`. The existing
mismatched-body case and unrelated tests remained intact. After the one-line
schema correction, local `validate.sh` exited 0 using Homebrew Python >=3.10:
seven tests passed, lifecycle exits remained 7/7/99, and synthetic report/gate
replays retained exits 0/1. LSP was attempted on changed Python files but
basedpyright is unavailable, with installation previously declined.

Carrack used Python 3.14.7. Let:

```bash
R=/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ
T=$R/item26-reanalysis-tools-20261017-r1
N=$R/item26-b-reanalysis-20261017-r1
```

`T/matched-runner-20261017` is a separate corrected runner copy. `T/before`
contains the archived runner with the new tests, not the corrected validator.
The synthetic CLI-proof dependency is a read-only symlink to archived source.

```bash
python3 -m unittest discover -s "$T/before" -p test_contract.py
# exit 1, two failures; T/regression-before.log
bash "$T/matched-runner-20261017/validate.sh"
# exit 0; T/validate-after.log
python3 "$T/matched-runner-20261017/replay_item26.py" "$R/item26-b" "$N"
# replay exit 0; T/replay.log. The report/gate result is separately recorded as 1.
```

The replay reconstructs original sample argv from `run-matched.sh`, source paths,
run configuration, saved environment, console completion/exit lines, and server
configs. It invokes `stats.py sample-ninfer` 245 times and `sample-ours` 245 times
against original raw trial/map/log/memory/input receipts. `collector-argv.json`
records every command. `report.sh N 7` recomputes statistics and invokes
`report_gate.py --required-pairs 7`, without changed thresholds.

`N` contains 490 unique cell/side/rep keys, 14 samples per cell, all status ok and
valid. Only validation fields changed, for the 245 NInfer samples. Its
`original-hashes-{before,after}.json` cover all 3,238 original files and match;
`provenance.json` records coverage and field equality. `gate-exit.txt` is 1,
`gate.json` is FAIL with complete=true, one PASS cell and 34 FAIL cells.
`analysis.md` has all four metric medians, paired ratios, and conservative 95%
CI envelopes for every profile/input; `report.json` retains both separate CIs.

No historical item26-a/item26-b files, services, GPU code, Cargo, or Git state
were changed. Final read-only service observation: ninfer active, comfy inactive,
health HTTP 200. The original cleanup receipt remains restored=true, run_rc=1.

## Local integration of reviewed recovery

The small remote receipts and both original-hash manifests are preserved in
`../item26-reanalysis-20261017/`. Its `raw-manifest.tsv` records paths relative
to the named remote worktree, sizes, SHA-256 hashes, and excluded files.
A fresh read-only hash check matched all 3,238 originals to both manifests.
Each of the ten copied receipts matched its remote size and SHA-256 hash.
Read-only service checks returned ninfer active and HTTP 200 at port 1235's
`/health`; no inference request, service change, or GPU run was performed.

Integration reran `env PATH=/opt/homebrew/bin:$PATH bash
crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261017/validate.sh`.
It exited 0: seven tests passed, lifecycle exits were 7/7/99, and synthetic
happy/failure report+gate exits were 0/1. Explicit `python3 -m py_compile` for
`prompt_contract.py`, `test_contract.py`, and `replay_item26.py` also exited 0
with a temporary bytecode cache. `git diff --check` passed. No Cargo or GPU
validation was run; the previously recorded LSP limitation is unchanged.
