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

Live process isolation, CUDA startup, long-context throughput, service recovery,
and the full matrix remain unrun. See AUDIT.md for methodological limits.
