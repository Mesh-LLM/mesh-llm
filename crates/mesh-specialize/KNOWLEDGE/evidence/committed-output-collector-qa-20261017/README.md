# Repaired diagnostic collector archive QA

The repaired collector passed the bounded real-archive replay on 2026-10-17.
This directory is a lean evidence selection, not a new benchmark or a complete
copy of either QA archive. `REPORT.md` is the unchanged successful remote report.

| Check | Recorded result |
| --- | --- |
| Ours instrumented receipts | 52/52 admitted |
| NInfer measured trials | 245/245 admitted; 245 warmups excluded |
| Independent normalized and raw checks | 297/297 |
| Uninstrumented controls | 52/52 rejected, empty stdout |
| Intentional output=1 probes | 2/2 rejected, empty stdout |
| Malformed task-owned copies | 10/10 rejected, empty stdout |
| Copied collector unit tests | 31 PASS on remote Python 3.14.7 |
| Original source archives | 3391 hashes unchanged in recorded before/after manifests |
| Previous failed QA | 1461 files unchanged in recorded before/after manifests |

Coverage includes plain/MTP1/MTP4, graph/eager, tails 2..6 and 256, eight
8192-token prompts with max_rows 2048, four pending-EOS singleton receipts,
four short-EOS receipts, and two MTP4 FP8 receipts. Graph modes split 26 on,
26 off. Singleton rates are null and ineligible. NInfer includes seven profiles,
35 measured sets each. See `coverage.json`, `raw-audit.json`, and `sse-audit.json`.

## Provenance and selection

`archive-references.json` names the exact local and remote roots and the large
source before/after manifests by path, SHA-256, and byte count. Their equality
and cardinalities were checked during integration. Those manifests are not
duplicated here. The original successful and failed QA trees remain untouched.

`successful-inventory.tsv` and `failed-inventory.tsv` enumerate every actual file
in those trees with SHA-256, size, relative path, disposition, and rationale.
The successful tree has 1453 files: the 1452 covered by `raw-manifest.json` plus
that manifest itself. The failed tree has 1461 files. `raw-manifest.json` is
retained unchanged. Inventory hashes and sizes were computed from actual local
files, not inferred from the manifests. `SHA256SUMS` binds this selection.

`cli/*.json` retains exact argv, rc, stdout, stderr, and input hashes for selected
plain/MTP1/MTP4, EOS, FP8, graph/eager, 8K, and NInfer successes, all ten negative
mutations, one control, both output=1 probes, help, version, and remote tests.
Empty stdout/stderr are explicit JSON strings, not hundreds of empty files.
Referenced expectations are retained under `expect/`, with the small mutated
warmup expectation under `mutations/`; `bindings-selected.json`
retains the corresponding plan/prompt and startup/measured/warmup provenance.
The full 2.3 MB binding file and all raw model/output/request dumps are excluded.
Excluded files remain individually discoverable by inventory hash and path.

The parent supplied independent verification of the 1452-file raw manifest,
297 normalized results, 52 controls, and two invalid probes. The parent also
reported APPROVE in session `ses_eb6f42a3cffekY9htoIFScOM4U`, limited to the
admission-repair delta. This is an attributed session reference, not a fabricated
review receipt or approval of performance or cross-engine qualification.

## Reproduction and local validation

`replay.py` and `audit.py` are byte-preserving copies of the original QA tools.
They do not import collector validation logic. To reproduce the recorded full
run, use a fresh owned directory and the original archive paths on the original
host, with a copy of the sibling collector placed at `NEW/collector`:

```bash
python3 -B NEW/replay.py NEW > NEW/replay.stdout 2> NEW/replay.stderr
python3 -B NEW/audit.py NEW > NEW/audit.stdout 2> NEW/audit.stderr
```

The replay hardcodes the original source paths and performs read-only health
and systemctl queries. It verifies model/PTX hashes and writes only under NEW.
Do not point it at either preserved QA tree or this evidence directory.
The lean selection alone is insufficient for a full replay: raw source receipts,
model/PTX files, and the original host tools are intentionally not copied.
Local integration reruns only the existing 31 tests and explicit compilation;
exact commands and captured output are in `local-validation.json`. No SSH, GPU,
Cargo, service queries, or benchmark ran during integration.

`replay.py` remains 231 pure LOC, in the warning band; future coverage should
go in a separate audit. `audit.py` remains 75 pure LOC. Neither was expanded.
No Python LSP/type-checker pass or Python 3.10 execution is claimed. Local
validation uses Homebrew Python 3.15.0; remote version is recorded separately.

## Limits

Diagnostic-only. Supplied and corroborated NInfer request association is not a
proved trial/server join, token-ID identity, or source-to-binary identity.
Ours permits queued maintenance after host commit; NInfer uses synchronized tail
completion. `cross_engine_qualified` remains false. TTFT, full-request metrics,
and warmup qualification remain OPEN. This record makes no speed, gain, parity,
equivalence, or historical four-metric gate claim. No formula or gate changed.
