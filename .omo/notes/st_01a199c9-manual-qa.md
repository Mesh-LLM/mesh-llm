# manualQa: qualification storage feasibility

No ulw-loop plan exists: `agentToolkit.status()` returned `ULW_LOOP_PLAN_MISSING`. The caller's established evidence directory is `.omo/notes/`. This is a source-and-arithmetic feasibility check, not GPU qualification. No SSH, GPU, Cargo, git, service, or product edit was performed.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | Writer, extent, dedup, and replay provenance | Repository source data | Read `tools/xtask/src/specialize/prefill_boundary_check.rs`, `crates/mesh-specialize/src/packages/qwen3_8_27b/{schedule,decoder}.rs`, `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/{capture,compare,snapshot,execution,live}.rs`, `crates/mesh-specialize/src/kernels/prefill_boundary_check/replay.rs`, and the runner and archive receipts. | PASS: source-backed formula and limitations recorded; no runtime behavior inferred as measured. | A1, A2, A3, A4 |
| S2 | 406-row and 224-boundary inventory | CLI data | `bash -c 'source crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-qualification.sh; inventory | awk -F/ '\''{n++; count[$1]++} END {print "total=" n; for (x in count) print x "=" count[x]}'\'' | sort'` | PASS: total=406, boundary=224, eos=8, failure=20, generation=8, interleaving=4, operator=22, quality=42, sanitizer=66, stack-sanitizer=12. | A1, A2 |
| S3 | Conservative total and maximum per boundary row | CLI integer arithmetic | `python3 -` with `G=48*(3*10240*2+48*128*128*4)`, runner lengths, and the explicit `B(n,K)` formula recorded in A1; sum each KV result across lengths with multiplier 16. | PASS: 2,072,329,412,608 logical bytes total; max 59,870,097,408 bytes per row, before dedup and overhead. | A1, A3 |
| S4 | Concrete full-suite fit or non-fit at 178 GiB | Source and calculated data | Compare S3 bound against `178*2**30`, inspect automatic dedup and separate additional outputs. | FAIL / blocked: upper bound exceeds budget but is not a lower bound; actual unique chunk bytes, other outputs, compression, and current destination availability are missing. Neither fit nor non-fit is proven. A representative or full retained-byte measurement, and storage availability, are prerequisites. | A1, A3 |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| S3 | Conservative sizing | All snapshots distinct, including identical-by-contract Run/Skip | Avoid assuming dedup or compression; explicitly label resulting bound and excluded overhead. | PASS: logical upper bound makes no reuse assumption; report identifies deliberately overcounted equal bytes and excludes non-boundary storage. | A1, A3 |
| S4 | Reliable 178 GiB verdict | Treating an upper bound as proof of non-fit or guaranteed fit | Reject both claims when actual unique bytes are unknown. | PASS: note explicitly declines both unsupported claims; full-fit criterion remains blocked. | A1 |
| S5 | Replay preservation | Lossy deletion or archive-only direct replay | Keep required originals losslessly and identify absolute-path, readonly, and extraction constraints. | PASS: no deletion proposed; existing in-run dedup and archive precedent are distinguished from boundary direct replay. | A1, A3, A4 |
| S6 | Runtime / external-host qualification | GPU, SSH, and live disk measurement | Not applicable: caller explicitly excludes these surfaces from this bounded source feasibility task. | not_applicable: GPU and remote measurement were forbidden. | A1 |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | report | Source-derived arithmetic, numbers, limits, and recommendations. | `.omo/notes/qualification-storage-budget.md` |
| A2 | source | Actual row inventory and batch directory handling. | `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-qualification.sh` |
| A3 | source | Real immutable chunk persistence, byte-checked deduplication, and replay reads. | `crates/mesh-specialize/src/kernels/cuda/stream_forward/prefill_boundary_check/snapshot.rs` |
| A4 | source | Offline replay requires original snapshot paths. | `crates/mesh-specialize/src/kernels/prefill_boundary_check/replay.rs` |

Markdown LSP diagnostics were unavailable because no Markdown language server is configured; the report was read back after writing. Arithmetic and inventory were executed once. The quality archive precedent was inspected as a receipt, not independently replayed.
