# manualQa: current evidence status index

The JS eval / toolkit status interface is unavailable; the caller's established evidence directory is `.omo/notes/`. The requested script remains unapplied; A1 is the complete fallback patch. Carrack RT and `/data` are not mounted here. Successful behavioral cases use synthetic local files, not live receipts.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | Shell syntax and lint | Local CLI | `bash -n .omo/notes/st_01a19a20-status-candidate.sh`; `shellcheck .omo/notes/st_01a19a20-status-candidate.sh` | PASS, both exited zero. | A1, A2, A3 |
| S2 | Correct GDN roots and launcher report counts | Local CLI data | `python3 .omo/notes/st_01a19a20-fixtures.py` | PASS, fixtures use the specified sanitizers, timing, and producer names and check counts without completion claims. | A2, A3, A4 |
| S3 | Token observation and large QK report | Local CLI data | `python3 .omo/notes/st_01a19a20-fixtures.py` | PASS, observer fields including `scoring_completed=false` are exposed, private stream contents are not, and a >1 MiB dual report is read. | A2, A3, A4 |
| S4 | Matrix corrupt receipt and collection-only state | Local CLI data | `python3 .omo/notes/st_01a19a20-fixtures.py` | PASS, corrupt receipt blocks completed status even with PASS report; 490 valid receipts and INCOMPLETE report remain partial. | A2, A3, A4 |
| S5 | Real current filesystem | Carrack filesystem CLI | `bash .omo/notes/current-evidence-status.sh` on Carrack | FAIL / blocked: requested roots are not mounted here; parent must apply and run on Carrack. No live result is claimed. | A1, A5 |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| A01 | Strict JSON | NaN, overflow, duplicate keys | Reject invalid or non-finite JSON. | PASS | A3, A4 |
| A02 | JSON bound | Greater than 8 MiB dual report | Reject without exposing contents. | PASS | A3, A4 |
| A03 | Matrix receipts | Missing status, malformed status, slot 490 | Do not count unfinished or out-of-range slots; corrupt status prevents completed. | PASS | A3, A4 |
| A04 | Partial quality | Two of three comparisons pass | Remain partial, not global PASS. | PASS | A3, A4 |
| A05 | Forbidden surfaces | HTTP, GPU, services, SSH | Not applicable: filesystem-only CLI and these surfaces are explicitly forbidden. | not_applicable: no such interface is invoked. | A2 |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | patch | Complete fallback patch, verified byte-for-byte against candidate contents. | `.omo/notes/st_01a19a20-status.apply_patch` |
| A2 | script | 176-line candidate tested locally. | `.omo/notes/st_01a19a20-status-candidate.sh` |
| A3 | log | Final syntax, ShellCheck, and fixture results. | `.omo/notes/st_01a19a20-validation.log` |
| A4 | fixture | Synthetic CLI test scenarios. | `.omo/notes/st_01a19a20-fixtures.py` |
| A5 | report | Parent checkpoint and remote layout context. | `.omo/notes/parity-current-checkpoint-20261102.md` |

Counts are valid JSON report counts, not validation or process-completion evidence. Attention and GDN launchers lack overall exit receipts and remain partial absent separate explicit exit data. A zero wrapper exit means process completion, not independent qualification. Bash LSP was unavailable; fixture Python LSP reports annotation/type warnings. No installation was attempted.
