# manualQa: slim the 2026-10-25 state-byte outputs (st_01a18e9b)

The ulw `currentAttemptDir` was undefined (no plan), so artifacts are stored in this caller evidence dir.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | (1) identify payload type; summary exists alongside | Carrack shell (ssh) | `find <dir> -path '*-bytes' -prune -o -type f`, `xxd` header, `python3` walk of case-0000.json | PASS | A1, A3 |
| S2 | (1) committed evidence does not re-read raw bytes | local git | `git grep -n -E '(head-long\|head-edges\|...)' -- crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025`; `grep -rn state-bytes tools/xtask/src` | PASS | A2 |
| S3 | (2) removed-manifest.txt + kept.sha256 written before deletion | Carrack systemd unit `slim-dumps-20261030` | `systemd-run --user --unit=slim-dumps-20261030 bash tmp/slim-dumps-20261030.sh` (script = A4) | PASS | A1, A3, A4 |
| S4 | (3) only payloads deleted; kept files intact | Carrack shell | `sha256sum -c --quiet <dir>/kept.sha256` gives 0 failures in all 18 dirs; `find -path '*-bytes/.tmp*'` finds 0 files left | PASS | A3 |
| S5 | (4) receipt with df before/after, per-dir freed, skips | Carrack file | `cat RT/tmp/cleanup-receipt-slim-20261030.txt` | PASS | A1 |
| S6 | deliverable notes | local file | `.omo/notes/slim-dumps.md` | PASS | A5 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
|---|---|---|---|---|---|
| X1 | do not touch files newer than 2026-10-28 | time-cutoff guard | the script skips any dir with a newer file; the pre-scan found 0 such files in every candidate | PASS | A1, A4 |
| X2 | do not touch the live parity-* units | concurrent live work | unit scripts (pdl2, san4/san5, splitk3) reference none of the candidate dirs; the units are still running afterwards | PASS | A3 |
| X3 | evidence stays verifiable | hash integrity gate | delete only if each payload sha256 equals its case-*.json record; mismatched=0 in all dirs. 12288 (full-state) and 6144 (fold-state) payloads had no JSON record and are proven only by the manifest | PASS (caveat noted) | A1 |
| X4 | skip bytes used as re-verification inputs | input-vs-output reuse | verify-fusion-quality `*.scores.bin` (compare_scores.py inputs) skipped and kept whole (75M) | PASS | A1, A3 |
| X5 | never delete json/log/md/txt/sha256/py/sh | over-broad glob | the deletion glob is restricted to `case-NNNN-bytes/.tmp*`; all kept checksums verify | PASS | A3, A4 |
| X6 | protected paths (/data/ai, helper-*, inputs) | out-of-scope path | not in the DIRS list; helper-* (25) and inputs (294 entries) still present | PASS | A3, A4 |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | receipt | combined receipt: df before/after, per-dir freed and hash check, skips | .omo/evidence/slim-dumps-20261030/cleanup-receipt-slim-20261030.txt (Carrack: RT/tmp/cleanup-receipt-slim-20261030.txt) |
| A2 | grep output | committed KNOWLEDGE references to the dirs (output only) | .omo/evidence/slim-dumps-20261030/git-grep-refs.txt |
| A3 | verification log | post-run kept.sha256 check, payload_left, manifest sample, parity units, untouched dirs | .omo/evidence/slim-dumps-20261030/post-verify.txt |
| A4 | script | the exact script that ran | .omo/evidence/slim-dumps-20261030/slim-dumps-20261030.sh |
| A5 | notes | summary for the parent | .omo/notes/slim-dumps.md |
