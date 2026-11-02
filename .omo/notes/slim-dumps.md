# Slim of the 2026-10-25 state-byte outputs (Carrack, 2026-10-30)

User-approved. RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025.

## Result

- Freed 118.6 GiB (124410856K). `df -h /home` showed 121G available before and 235G after.
- 18 dirs were slimmed. Before deleting anything, each dir got `removed-manifest.txt` (one line per payload: sha256, size and absolute path) and `kept.sha256` (sha256sum of every kept file, manifest included).
- After deletion, `sha256sum -c kept.sha256` reports 0 failures in all 18 dirs, and 0 payload files remain.
- Receipt: `RT/tmp/cleanup-receipt-slim-20261030.txt`. Local copy: `.omo/evidence/slim-dumps-20261030/`.
- Script: `.omo/notes/slim-dumps-20261030.sh`. It ran on Carrack as the transient unit `slim-dumps-20261030`, which finished with Result=success and exit 0.

## What was removed

The only files removed are `**/case-NNNN-bytes/.tmp*`: mode 0400 raw f32/bf16 state snapshots written by `xtask specialize qwen-prefill-boundary-check`. The case-*-bytes dirs contained nothing else.

No json, log, txt or sha256 file was touched. `case-*.json` and `summary.json`, the logs, `inputs.sha256`, `binary.sha256`, and `containers-*.txt` / `services-*.txt` / `state-before.txt` were all kept.

A dir was deleted only if every payload's sha256 equalled the `sha256` recorded for that path in its `case-*.json`. For 16 dirs every payload was recorded there (matched = all, mismatched = 0).

**Caveat for `verify-full-state` and `verify-fold-state`:** only 2380 payloads in each dir had a per-path JSON record, and all of those matched. The other 12288 (14.3 GB) and 6144 (7.1 GB) files were not named in the case JSON. Those files are now proven only by `removed-manifest.txt`, not by the case JSON. Both runs failed on purpose ("prefill boundary qualification failed; retained case receipts"), and the failure receipts (case JSON, summary, log) are kept.

| dir | payload files | freed |
|---|---|---|
| head-long | 6974 | 32.9 GiB |
| verify-full-state | 14668 | 16.0 GiB |
| verify-fold-state | 8524 | 9.3 GiB |
| head-edges | 6364 | 9.2 GiB |
| head-safety | 4710 | 5.4 GiB |
| head-eos | 3950 | 4.5 GiB |
| verify-fused-gdn-long-on / verify-long-round36 / verify-original256-margin / verify-original256-both-margin | 2390 each | 4.7 GiB each |
| default-proof | 3552 | 4.0 GiB |
| smoke | 2766 | 3.1 GiB |
| head-divergence / -baseline-verify / -eager, verify-fused-gdn-on, verify-same-state | 2380 each | 2.7 GiB each |
| failure-smoke | 1596 | 1.9 GiB |

## Why the bytes were safe to drop

- The committed run scripts (`run-head-long.sh`, `run-head-edges.sh`, `run-eos-check.sh`, `run-head-safety.sh`, `run-default-proof.sh`, `run-smoke.sh`, `run-failures.sh`, `run-verify-diagnostic.sh`, `run-gdn-fusion-diagnostic.sh`) only write these dirs through `--output`.
- Their post-checks read `summary.json` or `case-0000.json` with jq.
- No committed script or xtask code reads `case-*-bytes` back as input: `git grep` finds only `prefill_boundary_check.rs`, which creates the sidecar dir.
- The active units (parity-pdl2, parity-splitk3, parity-san4/san5) and their `inputs/*.sh` scripts do not reference any of these dirs.
- No candidate file was newer than 2026-10-28.

## Skipped

- `verify-fusion-quality` (75M): it has no case-*-bytes payload. Its `*.scores.bin` files are inputs to `validation/scripts/compare_scores.py` in `run-verify-fusion-quality.sh`, so it was kept whole.
- Not touched, as instructed: /data/ai, `RT/helper-*`, `RT/inputs`, the head-bundle/head-equiv dirs (10-26 and later), and every working file of the parity-* units.

## Not done

`run-head-long.sh` and the other run scripts still say "Full active-byte snapshots are durable". A re-run regenerates the bytes. If anyone ever needs the removed bytes themselves, they have to re-run the scripts; the manifests prove what existed but cannot restore it.
