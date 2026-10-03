# Portssplit decode stack qualification, 2026-10-03

Status: quality gate PASS, memcheck and synccheck clean, racecheck NOT RUN to completion (OOM). Not promoted to default.

## Stack

Base: `MESH_SPECIALIZE_EXECUTION=stream AB_SCHEDULE=paired-fp64 NVFP4_DECODE_SCHEDULE=prmt STAGED_FP64_SCHEDULE=prefix-parallel-v2`.
Candidate adds `FP8_DECODE_SCHEDULE=a16 GDN_DECODE_SCHEDULE=ninfer ATTENTION_PROFILE=split-decode` (no reuse-input).
Control is the combined exact stream stack (`FP8_DECODE_SCHEDULE=vector16 FP8_QUANTIZE_SCHEDULE=reuse-input ATTENTION_PROFILE=staged-fp64`).
Timing from [ninfer-decode-ports-20261003.md](ninfer-decode-ports-20261003.md): 59.71/59.53 decode tok/s vs control 45.08/40.51 at 106/512 inputs.

## Scorer change

`qwen-model-score` used to reject `MESH_SPECIALIZE_EXECUTION=stream`, so the ported kernels could not be scored. It now accepts stream execution in decode mode only (`resident_model_score/stream.rs`). Each window gets a fresh session. The scorer prefills through the first scored row, then runs one-token forwards, and computes records on the host from the stream's BF16 head logits with the independent FP64 `row_logprob_topk_reference`. The report records `execution: stream` and the stream dispatch report. Control and candidate both go through this same path, so they share head rounding.

## Score (current gate, quality-gates.md)

Corpus `ninfer-ppl-1m-v1-slice12k`, 512/256 windows, 49,148 targets, decode mode, full-logit hash on. Comparator `validation/scripts/compare_scores.py --decode-only --repeat --ninfer` (Ninfer BF16-KV report from reassess-20260928). Verdict PASS.

| Row | Result | Limit |
|---|---|---|
| Mean NLL vs control, overall | -0.188% (1.62141765 -> 1.61836724) | <= +0.5% |
| Chinese / English long / English ref / code | -0.384% / -0.230% / +0.123% / -0.364% | <= +1% each |
| Targets losing > 2 nats | 0.0326% | < 0.1% |
| Mean NLL vs Ninfer BF16 (1.620777) | -0.149% | <= +0.1% |
| Full-logit determinism (portssplit vs repeat) | identical hashes | identical |
| Decode-mode scoring, a16 dispatch counters > 0 | PASS | required |

Reported only: top-1 agreement 94.70%, mean common-partition KL 0.0167, p99.9 0.821. The stream-scored control lands +0.040% above Ninfer (`cmp-ctl.json`).

## Generation

Trial g bench outputs for story-128 and pg19-512 (256 greedy tokens each) for control, portssplit and portsswiglu all have max 8-gram repeat count 1. No degeneration.

## Sanitizers

qwen-model-bench story-128, 3 output tokens, 1 repetition, GPU0 exclusive.

| Tool | Result |
|---|---|
| memcheck | exit 0, 0 errors |
| synccheck | exit 0, 0 errors |
| racecheck (32G cap) | OOM-killed after 71 s, exit 143, empty report |
| racecheck (52G cap) | OOM-killed after about 2 min, exit 143, empty report |
| racecheck (56G cap, 8-token prompt, 2 outputs), trial c | OOM-killed after 70 s, exit 143, empty report |
| trial d | invalid filter syntax (`regex:`), exit 1, not a run |
| racecheck (56G, 8 tokens, 2 outputs, `--kernel-name regex=attention_split\|fp8_a16\|gdn_recurrent_ninfer`, memcpy-async off), trial e | OOM-killed after about 70 s, exit 143, empty report |

Peak host memory does not depend on prompt length or on which kernels are instrumented, so the cost comes from racecheck tracking the whole model's device allocations (about 24 GB of weights plus arena). Racecheck on the whole model does not fit in the 62 GiB host. It needs per-kernel racecheck of the new kernels (fp8_a16_decode, gdn_recurrent_ninfer, split-decode attention) through operator checks. That has not been done.

## Hashes

xtask f6533403692f396e107eba3b52bd6adbeb43365d424d88d1eb7baf011832fafb, PTX 6e709076c75b1c07cfb1f470d0edb24b729004fefd6b38728db7f803cbc31663, artifact 74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82. The score `.bin` records are not in git. Their SHA-256 hashes are in `evidence/portssplit-qualification-20261003/score-records.sha256`.

## Gates on the scorer change

Mac 461 tests, host clippy, no-console-print, Linux-target clippy, Carrack native 746+26 tests.
