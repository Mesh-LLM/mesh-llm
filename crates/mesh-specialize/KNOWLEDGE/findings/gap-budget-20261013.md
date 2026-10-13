# Gap budget, 2026-10-13 (w64)

Status: Measurement. Build: 4ca735686 (defaults through the windowed draft FC; the only change since the w63 build is comments).
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4, SHA256 74d2c571...7d82. BF16 KV on our side.
Evidence: `KNOWLEDGE/evidence/gap-budget-20261013/`. It holds the collect.sh output (`w64-gap-20261013/`), the 32K section (`w64-run-20261013/l32k/`), and the rendered `budget.md` / `budget.json`.
NInfer side: d44ab584 op benches from `gap-budget-20261011` (warm pass), whole-model numbers from `combined-sweep-20261010` and the w56 matched run.

## Commands

- `STAGES=ours PROMPTS="pg19-512 wiki-2k pg19-8k" NSYS=off bash collect.sh w64-gap-20261013`
- 32K: `qwen-model-bench --tokens @wiki-32k.txt` (32767 tokens, SHA256 884a25c2..., from the w56 matched inputs). It ran MTP4 OUT=256, plain OUT=64, and verify/decode stream profiles.
- `python3 budget.py --trial <ours + gap-budget-20261011/ninfer> --ninfer-pass warm`

## Full-request view

| Phase | 512 | 2K | 8K | 32K |
| --- | --- | --- | --- | --- |
| Target prefill, ours | 44.8 ms | 163.7 ms | 736.8 ms | 4052 ms |
| Target prefill, NInfer MTP0 (w56) | 48.3 | 135.1 | 568.8 | 3038 |
| Target prefill, NInfer fastest MTP4 (w56) | 51.1 | 140.0 | 573.2 | 2792 |
| Draft prefill, ours (w63, w64) | 19.2 | 74.9 | 299.4 | 1271 |
| MTP4 round, ours | 18.73 ms | 18.91 | 20.08 | 22.46 |
| MTP4 round, NInfer fastest (FP8 KV) | 16.04 | — | — | — |

NInfer's MTP4 target prefill is within 5 ms of its MTP0 prefill at 2K and 8K, and faster at 32K (FP8 KV), so its draft-cache prefill costs almost nothing. Ours costs 75 ms at 2K, 299 ms at 8K and 1271 ms at 32K. That makes draft prefill the largest full-request gap at 2K and above, ahead of target prefill (+29 / +168 / about +1000 ms) and round cost (65–95 rounds at about 2.5–6 ms each).

## MTP4 round split (ms per round, ours)

| Prompt | Round | Verify | Draft | Teacher | Fold |
| --- | --- | --- | --- | --- | --- |
| pg19-512 | 18.73 | 14.69 | 2.05 | 1.88 | 0.11 |
| wiki-2k | 18.91 | 15.13 | 2.07 | 1.62 | 0.09 |
| pg19-8k | 20.08 | 15.73 | 2.13 | 2.06 | 0.15 |
| wiki-32k | 22.46 | 17.40 | 2.72 | 2.25 | 0.08 |

The teacher forward covers 1 to 5 accepted rows, and runs rows 2..4 one at a time with T1 kernels. That costs about as much as three draft steps. 7472e5538 adds a one-pass candidate behind `MESH_SPECIALIZE_MTP_TEACHER_ROWS=batched`.

## Kernel classes (budget.md)

- Plain decode: 13.60 vs 13.02 ms per token. FP8 linear+add accounts for +0.40 ms, GDN input projection for +0.12 ms, and 0.30 ms is unattributed.
- 5-row verify (eager): FP8 small-T projections are +1.1 ms. This class includes our FP8 MLP projections, which NInfer's benches don't split out.
- Prefill FP8 A8 projections: +5.0 ms at 512, +22.0 ms at 2K, +91.3 ms at 8K. This is the largest attributed target-prefill row. RMSNorm adds +4.2 ms at 8K. Attention core is 118.7 ms at 8K, with no NInfer bench to compare against.

## Gaps in this measurement

- The 32K chunked prefill profile failed: `CUDA launch profile exceeded the 8192-launch limit` (`l32k/chunkprof-32k.json`). That's a profiler cap, not a runtime failure. 32K target prefill has a timed total but no kernel attribution.
- Each cell is one or two samples. These numbers rank work; they are not the paired seven-repetition proof.
- NInfer has no per-phase MTP split, because its round bench fails.

## Next

1. A/B the batched teacher (w66).
2. Find out how NInfer prefills the draft cache almost for free, then port that mechanism. That's the largest row.
3. Then the FP8 A8 prefill projections.
