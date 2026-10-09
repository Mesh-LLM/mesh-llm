# NInfer reference bench and op-level table (2026-10-09)

NInfer d44ab584, RTX 5090 GPU0 on Carrack, artifact
`/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer`.

## Whole model

The whole-model reference is the 2026-10-04 rebaseline
(`evidence/ninfer-d44ab584-rebase-20261004/run-ninfer-rebase.sh`). It runs
`ninfer-serve` on the same text prompts as our plan (story 106 tokens, pg19
512, wiki 2048, pg19 8192, wiki 32767), 256 greedy output tokens, prefill
chunk 2048. Reuse that script for the final comparison.

| Prompt | Prefill tok/s | MTP0 BF16 decode | MTP4 FP8 decode | MTP4 acceptance | tok/round | ms/round |
|---|---:|---:|---:|---:|---:|---:|
| story 106 | 3455-3556 | 76.9 | 150.0 | 149/419 = 0.36 | 2.42 | 16.04 |
| pg19 512 | 10588 | 76.8 | 195.9 | 174/323 = 0.54 | 3.16 | 16.08 |
| wiki 2K | 15218 | 76.4 | 223.1 | 184/279 = 0.66 | 3.66 | 16.33 |
| pg19 8K | 14421 | 74.9 | 184.4 | 170/337 = 0.50 | 3.01 | 16.27 |
| wiki 32K | 10790 | 69.8 | 235.6 | 191/255 = 0.75 | 4.00 | 16.91 |

Acceptance per draft position, pg19 512: `[70, 49, 32, 23]`; story:
`[74, 41, 25, 9]`.

Our acceptance on the same prompts is 0.55 (pg19 512) and 0.37 (story), so
the MTP gap is not acceptance. It is the cost of a round: NInfer spends about
16.1 ms per round (5-row verify plus 4 drafts, FP8 KV), about one plain decode
step plus 3 ms. Ours spends about 35 ms (verify 28, draft 3.7, teacher 3.6).

`ninfer_qwen3_5_mtp_round_bench` exited 1 in graph and eager mode with
"benchmark did not stay on the native MTP proposal/verify path", so there is
no isolated round number; the request-log figures above stand in for it.

## Op level

Script: `evidence/ninfer-reference-bench-20261009/run-ninfer-opbench.sh`,
logs and CSVs in `opbench/`. Median microseconds. Linear benches flush L2;
the projection and gating benches run warm in a CUDA graph, so their
logical bandwidth can exceed HBM.

| Op (our shape) | T=1 | T=2 | T=5 | T=8 | T=106 | T=128 | T=512 | T=2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NVFP4 SwiGLU N34816 K5120, A16 | 65.2 | 65.5 | 65.2 | 65.2 | | | | |
| NVFP4 SwiGLU, A4 | 63.5 | 65.5 | 67.6 | 67.3 | 77.5 | 75.8 | 167.9 | 544.4 |
| NVFP4 linear_add N5120 K17408, A16 | 36.5 | 34.8 | 38.9 | 61.4 | | | | |
| NVFP4 linear_add, A4 | 38.6 | 38.6 | 45.0 | 46.8 | 52.9 | 53.2 | 106.2 | 304.8 |
| FP8 linear_add N5120 K6144, A16 | 22.5 | 22.5 | 24.3 | 24.6 | | | | |
| FP8 linear_add, A8 | 26.3 | | | 26.6 | 34.5 | 34.8 | 53.2 | 198.3 |
| GDN input proj FP8 (warm graph) | 15.9 | 24.1 | 28.3 | 28.2 | 46.7 | 46.4 | 129.2 | 444.5 |
| Attn input proj FP8 (warm graph) | 15.7 | 24.1 | 26.2 | 26.2 | 43.4 | 43.1 | 110.6 | 395.2 |
| GDN gating proj, parent norm, graph | 3.6 | 3.6 | 5.7 | 5.7 | | | | |
| FP8 full LM head + top-16 (columns) | 769.8 | 770.0 | 770.0 | 774.1 | | | | |
| RMSNorm D5120 | 4.1 | | | | 4.1 | 4.1 | | 16.4 |

## What the table says about our gaps

- Verify head: NInfer's target verification normalises all columns once,
  runs one batched FP8 head projection and one argmax
  (`execution/text.cpp` `target_verify_batch`). A five-column full head costs
  about 0.77 ms. We launch `fp8_a16_head_mma` once per row, 3.77 ms for five
  rows. `linear_topk` is only used for the draft proposal head.
- Decode weight kernels are flat from T=1 to T=8 in NInfer (SwiGLU 65 us,
  linear_add 35-39 us), so a 5-row verify costs about the same as an M=1 step.
- Prefill A4 SwiGLU at T=512 is 168 us per layer in NInfer.
