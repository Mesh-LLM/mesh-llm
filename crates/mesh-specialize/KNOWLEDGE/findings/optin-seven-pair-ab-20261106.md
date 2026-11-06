# Seven-pair A/B of the three FP8 opt-ins (2026-11-06)

Root `$RT/evidence/optin-seven-pair-ab-polaris-20261106-v1` (SHA256SUMS 9aeef5d3) was produced by
`.omo/notes/optin-seven-pair-ab.sh` (130a560a). The selectors were added by commits dce42e16d
(split-loop), 20d9fb0e0 (warp-query) and 3c4a33d18 (t64r64).

## Setup

| Item | Value |
|---|---|
| Bundle | gates-v4 xtask 0545d03d with PTX 0e7b9336 (the script checks both hashes) |
| Hardware | Carrack GPU0, RTX 5090, under the GPU lock; GPU0 empty before and after |
| Configuration | FP8 KV, MTP4, stream execution, chunk 2048, capacity 40960, 64 output tokens |
| Prompts | the first 2048 and all 8192 raw IDs of `pg19-8k` |
| Pairs | seven alternating off/on pairs per selector and length, in AB/BA order, with a fresh process per arm |
| Per-pair checks | prompt IDs and all 64 generated IDs must be identical between arms |

Result: 42 of 42 pairs were token-identical and 84 of 84 arm admissions passed. The service list was unchanged
and ComfyUI was inactive before and after.

## Medians of per-pair on/off time ratios (below 1 = the opt-in is faster)

| Selector | 2048 tokens | 8192 tokens |
|---|---|---|
| `MESH_SPECIALIZE_PREFILL_ATTN_SPLIT_LOOP` | prefill 1.0036 (0.9927-1.010), decode 1.0006 | prefill **0.9970** (0.9962-0.9981, 7/7 < 1), decode 0.9996 |
| `MESH_SPECIALIZE_MTP_FP8_WARP_QUERY` | decode **0.9991** (0.9985-0.9999, 7/7 < 1), prefill 1.0007 | decode **0.9985** (0.9958-0.9995, 7/7 < 1), prefill 0.9997 |
| `MESH_SPECIALIZE_FP8_PREFILL_N5120_T64R64` | prefill 0.9996 (0.9913-1.0082), decode 1.0002 | prefill 0.9994 (0.9988-1.0027), decode 1.0002 |

The unmodified prefill medians were 0.1333 s at 2048 tokens and 0.6022 s at 8192 tokens.

## Interpretation

- **Split-loop:** cuts about 1.8 ms from 8K FP8 prefill. That is roughly a quarter of the +7.8 ms
  prompt-attention producer gap previously attributed against NInfer. At 2048 tokens the result is neutral to
  slightly negative, so any policy should apply split-loop to long prompts only. The 32767-token cell, where the
  quadratic attention cost should make the gain larger, was not measured.
- **Warp-query:** decode improves by 0.09% at 2048 tokens and 0.15% at 8192 tokens, and every pair was faster.
  This matches the small share of the FP8 draft attention partial in an MTP4 round.
- **t64r64:** no gain is measurable at these lengths, so this evidence does not support promoting it.
- **Overall:** all three effects are far smaller than the remaining short-prompt NVFP4/FP8 and cold-TTFT gaps
  listed in `c2-c3-remaining-gap-inventory`. These A/B results are not a promotion. Promotion still needs the
  default-policy gates and the full C2 parity matrix.

Limitations: only FP8 MTP4 with 64 output tokens was measured. BF16, plain/MTP1, 106/512/32767-token cells and
NInfer pairing are outside this run.
