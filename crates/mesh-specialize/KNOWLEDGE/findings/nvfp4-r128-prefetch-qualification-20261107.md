# NVFP4 r128 fragment prefetch: seven-pair A/B and sanitizers (2026-11-07)

Candidate: opt-in `MESH_SPECIALIZE_NVFP4_SMALL_R128_PREFETCH`, entry `nvfp4_a4_linear_add_prefill_t32ldm_r128_pf`. The
source is the uncommitted patch `.omo/notes/nvfp4-r128-fragment-prefetch.apply_patch`; it is not in this tree. Bundle
`prefetch-gates-v1` (xtask `f6feaed5`, PTX `c0ec3464`), Carrack GPU0 RTX 5090, under the GPU lock.

## A/B

Root `$RT/evidence/prefetch-seven-pair-ab-galaxy-20261107-v1` (5165 s, SHA256SUMS verified). Seven alternating
off/on pairs, MTP4, 64 output tokens, `pg19-8k` prefixes. 84 of 84 arms admitted, 42 of 42 pairs token-identical,
services unchanged, comfyui-mcp inactive before and after.

Median per-pair on/off prefill ratio (below 1 is faster):

| KV | 106 tokens | 192 tokens | 512 tokens (route control) |
|---|---|---|---|
| BF16 | 0.9992, 7/7 below 1 | 0.9991, 7/7 | 1.0000, 5/7 |
| FP8 | 0.9995, 5/7 | 0.9985, 6/7 | 1.0000, 3/7 |

Decode and draft prefill were neutral (0.998-1.002). The off-arm prefill medians were 18.5 ms at 106 tokens, 24.8-24.9
ms at 192 and 39.4-39.8 ms at 512, so the gain is about 15-37 us.

## Sanitizers

Root `$RT/evidence/prefetch-sanitizers-galaxy-20261107-v2` (2549 s, SHA256SUMS verified). memcheck, synccheck and
racecheck, filtered to the `_pf` entry, at 32, 64 and 106 rows for both KV dtypes: all 18 runs clean (0 errors, 0
hazards). Coverage dumps show 112 `_pf` launches at 32 and 106 rows. At 64 rows there are 0, which is correct
routing: 33..64 rows take `t64ldm_r128`, and the patch adds only a t32 `_pf` entry. The script's `fail=1` comes only
from its own 64-row coverage requirement, which was wrong.

The first attempt (`-v1`, retained) never reached the GPU. It passed `--capacity` before `--output`, but
`qwen-model-bench` accepts `--capacity` only as the trailing option (`tools/xtask/src/specialize/model_bench.rs:15-16`).

## Conclusion

Token-identical and sanitizer-clean wherever it runs, with a small, consistent short-prompt prefill gain. The gain is
far smaller than the measured 1.060x gap to NInfer at 106 tokens, so it remains opt-in and is not a C2 fix on its own.
