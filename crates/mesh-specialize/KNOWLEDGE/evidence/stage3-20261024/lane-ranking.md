# Stage-3 lane ranking from the Phase 0 attribution (2026-10-24)

Threshold: >= ~15 ms of 32K prefill, or >= 1% of round time (about 0.17 ms/round).

| Lane | Flag | Target gap (32K FP8) | Status |
|---|---|---|---|
| R2 | KV_FP8_PROMPT_MMA_V3 | prompt attention main +95 ms, merge +4 | running (artistry) |
| R3 | ATTN_PREP_FUSED | attention prep about +55 ms (gate, Q/K prepare, KV encode) | committed 9d9709511, reviewed |
| R1 | PREFILL_SMALL_KERNELS (rerouted) | FP8 quantize +33, GDN Q/K norm about +40 | committed cdf833492, reviewed |
| R5 | GDN_PREFILL_FUSED | GDN Q/K norm folded into prepare (about 20-30 ms; overlaps R1) | committed a6f04909f, reviewed |
| R7 | PREFILL_RESIDUAL_NORM | residual/embedding norms about +24 ms | running |
| R4 | FP8_GEMM_TAIL | FP8 pair tail (family gap +27 incl. quantize) | committed f1946b37d, reviewed |
| R6a | KV_FP8_VERIFY_V2 | target verify attention +1.15 ms/round at 32K (+0.5 at 8K) | running (artistry) |
| R6d | MTP_DRAFT_FP8_KV | draft-layer attention +0.61 ms/round at 32K | running |
| R6b | NVFP4_VERIFY_DOWN_V2 | NVFP4 verify down +0.45..0.51 ms/round | running |
| R6c | GDN_VERIFY_V2 | GDN verify +0.26 (8K) / +0.13 (32K) ms/round | running |

Not laned (below threshold or already ahead): norms in rounds (+0.06..0.12 ms/round), launch gap at 32K (+0.22 ms/round,
revisit after R6a/R6d cut launches), NVFP4 MLP prefill (we are 15-20 ms faster), FP8 GEMM aggregate (about equal),
GDN recurrence and conv (equal or faster), BF16 prompt attention main kernel (+66 ms at 32K BF16; BF16 is not in the
DONE cells, recorded as a next step).
