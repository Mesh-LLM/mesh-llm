# FP8 SwiGLU prefill: Bulk TMA vs cp.async, request A/B (2026-10-29)

Carrack GPU0 RTX 5090, bundle head-bundle-a5e57a21db, default stack, 2 output
tokens (prefill-dominated), pg19-8k at 8192 and its first 2048 tokens, 7
alternating pairs per cell, `MESH_SPECIALIZE_FP8_SWIGLU_TMA=off` vs `bulk`.
Script RT/inputs/prefill-cand-ab.sh; evidence
/data/parity4-evidence-20261025/fp8-swiglu-bulk-prefill-ab-20261029.

| KV | Prompt | Pairs | off prefill ms (median) | bulk/off median | range |
|---|---|---|---|---|---|
| bf16 | 2048 | 7 | 133.2 | 0.9707 | 0.9685-0.9760 |
| bf16 | 8192 | 7 | 608.9 | 0.9749 | 0.9724-0.9764 |
| fp8 | 2048 | 7 | 136.1 | 0.9731 | 0.9715-0.9776 |
| fp8 | 8192 | 7 | 612.4 | 0.9751 | 0.9742-0.9762 |

Generated token IDs equal off vs bulk in every pair (identity files all true).
Bulk was previously qualified (findings/prefill-lanes-qualification-20261023.md):
operator rows 193/512/2048 bit-exact, NLL +0.000%, identity cells matched.
