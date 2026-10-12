# Four-stage TMA FP8 prefill (negative)

Status: Negative. The `MESH_SPECIALIZE_FP8_PREFILL_STAGES=4` switch stays opt-in and the default stays at 3 stages.
Commit: 24c286647 (kernel `fp8_a8_prefill_tma_mxf8_s4`, 99,392 B dynamic shared).
GPU: RTX 5090 (Carrack GPU0), SM120a.
Evidence: `KNOWLEDGE/evidence/fp8-prefill-stages-20261012/` (w25 run, `w25.sh`).

| Cell | 3 stages (default) | 4 stages | Tokens |
| --- | --- | --- | --- |
| Prefill pg19-512 | 10,799 tok/s | 10,742 (-0.5%) | e5ae2afa, identical |
| Prefill story-128 | 3,808 | 3,809 | 83ec6843, identical |
| Chunked wiki-2k | ~12,115 | ~12,060 (-0.4%) | f5bed0c4, identical |
| Chunked pg19-8k | ~10,732 | ~10,692 (-0.4%) | 81a4a05a, identical |

Rule: the extra stage cuts occupancy more than deeper prefetch helps. The 2K/8K FP8 A8 gap is not caused by pipeline depth.

## Recheck after the CTA-shared TMA fix (w53)

Evidence: `KNOWLEDGE/evidence/tma-recheck-20261012/`. Pair off as control: pg19-512 11,180 (3 stages) vs 11,140 (4 stages); story-128 3,868 vs 3,880. Default (3 stages + pair) 11,437 / 3,970. Still negative; tokens identical.
