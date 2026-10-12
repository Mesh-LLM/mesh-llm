# Paired TMA FP8 prefill projections (2026-10-12)

Status: Default since b39502679 (switch added in 4c140ab18). `MESH_SPECIALIZE_FP8_PREFILL_PAIR=off` restores separate launches.

Model/recipe: Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0, SM120a), BF16 KV, TMA FP8 A8 t64r128 mxf8, 3 stages.

Change: projections sharing one quantized input (GDN qkv+z, attention k+v) run in one
`fp8_a8_prefill_tma_mxf8_pair` launch. Blocks below `ceil(m/64)*n0/128` use matrix 0, the rest
matrix 1. Per-matrix arithmetic is unchanged, so output is bit-identical. NInfer does the same with
segmented outputs (`LinearBf16SegmentedOutput`).

| Cell | Separate | Paired | Tokens |
| --- | --- | --- | --- |
| Prefill pg19-512 | 10,807 | 11,043 (+2.2%) | e5ae2afa both |
| Prefill story-128 | 3,806 | 3,909 (+2.7%) | 83ec6843 both |
| Chunked wiki-2k | 12,116 | 12,271 (+1.3%) | f5bed0c4 both |
| Chunked pg19-8k | 10,735 | 10,853 (+1.1%) | 81a4a05a both |

Evidence: KNOWLEDGE/evidence/fp8-prefill-pair-20261012/ (w26.sh, w26-fpair-20261012, w26-chunk-20261012).

Rule: shared-input projections should launch together; small k/v matrices fill waves poorly alone.
Not yet done: q|gate+k+v as one three-way launch.
