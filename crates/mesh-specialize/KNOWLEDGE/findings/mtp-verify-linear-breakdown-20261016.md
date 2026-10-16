MTP4 verify linear/MLP breakdown

Evidence: nsys captures in `KNOWLEDGE/evidence/verify-attn-share-20261015/`, Carrack V, run `verify-attn-share-a`.

The verify linear/MLP bucket is 12.744 ms/round at 8K and 12.739 ms/round at 32K. These totals exclude `mlp_silu_product` (+0.055 ms); inclusive totals are 12.799/12.794 ms. The leading work uses multi-row kernels, not M1 loops. Per-launch verify/T1 decode ratios are approximately 1.00 for SwiGLU, 1.0 GDN pair, 0.99 FP8 MLP pair, 0.79 K/V pair, 1.155 NVFP4 down (largest), 0.92 FP8 out, 0.98 FP8 down, 1.005 head, 0.97 Q+gate, and 1.17 SiLU. Near rows=1, weight-bandwidth-bound execution is expected.

Top 32K kernels per round:

| Kernel | us/round | launches × us/launch | Share |
| --- | ---: | ---: | ---: |
| `nvfp4_swiglu_small_t_w8s2_ninfer_silu` | 3681 | 56 × 65.7 | 28.9% |
| `fp8_a16_small_t_w16s1_pair` | 3637 | 72 × 50.5 | 28.6% |
| NVFP4 MLP down (`nvfp4_a16_small_t_w4s2`) | 2248 | 56 × 40.1 | 17.6% |
| `fp8_a16_small_t_w8s2` | 1777 | 72 × 24.7 | — |
| `fp8_a16_head_mma_rows` | 758 | 1 launch | — |
| `fp8_a16_small_t_w16s1` | 638 | — | — |

Candidate 1: fuse a residual epilogue into the NVFP4 verify down kernel and use the exact T5 schedule from NInfer d44ab584 (`src/ops/linear_add/nvfp4/nvfp4_linear_add_small_t.cu:19-30,49-57`; T1 36.5 to T5 38.9 us). The current implementation is `kernels/nvptx/a16_verify/nvfp4.rs:260`, scheduled in `host/stream_forward/verify_schedule.rs:461-496`; residual addition remains separate at `stream_forward/layers.rs:513-514`, with BF16 output and an FP32 diagnostic plane. Estimated gain: 0.15–0.16 ms/round (~0.8%/0.7% of graph-on MTP4 decode); optimistic ceiling 0.38 ms.

Candidate 2: fuse FP8 MLP gate/up and activation. Estimated gain: 0.10–0.14 ms (~0.5–0.8%). The staged `fp8_mlp_verify_fused` rereads weights per token.

Decision: P3 is not implemented. Both candidates are below the ~1% threshold; reopen if larger verify gaps appear.
