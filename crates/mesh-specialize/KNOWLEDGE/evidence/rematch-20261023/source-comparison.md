# Prefill source comparison, ours vs NInfer 64d10fbf (read-only, 2026-10-23)

Code reading only, no GPU runs. Shares of the gap come from `attribute.py` on the profile, not from this note.

## Matches (not gap candidates)

- BF16 prompt attention: both use Tiled64 (64x64x256, 128 threads, single `cp.async` buffer, causal full-tile
  specialization, no KV split). Ours `kernels/nvptx/attention_prompt_tiled.rs:9-18,224-235`; NInfer
  `dense/causal_cache/bf16/plan.cpp:19-30`.
- GQA mapping 24 query heads to 4 KV heads on both sides.
- A8 activation quantize is a separate launch on both sides (NInfer `ops/linear/projection/fp8/fp8_launch.cuh:33-53`).
- NVFP4 MLP boundaries: quantize, then fused gate/up+SiLU, then fused down+residual on both sides.
- GDN chunked recurrence: same 16-row chunks, 64-wide value tile, 61,952 B smem, two launches.

## Differences (candidates, ranked by expected size)

1. FP8-KV prompt attention. NInfer: 128 query rows x 64 keys, 4 warps, FP8 QK on cached K codes,
   adaptive split 1-8 chosen by padded waves (`causal_cache/fp8/plan.cpp:23-45,76-87`,
   `kernels/causal/mxfp8_tiled_mma.cuh:74-105,176-240,290-298`). Ours: default decodes the visible prefix
   to BF16 scratch and runs Tiled64 (`src/kernels/cuda/stream_forward/kv_fp8.rs:1-16`); the PROMPT_MMA kernel
   uses 128 rows with 8 warps and its selector picks one split for 2048 rows on 170 SMs
   (`src/kernels/kv_fp8_prompt_mma.rs:63-74`).
2. A8 projection split-K on underfilled tails. NInfer selects split-K for the final partial wave
   (`projection/fp8/shapes/n34816_k5120.cu:37-50`, `n5120_k6144.cu:32-46`); ours has split-K but off by default
   (`src/kernels/cuda/stream_forward/fp8_prefill_tma.rs:21-24`). A8 TMA: NInfer has a producer warp; ours
   issues TMA from thread 0 (`kernels/nvptx/fp8_a8_prefill_tma.rs:1-16`).
3. NVFP4 A4 TMA producer/consumer split. NInfer: 128 producer threads plus 8 consumer warps (384 threads),
   3 stages, `setmaxnreg` (`ops/linear/kernels/nvfp4/nvfp4_schedule.cuh:132-160`). Ours: 256 threads,
   thread 0 issues TMA, all threads consume (`kernels/nvptx/nvfp4_a4_swiglu_tma.rs:407-455`,
   `nvfp4_a4_linear_add_tma.rs:295-305`).
4. A4 token-tile routes. NInfer has 32/64/96/128 token tiles below its 256 TMA route
   (`swiglu/nvfp4/shapes/n34816_k5120/a4.cu:18-24,48-60`); ours always uses 256
   (`src/kernels/cuda/stream_forward/nvfp4_swiglu_tma.rs:45-52`).
5. RMSNorm width-specific routes with weight prefetch (`ops/normalization/rmsnorm/dispatch.cpp:10-30`);
   our norm+FP8 quantize fusion exists but is off by default (`src/kernels/cuda/stream_forward/fused_norm_fp8.rs`).
6. Any FP8 down projection taking the unfused `residual_add_bf16` fallback (`stream_forward/layers.rs:528-577`).
7. KV layout: NInfer per-head contiguous rows, ours token-major `[capacity,4,256]`. Low confidence.
