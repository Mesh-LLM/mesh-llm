# FP8 prefill GEMM final-wave split-K (2026-10-24)

Status: implemented, opt-in, **GPU NOT RUN**. Class CHANGED (FP32 partial-sum order only).

## Switch

`MESH_SPECIALIZE_FP8_GEMM_TAIL=off|on`, default `off`, read once; invalid values fail startup.
Off leaves every launch, argument, kernel name, grid and order unchanged.

## NInfer reference (2c94555b)

- `src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh:24-49` `Fp8TmaSplitKPlan` and `fp8_tma_split_k_plan`: the split decision.
  `tail = tiles % kSplitWaveCtas`; split only when `tail != 0 && tail <= wave/2`; `split_ctas = min(wave, tail*max_parts)`.
- `:100-115` partial tile/part mapping, `:178-204` FP32 partial store, `:209-220` reduce kernel, `:287-310` launch (grid = full + split_ctas, reduce grid = tail*kReductionBlocks).
- `src/ops/linear/kernels/fp8/fp8_a8.cu:19-80` `fp8_a8_quantize_kernel`: one block per token, 256 threads, 2 blocks/SM,
  each thread holds K/512 bf16 pairs in registers, block max via warp shuffle then smem, one pass of E4M3 conversion.

## Design (ours)

- Host policy `src/kernels/fp8_gemm_tail.rs`: wave = 170 CTAs, tail = tiles % 170, admitted when 0 < tail <= 85 and K/128 >= 2;
  parts per tail tile = min(4, K/128); partial CTAs = min(170, tail*parts); distributed evenly (`parts`, `first`).
- Applies to the 128x256 mxf8 tile only (single projection and the pair kernel), through `stream_forward/fp8_gemm_tail.rs`.
- Kernels `fp8_gemm_tail_partial` (256 thr, 99392 B dynamic smem, grid full+partials) and `fp8_gemm_tail_reduce`
  (256 thr, no smem, grid tail*32). Full-wave CTAs run the unchanged epilogue; split CTAs write FP32 to a workspace;
  reduce sums parts in order, applies the activation and weight scales, rounds to BF16 (and writes the raw plane if requested).
- Admission by grid (tiles = ceil(rows/128) * N/256, K=5120): 4 -> 16 split CTAs (grid 1020+16); 68 -> 170 split CTAs;
  grids 128, 320, 768 are NOT admitted (tail 128, 150, 88 > 85), as in NInfer's half-wave rule. The launches named in the task
  as badly underfilled ([128], [768]) therefore stay unsplit. A looser rule needs GPU measurement and was not tried.

## Expected effect

Only grids with tail <= 85 gain; the final wave drops from a full-K tile to about K/4 per CTA. The saving at 32K is **not measured
and not estimated**; the measured [1024] grid (768 launches) has tail 4, the best case for the rule.

## Not done

- Quantize improvement (A8 fold/cheapening): not implemented; quantize geometry recorded above. 
- Looser admission for grids [128]/[320]/[768].

## Limits

Op check `fp8-gemm-tail-check` compares against the current kernel and host FP64 on E4M3 operands; it cannot run here.
Tolerance: max(1 BF16 ulp, 2e-3 relative). GPU NOT RUN.
