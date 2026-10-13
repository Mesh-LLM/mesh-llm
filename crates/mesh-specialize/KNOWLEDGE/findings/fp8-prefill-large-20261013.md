# 128x256 mxf8 TMA tile for FP8 A8 prefill

Status: Default (feature e70cc741c, default flipped in the commit that follows it). Outputs are bit-identical.
GPU: RTX 5090 (Carrack GPU0), sm_120a, driver 615.71.09. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/fp8-prefill-large-20261013/` (w71: `qwen-chunked-bench --chunk-size 2048`; OUT=32, two repetitions per arm at 2K/8K; OUT=8, one repetition at 32K; order def / large / large2 / def2. Sanitizers in `w71-san-large-20261013`).

## Diagnosis

Our FP8 A8 prefill projections and NInfer's use the same `kind::mxf8f6f4` unit-scale MMA, the same TMA 128-byte swizzle, K tile and epilogue scaling. The difference is tile size. We ran a 64-token x 128-row CTA tile (32x32 per warp) for every shape and chunk. NInfer's "Bulk" schedule runs 128x256 (64x64 per warp) above a few hundred rows. A larger warp tile halves shared-to-register bytes per MMA and L2-to-shared bytes per MAC. Earlier tile-table trials (32x64, 64x256, 96x256, 192x128) were negative, but they all used the legacy MMA, never used a 64x64 warp tile, and were forced onto every row count.

## Change

`fp8_a8_prefill_tma_mxf8_t128r256` and its `_pair` entry: 128 tokens x 256 rows x K128, 8 warps (2 x 4) of 64x64, 256 threads with thread 0 issuing TMA (no 288-thread launch, no setmaxnreg), 2 stages of 48 KiB, 99,392 B dynamic shared, one CTA per SM. ptxas: 210 registers, no spills. Chunks of at least 1024 rows (`MESH_SPECIALIZE_FP8_PREFILL_LARGE_ROWS`) whose output widths fill whole 256-row tiles take it; the rest keep the 64x128 tile. The TMA map cache key now includes box rows; before, two box sizes for one matrix could collide, and the split-K path's box-128 activation maps already could. The tile-table kernels no longer write a null raw plane.

## Result

| Prompt | Default 64x128 | Large tile | Gain | NInfer d44ab584 (w56) | md5 |
| --- | --- | --- | --- | --- | --- |
| wiki-2k | 163.7 ms | 144.8 ms | -11.5% | 135.1 ms | f5bed0c4 |
| pg19-8k | 736.7 ms | 660.8 ms | -10.3% | 568.8 ms | 81a4a05a |
| wiki-32k | 4039 ms | 3750 ms | -7.2% | 3038 ms | 58f11f25 |

The generated tokens match the default-tile references. memcheck, synccheck and racecheck (`--kernel-name regex=t128r256`, chunked wiki-2k) are clean.

Remaining target-prefill gap: about +10 ms at 2K, +92 ms at 8K and +712 ms at 32K. At 32K, prompt attention is 1547 ms of the default profile (`sanitizer-mtp-20261013/w69-prof32k-san-20261013/l32k/chunkprof-32k.json`). It runs the same 64x64 schedule as NInfer except for an in-shared BF16-to-FP16 V conversion. The FP8 SwiGLU (225 ms) still uses the legacy MMA.
