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

## 2026-11-07: not bit-identical to t64r128; triple routing fix

Evidence: `$RT/evidence/fp8-triple-diagnostic-ab-galaxy-20261107-v2` (Carrack RTX 5090). At 512 rows the default (LARGE on, threshold 512) and `MESH_SPECIALIZE_FP8_PREFILL_LARGE=off` generate different tokens: bf16 KV first diverges at generated index 24, fp8 KV at index 0. `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on` diverges from the default at the same indices, because the triple entry only has the `t64r128` form while the default runs attention Q and the K/V pair on `t128r256` at 512 rows and above. At 106 rows, below the threshold, TRIPLE is token-identical to the default and 2.1-2.5% faster at prefill. The "bit-identical" claim above held only for the w71 runs at the earlier 1,024-row threshold and is withdrawn. The module doc in `fp8_prefill_tma.rs` now says so.

Fix (host only): `Fp8Tma::triple_tile(rows, [q, k, v])` returns `None` when the large tile is loaded and any of the three widths would take it alone (`triple_declines`). That covers the Q single (`tile`) and the K/V `pair_tile`, since a pair takes the large tile only when both widths do. The existing Q single plus K/V pair path then runs unchanged. With TRIPLE unset, `triple_tile` still returns `None` at its first line. The arena lifetime extension in `fp8_prefill_triple::prepare` stays keyed on the plan's `max_rows >= 9`. One plan serves every chunk of up to `max_rows` rows, so the triple can still run on short chunks. Where it declines, the extension only changes arena offsets, not sizes or arithmetic. Unit tests: `fp8_prefill_tma/triple_large_tests.rs`. They are Linux-gated with `stream_forward` and were not run on the macOS host. Not yet re-measured on GPU.


## Diagnostic A/B of TRIPLE and LARGE (2026-11-07)

Root `$RT/evidence/fp8-triple-diagnostic-ab-galaxy-20261107-v2` (4944 s, SHA256SUMS verified, services unchanged, comfyui-mcp
inactive). Current product (xtask e637d1d8, PTX 90182bee), MTP4, 64 output tokens, 4 alternating pairs per cell with a rotating
arm order. Arms: default, `MESH_SPECIALIZE_FP8_PREFILL_LARGE=off`, `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=on` and TRIPLE plus
`MESH_SPECIALIZE_FP8_PREFILL_T64_MAINLOOP=on`. The table shows the median per-pair arm/default prefill ratio and the first
generated index that differs from the default (identical in every pair of a cell). This run uses the TRIPLE routing before the
large-tile decline was added.

| Cell | default prefill | LARGE=off | TRIPLE | TRIPLE+T64 |
|---|---|---|---|---|
| FP8 106 | 18.60 ms | 1.0042, identical | 0.9857, identical | 0.9811, identical |
| BF16 512 | 39.97 ms | 1.0503, differs at 24 | 1.0084, differs at 24 | 1.0111, differs at 24 |
| FP8 512 | 40.68 ms | 1.0452, differs at 0 | 0.9903, differs at 1 | 1.0006, differs at 1 |
| BF16 2048 | 131.34 ms | 1.1552, differs at 3 | 1.0217, identical | 1.0250, identical |
| FP8 2048 | 133.66 ms | 1.1487, differs at 4 | 1.0225, identical | 1.0228, identical |

Findings:
- LARGE is not bit-identical to the t64r128 tile at any measured length of at least 512 rows. The divergence is deterministic.
- At 512 rows, TRIPLE skipped the large tile that the default uses for Q/K/V, so it inherited the LARGE=off divergence. At 2048 it
  is identical but about 2.2% slower in prefill. Below the large-tile threshold TRIPLE is identical and 1.4-2.5% faster
  (BF16 106 v1: 0.9793 / 0.9753; FP8 106 here: 0.9857 / 0.9811).
- Routing fix in the tree: `Fp8Tma::triple_tile(rows, channels)` declines whenever any of Q/K/V would take the large tile, so
  chunks at or above the threshold keep the default path. Expected: identical and neutral at 512 and 2048, with the 106-row gain
  unchanged. The routing-fixed bundle has not been re-measured yet.
- Decode-cost entries above 1 (for example BF16 512, 1.13-1.18) come from the diverged token streams, which changes MTP
  acceptance. They are not a decode-kernel effect.
