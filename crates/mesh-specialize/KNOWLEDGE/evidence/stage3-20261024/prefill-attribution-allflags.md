# All-flags prefill attribution vs NInfer dev 2c94555b (FP8 KV), stage-3 final

Same profiler and basis as `prefill-attribution.md` (Phase 0). Ours: `MESH_SPECIALIZE_STREAM_PROFILE=prefill`, which
synchronizes after every launch, so the kernel durations are comparable with the Phase-0 tables but launch gaps are
not counted. Bundle 0d01e3fde, env = `all-flags-fp8.env`: the fastest stack plus all ten stage-3 lanes. NInfer is the
Phase-0 nsys of `ninfer-serve --kv-dtype fp8`. Raw per-kernel table: `allflags-vs-base.txt`
(`qualF/run/profile-all-fp8-*.json` on Carrack).

## Totals (ms, sum of kernel durations)

| Cell | Baseline ours | All flags | NInfer | All flags / NInfer |
|---|---|---|---|---|
| 8K (pg19-8k) | 627.2 | 596.3 | 585.8 | 1.018 |
| 32K (wiki-32k) | 3096.0 | 2931.8 | 2843.0 | 1.031 |

The lanes removed 164 ms at 32K and 31 ms at 8K; 89 ms and 10.5 ms are left.

## What the lanes changed at 32K (kernel sums)

| Lane | Before | After | Saved |
|---|---|---|---|
| R1 + R5: GDN Q/K norm folded into prepare | `gdn_qk_norm` 52.0 + `gdn_chunk_ninfer_prepare` 25.2 | `gdn_chunk_ninfer_prepare_fused` 29.3 | 47.9 |
| R2: prompt attention v3 at 255 registers | v2 main 865.0 + merge 58.2 | v3 main 809.9 + merge 59.0 | 54.3 |
| R3: attention prep fusion | `attention_qk_prepare` 34.0 + `attention_gate_bf16` 30.8 | `attention_prep_qk_fused` 13.3 + `attention_gate_fused` 6.9 + `attention_prep_kv_encode` 4.2 | 40.4 |
| R4: FP8 GEMM tail split | `_pair` 416.1 | `_pair` 18.7 + `fp8_gemm_tail_partial` 377.1 + reduce 3.5 | 16.8 |
| R1: FP8 row quantize | `fp8_quantize_bf16` 51.8 | `fp8_quantize_bf16_rows` 36.4 | 15.4 |
| R7: residual/embedding norms | 31.2 + 20.0 | 30.2 + 13.5 | 7.5 |

## What is left at 32K, per kernel family (all flags minus NInfer)

| Family | Ours | NInfer | Left | Named kernel and next step |
|---|---|---|---|---|
| Prompt attention main | 809.9 | 770.2 | **+39.7** | `attention_prompt_fp8_mma_v3_k_rotated`: three CTA barriers per key tile against NInfer's one; adopt `mxfp8_tiled_mma.cuh`'s convert-in-place, single-barrier loop (`ninfer-structural-comparison-20261024.md` item 3) |
| FP8 activation quantize | 36.4 | 18.5 | +17.9 | `fp8_quantize_bf16_rows`: 14 us per launch vs NInfer's 6-8 us at the same grid; match `fp8_a8_quantize_kernel`'s vector width |
| GDN (all) | 252.5 | 235.3 | +17.2 | gating partial/finish 24.8 and gated norm 17.0, against NInfer's fused `prepare_kernel` + `mma_kernel`; fold the gating into the fused prepare |
| Residual/embedding norms | 43.7 | 27.0 | +16.7 | `residual_norm_bf16_prefill`: EXACT div/sqrt epilogue; NInfer uses `rsqrtf` (a CHANGED lane) |
| Attention merge | 59.0 | 54.2 | +4.8 | `attention_prompt_fp8_mma_v3_merge` |
| NVFP4 (all) | 814.9 | 811.2 | +3.7 | at parity |
| FP8 GEMM (all) | 881.7 | 892.2 | **-10.5** | we are now faster |
| **Total** | 2931.8 | 2843.0 | **+88.8** | |

At 8K the same families leave +10.5 ms (1.8%). Prompt attention is close to parity there, and quantize, GDN and
norms make up the rest.

Outside the target prefill, the request also pays the **separate draft prefill (116 ms at 32K, 30 ms at 8K)**, which
no stage-3 lane touches. Its kernel `native_mtp_q8_sliced_k_fc_c8` is 5.1x slower than NInfer's tiled `q8_a16_mma`
prompt GEMM (`ninfer-structural-comparison-20261024.md` section 3). At 32K that is the largest single remaining item
in the full request.
