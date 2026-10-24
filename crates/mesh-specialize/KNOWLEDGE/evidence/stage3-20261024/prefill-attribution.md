# Prefill attribution vs NInfer dev 2c94555b (FP8 KV, speculation off), stage-3 baseline

Carrack GPU0 RTX 5090. Ours: qwen-model-bench, MESH_SPECIALIZE_STREAM_PROFILE=prefill, base bundle 6ff61c633, env SPECULATION=off KV_DTYPE=fp8
KV_FP8_VERIFY_MMA KV_FP8_GROUPED KV_FP8_PROMPT_MMA KV_FP8_PROMPT_MMA_V2 FP8_SWIGLU_TMA=bulk SESSION_ZERO=device. NInfer: nsys around ninfer-serve
--kv-dtype fp8 --prefill-chunk 2048; kernels launched inside the timed request's prefill.* span (dev has no top-level "prefill" range).
Our profiler synchronizes per launch; kernel durations are comparable, launch gaps are not counted. Scripts: attribute.py, prefill-kernels-fp8-32k.txt.

## Families (ms)

| Family | 8K ours | 8K NInfer | 8K delta | 32K ours | 32K NInfer | 32K delta |
|---|---|---|---|---|---|---|
| Attention | 99.4 | 72.7 | +26.7 | 997.5 | 826.7 | **+170.8** |
| GDN | 73.8 | 58.7 | +15.1 | 296.7 | 235.3 | +61.4 |
| FP8 GEMM + quantize | 238.1 | 234.1 | +3.9 | 944.2 | 916.9 | +27.3 |
| Norms/elementwise | 13.9 | 12.0 | +1.9 | 55.7 | 47.3 | +8.3 |
| NVFP4 GEMM | 202.1 | 208.3 | -6.2 | 802.0 | 816.8 | -14.8 |
| Total | 627.2 | 585.8 | +41.4 | 3096.0 | 2843.0 | +253.0 |

## Kernel gaps at 32K (owning lane)

| Gap | Ours | NInfer | Delta | Lane |
|---|---|---|---|---|
| Prompt attention main | attention_prompt_fp8_mma_v2_k_rotated 865.0 (256) | mxfp8_kv_tiled_mma_kernel 770.2 (256) | +94.8 | R2 |
| Attention merge | attention_prompt_fp8_mma_v2_merge 58.2 | causal_tiled_merge_kernel 54.2 | +4.0 | R2 |
| Attention prep | attention_qk_prepare 34.0 + attention_gate_bf16 30.8 + kv_fp8_encode* 6.9 = 71.7 | share of rmsnorm_d128 13.8 + sigmoid_mul 4.9 + rope_fixed 1.5 + write_fp8 1.4 | about +55 | R3 (gate part R1 neutral) |
| GDN Q/K norm | gdn_qk_norm 52.0 | inside rmsnorm_d128 13.8 (shared) | about +40 | R1 (gdn_qk_norm_rows 11.8 measured stage 2) |
| GDN gated norm, prepare, gating | gdn_gated_rms_norm 17.1 + prepare 25.2 + gating 20.3 | prepare_kernel 24.3 + mma_kernel 21.8 | about +16 | R5 |
| GDN conv | causal_conv4_ninfer_prefill 42.3 | causal_conv1d_prefill_pairs 49.9 + state 1.1 | -8.7 (ours faster) | - |
| GDN recurrence | gdn_chunk_ninfer_recurrence 136.7 | chunk_recurrence_kernel 137.8 | -1.1 | - |
| FP8 A8 quantize | fp8_quantize_bf16 51.8 (2560) | fp8_a8_quantize_kernel 18.5 (2304) | +33.3 | R1 (rows 35.1 stage 2) / R4 not done |
| FP8 GEMM (proj + SwiGLU) | pair 416.1 + single 340.1 + swiglu bulk 135.0 = 891.2 | fp8_a8_tma_mma_kernel 887.2 + split_k_reduce 5.0 = 892.2 | about 0 | R4 targets the pair tail |
| NVFP4 (MLP) | swiglu 488.0 + linear_add 268.9 + quantize 45.1 = 802.0 | nvfp4_a4_tma 780.9 + quantize 30.3 = 811.2 | -9 | - |
| Residual/embedding norms | residual_norm_bf16_v2 31.2 + embedding_norm 20.0 | rmsnorm_cta 21.4 + rmsnorm_warp 5.6 | about +24 | none yet (candidate R7) |

Reading: at 32K the remaining FP8 prefill gap is +253 ms (8.9%). Attention is two thirds of it (main kernel +95, prep about +55),
then the GDN Q/K norm and the FP8 A8 quantize (both addressed by R1 row kernels), and residual/embedding norms (+24, no lane yet).
FP8 GEMMs now match NInfer in aggregate; R4's tail split targets the 1024-tile pair launches.
